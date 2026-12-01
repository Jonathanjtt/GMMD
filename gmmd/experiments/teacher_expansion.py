"""Expand the clean teacher bank to 1024, preserving the original 64 images.

Full 2000-step EMA teacher only. New images use Exp4's prior and three
independent per-image noise streams at the original 800/840 boundaries.
Completed batches are immutable; checkpoints resume unfinished trajectories.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT/"outputs/exp6_latent_feasibility"
DEFAULT = ROOT/"outputs/exp6_teacher_expansion_n1024"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2)+"\n")
    temp.replace(path)


def initialize(out):
    bank = PILOT/"teacher_images.npz"
    manifest = json.loads((PILOT/"manifest.json").read_text())
    with np.load(bank, allow_pickle=False) as a:
        x = a["images"]
    assert x.shape == (64,3,256,256) and x.dtype == np.uint8
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in x] == manifest["image_sha256"]
    checkpoint = ROOT/"data/checkpoints/ve/celebahq_256_ncsnpp_continuous/checkpoint_48.pth"
    protocol = dict(target_total=1024, reused_images=64, new_images=960, prior_seed_base=1000000,
                    pilot_bank=str(bank), pilot_bank_sha256=digest(bank),
                    checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                    config="ve/celebahq_256_ncsnpp_continuous", steps=2000, use_ema=True,
                    predictor="reverse_diffusion", corrector="none", noise_removal=True,
                    precision="fp32; TF32 disabled", stage_boundaries=[0,800,840,2000],
                    noise_seed_rule="gmmd.pipeline.stage_seed(prior_seed, prefix/segment/suffix)",
                    prior="CPU generator per prior_seed; sigma_max * standard normal",
                    uint8_rule="clip(final_predictor_mean * 255, 0, 255).astype(uint8), NHWC",
                    pipeline_source_commit="16b14f9caea49d4d2512dd1be6f122526cffed33",
                    split_rule="Fresh val128/test128 from new images only; all original 64 are in train768; seed 20261103")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("samples", "state", "progress", "locks"):
        (out/name).mkdir(exist_ok=True)
    p = out/"protocol.json"
    if p.exists():
        assert json.loads(p.read_text()) == protocol, "Existing expansion protocol differs"
    else:
        atomic_json(p, protocol)
    return protocol


def completed(out, protocol):
    rows = {}
    for p in sorted((out/"samples").glob("batch*.npz")):
        with np.load(p, allow_pickle=False) as a:
            seeds, images = a["seeds"], a["images"]
            metadata = json.loads(str(a["metadata_json"]))
        assert images.dtype == np.uint8 and images.shape == (len(seeds),256,256,3)
        assert metadata["protocol_sha256"] == digest(out/"protocol.json")
        assert metadata["teacher"]["checkpoint_sha256"] == protocol["checkpoint_sha256"]
        assert metadata["steps"] == metadata["nfe_per_image"] == 2000
        assert metadata["seeds"] == seeds.tolist()
        for i, seed in enumerate(seeds):
            seed = int(seed)
            assert 1000064 <= seed < 1001024 and seed not in rows, (seed,p)
            assert hashlib.sha256(images[i].tobytes()).hexdigest() == metadata["image_sha256"][i]
            rows[seed] = (p, i)
    return rows


def full_sample(teacher, seeds, *, batch_size, checkpoint, progress, block=100, stop_after=None):
    """Run/resume the vendored sampler; stop_after is only for analytic tests."""
    import torch
    from gmmd import pipeline as P
    boundaries = [0,800,840,teacher.sde.N] if teacher.sde.N == 2000 else [0,teacher.sde.N]
    stages = ["prefix", "segment", "suffix"] if teacher.sde.N == 2000 else ["prefix"]
    step, previous_s, resume = 0, 0., None
    if checkpoint.exists():
        resume = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert resume["seeds"] == list(seeds) and resume["steps"] == teacher.sde.N
        assert resume["protocol_sha256"] == progress["protocol_sha256"]
        assert resume["checkpoint_sha256"] == progress.get("checkpoint_sha256")
        assert resume["batch_size"] == batch_size
        step, previous_s = resume["next_step"], resume["sampling_s"]
        x, x_mean = resume["x"].to(teacher.device), resume["x_mean"].to(teacher.device)
    else:
        x = P.prior_sample(teacher, seeds)
        x_mean = x
    started = time.perf_counter()
    for index, (left, right, stage) in enumerate(zip(boundaries[:-1], boundaries[1:], stages)):
        if step >= right:
            continue
        generators = P.Generators(seeds, stage, teacher.device)
        if resume is not None and resume["stage"] == stage:
            for g, state in zip(generators.gens, resume["generator_states"]):
                g.set_state(state)
        for start in range(max(left, step), right, block):
            end = min(start+block, right)
            x, x_mean, _ = P.fine_steps(teacher, x, start, end, generators, batch_size)
            if teacher.device.type == "cuda": torch.cuda.synchronize(teacher.device)
            assert torch.isfinite(x).all() and torch.isfinite(x_mean).all(), f"Nonfinite teacher state at step {end}"
            elapsed = previous_s+time.perf_counter()-started
            state = dict(seeds=list(seeds), steps=teacher.sde.N, next_step=end, stage=stage,
                         protocol_sha256=progress["protocol_sha256"], x=x.cpu(), x_mean=x_mean.cpu(),
                         checkpoint_sha256=progress.get("checkpoint_sha256"),batch_size=batch_size,
                         generator_states=[g.get_state().cpu() for g in generators.gens], sampling_s=elapsed)
            temp = checkpoint.with_suffix(".pt.tmp")
            torch.save(state, temp); temp.replace(checkpoint)
            atomic_json(Path(progress["path"]), dict(progress, next_step=end, sampling_s=elapsed,
                        seeds=list(seeds), projected_remaining_s=elapsed/max(end,1)*(teacher.sde.N-end)))
            print(f"seeds={seeds[0]}..{seeds[-1]} step={end}/{teacher.sde.N} elapsed={elapsed:.1f}s", flush=True)
            if stop_after is not None and end >= stop_after:
                return None, elapsed
    return x_mean, previous_s+time.perf_counter()-started


def generate(args, protocol):
    import torch
    from gmmd.teachers.score_sde.teacher import ScoreSDETeacher
    assert 0 <= args.shard < 15 and 1 <= args.limit <= 64 and args.batch > 0
    left = 1000064+64*args.shard
    seeds = list(range(left,left+args.limit))
    with (args.out/"locks"/f"shard{args.shard:02d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        found = completed(args.out, protocol)
        todo = [s for s in seeds if s not in found]
        if not todo:
            print("All requested seeds completed; no teacher constructed", flush=True); return
        print(f"Loading teacher, shard={args.shard}, missing={len(todo)}, batch={args.batch}", flush=True)
        start = time.perf_counter()
        teacher = ScoreSDETeacher.from_config(protocol["config"], protocol["checkpoint"], device=args.device,
                  use_ema=True, allow_tf32=False, deterministic_cudnn=False)
        assert teacher.info["checkpoint_sha256"] == protocol["checkpoint_sha256"]
        torch.backends.cudnn.benchmark = False
        assert teacher.sde.N == 2000 and teacher.image_shape == (3,256,256)
        model_load_s = time.perf_counter()-start
        protocol_sha = digest(args.out/"protocol.json")
        for offset in range(0,len(todo),args.batch):
            subset = todo[offset:offset+args.batch]
            name = f"batch{min(subset)}_{max(subset)}"
            destination = args.out/"samples"/f"{name}.npz"
            assert not destination.exists()
            checkpoint = args.out/"state"/f"{name}.pt"
            if args.device.startswith("cuda"): torch.cuda.reset_peak_memory_stats()
            y, seconds = full_sample(teacher,subset,batch_size=args.batch,checkpoint=checkpoint,
                     progress=dict(path=str(args.out/"progress"/f"shard{args.shard:02d}.json"),
                                   protocol_sha256=protocol_sha,checkpoint_sha256=protocol["checkpoint_sha256"],
                                   job_id=os.environ.get("SLURM_JOB_ID")))
            raw = y.cpu().permute(0,2,3,1).numpy()
            images = np.clip(raw*255,0,255).astype(np.uint8)
            assert images.shape == (len(subset),256,256,3)
            metadata = dict(method="teacher", protocol_sha256=protocol_sha, teacher=teacher.describe(),
                            seeds=subset, steps=2000, nfe_per_image=2000, sampling_s=seconds,
                            seconds_per_image=seconds/len(subset), model_load_s=model_load_s,
                            gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
                            peak_cuda_gib=torch.cuda.max_memory_allocated()/2**30 if args.device.startswith("cuda") else None,
                            raw_range=dict(min=float(raw.min()),max=float(raw.max()),mean=float(raw.mean()),
                                           clipped_fraction=float(((raw<0)|(raw>1)).mean())),
                            image_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in images],
                            job_id=os.environ.get("SLURM_JOB_ID"),torch=torch.__version__)
            temp = destination.with_suffix(".npz.tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f,images=images,seeds=np.asarray(subset),metadata_json=json.dumps(metadata))
            temp.replace(destination)
            atomic_json(destination.with_suffix(".json"),metadata)
            from PIL import Image
            columns = min(8,len(images)); rows = (len(images)+columns-1)//columns
            grid = np.zeros((rows*256,columns*256,3),dtype=np.uint8)
            for i,image in enumerate(images): grid[i//columns*256:(i//columns+1)*256,i%columns*256:(i%columns+1)*256]=image
            Image.fromarray(grid).save(destination.with_suffix(".png"))
            checkpoint.unlink()
            print(json.dumps(dict(completed=str(destination), n=len(images),sampling_s=seconds,
                                  seconds_per_image=seconds/len(images),gpu=metadata["gpu"])),flush=True)


def finalize(args, protocol):
    rows = completed(args.out,protocol)
    assert len(rows)==960, f"Only {len(rows)}/960 new teacher images are complete"
    target = args.out/"teacher_images_1024.npz"
    if target.exists(): raise FileExistsError(f"Preserving completed bank {target}")
    with np.load(protocol["pilot_bank"],allow_pickle=False) as a: old=a["images"]
    images = [v for v in old]
    cache = {}
    for seed in range(1000064,1001024):
        path,index = rows[seed]
        if path not in cache:
            with np.load(path,allow_pickle=False) as a: cache[path]=a["images"]
        images.append(cache[path][index].transpose(2,0,1))
    images = np.stack(images)
    hashes = [hashlib.sha256(v.tobytes()).hexdigest() for v in images]
    assert len(set(hashes))==1024
    np.testing.assert_array_equal(images[:64],old)
    shuffled = np.random.default_rng(20261103).permutation(np.arange(64,1024))
    val,test = shuffled[:128],shuffled[128:256]
    train = np.concatenate([np.arange(64),shuffled[256:]])
    with target.with_suffix(".npz.tmp").open("wb") as f:
        np.savez_compressed(f,images=images,seeds=np.arange(1000000,1001024),train=train,val=val,test=test)
    target.with_suffix(".npz.tmp").replace(target)
    atomic_json(args.out/"manifest.json",dict(n=1024,reused=64,new=960,bank_sha256=digest(target),
                protocol_sha256=digest(args.out/"protocol.json"),image_sha256=hashes,
                splits=dict(train=train.tolist(),val=val.tolist(),test=test.tolist()),
                note="All pilot images are training-only in this new experiment; original pilot bank and splits are unchanged."))
    print(f"Complete: {target}; train768/val128/test128",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["init","generate","status","finalize"])
    p.add_argument("--out",type=Path,default=DEFAULT)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--limit",type=int,default=64)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--device",default="cuda")
    args=p.parse_args(); protocol=initialize(args.out)
    if args.stage=="generate": generate(args,protocol)
    elif args.stage=="finalize": finalize(args,protocol)
    else: print(json.dumps(dict(reused=64,new_completed=len(completed(args.out,protocol)),new_target=960,out=str(args.out))))


if __name__=="__main__": main()
