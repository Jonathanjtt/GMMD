"""exp6 student training: the DCT band-diagonal mixture network on cached TEACHER ENDPOINTS
(preregistration.md, addendum A).

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.train --tag dct_endpoints        # resumes if interrupted

Identical to exp5's ``train --data endpoints`` (``gmmd/exp5/train.py``: same data loader, batch
composition, optimiser, schedule, EMA, evaluation cadence, checkpoint selection and resume logic) except
for the model and the likelihood: :class:`gmmd.exp6.student.DCTMixtureStudent` (fixed weights 1/K, K x B
conditional band variances) and :func:`gmmd.exp6.student.dct_standardized_nll` (exact, standardised by
the per-interval, per-band reference variances ``lambda_ref,j,b`` = median over the training pairs of
the endpoints' unbiased band spread).  Checkpoints: ``outputs/exp6_dct_fisher/student/<tag>/``.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5.train import PairData, _append, _ema_update
from gmmd.exp6 import common as C
from gmmd.exp6.student import DCTMixtureStudent, dct_standardized_nll
from gmmd.exp5.student import count_parameters

__all__ = ["band_reference_log_variances", "evaluate_pairs_dct", "main"]


def band_reference_log_variances(data, basis, n_intervals):
    """``log lambda_ref,j,b``: per interval, the median over its training pairs of each band's unbiased
    endpoint spread (the bank's rows around their own mean)."""
    out = []
    for j in range(n_intervals):
        rows = []
        for i in data.by_j.get(j, []):
            Y = data.pairs[i]["bank"].float()
            Yc = basis.fwd(Y - Y.mean(0, keepdim=True)).double()
            rows.append((basis.band_sum(Yc ** 2).sum(0) / (basis.n_b.double() * (len(Y) - 1))).cpu().numpy())
        if not rows:
            raise RuntimeError(f"no training pairs for interval {j}")
        out.append(np.log(np.median(np.stack(rows), 0)).tolist())
    return out


@torch.no_grad()
def evaluate_pairs_dct(student, data, basis, M, seed, batch=8):
    """Per-interval standardised NLL per dimension of fixed bank draws (exp5's protocol)."""
    student.eval()
    g = torch.Generator(device=data.device).manual_seed(int(seed))
    per = {}
    for s in range(0, len(data), batch):
        idx = list(range(s, min(s + batch, len(data))))
        x = torch.stack([data.pairs[i]["x"] for i in idx])
        j = torch.as_tensor([data.pairs[i]["j"] for i in idx], device=data.device)
        z = torch.stack([data.draw(i, M, g) for i in idx])
        _, means, loglam = student(x, j)
        nll = dct_standardized_nll(z, x.reshape(len(idx), -1), means.reshape(len(idx), student.K, -1), loglam,
                                   student.log_lamref[j], basis)
        for k, i in enumerate(idx):
            per.setdefault(data.pairs[i]["j"], []).append(float(nll[k].mean()))
    out = {str(j): dict(nll=float(np.mean(v)), n_pairs=len(v)) for j, v in sorted(per.items())}
    out["mean_nll"] = float(np.mean([v["nll"] for k, v in out.items()]))
    student.train()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--tag", default="dct_endpoints")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    c5 = C.cfg5(cfg)
    cs = c5["student"]
    dev = torch.device(a.device)
    tf = bool(cfg["precision"]["student_tf32"])
    torch.backends.cudnn.allow_tf32 = tf
    torch.backends.cuda.matmul.allow_tf32 = tf
    out = C.out_dir(cfg) / "student" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    steps = int(a.steps or cs["main_steps"])
    nI = int(c5["partition"]["n_intervals"])
    trajs = [n for n, _ in C5.split_seeds(c5, "train")]
    train = PairData(c5, [("train", "endpoints", trajs)], nI, dev, kind="endpoints")
    val = PairData(c5, [("val", "refs", [n for n, _ in C5.split_seeds(c5, "val")])], nI, dev, kind="endpoints")
    C.log(f"exp6 train {a.tag}: {len(train)} training pairs (endpoints), {len(val)} val pairs (ref set A)")
    teacher = C5.build_teacher(c5, dev, tf32=tf)
    parts = C5.partition(c5, teacher)
    basis = C.basis_for("dct", cfg, teacher.image_shape, dev)
    ckpt_last = out / "ckpt_last.pt"
    ck = torch.load(ckpt_last, map_location="cpu", weights_only=False) if ckpt_last.exists() else None
    if ck is not None:
        intervals = ck["arch"]["intervals"]
        C.log(f"resuming {a.tag} from step {ck['step']}")
    else:
        lr = band_reference_log_variances(train, basis, nI)
        intervals = [dict(j=iv.j, sigma_start=iv.sigma_start, mean_gap=iv.mean_gap, log_lamref=lr[iv.j],
                          v_anc=iv.v_anc, terminal=iv.terminal) for iv in parts]
    student = DCTMixtureStudent.from_teacher(teacher.model, c5["teacher"]["config"], intervals,
                                             n_components=int(cs["n_components"]), perturb=float(cs["perturb"]),
                                             seed=a.seed, head_width=int(cs["head_width"]),
                                             embed_dim=int(cs["embed_dim"]), n_bands=basis.B)
    meta = dict(sigma_max=float(teacher.sde.sigma_max), image_shape=list(teacher.image_shape), n_intervals=nI,
                teacher=C5.teacher_id(teacher), partition=C5.partition_table_dicts(parts), data="endpoints (exp5 train, E=4)",
                family="dct", basis=basis.describe(), weights="fixed 1/K", tag=a.tag,
                prior="x_T = sigma_max * N(0, I) from a CPU generator seeded by the image seed",
                draw_seed="seed_of(71, image seed)", precision=dict(train_tf32=tf), git=C5.git_state())
    del teacher
    torch.cuda.empty_cache()
    student.to(dev).train()
    ema = DCTMixtureStudent.from_arch(student.arch()).to(dev)
    ema.load_state_dict(student.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    head_names = {n for n, _ in student.named_parameters()
                  if n.startswith("head.") or n.startswith("embed.")
                  or any(n.startswith(f"net.all_modules.{i}.") for i in student._out_idx)}
    trunk = [p for n, p in student.named_parameters() if p.requires_grad and n not in head_names]
    headp = [p for n, p in student.named_parameters() if p.requires_grad and n in head_names]
    opt = torch.optim.AdamW([dict(params=trunk, lr=float(cs["lr"])), dict(params=headp, lr=float(cs["lr_head"]))],
                            betas=(0.9, 0.999), weight_decay=float(cs["weight_decay"]))
    base_lrs = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator(device=dev).manual_seed(int(a.seed) + 12345)
    cpu_rng = np.random.default_rng(int(a.seed) + 777)
    step, best = 0, float("inf")
    if ck is not None:
        student.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step, best = int(ck["step"]), float(ck["best"])
        gen.set_state(ck["gen_state"])
        cpu_rng.bit_generator.state = ck["cpu_rng"]
    B, M = int(cs["batch_pairs"]), int(cs["samples_per_pair"])
    warm = int(cs["warmup"])
    curves = out / "curves.jsonl"
    C.log(f"student: {count_parameters(student)} parameters ({count_parameters(student, True)} trainable); "
          f"B={B} pairs x M={M} rows; steps {step}->{steps}")
    if step == 0:
        ev = evaluate_pairs_dct(ema, val, basis, 16, seed=999)
        _append(curves, dict(step=0, val=ev))
        C.log(f"step 0 val NLL {ev['mean_nll']:.4f}")
    run_loss, run_j = [], {}
    t0 = time.perf_counter()
    while step < steps:
        frac = step / max(1, steps)
        mult = min(1.0, (step + 1) / max(1, warm)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g_, b in zip(opt.param_groups, base_lrs):
            g_["lr"] = b * mult
        x, j, z, _ = train.batch(B, M, gen, cpu_rng)
        _, means, loglam = student(x, j)
        nll = dct_standardized_nll(z, x.reshape(B, -1), means.reshape(B, student.K, -1), loglam,
                                   student.log_lamref[j], basis)
        loss = nll.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), float(cs["grad_clip"])))
        opt.step()
        _ema_update(ema, student, float(cs["ema"]))
        step += 1
        run_loss.append(loss.item())
        for jj, v in zip(j.tolist(), nll.mean(1).tolist()):
            run_j.setdefault(jj, []).append(v)
        if step % int(cs["eval_every"]) == 0 or step == steps:
            ev = evaluate_pairs_dct(ema, val, basis, 16, seed=999)
            with torch.no_grad():
                dl = (loglam - student.log_lamref[j][:, None, :]).float()
            rec = dict(step=step, loss=float(np.mean(run_loss)), grad_norm=gn, lr=opt.param_groups[0]["lr"],
                       train_nll={str(k): float(np.mean(v)) for k, v in sorted(run_j.items())},
                       loglam_offset_mean=float(dl.mean()), loglam_offset_absmax=float(dl.abs().max()),
                       val=ev, seconds=time.perf_counter() - t0)
            _append(curves, rec)
            C.log(f"step {step}: loss {rec['loss']:.4f} | val NLL {ev['mean_nll']:.4f} | " +
                  " ".join(f"j{k}:{v['nll']:.3f}" for k, v in ev.items() if k != "mean_nll") +
                  f" | {rec['seconds']:.0f}s")
            run_loss, run_j = [], {}
            state = dict(arch=student.arch(), meta=meta, step=step, ema=ema.state_dict())
            if ev["mean_nll"] < best:
                best = ev["mean_nll"]
                torch.save(dict(state, best=best, val=ev), out / "ckpt_best.pt")
            if step % int(cs["ckpt_every"]) == 0 or step == steps:
                tmp = out / "ckpt_last.tmp.pt"
                torch.save(dict(state, model=student.state_dict(), opt=opt.state_dict(), best=best,
                                gen_state=gen.get_state(), cpu_rng=cpu_rng.bit_generator.state), tmp)
                tmp.rename(ckpt_last)
    torch.save(dict(arch=student.arch(), meta=meta, step=step, ema=ema.state_dict(), best=best), out / "ckpt_final.pt")
    C5.dump(dict(tag=a.tag, steps=step, best_val_nll=best, seconds=time.perf_counter() - t0, n_train_pairs=len(train),
                 parameters=count_parameters(student), trainable=count_parameters(student, True), config=cs, meta=meta),
            out / "train_summary.json")
    C.log(f"train {a.tag} done: {step} steps, best val NLL {best:.4f}")


if __name__ == "__main__":
    main()
