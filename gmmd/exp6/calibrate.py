"""exp6 Stage 0 on the GPU: oracle audit, TF32-vs-strict-fp32 fits, and H200 timing.

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.calibrate --parts oracle tf32 timing evaltime

Data: exp5 TRAIN anchors (trajectories 0-3) -- neither exp6 selection (val) nor confirmation (test
4-7) data; ``evaltime`` times the evaluation path on development pair test traj 0 (no metric value
is used for any decision).  Writes ``outputs/exp6_dct_fisher/calibration/*.json``.

* oracle : ``VEConditionalScores`` against an independent recomputation -- a direct
  ``teacher.model(x, sigma)`` call with ``sigma = 0.01 (348 / 0.01)^s`` from the closed form at the
  END-state time ``s`` plus ``(x_t - x) / (sigma_t^2 - sigma_s^2)``; the pure-noise normalisation
  ``-<s(y), y> sigma^2 / ||y||^2 ~ 1`` at the start of the chain (evaluating at the wrong time would
  give sigma_s^2 / sigma_t^2 ~ 0.12); image range of the teacher's final images.
* tf32   : the DCT joint-Fisher fit (h = 0.5, 25 iterations, 4 anchors, j = 1, 5, 8) with the score
  network in TF32 vs strict fp32, IDENTICAL init and noise seeds; differences in component SDs and
  in log band variances, next to an independent-seed replicate of the fp32 fit as the yardstick.
* timing : seconds per iteration (warm-up excluded, synchronised), oracle calls and peak memory for
  IBW, iso joint-Fisher and DCT joint-Fisher on the same 4 anchors at j = 1, 5, 8; the score network
  alone on the same 128 images per iteration.
* evaltime : one fit snapshot's evaluation (32 draws, fp32 Tweedie denoising, DINOv2 + pixel
  features, MMD tests, held-out NLL of 64 references).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from gmmd import ibw_batched
from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5 import grid as G
from gmmd.exp5 import ibw_targets as IT
from gmmd.exp6 import common as C
from gmmd.exp6 import dct as DC
from gmmd.exp6 import fisher as FI

TIMING_J = (1, 5, 8)
TRAJS = (0, 1, 2, 3)


def _sync():
    torch.cuda.synchronize()


def _anchors(c5, split, trajs, j, dev):
    return torch.stack([C5.load_anchor(c5, split, n, j) for n in trajs]).to(dev)


def _init(teacher, iv, x, K, split, trajs, vid=0):
    seeds = [G.seed_of(C5.NS_INIT, C5.sid(split), n, iv.j, vid) for n in trajs]
    m0, v0, _ = IT.initial_mixture("prior_free", teacher, iv, x, K, seeds, spread=1.0, var="gap")
    return m0, v0


def _noise_seeds(split, trajs, j, vid=0):
    return [G.seed_of(C5.NS_NOISE, C5.sid(split), n, j, vid) for n in trajs]


# ----------------------------------------------------------------------------------------- oracle
def part_oracle(cfg, c5, dev):
    teacher = C5.build_teacher(c5, dev, tf32=False)
    parts = C5.partition(c5, teacher)
    d = int(np.prod(teacher.image_shape))
    sig = lambda t: 0.01 * (348.0 / 0.01) ** float(t)
    rows = []
    with IT.tf32(False), torch.no_grad():
        for j in (0, 4, 8, 9):
            iv = parts[j]
            x_t = C5.load_anchor(c5, "train", 0, j)[None].to(dev)
            tgt = IT.make_target(teacher, iv, x_t)
            g = torch.Generator(device=dev).manual_seed(1234 + j)
            x = x_t.reshape(1, -1) + math.sqrt(iv.v_anc) * torch.randn((4, d), generator=g, device=dev)
            b = tgt(x, torch.zeros(4, dtype=torch.long, device=dev))
            sig_t, sig_s = sig(iv.t_start), sig(iv.t_end_state)
            lab = torch.full((4,), sig_s, device=dev)
            s_direct = teacher.model(x.reshape(4, *teacher.image_shape), lab).reshape(4, -1)
            b_ind = s_direct + (x_t.reshape(1, -1) - x) / (sig_t ** 2 - sig_s ** 2)
            rel = float((b - b_ind).norm() / b_ind.norm())
            rows.append(dict(j=j, t_start=iv.t_start, t_end_state=iv.t_end_state, sigma_start=sig_t,
                             sigma_end=sig_s, sigma_start_partition=iv.sigma_start, sigma_end_partition=iv.sigma_end_state,
                             gap=iv.gap, gap_closed_form=sig_t ** 2 - sig_s ** 2, oracle_rel_diff=rel,
                             target_describe=tgt.describe()))
            C.log(f"oracle j{j}: rel diff {rel:.2e}; sigma_t {sig_t:.6g} (partition {iv.sigma_start:.6g}), "
                  f"sigma_s {sig_s:.6g} (partition {iv.sigma_end_state:.6g})")
        iv = parts[0]
        g = torch.Generator(device=dev).manual_seed(99)
        sig_s = sig(iv.t_end_state)
        y = sig_s * torch.randn((8, d), generator=g, device=dev)
        s = teacher.score(y.reshape(8, *teacher.image_shape), iv.t_end_state).reshape(8, -1)
        ratio = float((-(s * y).sum(1) * sig_s ** 2 / (y * y).sum(1)).mean())
        with np.load(C5.ref_path(c5, "test", 0, 9)) as z:          # development pair: range only
            fin = z["A"]
    out = dict(rows=rows, pure_noise_ratio=dict(value=ratio, sigma=sig_s,
                                                expected="~1 (score of p_s at y = sigma_s z); ~0.12 if "
                                                         "evaluated at the start time instead"),
               final_image_range=dict(min=float(fin.min()), max=float(fin.max()), mean=float(fin.mean())),
               data_centered=False, image_shape=list(teacher.image_shape),
               note="oracle = VEConditionalScores (exp5/IBW), compared with a direct NCSN++ call at the "
                    "closed-form sigma of the END-state time plus the exact forward-kernel term")
    C.log(f"pure-noise normalisation ratio {ratio:.4f}; final images in [{out['final_image_range']['min']:.3f}, "
          f"{out['final_image_range']['max']:.3f}]")
    return out


# ------------------------------------------------------------------------------------------ tf32
def _fit(teacher, basis, iv, x, m0, lam0, seeds, iters, step, M, clip, bs):
    tgt = IT.make_target(teacher, iv, x, bs)
    return FI.fit_fisher(tgt, basis, m0, lam0, seeds, n_iterations=iters, step=step, n_grad_samples=M,
                         logstep_clip=clip, diag_every=0, device=teacher.device), tgt.nfe


def part_tf32(cfg, c5, dev):
    cf = cfg["fisher"]
    K, M, clip, bs = int(cf["n_components"]), int(cf["n_grad_samples"]), float(cf["logstep_clip"]), int(cf["batch_size"])
    teacher = C5.build_teacher(c5, dev, tf32=False)
    parts = C5.partition(c5, teacher)
    basis = C.basis_for("dct", cfg, teacher.image_shape, dev)
    rows = []
    for j in TIMING_J:
        iv = parts[j]
        x = _anchors(c5, "train", TRAJS, j, dev)
        m0, v0 = _init(teacher, iv, x, K, "train", TRAJS)
        lam0 = v0.double()[..., None].expand(-1, -1, basis.B).clone()
        seeds = _noise_seeds("train", TRAJS, j)
        res = {}
        for name, tf, sd in (("fp32", False, seeds), ("tf32", True, seeds),
                             ("fp32_replicate", False, [s + 1 for s in seeds])):
            with IT.tf32(tf):
                r, _ = _fit(teacher, basis, iv, x, m0, lam0, sd, 25, 0.5, M, clip, bs)
            res[name] = r
        ref = res["fp32"]
        sd_comp = ref["lam"].mean(-1).sqrt()                                             # (A, K) avg band SD
        for other in ("tf32", "fp32_replicate"):
            o = res[other]
            dm = ((o["means"] - ref["means"]).norm(dim=-1) / (sd_comp.float() * math.sqrt(basis.d)))  # (A, K)
            dl = (torch.log(o["lam"]) - torch.log(ref["lam"])).abs()
            rows.append(dict(j=j, compare=f"{other} vs fp32", mean_shift_component_sd_max=float(dm.max()),
                             mean_shift_component_sd_median=float(dm.median()), logvar_absdiff_max=float(dl.max()),
                             logvar_absdiff_median=float(dl.median()), stopped=o["stopped_early"]))
            C.log(f"tf32 check j{j} {other} vs fp32: mean shift {float(dm.median()):.2e} (max {float(dm.max()):.2e}) "
                  f"component SDs per coordinate-norm; |dlog lam| median {float(dl.median()):.2e} max {float(dl.max()):.2e}")
    return dict(rows=rows, settings=dict(step=0.5, iterations=25, K=K, M=M, anchors="train 0-3",
                                         metric="||dm|| / (sqrt(d) * mean band SD); |d log lambda|"))


# ---------------------------------------------------------------------------------------- timing
def part_timing(cfg, c5, dev, n_iter=10, warm=2):
    cf = cfg["fisher"]
    K, M, clip, bs = int(cf["n_components"]), int(cf["n_grad_samples"]), float(cf["logstep_clip"]), int(cf["batch_size"])
    teacher = C5.build_teacher(c5, dev, tf32=bool(cfg["precision"]["fit_tf32"]))
    parts = C5.partition(c5, teacher)
    rows = []
    gpu = torch.cuda.get_device_properties(0)
    for j in TIMING_J:
        iv = parts[j]
        x = _anchors(c5, "train", TRAJS, j, dev)
        m0, v0 = _init(teacher, iv, x, K, "train", TRAJS)
        seeds = _noise_seeds("train", TRAJS, j)
        A = len(TRAJS)
        # the score network alone on A K M images (one iteration's oracle work)
        with IT.tf32(True), torch.no_grad():
            imgs = m0[:, :, None].expand(-1, -1, M, -1).reshape(A * K * M, *teacher.image_shape).contiguous()
            vec = torch.full((bs,), iv.t_end_state, device=dev)
            for _ in range(warm):
                for i in range(0, len(imgs), bs):
                    teacher._score_fn(imgs[i:i + bs], vec[:len(imgs[i:i + bs])])
            _sync()
            t0 = time.perf_counter()
            for _ in range(n_iter):
                for i in range(0, len(imgs), bs):
                    teacher._score_fn(imgs[i:i + bs], vec[:len(imgs[i:i + bs])])
            _sync()
            net_s = (time.perf_counter() - t0) / n_iter
        del imgs
        row = dict(j=j, anchors=A, oracle_calls_per_iteration=A * K * M, network_only_s_per_iteration=net_s)
        for method in ("ibw", "iso", "dct"):
            torch.cuda.reset_peak_memory_stats()
            with IT.tf32(True):
                if method == "ibw":
                    tgt = IT.make_target(teacher, iv, x, bs)
                    run = lambda it: ibw_batched.fit_batched(tgt, m0, v0, seeds, n_iterations=it,
                                                             step_size=0.5 * iv.v_anc, n_grad_samples=M,
                                                             device=dev)
                else:
                    basis = C.basis_for(method, cfg, teacher.image_shape, dev)
                    lam0 = v0.double()[..., None].expand(-1, -1, basis.B).clone()
                    tgt = IT.make_target(teacher, iv, x, bs)
                    run = lambda it: FI.fit_fisher(tgt, basis, m0, lam0, seeds, n_iterations=it, step=0.5,
                                                   n_grad_samples=M, logstep_clip=clip, diag_every=0, device=dev)
                run(warm)
                _sync()
                t0 = time.perf_counter()
                run(n_iter)
                _sync()
                sec = (time.perf_counter() - t0) / n_iter
            row[f"{method}_s_per_iteration"] = sec
            row[f"{method}_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9
            C.log(f"timing j{j} {method}: {sec:.3f} s/iteration ({A} anchors, {A * K * M} oracle calls; "
                  f"network alone {net_s:.3f} s); peak {row[f'{method}_peak_GB']:.1f} GB")
        rows.append(row)
    return dict(rows=rows, gpu=dict(name=gpu.name, total_GB=gpu.total_memory / 1e9),
                precision="score network TF32; DCT transforms strict fp32", warmup_iterations=warm,
                timed_iterations=n_iter, batch_size=bs)


# -------------------------------------------------------------------------------------- evaltime
def part_evaltime(cfg, c5, dev):
    from gmmd.exp5 import metrics as MT
    ce = c5["evaluation"]
    teacher = C5.build_teacher(c5, dev, tf32=False)
    parts = C5.partition(c5, teacher)
    iv = parts[5]
    basis = C.basis_for("dct", cfg, teacher.image_shape, dev)
    x = C5.load_anchor(c5, "test", 0, iv.j)[None].to(dev)
    K = int(cfg["fisher"]["n_components"])
    m0, v0 = _init(teacher, iv, x, K, "test", (0,))
    lam = v0.double()[..., None].expand(-1, -1, basis.B)[0].clone() / 8.0
    rz = np.load(C5.ref_path(c5, "test", 0, iv.j))
    refA, refB = (rz["dino"][:32], rz["pixel"][:32]), (rz["dino"][32:], rz["pixel"][32:])
    refs = torch.as_tensor(np.concatenate([rz["A"], rz["B"]])).reshape(64, -1).to(dev)
    out = {}
    for rep in range(2):                                   # rep 0 warms up DINOv2 / cuDNN
        _sync()
        t0 = time.perf_counter()
        g = torch.Generator(device=dev).manual_seed(7)
        y, _ = DC.sample_mixture(m0[0], lam, 32, g, basis)
        _sync()
        t1 = time.perf_counter()
        f = MT.featurize(teacher, iv, y.reshape(32, *teacher.image_shape).cpu(), ce, batch_size=64, device=dev)
        _sync()
        t2 = time.perf_counter()
        MT.compare(refA, refB, f, ce, seed=0)
        t3 = time.perf_counter()
        DC.mixture_logpdf(refs, m0[0], lam, basis)
        _sync()
        t4 = time.perf_counter()
        out = dict(sample_s=t1 - t0, featurize_s=t2 - t1, mmd_tests_cpu_s=t3 - t2, heldout_nll_s=t4 - t3,
                   total_s=t4 - t0)
    C.log(f"evaltime (one fit snapshot): {json.dumps({k: round(v, 3) for k, v in out.items()})}")
    return out


def part_student(cfg, c5, dev, n_steps=10, warm=3):
    """Seconds per training step (forward, exact likelihood, backward, AdamW) of the exp6 DCT student
    and of exp5's isotropic student, same batch (16 pairs x 8 draws, TF32), random targets of the
    right scale; plus checkpoint save/load seconds."""
    from gmmd.exp5.student import MixtureStudent, standardized_nll
    from gmmd.exp6.student import DCTMixtureStudent, dct_standardized_nll
    import tempfile
    cs = c5["student"]
    teacher = C5.build_teacher(c5, dev, tf32=True)
    parts = C5.partition(c5, teacher)
    basis = C.basis_for("dct", cfg, teacher.image_shape, dev)
    nI, K, Bt, M = len(parts), int(cs["n_components"]), int(cs["batch_pairs"]), int(cs["samples_per_pair"])
    ivs = [dict(j=iv.j, sigma_start=iv.sigma_start, mean_gap=iv.mean_gap, log_vref=math.log(iv.v_anc),
                log_lamref=[math.log(iv.v_anc)] * basis.B, v_anc=iv.v_anc, terminal=iv.terminal) for iv in parts]
    x = torch.stack([C5.load_anchor(c5, "train", n % 4, n % nI) for n in range(Bt)]).to(dev)
    j = torch.as_tensor([n % nI for n in range(Bt)], device=dev)
    v_anc = torch.as_tensor([parts[int(i)].v_anc for i in j], device=dev)
    z = x.reshape(Bt, 1, -1) + v_anc.sqrt()[:, None, None] * torch.randn((Bt, M, basis.d), device=dev)
    out = {}
    for name in ("exp6_dct", "exp5_iso"):
        if name == "exp6_dct":
            net = DCTMixtureStudent.from_teacher(teacher.model, c5["teacher"]["config"], ivs, n_components=K,
                                                 perturb=float(cs["perturb"]), head_width=int(cs["head_width"]),
                                                 embed_dim=int(cs["embed_dim"]), n_bands=basis.B).to(dev).train()
            lref = net.log_lamref[j]

            def loss_fn():
                _, means, loglam = net(x, j)
                return dct_standardized_nll(z, x.reshape(Bt, -1), means.reshape(Bt, K, -1), loglam, lref, basis).mean()
        else:
            net = MixtureStudent.from_teacher(teacher.model, c5["teacher"]["config"], ivs, n_components=K,
                                              perturb=float(cs["perturb"]), head_width=int(cs["head_width"]),
                                              embed_dim=int(cs["embed_dim"])).to(dev).train()

            def loss_fn():
                logits, means, logv = net(x, j)
                return standardized_nll(z, x.reshape(Bt, -1), means.reshape(Bt, K, -1), logv, logits,
                                        0.5 * net.log_vref[j]).mean()
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-6)
        torch.cuda.reset_peak_memory_stats()
        with IT.tf32(True):
            for it in range(warm + n_steps):
                if it == warm:
                    _sync()
                    t0 = time.perf_counter()
                loss = loss_fn()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            _sync()
        sec = (time.perf_counter() - t0) / n_steps
        with tempfile.TemporaryDirectory() as td:
            t1 = time.perf_counter()
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict()), f"{td}/ck.pt")
            t2 = time.perf_counter()
            torch.load(f"{td}/ck.pt", map_location="cpu", weights_only=False)
            t3 = time.perf_counter()
        out[name] = dict(s_per_step=sec, peak_GB=torch.cuda.max_memory_allocated() / 1e9, ckpt_save_s=t2 - t1,
                         ckpt_load_s=t3 - t2, loss=float(loss.detach()))
        C.log(f"student timing {name}: {sec:.3f} s/step (batch {Bt} pairs x {M} draws), peak "
              f"{out[name]['peak_GB']:.1f} GB, checkpoint save {t2 - t1:.1f}s load {t3 - t2:.1f}s")
        del net, opt
        torch.cuda.empty_cache()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--parts", nargs="+", default=["oracle", "tf32", "timing", "evaltime", "student"])
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    c5 = C.cfg5(cfg)
    dev = torch.device("cuda")
    od = C.out_dir(cfg) / "calibration"
    fns = dict(oracle=part_oracle, tf32=part_tf32, timing=part_timing, evaltime=part_evaltime, student=part_student)
    for p in a.parts:
        t0 = time.perf_counter()
        res = fns[p](cfg, c5, dev)
        res.update(part=p, wall_s=time.perf_counter() - t0, git=C5.git_state(),
                   cuda_visible_devices=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
                   nvidia_smi=_smi())
        C5.dump(res, od / f"{p}.json")
        torch.cuda.empty_cache()


def _smi():
    import subprocess
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:                              # noqa: BLE001 - informational only
        return f"unavailable: {e}"


if __name__ == "__main__":
    main()
