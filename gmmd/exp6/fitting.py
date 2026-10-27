"""exp6 stage A: fixed-weight joint-Fisher fits (iso or DCT family) at (split, trajectory, interval).

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.run fit --variant dct_h0p5 --split val
        [--trajs 0 1 2 3] [--intervals ...] [--shard 0 --n-shards 1]

Variants are declared in ``configs/exp6_dct_fisher.toml`` ([[fisher.variants]]: family, step,
n_iterations, snapshots, seed_vid).  Initialisation and Monte-Carlo noise reuse IBW's seed streams
(``gmmd.exp5.common`` namespaces NS_INIT / NS_NOISE with variant id ``seed_vid``: 0 = exp5's
prior_free / frozen streams, 1001 = exp5's ``frozen_r1`` replicate streams), so candidates B and C
start from IBW's exact initial mixture and draw IBW's noise.  Outputs per fit:
``fits/<split>/<variant>/traj<n>_j<j>.npz`` (final ``means`` (K, d) float32, ``lam`` (K, B) float64,
``snap<it>_means`` / ``snap<it>_lam``, per-iteration ``grad_norms`` / ``clip_frac``, diagnostics)
and a ``.json`` record (seeds, interval, settings, basis description and map hash, oracle calls,
seconds, clip statistics, stopping, teacher, precision, git).  Resumable: finished fits are skipped;
work is claimed per fit so several workers can share a queue.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from gmmd.exp5 import common as C5
from gmmd.exp5 import grid as G
from gmmd.exp5 import ibw_targets as IT
from gmmd.exp6 import common as C
from gmmd.exp6 import fisher as FI

__all__ = ["variant_cfg", "fit_path", "stage_fit"]


def variant_cfg(cfg, name):
    for v in cfg["fisher"].get("variants", []):
        if v["name"] == name:
            return dict(v)
    raise KeyError(f"unknown exp6 variant {name!r} (declare it in [[fisher.variants]])")


def fit_path(cfg, split, variant, n, j):
    return C.out_dir(cfg) / "fits" / split / variant / f"traj{n:03d}_j{j}.npz"


def _tasks(c5, a, split, have):
    trajs = a.trajs if a.trajs else [n for n, _ in C5.split_seeds(c5, split)]
    js = a.intervals if a.intervals else list(range(int(c5["partition"]["n_intervals"])))
    out = [(n, j) for n in trajs for j in js if not have(n, j)]
    return [t for k, t in enumerate(out) if k % a.n_shards == a.shard]


def stage_fit(cfg, a):
    c5 = C.cfg5(cfg)
    cf = cfg["fisher"]
    v = variant_cfg(cfg, a.variant)
    K, M = int(cf["n_components"]), int(cf["n_grad_samples"])
    iters = int(a.iterations) if getattr(a, "iterations", None) else int(v["n_iterations"])
    snaps = tuple(int(s) for s in v.get("snapshots", ()) if int(s) <= iters)
    done = lambda n, j: fit_path(cfg, a.split, a.variant, n, j).with_suffix(".json").exists()
    tasks = _tasks(c5, a, a.split, done)
    C.log(f"exp6 fit {a.split}/{a.variant} shard {a.shard}/{a.n_shards}: {len(tasks)} fits; {v}")
    if not tasks:
        return
    teacher = C5.build_teacher(c5, a.device, tf32=bool(cfg["precision"]["fit_tf32"]))
    parts = C5.partition(c5, teacher)
    basis = C.basis_for(v["family"], cfg, teacher.image_shape, a.device)
    by_j = {}
    for n, j in tasks:
        by_j.setdefault(j, []).append(n)
    for j in sorted(by_j):
        pending = list(by_j[j])
        while pending:
            grp = []
            while pending and len(grp) < int(cf["anchor_batch"]):
                n = pending.pop(0)
                lock = C5.lock_path({"output": cfg["output"]}, "fit6", a.split, a.variant, n, j)
                if not done(n, j) and C5.claim(lock):
                    grp.append(n)
            if not grp:
                break
            try:
                _fit_group(cfg, c5, a, teacher, parts[j], basis, v, grp, K, M, iters, snaps)
            finally:
                for n in grp:
                    C5.release(C5.lock_path({"output": cfg["output"]}, "fit6", a.split, a.variant, n, j))


def _fit_group(cfg, c5, a, teacher, iv, basis, v, grp, K, M, iters, snaps):
    cf = cfg["fisher"]
    s_id = C5.sid(a.split)
    vid = int(v.get("seed_vid", cf["seed_variant_id"]))
    dev = teacher.device
    x = torch.stack([C5.load_anchor(c5, a.split, n, iv.j) for n in grp]).to(dev)
    init_seeds = [G.seed_of(C5.NS_INIT, s_id, n, iv.j, vid) for n in grp]
    noise_seeds = [G.seed_of(C5.NS_NOISE, s_id, n, iv.j, vid) for n in grp]
    t0 = time.perf_counter()
    m0, v0, info = IT.initial_mixture("prior_free", teacher, iv, x, K, init_seeds, spread=1.0, var="gap")
    lam0 = v0.double()[..., None].expand(-1, -1, basis.B).clone()
    tgt = IT.make_target(teacher, iv, x, int(cf["batch_size"]))
    torch.cuda.reset_peak_memory_stats(dev)
    with IT.timed(dev) as tf:
        res = FI.fit_fisher(tgt, basis, m0, lam0, noise_seeds, n_iterations=iters, step=float(v["step"]),
                            n_grad_samples=M, snapshot_at=snaps, logstep_clip=float(cf["logstep_clip"]),
                            diag_every=int(cf["diag_every"]), device=dev)
    peak = torch.cuda.max_memory_allocated(dev) / 1e9
    total_s = time.perf_counter() - t0
    for k, n in enumerate(grp):
        arrays = dict(means=res["means"][k].float().cpu().numpy(), lam=res["lam"][k].cpu().numpy(),
                      grad_norms=res["grad_norms"][:, k], clip_frac=res["clip_frac"][:, k],
                      diag_iterations=res["diagnostics"]["iterations"],
                      diag_lam=res["diagnostics"]["lam"][:, k],
                      diag_mean_drift=res["diagnostics"]["mean_drift"][:, k],
                      diag_logvar_drift=res["diagnostics"]["logvar_drift"][:, k])
        for it, (mm, ll) in res["snapshots"].items():
            arrays[f"snap{it}_means"] = mm[k].float().cpu().numpy()
            arrays[f"snap{it}_lam"] = ll[k].cpu().numpy()
        path = fit_path(cfg, a.split, a.variant, n, iv.j)
        C5.save_npz_atomic(path, **arrays)
        cfr = res["clip_frac"][:, k]
        anchor_meta = json.loads(C5.anchor_path(c5, a.split, n).with_suffix(".json").read_text())
        lam_f = res["lam"][k]
        meta = dict(
            split=a.split, n=n, xT_seed=anchor_meta["xT_seed"], j=iv.j, interval=G.partition_table([iv])[0],
            variant=a.variant, variant_cfg=v, family=v["family"], n_components=K, weights="fixed 1/K",
            n_grad_samples=M, step=float(v["step"]), logstep_clip=float(cf["logstep_clip"]),
            n_iterations=iters, snapshots=list(snaps), seed_vid=int(v.get("seed_vid", cf["seed_variant_id"])),
            init=dict(scheme="prior_free (IBW's)", spread=1.0, var="gap", v0=float(iv.gap), seed=init_seeds[k]),
            noise_seed=noise_seeds[k], stopped_early=res["stopped_early"][k],
            clip=dict(frac_mean=float(np.nanmean(cfr)), frac_first10=float(np.nanmean(cfr[:10])),
                      frac_after10=float(np.nanmean(cfr[10:])) if len(cfr) > 10 else None,
                      iterations_with_any_clip=int((cfr > 0).sum())),
            grad_norm_first=float(res["grad_norms"][0, k]), grad_norm_last=float(res["grad_norms"][-1, k]),
            lam_over_v_anc=dict(min=float(lam_f.min() / iv.v_anc), max=float(lam_f.max() / iv.v_anc),
                                mean=float(lam_f.mean() / iv.v_anc)),
            finite=bool(torch.isfinite(res["means"][k]).all() and torch.isfinite(lam_f).all()),
            basis=basis.describe(),
            cost=dict(group_size=len(grp), oracle_calls=int(tgt.nfe) // len(grp),
                      fit_seconds=tf.seconds / len(grp), total_seconds=total_s / len(grp),
                      peak_gpu_GB_group=peak),
            settings=res["settings"], target=tgt.describe(), teacher=C5.teacher_id(teacher),
            precision=dict(score_network_tf32=bool(cfg["precision"]["fit_tf32"]), transforms="strict fp32"),
            git=C5.git_state())
        C5.dump(meta, path.with_suffix(".json"))
    C.log(f"exp6 fit {a.split}/{a.variant} j={iv.j} trajs {grp}: {tf.seconds:.0f}s, {tgt.nfe} oracle calls; "
          f"lam/v_anc mean {[round(float(res['lam'][k].mean() / iv.v_anc), 3) for k in range(len(grp))]}; "
          f"clip frac after it 10 {[round(float(np.nanmean(res['clip_frac'][10:, k])), 4) for k in range(len(grp))]}; "
          f"stopped {res['stopped_early']}")
