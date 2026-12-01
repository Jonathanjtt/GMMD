"""Gate G2 composition diagnostic: an online joint-Fisher chain (preregistration.md section 8).

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.chain generate --variant dct_h0p5 --iterations 25 [--n 64]
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.chain fid --variant dct_h0p5 --iterations 25 [--n 64]

exp5's IBW chain (:func:`gmmd.exp5.oracle.ibw_chain`) with only the solver swapped: from the teacher's
own ``x_T`` (exp5's image seeds 1,000,000+), each of the ten intervals is fitted ONLINE at the chain's
current state (prior-free init with exp5's chain init seeds, exp5's chain noise seeds, the given
variant and iteration count), one draw is made from the fitted mixture (weights 1/K, exp5's chain
draw seeds), and the terminal draw goes through the teacher's noise removal.  No network, no
amortisation, no rollout shift: it shows what a perfect amortisation of these targets would generate.
A DIAGNOSTIC, never the sampler.  ``fid`` scores it with exp5's protocol (30 k CelebA-HQ reference,
Inception features, paired bootstrap on the same x_T) against the teacher's images and exp5's cached
IBW chain, plus the other exp5 methods that exist at the same n for context.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from gmmd import pipeline as P
from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5 import grid as G
from gmmd.exp5 import ibw_targets as IT
from gmmd.exp5.oracle import NS_CHAIN_DRAW, NS_CHAIN_INIT, NS_CHAIN_NOISE
from gmmd.exp6 import common as C
from gmmd.exp6 import dct as DC
from gmmd.exp6 import fisher as FI
from gmmd.exp6.fitting import variant_cfg


def fisher_chain(cfg, c5, teacher, seeds, variant, iterations, batch_size=64):
    v = variant_cfg(cfg, variant)
    cf = cfg["fisher"]
    K, M = int(cf["n_components"]), int(cf["n_grad_samples"])
    parts = C5.partition(c5, teacher)
    basis = C.basis_for(v["family"], cfg, teacher.image_shape, teacher.device)
    seeds = [int(s) for s in seeds]
    x = P.prior_sample(teacher, seeds).to(teacher.device)
    calls, per = 0, []
    for iv in parts:
        m0, v0, _ = IT.initial_mixture("prior_free", teacher, iv, x, K,
                                       [G.seed_of(NS_CHAIN_INIT, s, iv.j) for s in seeds], spread=1.0, var="gap")
        lam0 = v0.double()[..., None].expand(-1, -1, basis.B).clone()
        tgt = IT.make_target(teacher, iv, x, batch_size)
        res = FI.fit_fisher(tgt, basis, m0, lam0, [G.seed_of(NS_CHAIN_NOISE, s, iv.j) for s in seeds],
                            n_iterations=int(iterations), step=float(v["step"]), n_grad_samples=M,
                            logstep_clip=float(cf["logstep_clip"]), diag_every=0, device=teacher.device)
        calls += int(tgt.nfe)
        ys = []
        for a, s in enumerate(seeds):
            g = torch.Generator(device=teacher.device).manual_seed(G.seed_of(NS_CHAIN_DRAW, s, iv.j))
            y, _ = DC.sample_mixture(res["means"][a], res["lam"][a].float(), 1, g, basis)
            ys.append(y[0])
        x = torch.stack(ys).reshape(len(seeds), *teacher.image_shape)
        if iv.terminal:
            x, nb = G.terminal_denoise(teacher, x, batch_size)
            calls += int(nb)
        per.append(dict(j=iv.j, lam_over_v_anc=float(res["lam"].mean() / iv.v_anc),
                        stopped=[m for m in res["stopped_early"] if m is not None],
                        clip_frac_mean=float(np.nanmean(res["clip_frac"]))))
    return x, dict(variant=variant, iterations=int(iterations), step=float(v["step"]), family=v["family"],
                   n_components=K, n_grad_samples=M, oracle_calls=calls, per_interval=per)


def _gen_dir(cfg, variant, iterations):
    return C.out_dir(cfg) / "generation" / f"fisherchain_{variant}_it{iterations}"


def stage_generate(cfg, a):
    c5 = C.cfg5(cfg)
    gc = c5["generation"]
    seeds = [int(gc["xT_seed_base"]) + k for k in range(int(a.n))]            # = exp5's chunk 0 for n = 64
    root = _gen_dir(cfg, a.variant, a.iterations)
    path = root / "chunk000.npz"
    if path.exists():
        C.log(f"{path} exists")
        return
    from gmmd import fid as FID
    teacher = C5.build_teacher(c5, a.device, tf32=bool(cfg["precision"]["fit_tf32"]))
    outs, recs, t0 = [], [], time.perf_counter()
    for i in range(0, len(seeds), int(a.batch)):
        x, rec = fisher_chain(cfg, c5, teacher, seeds[i:i + int(a.batch)], a.variant, a.iterations,
                              int(cfg["fisher"]["batch_size"]))
        outs.append(x.cpu())
        recs.append(rec)
        C.log(f"fisher chain {a.variant} it {a.iterations}: images {i}-{i + len(x) - 1} done "
              f"({time.perf_counter() - t0:.0f}s, {rec['oracle_calls']} oracle calls)")
    x0 = torch.cat(outs)
    rng = dict(min=float(x0.min()), max=float(x0.max()), frac_clipped=float(((x0 < 0) | (x0 > 1)).float().mean()),
               finite=bool(torch.isfinite(x0).all()))
    C5.save_npz_atomic(path, images=FID.to_uint8_upstream(x0), seeds=np.asarray(seeds))
    C5.dump(dict(method=f"fisherchain:{a.variant}:{a.iterations}", n=len(seeds), seconds=time.perf_counter() - t0,
                 oracle_calls=sum(r["oracle_calls"] for r in recs), records=recs, range=rng, git=C5.git_state()),
            path.with_suffix(".json"))


def stage_fid(cfg, a):
    """exp5's FID protocol (same reference, extractors, preprocessing, paired bootstrap)."""
    from gmmd import fid as FID
    from gmmd.exp5 import evaluation as E5
    from gmmd.experiments.interval_replacement import reference_features
    from torch_fidelity.metric_fid import fid_features_to_statistics
    c5 = C.cfg5(cfg)
    n = int(a.n)
    ref = reference_features(c5, a.device)
    ref_stats = fid_features_to_statistics(torch.as_tensor(ref["fid"].astype(np.float64)))
    mine = f"fisherchain:{a.variant}:{a.iterations}"
    methods = ["teacher", "ibwchain", mine, "student:main", "student:init_main", "coarse:ancestral:10"]
    imgs = {}
    for m in methods:
        if m == mine:
            with np.load(_gen_dir(cfg, a.variant, a.iterations) / "chunk000.npz") as z:
                im, s = z["images"][:n], z["seeds"][:n]
        else:
            try:
                im, s = E5._images(c5, m, n)
            except (RuntimeError, ValueError, FileNotFoundError) as e:
                C.log(f"skip {m}: {e}")
                continue
        if m == "teacher":
            seeds0 = s
        elif not np.array_equal(s, seeds0):
            raise RuntimeError(f"{m}: x_T seeds differ from the teacher's")
        imgs[m] = im
    feats, out = {}, dict(n_images=n, methods={}, protocol="exp5 stage_fid (inception-v3-compat/2048, 30k reference)")
    for m, im in imgs.items():
        feats[m] = FID.extract(im, "fid", a.device)
        out["methods"][m] = dict(fid=FID.fid(feats[m], ref_stats), image_stats=E5.image_stats(im))
        C.log(f"chain fid {m}: {out['methods'][m]['fid']:.2f} (n = {n})")
    boot, out["pairwise_diff_ci95"] = FID.bootstrap_fid(feats, ref_stats, int(c5["fid"]["n_boot"]), 0, pairwise=True)
    for m in imgs:
        out["methods"][m]["bootstrap"] = boot[m]
    key = f"{mine} - ibwchain"
    ci = out["pairwise_diff_ci95"].get(key) or [-x for x in out["pairwise_diff_ci95"][f"ibwchain - {mine}"]][::-1]
    out["G2"] = dict(contrast=key, ci95=ci, pass_rule="CI upper < 0", passed=bool(ci[1] < 0))
    C5.dump(out, C.out_dir(cfg) / "pilot" / f"chain_fid_{a.variant}_it{a.iterations}_n{n}.json")
    print(out["G2"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["generate", "fid"])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    (stage_generate if a.stage == "generate" else stage_fid)(cfg, a)


if __name__ == "__main__":
    main()
