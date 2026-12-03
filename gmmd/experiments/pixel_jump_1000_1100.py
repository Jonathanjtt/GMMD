"""Controlled pixel-space fit of the exact x_1000 -> x_1100 teacher transition.

The sampler state at grid index ``i`` is the raw stochastic state after predictor updates
``[0, i)``.  Consequently this experiment fixes an actual teacher ``x_1000`` and branches the
100 predictor updates ``[1000, 1100)``.  No latent encoder, neural student, or multi-jump rollout
is involved.

The ``ablate*`` stages compare K=1 isotropic and DCT fits at 30, 60, and 100 updates from the
same anchors, snapshotting shared teacher prefixes and reusing audited original 100-step
artifacts. Those stages write separate outputs and perform local endpoint evaluation only.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import inspect
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from gmmd import diagnostics as D
from gmmd import features as Fe
from gmmd import fid as FID
from gmmd import pipeline as P
from gmmd import provenance as Pv
from gmmd.config import load_config
from gmmd.datasets.celebahq import data_root
from gmmd.exp5 import grid as G
from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.experiments import interval_validation as IV

_REPO = Path(__file__).resolve().parents[2]
ARMS = ("iso_k1", "dct_k1", "iso_k8", "dct_k8")
POOLS = ("fit", "eval_a", "eval_b")
POOL_ID = {"fit": 0, "eval_a": 1, "eval_b": 2}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def root(cfg):
    return _REPO / cfg["output"]["dir"]


def dump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def sha256_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def build_teacher(cfg, device):
    return IV.build_teacher(cfg, device)


def anchor_ids(cfg, requested=None):
    n = int(cfg["anchors"]["n_anchors"])
    ans = list(range(n)) if requested is None or len(requested) == 0 else [int(x) for x in requested]
    if any(x < 0 or x >= n for x in ans):
        raise ValueError(f"anchors must be in [0, {n}), got {ans}")
    return ans


def anchor_path(cfg, a):
    return _REPO / cfg["anchors"]["source_dir"] / f"traj{a:03d}.npz"


def load_anchor(cfg, a):
    with np.load(anchor_path(cfg, a)) as z:
        grid = z["grid_index"]
        slot = int(cfg["anchors"]["state_slot"])
        expected = int(cfg["anchors"]["expected_grid_index"])
        if int(grid[slot]) != expected:
            raise RuntimeError(f"anchor {a} slot {slot} is grid {grid[slot]}, expected {expected}")
        return np.asarray(z["states"][slot], np.float32)


def interval(cfg, teacher):
    i0, i1 = int(cfg["interval"]["i_start"]), int(cfg["interval"]["i_end"])
    if int(teacher.sde.N) != 2000 or i0 != 1000 or i1 not in (1030, 1060, 1100):
        raise RuntimeError(f"expected N=2000 and [1000,1030/1060/1100), got N={teacher.sde.N}, [{i0},{i1})")
    sig0, _ = P.step_sigmas(teacher, i0)
    _, sig1 = P.step_sigmas(teacher, i1 - 1)
    return dict(i_start=i0, i_end=i1, predictor_updates=list(range(i0, i1)), n_updates=i1 - i0,
                start_state=f"raw stochastic state after updates [0,{i0})",
                end_state=f"raw stochastic state after updates [0,{i1})",
                t_start=float(teacher.timesteps[i0]), t_end=float(teacher.timesteps[i1]),
                continuous_sigma_start=teacher.sigma(float(teacher.timesteps[i0])),
                continuous_sigma_end=teacher.sigma(float(teacher.timesteps[i1])),
                discrete_sigma_start=sig0, discrete_sigma_end=sig1)


def stage_inventory(cfg, device):
    teacher = build_teacher(cfg, device)
    iv = interval(cfg, teacher)
    rows = []
    for a in anchor_ids(cfg):
        x = load_anchor(cfg, a)
        meta = anchor_path(cfg, a).with_suffix(".json")
        rows.append(dict(anchor=a, source=str(anchor_path(cfg, a).relative_to(_REPO)),
                         source_metadata=str(meta.relative_to(_REPO)) if meta.exists() else None,
                         xT_seed=int(cfg["anchors"]["xT_seed_base"]) + a,
                         shape=list(x.shape), dtype=str(x.dtype), sha256=sha256_array(x)))
    counts = {p: int(cfg["banks"][f"n_{p}"]) for p in POOLS}
    inv = dict(question="Gaussian versus Gaussian-mixture fit to p(x_1100 | fixed x_1000)",
               state_convention="state i is after exactly the half-open update range [0,i)",
               interval=iv, teacher=teacher.describe(), anchors=rows, bank_counts=counts,
               seed_protocol=dict(
                   formula="seed_of(seed_namespace, anchor, pool_id, endpoint_index)",
                   namespace=int(cfg["banks"]["seed_namespace"]), pool_ids=POOL_ID,
                   disjoint_by_construction=True), config=cfg, provenance=Pv.snapshot(cfg, device))
    dump(inv, root(cfg) / "INVENTORY.json")
    log(f"verified raw x_1000 -> x_1100: {iv['n_updates']} updates, "
        f"t {iv['t_start']:.9f}->{iv['t_end']:.9f}, "
        f"continuous sigma {iv['continuous_sigma_start']:.6g}->{iv['continuous_sigma_end']:.6g}")


def bank_path(cfg, a, pool):
    return root(cfg) / "banks" / f"anchor{a:03d}" / f"{pool}.npz"


def load_bank(cfg, a, pool):
    p = bank_path(cfg, a, pool)
    if not p.exists():
        return np.empty((0, 3, 256, 256), np.float32), np.empty(0, np.int64)
    with np.load(p) as z:
        return z["x"], z["seeds"]


def endpoint_seed(cfg, a, pool, r):
    return G.seed_of(int(cfg["banks"]["seed_namespace"]), int(a), POOL_ID[pool], int(r))


def stage_banks(cfg, requested, device, pilot=False, fit_target=None):
    teacher = build_teacher(cfg, device)
    iv = interval(cfg, teacher)
    bs = int(cfg["teacher"]["batch_size"])
    targets = {p: int(cfg["banks"][f"n_{p}"]) for p in POOLS}
    if pilot:
        targets.update(fit=min(16, targets["fit"]), eval_a=int(cfg["banks"]["pilot_eval"]),
                       eval_b=int(cfg["banks"]["pilot_eval"]))
    if fit_target is not None:
        targets.update(fit=int(fit_target), eval_a=0, eval_b=0)
    for a in anchor_ids(cfg, requested):
        old = {p: load_bank(cfg, a, p) for p in POOLS}
        missing = [(p, r, endpoint_seed(cfg, a, p, r)) for p in POOLS
                   for r in range(len(old[p][0]), targets[p])]
        if not missing:
            log(f"anchor {a}: requested endpoint banks already cached")
            continue
        x0 = torch.as_tensor(load_anchor(cfg, a), device=device)
        x = x0[None].expand(len(missing), *x0.shape).contiguous()
        gens = G.SeededGenerators([v[2] for v in missing], device)
        with P.Timer(device) as tm:
            y, _, nfe = P.fine_steps(teacher, x, iv["i_start"], iv["i_end"], gens, bs)
        y = y.detach().cpu().numpy().astype(np.float32, copy=False)
        for p in POOLS:
            take = [j for j, v in enumerate(missing) if v[0] == p]
            if not take:
                continue
            xx = np.concatenate([old[p][0], y[take]])
            ss = np.concatenate([old[p][1], np.asarray([missing[j][2] for j in take], np.int64)])
            savez(bank_path(cfg, a, p), x=xx, seeds=ss)
        mp = root(cfg) / "banks" / f"anchor{a:03d}" / "metadata.json"
        rec = json.loads(mp.read_text()) if mp.exists() else dict(anchor=a, calls=[])
        rec.update(anchor_sha256=sha256_array(load_anchor(cfg, a)), interval=iv,
                   pixel_units="raw model/data units; noisy states are not clipped",
                   current_sizes={p: len(load_bank(cfg, a, p)[0]) for p in POOLS})
        rec["calls"].append(dict(pilot=bool(pilot), fit_target=fit_target, n=len(missing),
                                 nfe=nfe, seconds=tm.seconds, peak_gb=tm.peak_gb,
                                 seeds=[v[2] for v in missing]))
        dump(rec, mp)
        log(f"anchor {a}: generated {len(missing)} endpoints in {tm.seconds:.1f}s, "
            f"sizes {rec['current_sizes']}")


def arm_spec(arm):
    return ("dct" if arm.startswith("dct") else "iso", 8 if arm.endswith("k8") else 1)


def basis(cfg, family, shape, device):
    if family == "dct":
        return DC.DCTBasis(shape, int(cfg["dct"]["n_radial"]), device=device, dtype=torch.float64)
    return DC.IdentityBasis(shape, device=device, dtype=torch.float64)


def fit_base(cfg, a, nfit, arm):
    return root(cfg) / "fits" / f"anchor{a:03d}" / f"n{nfit}_{arm}"


def shared_initial_indices(cfg, X, a, nfit):
    f = cfg["fitting"]
    seed = int(f["seed_base"]) + 1000 * int(a) + int(nfit)
    out = []
    Xcpu = X.detach().double().cpu()
    for r in range(int(f["restarts"])):
        gen = torch.Generator().manual_seed((seed * 1000 + r) % (2 ** 63 - 1))
        out.append(ML._kmeanspp_indices(Xcpu, int(f["k_gmm"]), gen))
    return np.asarray(out, np.int64)


def fit_one(cfg, X, a, nfit, arm, init_idx, device):
    family, K = arm_spec(arm)
    b = basis(cfg, family, X.shape[1:], device)
    t0 = time.perf_counter()
    Y = b.fwd(X.reshape(nfit, -1).double())
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    transform_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    if K == 1:
        mc, lam = ML.fit_k1(Y, b, unbiased=False)
        weights = torch.ones(1, dtype=torch.float64, device=device)
        detail = dict(closed_form=True, variance_denominator="n (maximum likelihood)")
    else:
        f = cfg["fitting"]
        mc, lam, weights, detail = ML.fit_em_learned_weights(
            Y, b, K, restarts=int(f["restarts"]), iterations=int(f["iterations"]),
            nu=float(f["shrinkage_nu"]), floor_frac=float(f["variance_floor_frac"]),
            seed=int(f["seed_base"]) + 1000 * int(a) + int(nfit), tol=float(f["tol"]),
            negligible_weight=float(f["negligible_weight"]), initial_indices=init_idx,
            near_empty_mass=float(f["near_empty_mass"]))
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    em_s = time.perf_counter() - t1
    means = b.inv(mc).reshape(K, -1)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    total = time.perf_counter() - t0
    return means, lam, weights, dict(family=family, K=K, transform_seconds=transform_s,
                                     em_seconds=em_s, total_seconds=total, detail=detail,
                                     basis=b.describe())


def stage_fit(cfg, requested, device, nfit=16, force=False, arms=ARMS):
    nfit = int(nfit)
    for a in anchor_ids(cfg, requested):
        Xn, seeds = load_bank(cfg, a, "fit")
        if len(Xn) < nfit:
            raise RuntimeError(f"anchor {a} has {len(Xn)} fit endpoints; need {nfit}")
        X = torch.as_tensor(Xn[:nfit], device=device)
        init_idx = (shared_initial_indices(cfg, X.reshape(nfit, -1), a, nfit)
                    if any(arm.endswith("k8") for arm in arms) else None)
        for arm in arms:
            base = fit_base(cfg, a, nfit, arm)
            if not force and base.with_suffix(".npz").exists() and base.with_suffix(".json").exists():
                continue
            means, lam, weights, meta = fit_one(cfg, X, a, nfit, arm, init_idx, device)
            savez(base.with_suffix(".npz"), means=means.cpu().numpy(), lam=lam.cpu().numpy(),
                  weights=weights.cpu().numpy())
            meta.update(anchor=a, arm=arm, n_fit=nfit, endpoint_seeds=seeds[:nfit].tolist(),
                        shared_kmeanspp_indices=init_idx.tolist() if arm.endswith("k8") else None,
                        fitting_objective=("closed-form maximum likelihood" if arm.endswith("k1") else
                                           "maximum likelihood constrained by relative variance floor"),
                        provenance=Pv.snapshot(cfg, device))
            dump(meta, base.with_suffix(".json"))
            log(f"anchor {a} n={nfit} {arm}: {meta['total_seconds']:.3f}s")
            del means, lam, weights
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()


def load_fit(cfg, a, nfit, arm, device):
    base = fit_base(cfg, a, nfit, arm)
    meta = json.loads(base.with_suffix(".json").read_text())
    with np.load(base.with_suffix(".npz")) as z:
        means = torch.as_tensor(z["means"], device=device)
        lam = torch.as_tensor(z["lam"], device=device)
        weights = torch.as_tensor(z["weights"], device=device)
    return means, lam, weights, meta


def eval_path(cfg, a, nfit, pilot=False):
    tag = "pilot" if pilot else "evaluation"
    return root(cfg) / tag / f"n{nfit}" / f"anchor{a:03d}.json"


def feature_cache(cfg, a, pilot):
    tag = "pilot" if pilot else "evaluation"
    return root(cfg) / tag / "teacher_features" / f"anchor{a:03d}.npz"


def featurize(teacher, x, t, cfg, device):
    bs = int(cfg["teacher"]["batch_size"])
    den = torch.cat([teacher.tweedie_denoise(torch.as_tensor(x[j:j + bs], device=device), t).cpu()
                     for j in range(0, len(x), bs)]).numpy()
    dino = Fe.extract(cfg["evaluation"]["feature"], den, device=device, batch_size=32)
    pixel = Fe.extract("pixel", x, downsample=int(cfg["evaluation"]["pixel_downsample"]))
    return dino, pixel


def eval_cfg(cfg):
    e = cfg["evaluation"]
    return dict(n_perm=int(e["n_perm"]), n_projections=int(e["n_projections"]),
                pixel_downsample=int(e["pixel_downsample"]))


def compare_features(A, B, M, cfg, seed):
    out = {}
    for j, rep in enumerate(("dinov2", "pixel")):
        a, b, m = A[j], B[j], M[j]
        h = D.median_bandwidth(a, b, seed=seed)
        gm = D.mmd_permutation_test(m, a, n_perm=int(cfg["evaluation"]["n_perm"]),
                                    bandwidth=h, seed=seed)
        fl = D.mmd_permutation_test(b, a, n_perm=int(cfg["evaluation"]["n_perm"]),
                                    bandwidth=h, seed=seed)
        r = dict(bandwidth=h, mmd2_model=gm["mmd2"], p_model=gm["p_value"],
                 mmd2_floor=fl["mmd2"], p_floor=fl["p_value"],
                 excess=gm["mmd2"] - fl["mmd2"])
        if rep == "dinov2":
            r["swd_model"] = D.sliced_wasserstein(m, a, int(cfg["evaluation"]["n_projections"]),
                                                   seed=seed)["mean"]
            r["swd_floor"] = D.sliced_wasserstein(b, a, int(cfg["evaluation"]["n_projections"]),
                                                   seed=seed)["mean"]
        out[rep] = r
    return out


def stage_evaluate(cfg, requested, device, nfit=16, pilot=False, arms=ARMS):
    nfit = int(nfit)
    teacher = build_teacher(cfg, device)
    iv = interval(cfg, teacher)
    neval = int(cfg["banks"]["pilot_eval"]) if pilot else int(cfg["banks"]["n_eval_a"])
    ndraw = min(neval, int(cfg["evaluation"]["n_draws"]))
    for a in anchor_ids(cfg, requested):
        A, sa = load_bank(cfg, a, "eval_a")
        B, sb = load_bank(cfg, a, "eval_b")
        if len(A) < neval or len(B) < neval:
            raise RuntimeError(f"anchor {a} needs {neval} endpoints in both evaluation banks")
        A, B = A[:neval], B[:neval]
        fc = feature_cache(cfg, a, pilot)
        if fc.exists():
            with np.load(fc) as z:
                fA = (z["A_dino"], z["A_pixel"]); fB = (z["B_dino"], z["B_pixel"])
        else:
            fA = featurize(teacher, A, iv["t_end"], cfg, device)
            fB = featurize(teacher, B, iv["t_end"], cfg, device)
            savez(fc, A_dino=fA[0], A_pixel=fA[1], B_dino=fB[0], B_pixel=fB[1])
        Af = torch.as_tensor(A, device=device).reshape(neval, -1)
        Bf = torch.as_tensor(B, device=device).reshape(neval, -1)
        methods = {}
        # Preserve common random numbers across both covariance arms and nested fit sizes.
        shared_draw_seed = int(cfg["evaluation"]["draw_seed_base"]) + 1000 * a + int(cfg["banks"]["n_fit"])
        for arm in arms:
            means, lam, weights, fm = load_fit(cfg, a, nfit, arm, device)
            b = basis(cfg, fm["family"], teacher.image_shape, device)
            lw = torch.log(weights.double().clamp_min(torch.finfo(torch.float64).tiny))
            nll_a = float(-DC.mixture_logpdf(Af, means, lam, b, log_weights=lw).mean() / b.d)
            nll_b = float(-DC.mixture_logpdf(Bf, means, lam, b, log_weights=lw).mean() / b.d)
            gen = torch.Generator(device=device).manual_seed(shared_draw_seed)
            with P.Timer(device) as tm:
                draws, comp = DC.sample_mixture(means, lam, ndraw, gen, b, weights=weights)
            draws = draws.reshape(ndraw, *teacher.image_shape).float()
            fM = featurize(teacher, draws.cpu().numpy(), iv["t_end"], cfg, device)
            met = compare_features(fA, fB, fM, cfg, seed=80000 + a)
            w = weights.double().cpu().numpy()
            ent = float(-(w * np.log(np.maximum(w, np.finfo(float).tiny))).sum())
            methods[arm] = dict(arm=arm, family=fm["family"], K=len(w), n_fit=nfit,
                                n_eval_per_bank=neval, n_draws=ndraw, nll_a=nll_a, nll_b=nll_b,
                                nll=(nll_a + nll_b) / 2, metrics=met, weights=w.tolist(),
                                weight_entropy=ent, effective_components=float(np.exp(ent)),
                                component_draw_counts=np.bincount(comp.cpu().numpy(), minlength=len(w)).tolist(),
                                sample_seconds=tm.seconds, sample_seconds_per_draw=tm.seconds / ndraw,
                                fit_seconds=fm["total_seconds"], fit_detail=fm["detail"],
                                draws_finite=bool(torch.isfinite(draws).all()))
            log(f"anchor {a} n={nfit} {arm}: NLL {methods[arm]['nll']:.6f}, "
                f"excess {met['dinov2']['excess']:+.5f}, SWD {met['dinov2']['swd_model']:.5f}")
        rec = dict(anchor=a, n_fit=nfit, pilot=bool(pilot), interval=iv,
                   eval_a_seeds=sa[:neval].tolist(), eval_b_seeds=sb[:neval].tolist(),
                   shared_draw_seed=shared_draw_seed, methods=methods,
                   teacher_floor=dict(dinov2_mmd2=next(iter(methods.values()))["metrics"]["dinov2"]["mmd2_floor"],
                                      dinov2_swd=next(iter(methods.values()))["metrics"]["dinov2"]["swd_floor"]),
                   provenance=Pv.snapshot(cfg, device))
        dump(rec, eval_path(cfg, a, nfit, pilot))


def stage_pilot_check(cfg):
    inv = json.loads((root(cfg) / "INVENTORY.json").read_text())
    rec = json.loads(eval_path(cfg, 0, 16, True).read_text())
    seeds = [set(load_bank(cfg, 0, p)[1].tolist()) for p in POOLS]
    k8 = [rec["methods"][x] for x in ("iso_k8", "dct_k8")]
    checks = dict(exact_indexing=inv["interval"]["i_start"] == 1000 and
                  inv["interval"]["i_end"] == 1100 and inv["interval"]["n_updates"] == 100,
                  disjoint_banks=not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2]),
                  likelihoods_finite=all(math.isfinite(v["nll"]) for v in rec["methods"].values()),
                  dct_sampling_finite=rec["methods"]["dct_k1"]["draws_finite"] and
                  rec["methods"]["dct_k8"]["draws_finite"],
                  weights_normalized=all(abs(sum(v["weights"]) - 1) < 1e-10 for v in k8))
    # The best restart may differ, so certify matching restart-by-restart from the fit metadata.
    fi = json.loads(fit_base(cfg, 0, 16, "iso_k8").with_suffix(".json").read_text())
    fd = json.loads(fit_base(cfg, 0, 16, "dct_k8").with_suffix(".json").read_text())
    checks["matched_k8_initial_indices"] = fi["shared_kmeanspp_indices"] == fd["shared_kmeanspp_indices"]
    checks["passed"] = all(checks.values())
    dump(dict(checks=checks, note="pilot uses the nested fit[:16], eval A[:8], eval B[:8] pools"),
         root(cfg) / "PILOT_CHECK.json")
    if not checks["passed"]:
        raise RuntimeError(f"pilot failed: {checks}")
    log(f"pilot passed: {checks}")


def stability_row(cfg, a, arm, nfit=16):
    fm = json.loads(fit_base(cfg, a, nfit, arm).with_suffix(".json").read_text())
    b = fm["detail"]["best"]
    s = cfg["stability"]
    family, _ = arm_spec(arm)
    with np.load(fit_base(cfg, a, nfit, arm).with_suffix(".npz")) as z:
        lam = z["lam"]
    with np.load(fit_base(cfg, a, nfit, family + "_k1").with_suffix(".npz")) as z:
        pool = z["lam"][0]
    at_floor = lam <= float(cfg["fitting"]["variance_floor_frac"]) * pool[None] * (1 + 1e-8)
    floor_collapsed = np.flatnonzero(at_floor.all(axis=1)).tolist()
    singleton = np.flatnonzero(np.asarray(b["N_k"]) <= 1.0 + 1e-8).tolist()
    ok = (bool(b["converged"]) and math.isfinite(float(b["objective"])) and
          float(b["effective_components_entropy"]) >= float(s["min_effective_components"]) and
          min(b["weights"]) >= float(s["min_weight"]) and
          int(b["components_with_N_ge_1"]) >= int(s["min_components_with_N_ge_1"]) and
          not floor_collapsed)
    return dict(anchor=a, arm=arm, stable=ok, converged=b["converged"],
                effective_components=b["effective_components_entropy"], min_weight=min(b["weights"]),
                components_with_N_ge_1=b["components_with_N_ge_1"], floor_hits=b["floor_hits"],
                singleton_components=singleton, floor_collapsed_components=floor_collapsed,
                final_fraction_of_variances_at_floor=float(at_floor.mean()))


def stage_diagnose(cfg, device):
    rows = [stability_row(cfg, a, arm) for a in anchor_ids(cfg) for arm in ("iso_k8", "dct_k8")]
    failed = [r for r in rows if not r["stable"]]
    subset = [int(x) for x in cfg["stability"]["diagnostic_anchors"]]
    rec = dict(criteria=cfg["stability"], rows=rows, unstable=bool(failed), failures=failed,
               diagnostic_64_run=bool(failed), diagnostic_anchors=subset if failed else [],
               review_note="Post-run inspection added all-band floor collapse to the numerical/weight "
               "criteria. Convergence and entropy alone missed singleton covariance collapse. "
               "The 64-endpoint subset [0,1] was already specified in the config; evaluation banks are unchanged.")
    if failed:
        n64 = int(cfg["stability"]["diagnostic_fit"])
        log(f"K=8 instability detected; running nested n={n64} diagnostic on anchors {subset}")
        stage_banks(cfg, subset, device, fit_target=n64)
        stage_fit(cfg, subset, device, nfit=n64)
        stage_evaluate(cfg, subset, device, nfit=n64)
        rec["diagnostic_64_stability"] = [stability_row(cfg, a, arm, n64)
            for a in subset for arm in ("iso_k8", "dct_k8")]
    else:
        log("all K=8 fits pass the declared stability criteria; no n=64 diagnostic needed")
    dump(rec, root(cfg) / "STABILITY.json")


def paired_ci(x, cfg, offset=0):
    x = np.asarray(x, float)
    e = cfg["evaluation"]
    rng = np.random.default_rng(int(e["bootstrap_seed"]) + int(offset))
    boot = x[rng.integers(0, len(x), (int(e["n_boot"]), len(x)))].mean(1)
    alpha = float(e["alpha"])
    return dict(mean=float(x.mean()), ci95=[float(np.quantile(boot, alpha / 2)),
                                            float(np.quantile(boot, 1 - alpha / 2))])


def method_summary(vals):
    get = lambda f: np.asarray([f(v) for v in vals], float)
    return dict(n_anchors=len(vals), n_fit=vals[0]["n_fit"], K=vals[0]["K"],
                nll_mean=float(get(lambda v: v["nll"]).mean()),
                nll_sd=float(get(lambda v: v["nll"]).std(ddof=1)),
                mmd2_mean=float(get(lambda v: v["metrics"]["dinov2"]["mmd2_model"]).mean()),
                floor_mmd2_mean=float(get(lambda v: v["metrics"]["dinov2"]["mmd2_floor"]).mean()),
                excess_mean=float(get(lambda v: v["metrics"]["dinov2"]["excess"]).mean()),
                excess_sd=float(get(lambda v: v["metrics"]["dinov2"]["excess"]).std(ddof=1)),
                swd_mean=float(get(lambda v: v["metrics"]["dinov2"]["swd_model"]).mean()),
                swd_floor_mean=float(get(lambda v: v["metrics"]["dinov2"]["swd_floor"]).mean()),
                fit_seconds_mean=float(get(lambda v: v["fit_seconds"]).mean()),
                sample_seconds_per_draw_mean=float(get(lambda v: v["sample_seconds_per_draw"]).mean()),
                weight_entropy_mean=float(get(lambda v: v["weight_entropy"]).mean()),
                effective_components_mean=float(get(lambda v: v["effective_components"]).mean()))


def comparison(recs, left, right, cfg, offset):
    ans = {}
    for j, metric in enumerate(("nll", "excess", "swd")):
        vals = []
        for r in recs:
            L, R = r["methods"][left], r["methods"][right]
            if metric == "nll": vals.append(L["nll"] - R["nll"])
            elif metric == "excess": vals.append(L["metrics"]["dinov2"]["excess"] - R["metrics"]["dinov2"]["excess"])
            else: vals.append(L["metrics"]["dinov2"]["swd_model"] - R["metrics"]["dinov2"]["swd_model"])
        ans[metric] = paired_ci(vals, cfg, offset + j)
    return ans


def stage_summarize_endpoint(cfg):
    recs = [json.loads(eval_path(cfg, a, 16).read_text()) for a in anchor_ids(cfg)]
    methods = {arm: method_summary([r["methods"][arm] for r in recs]) for arm in ARMS}
    pairs = {
        "B_dct_k1_minus_A_iso_k1": comparison(recs, "dct_k1", "iso_k1", cfg, 0),
        "D_dct_k8_minus_C_iso_k8": comparison(recs, "dct_k8", "iso_k8", cfg, 10),
        "C_iso_k8_minus_A_iso_k1": comparison(recs, "iso_k8", "iso_k1", cfg, 20),
        "D_dct_k8_minus_B_dct_k1": comparison(recs, "dct_k8", "dct_k1", cfg, 30),
    }
    pair_arms = (("dct_k1","iso_k1"),("dct_k8","iso_k8"),
                 ("iso_k8","iso_k1"),("dct_k8","dct_k1"))
    paired_per_anchor = []
    for r in recs:
        for name,(lft,rgt) in zip(pairs,pair_arms):
            l, rr = r["methods"][lft],r["methods"][rgt]
            paired_per_anchor.append(dict(anchor=r["anchor"],comparison=name,
                nll=l["nll"]-rr["nll"],
                mmd2=l["metrics"]["dinov2"]["mmd2_model"]-rr["metrics"]["dinov2"]["mmd2_model"],
                excess=l["metrics"]["dinov2"]["excess"]-rr["metrics"]["dinov2"]["excess"],
                swd=l["metrics"]["dinov2"]["swd_model"]-rr["metrics"]["dinov2"]["swd_model"]))
    best = min(ARMS, key=lambda x: methods[x]["nll_mean"])
    bank_cost = []
    for a in anchor_ids(cfg):
        bank_cost.extend(json.loads((root(cfg) / "banks" / f"anchor{a:03d}" / "metadata.json").read_text())["calls"])
    st = json.loads((root(cfg) / "STABILITY.json").read_text())
    diag = None
    if st["diagnostic_64_run"]:
        dr = [json.loads(eval_path(cfg, a, 64).read_text()) for a in st["diagnostic_anchors"]]
        nested16 = [r for r in recs if r["anchor"] in st["diagnostic_anchors"]]
        size_changes = {}
        for arm in ARMS:
            changes = []
            for r64, r16 in zip(dr, nested16):
                m64, m16 = r64["methods"][arm], r16["methods"][arm]
                changes.append(dict(anchor=r64["anchor"], nll=m64["nll"] - m16["nll"],
                    excess=m64["metrics"]["dinov2"]["excess"] - m16["metrics"]["dinov2"]["excess"],
                    swd=m64["metrics"]["dinov2"]["swd_model"] - m16["metrics"]["dinov2"]["swd_model"],
                    effective_components=m64["effective_components"] - m16["effective_components"]))
            size_changes[arm] = dict(per_anchor=changes, mean={k:float(np.mean([x[k] for x in changes]))
                for k in ("nll", "excess", "swd", "effective_components")})
        diag = dict(anchors=st["diagnostic_anchors"], methods={arm: method_summary(
            [r["methods"][arm] for r in dr]) for arm in ARMS},
            n16_subset_methods={arm: method_summary([r["methods"][arm] for r in nested16]) for arm in ARMS},
            paired_differences_left_minus_right={f"{l}_minus_{r}":comparison(dr,l,r,cfg,100+10*j)
                for j,(l,r) in enumerate((("dct_k1","iso_k1"),("dct_k8","iso_k8"),
                                         ("iso_k8","iso_k1"),("dct_k8","dct_k1")))},
            n64_minus_n16=size_changes)
    out = dict(methods=methods, paired_differences_left_minus_right=pairs,
               paired_per_anchor=paired_per_anchor, best_arm_by_mean_nll=best,
               per_anchor={str(r["anchor"]): r["methods"] for r in recs}, stability=st,
               diagnostic_64=diag, endpoint_acquisition=dict(seconds=sum(x["seconds"] for x in bank_cost),
                   gpu_hours=sum(x["seconds"] for x in bank_cost) / 3600,
                   score_network_examples=sum(x["nfe"] for x in bank_cost)), config=cfg)
    dump(out, root(cfg) / "ENDPOINT_SUMMARY.json")
    lines = ["# Completed endpoint comparison: x_1000 → x_1100", "",
        "Eight fixed teacher anchors; 16 fit endpoints and two disjoint 32-endpoint held-out banks "
        "per anchor. Exactly 100 predictor updates are replaced. Lower is better for all metrics.", "",
        "| arm | NLL nats/dim | DINO MMD² | teacher MMD² | excess MMD² | SWD | effective K |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        v=methods[arm]
        lines.append(f"| {arm} | {v['nll_mean']:.6f} | {v['mmd2_mean']:.6f} | "
                     f"{v['floor_mmd2_mean']:.6f} | {v['excess_mean']:.6f} | "
                     f"{v['swd_mean']:.6f} | {v['effective_components_mean']:.3f} |")
    lines += ["", "Paired differences (left minus right), with 95% anchor-bootstrap intervals:", "",
        "| comparison | NLL | excess MMD² | SWD |", "|---|---:|---:|---:|"]
    for name,pair in pairs.items():
        lines.append(f"| {name} | {ci_text(pair['nll'])} | {ci_text(pair['excess'])} | {ci_text(pair['swd'])} |")
    if diag is not None:
        lines += ["", "The nested 64-endpoint diagnostic on anchors 0 and 1 materially improves K=8 "
            "NLL but retains K=1 DCT as the winner. It changes the K=8 covariance ranking to favor DCT. "
            "Singleton covariance collapse remains at 64 endpoints; exact counts are in STABILITY.json.", "",
            "| arm | subset n=16 NLL | subset n=64 NLL | difference |",
            "|---|---:|---:|---:|"]
        for arm in ARMS:
            lines.append(f"| {arm} | {diag['n16_subset_methods'][arm]['nll_mean']:.6f} | "
                         f"{diag['methods'][arm]['nll_mean']:.6f} | "
                         f"{diag['n64_minus_n16'][arm]['mean']['nll']:+.6f} |")
    lines += ["", "Raw-pixel NLL and denoised DINO metrics disagree on K=8: the mixture memorizes "
        "fit endpoints and uses variance floors, while denoising and feature extraction suppress much of "
        "the noise that dominates pixel likelihood. Held-out NLL favors K=1 DCT.", "",
        "Per-anchor measurements, entropy, weights, paired differences, seed protocols, and runtime "
        "are in [ENDPOINT_SUMMARY.json](ENDPOINT_SUMMARY.json). The final continuation decision "
        "and matched grids are written to REPORT.md after all four continuations complete.", ""]
    (root(cfg)/"ENDPOINT_REPORT.md").write_text("\n".join(lines))
    log(f"endpoint selection by held-out NLL: {best}")


def sample_fit(cfg, a, arm, n, seed, device):
    means, lam, weights, fm = load_fit(cfg, a, 16, arm, device)
    b = basis(cfg, fm["family"], (3, 256, 256), device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    with P.Timer(device) as tm:
        x, _ = DC.sample_mixture(means, lam, n, gen, b, weights=weights)
    return x.reshape(n, 3, 256, 256).float(), dict(seconds=tm.seconds, n=n,
                                                   seconds_per_draw=tm.seconds / n, nfe=0)


def coarse_ancestral_one(teacher, x, i0, i1, seeds, batch_size):
    sig_a, _ = P.step_sigmas(teacher, i0)
    _, sig_b = P.step_sigmas(teacher, i1 - 1)
    with torch.no_grad():
        score, nfe = P._score(teacher, x, teacher.timesteps[i0], batch_size)
        g2 = sig_a ** 2 - sig_b ** 2
        mean = x + g2 * score
        std = math.sqrt(sig_b ** 2 * g2 / sig_a ** 2)
        noise = G.SeededGenerators(seeds, x.device).randn(x.shape[1:])
        return mean + std * noise, nfe, dict(sigma_start=sig_a, sigma_end=sig_b, std=std)


def continuation_indices(cfg):
    R = int(cfg["continuation"]["n_per_anchor"])
    if R < 2 or R % 2:
        raise ValueError("continuation n_per_anchor must be even and >=2")
    A = [a * R + r for a in anchor_ids(cfg) for r in range(R // 2)]
    B = [a * R + r for a in anchor_ids(cfg) for r in range(R // 2, R)]
    return A, B


def continuation_grid(images, path, R):
    from PIL import Image, ImageDraw
    methods = list(images)
    tiles = []
    for a in range(len(next(iter(images.values()))) // R):
        tiles.append(np.concatenate([FID.to_uint8_upstream(images[m][a * R:a * R + 1])[0]
                                     for m in methods], axis=1))
    grid = np.concatenate(tiles, axis=0)
    canvas = Image.new("RGB", (grid.shape[1], grid.shape[0] + 28), "white")
    canvas.paste(Image.fromarray(grid), (0, 28))
    d = ImageDraw.Draw(canvas)
    for j, m in enumerate(methods):
        d.text((j * 256 + 4, 6), m, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    for m,x in images.items():
        ims = FID.to_uint8_upstream(x)
        assert len(ims) == 64
        full = ims.reshape(8,8,256,256,3).transpose(0,2,1,3,4).reshape(2048,2048,3)
        Image.fromarray(full).save(path.parent/f"grid_{m}.png")


def stage_continuation_features(cfg, device):
    """Cache features for each completed continuation shard without waiting for the others."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cont = root(cfg) / "continuation"
    dump(dict(cudnn_allow_tf32=False,matmul_allow_tf32=False,deterministic_cudnn=True),
         cont/"features"/"precision.json")
    for m in ("teacher","coarse_ancestral_1","best_fit","iso_k1"):
        path = cont / f"{m}.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            x = z["images"]
        fp = cont / "features" / f"{m}.npz"
        if not fp.exists():
            dino = Fe.extract(cfg["evaluation"]["feature"],x,device=device,batch_size=32)
            pixel = Fe.extract("pixel",x,downsample=int(cfg["evaluation"]["pixel_downsample"]))
            savez(fp,dino=dino,pixel=pixel)
        qp = cont / "features" / f"{m}_quality.npz"
        if not qp.exists():
            # Convert a CHW torch tensor so to_uint8_upstream applies its documented transpose.
            u8 = FID.to_uint8_upstream(torch.as_tensor(x))
            savez(qp,fid=FID.extract(u8,"fid",device=device),prc=FID.extract(u8,"prc",device=device))
        log(f"continuation feature cache ready: {m}")


def continuation_metrics(cfg, images, device):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dump(dict(cudnn_allow_tf32=False,matmul_allow_tf32=False,deterministic_cudnn=True),
         root(cfg)/"continuation"/"features"/"precision.json")
    R = int(cfg["continuation"]["n_per_anchor"])
    ia, ib = continuation_indices(cfg)
    feats = {}
    for m, x in images.items():
        fp = root(cfg) / "continuation" / "features" / f"{m}.npz"
        if fp.exists():
            with np.load(fp) as z:
                feats[m] = (z["dino"], z["pixel"])
        else:
            feats[m] = (Fe.extract(cfg["evaluation"]["feature"], x.cpu().numpy(), device=device, batch_size=32),
                        Fe.extract("pixel", x.cpu().numpy(), downsample=int(cfg["evaluation"]["pixel_downsample"])))
            savez(fp, dino=feats[m][0], pixel=feats[m][1])
    cond = {}
    A = (feats["teacher"][0][ia], feats["teacher"][1][ia])
    B = (feats["teacher"][0][ib], feats["teacher"][1][ib])
    for m in images:
        # Teacher uses its disjoint B bank, so the control has exactly zero excess.
        M = B if m == "teacher" else (feats[m][0][ia], feats[m][1][ia])
        cond[m] = compare_features(A, B, M, cfg, seed=77000)
    per_anchor = {}
    for a in anchor_ids(cfg):
        aa = slice(a * R, a * R + R // 2)
        bb = slice(a * R + R // 2, (a + 1) * R)
        fA = tuple(x[aa] for x in feats["teacher"])
        fB = tuple(x[bb] for x in feats["teacher"])
        per_anchor[str(a)] = {m: compare_features(fA, fB,
            fB if m == "teacher" else tuple(x[aa] for x in feats[m]), cfg, seed=78000+a)
            for m in images}
    paired = {metric: paired_ci([
        per_anchor[str(a)]["best_fit"]["dinov2"][metric] -
        per_anchor[str(a)]["iso_k1"]["dinov2"][metric] for a in anchor_ids(cfg)], cfg, 200+j)
        for j,metric in enumerate(("excess", "swd_model"))} if "best_fit" in images and "iso_k1" in images else {}
    ref_fid = np.load(data_root() / "fid_cache" / "celebahq256_train+validation_fid.npy")
    ref_pr = np.load(data_root() / "fid_cache" / "celebahq256_train+validation_prc.npy")
    from torch_fidelity.metric_fid import fid_features_to_statistics
    ref_stats = fid_features_to_statistics(torch.as_tensor(ref_fid.astype(np.float64)))
    rng = np.random.default_rng(int(cfg["continuation"]["pr_subset_seed"]))
    ridx = rng.choice(len(ref_pr), len(next(iter(images.values()))), replace=False)
    quality, ff = {}, {}
    for m, x in images.items():
        qm = root(cfg)/"continuation"/"features"/f"{m}_quality_metrics.json"
        if qm.exists():
            quality[m] = json.loads(qm.read_text())
            continue
        u8 = FID.to_uint8_upstream(x)
        qp = root(cfg) / "continuation" / "features" / f"{m}_quality.npz"
        if qp.exists():
            with np.load(qp) as z:
                f, p = z["fid"], z["prc"]
        else:
            f = FID.extract(u8, "fid", device=device); p = FID.extract(u8, "prc", device=device)
            savez(qp, fid=f, prc=p)
        ff[m] = f
        quality[m] = dict(fid=FID.fid(f, ref_stats),
                          **FID.precision_recall(p, ref_pr[ridx], k=int(cfg["continuation"]["pr_k"]),
                                                device=device))
        dump(quality[m],qm)
    return dict(n_images=len(next(iter(images.values()))), conditional=cond, quality=quality,
                per_anchor=per_anchor, paired_best_minus_iso_k1=paired,
                conditional_teacher_A_indices=ia, conditional_teacher_B_indices=ib,
                note="FID/P/R at n=64 across eight shared anchors are descriptive continuation checks; "
                "anchor clustering and small counts limit population-quality inference. Pooled DINO uses "
                "32 samples per bank; per-anchor DINO uses four per bank and paired bootstrap resamples anchors.")


def suffix_checkpointed(teacher, x, i0, i1, seeds, batch_size, device, cache):
    """Resume the identical predictor/noise stream at saved 100-update boundaries."""
    cache = Path(cache)
    cache.parent.mkdir(parents=True,exist_ok=True)
    signature = dict(start_sha256=sha256_array(x.detach().cpu().numpy()),
                     i_start=int(i0),i_end=int(i1),seeds=[int(s) for s in seeds],
                     teacher_checkpoint=teacher.info.get("checkpoint_sha256"),
                     N=int(teacher.sde.N),device_type=torch.device(device).type)
    gens = G.SeededGenerators(seeds,device)
    begin, elapsed, nfe = int(i0),0.0,0
    x_mean = x
    if cache.exists():
        saved = torch.load(cache,map_location="cpu",weights_only=True)
        if saved["signature"] != signature:
            raise RuntimeError(f"suffix checkpoint signature mismatch: {cache}")
        begin,elapsed,nfe = saved["next_i"],saved["seconds"],saved["nfe"]
        x = saved["x"].to(device)
        x_mean = saved["x_mean"].to(device)
        for gen,state in zip(gens.gens,saved["generator_states"]):
            gen.set_state(state)
        log(f"suffix resume at completed update {begin}: {cache.name}")
    peak = 0.0
    for j in range(begin,int(i1),100):
        end = min(j+100,int(i1))
        with P.Timer(device) as tm:
            x,x_mean,nn = P.fine_steps(teacher,x,j,end,gens,batch_size)
        elapsed += tm.seconds; nfe += nn; peak=max(peak,tm.peak_gb)
        saved = dict(signature=signature,next_i=end,x=x.detach().cpu(),
                     x_mean=x_mean.detach().cpu(),seconds=elapsed,nfe=nfe,
                     generator_states=[g.get_state() for g in gens.gens])
        tmp=cache.with_suffix(".tmp.pt")
        torch.save(saved,tmp);os.replace(tmp,cache)
        log(f"suffix completed update {end}/{i1}; cumulative {elapsed:.1f}s")
    return x_mean,dict(seconds=elapsed,nfe=nfe,peak_gb=peak,resumed_from=begin,
                       checkpoint=str(cache.relative_to(_REPO)) if cache.is_relative_to(_REPO) else str(cache))


def stage_continuation(cfg, device, requested_methods=None, score=True):
    summary = json.loads((root(cfg) / "ENDPOINT_SUMMARY.json").read_text())
    best = summary["best_arm_by_mean_nll"]
    baseline = "iso_k1"
    teacher = build_teacher(cfg, device)
    iv = interval(cfg, teacher)
    R = int(cfg["continuation"]["n_per_anchor"])
    bs = int(cfg["teacher"]["batch_size"])
    ns = int(cfg["continuation"]["seed_namespace"])
    all_methods = ("teacher", "coarse_ancestral_1", "best_fit", "iso_k1")
    requested = list(all_methods) if not requested_methods else list(requested_methods)
    if set(requested) - set(all_methods):
        raise ValueError(f"continuation methods must be in {all_methods}, got {requested}")
    anchors = torch.stack([torch.as_tensor(load_anchor(cfg, a)) for a in anchor_ids(cfg)])
    start = anchors[:, None].expand(len(anchors), R, *anchors.shape[1:]).reshape(-1, *anchors.shape[1:]).to(device)
    seg_seeds = [G.seed_of(ns, 0, a, r) for a in anchor_ids(cfg) for r in range(R)]
    coarse_seeds = [G.seed_of(ns, 1, a, r) for a in anchor_ids(cfg) for r in range(R)]
    suffix_seeds = [G.seed_of(ns, 2, a, r) for a in anchor_ids(cfg) for r in range(R)]
    cont = root(cfg) / "continuation"
    cont.mkdir(parents=True, exist_ok=True)
    for m in requested:
        out_npz, out_json = cont / f"{m}.npz", cont / f"{m}.json"
        if out_npz.exists() and out_json.exists():
            log(f"continuation {m}: cached")
            continue
        if m == "teacher":
            with P.Timer(device) as tm:
                x, _, nfe = P.fine_steps(teacher, start.clone(), iv["i_start"], iv["i_end"],
                                         G.SeededGenerators(seg_seeds, device), bs)
            cost = dict(segment_seconds=tm.seconds, segment_nfe=nfe)
        elif m == "coarse_ancestral_1":
            with P.Timer(device) as tm:
                x, nfe, coarse_info = coarse_ancestral_one(
                    teacher, start.clone(), iv["i_start"], iv["i_end"], coarse_seeds, bs)
            cost = dict(segment_seconds=tm.seconds, segment_nfe=nfe, coarse=coarse_info)
        else:
            arm, sid = ((best, 3) if m == "best_fit" else (baseline, 4))
            chunks, cc = [], []
            for a in anchor_ids(cfg):
                xx, c = sample_fit(cfg, a, arm, R, G.seed_of(ns, sid, a), device)
                chunks.append(xx); cc.append(c)
            x = torch.cat(chunks)
            cost = dict(arm=arm, segment_seconds=sum(v["seconds"] for v in cc), segment_nfe=0,
                        sample_seconds_per_draw=float(np.mean([v["seconds_per_draw"] for v in cc])))
        x0,suf = suffix_checkpointed(teacher,x,iv["i_end"],int(teacher.sde.N),suffix_seeds,
                                    bs,device,cont/"checkpoints"/f"{m}_suffix.pt")
        x0 = x0.detach().cpu()
        cost.update(suffix_seconds=suf["seconds"], suffix_nfe=suf["nfe"],suffix_checkpoint=suf,
                    total_seconds=cost["segment_seconds"] + suf["seconds"],
                    total_nfe=cost["segment_nfe"] + suf["nfe"], method=m,
                    device=Pv.device_info(device), provenance=Pv.snapshot(cfg, device))
        savez(out_npz, images=x0.numpy(),
              suffix_seeds=np.asarray(suffix_seeds), segment_seeds=np.asarray(seg_seeds))
        dump(cost, out_json)
        log(f"continuation {m}: segment {cost['segment_seconds']:.1f}s, suffix {suf['seconds']:.1f}s")
        del x, x0
        torch.cuda.empty_cache()
    if not score:
        return
    missing = [m for m in all_methods if not (cont / f"{m}.npz").exists()]
    if missing:
        raise RuntimeError(f"continuation outputs missing for {missing}")
    final, costs = {}, {}
    for m in all_methods:
        with np.load(cont / f"{m}.npz") as z:
            final[m] = torch.as_tensor(z["images"])
        costs[m] = json.loads((cont / f"{m}.json").read_text())
    grid_path = root(cfg) / "continuation" / "matched_grid.png"
    continuation_grid(final, grid_path, R)
    with P.Timer(device) as score_timer:
        metrics = continuation_metrics(cfg, final, device)
    dump(dict(best_arm=best, baseline_arm=baseline, n_per_anchor=R, matched_anchors=anchor_ids(cfg),
              post_1100_suffix_seeds=suffix_seeds, costs=costs, metrics=metrics,
              scoring_seconds=score_timer.seconds, scoring_peak_gb=score_timer.peak_gb,
              grid=str(grid_path.relative_to(_REPO)), provenance=Pv.snapshot(cfg, device)),
         root(cfg) / "CONTINUATION.json")


def ci_text(x):
    return f"{x['mean']:+.6f} [{x['ci95'][0]:+.6f}, {x['ci95'][1]:+.6f}]"


def stage_audit(cfg):
    """Certify saved experimental invariants without collecting or changing any endpoints."""
    inv = json.loads((root(cfg) / "INVENTORY.json").read_text())
    checks, rows, all_seeds = {}, [], []
    for a in anchor_ids(cfg):
        source = json.loads(anchor_path(cfg, a).with_suffix(".json").read_text())
        assert source["teacher"]["checkpoint_sha256"] == inv["teacher"]["checkpoint_sha256"]
        assert source["teacher"]["N"] == 2000 and source["teacher"]["use_ema"]
        assert source["teacher"]["sampler"] == "reverse_diffusion predictor, no corrector, noise removal"
        assert source["xT_seed"] == int(cfg["anchors"]["xT_seed_base"]) + a
        assert not source["precision"]["cudnn_allow_tf32"]
        assert not source["precision"]["matmul_allow_tf32"]
        assert sha256_array(load_anchor(cfg, a)) == inv["anchors"][a]["sha256"]
        bank_meta = json.loads((root(cfg)/"banks"/f"anchor{a:03d}"/"metadata.json").read_text())
        assert all(c["nfe"] == 100*c["n"] for c in bank_meta["calls"])
        pools = {}
        for p in POOLS:
            x, seeds = load_bank(cfg, a, p)
            assert np.isfinite(x).all() and x.dtype == np.float32
            assert seeds.tolist() == [endpoint_seed(cfg,a,p,r) for r in range(len(x))]
            assert len(x) >= int(cfg["banks"][f"n_{p}"])
            pools[p] = dict(n=len(x), sha256=sha256_array(x), seeds_sha256=sha256_array(seeds))
            if p == "fit":
                pools[p]["nested_first16_sha256"] = sha256_array(x[:16])
            all_seeds.extend(seeds.tolist())
        rec = json.loads(eval_path(cfg,a,16).read_text())
        assert rec["eval_a_seeds"] == load_bank(cfg,a,"eval_a")[1].tolist()
        assert rec["eval_b_seeds"] == load_bank(cfg,a,"eval_b")[1].tolist()
        assert len({m["metrics"]["dinov2"]["bandwidth"] for m in rec["methods"].values()}) == 1
        assert all(m["n_eval_per_bank"] == m["n_draws"] == 32 for m in rec["methods"].values())
        for nfit in (16,64):
            if not fit_base(cfg,a,nfit,"iso_k1").with_suffix(".npz").exists():
                continue
            mi = json.loads(fit_base(cfg,a,nfit,"iso_k8").with_suffix(".json").read_text())
            md = json.loads(fit_base(cfg,a,nfit,"dct_k8").with_suffix(".json").read_text())
            assert mi["shared_kmeanspp_indices"] == md["shared_kmeanspp_indices"]
            X, seeds = load_bank(cfg,a,"fit")
            with np.load(fit_base(cfg,a,nfit,"iso_k1").with_suffix(".npz")) as z:
                np.testing.assert_allclose(z["means"][0], X[:nfit].astype(np.float64).mean(0).reshape(-1),
                                           rtol=1e-12, atol=1e-12)
            assert mi["endpoint_seeds"] == seeds[:nfit].tolist()
        rows.append(dict(anchor=a, banks=pools))
    assert len(all_seeds) == len(set(all_seeds))
    checks.update(source_teacher_and_precision_match=True, anchors_unchanged=True,
                  all_bank_seeds_unique_and_reproducible=True, evaluation_banks_untouched=True,
                  matched_counts_and_bandwidths=True, matched_k8_restart_indices=True,
                  k1_means_match_raw_bank=True)
    cp = root(cfg) / "continuation"
    ss = []
    for m in ("teacher","coarse_ancestral_1","best_fit","iso_k1"):
        with np.load(cp / f"{m}.npz") as z:
            assert z["images"].shape == (64,3,256,256) and np.isfinite(z["images"]).all()
            ss.append(z["suffix_seeds"])
    assert all(np.array_equal(ss[0],x) for x in ss[1:])
    checks["continuation_shapes_finite_and_suffix_seeds_matched"] = True
    precision = json.loads((cp/"features"/"precision.json").read_text())
    assert not precision["cudnn_allow_tf32"] and not precision["matmul_allow_tf32"]
    checks["continuation_features_strict_fp32"] = True
    continuation = json.loads((root(cfg)/"CONTINUATION.json").read_text())
    assert continuation["metrics"]["conditional"]["teacher"]["dinov2"]["excess"] == 0.0
    assert len({x["dinov2"]["bandwidth"] for x in continuation["metrics"]["conditional"].values()}) == 1
    checks["continuation_disjoint_teacher_control_and_shared_bandwidth"] = True
    files = ("gmmd/experiments/pixel_jump_1000_1100.py","gmmd/exp6/mle.py",
             "configs/exp7_pixel_jump_1000_1100.toml","run/exp7_pixel_jump_1000_1100.sh",
             "tests/test_pixel_jump_1000_1100.py")
    from gmmd.teachers.score_sde.teacher import file_sha256
    hub=Path(torch.hub.get_dir())/"checkpoints"
    assets=[hub/name for name in ("dinov2_vitb14_pretrain.pth", "weights-inception-2015-12-05-6726825d.pth",
                                  "vgg16-397923af.pth")]
    assets.extend(data_root()/"fid_cache"/name for name in (
        "celebahq256_train+validation_fid.npy","celebahq256_train+validation_prc.npy"))
    dump(dict(checks=checks, passed=True, anchors=rows, changed_files=list(files),
              evaluation_assets_sha256={str(p):file_sha256(p) for p in assets},
              source_sha256={f:hashlib.sha256((_REPO/f).read_bytes()).hexdigest() for f in files}),
         root(cfg) / "AUDIT.json")
    log("saved artifact audit passed")


def stage_timing(cfg, device):
    """Measure fitting, shared initialization, and hot density draws independently of the teacher."""
    rows = []
    for a in anchor_ids(cfg):
        x,_ = load_bank(cfg,a,"fit")
        X = torch.as_tensor(x[:16],device=device)
        with P.Timer(device) as ti:
            idx = shared_initial_indices(cfg,X.reshape(16,-1),a,16)
        row = dict(anchor=a, n_fit=16, shared_initialization_seconds=ti.seconds, arms={})
        for arm in ARMS:
            # Exact same data, initialization, regularization, and restarts as the saved fit.
            means,lam,w,fm = fit_one(cfg,X,a,16,arm,idx,device)
            b = basis(cfg,fm["family"],(3,256,256),device)
            g = torch.Generator(device=device).manual_seed(G.seed_of(79000,a,ARMS.index(arm)))
            DC.sample_mixture(means,lam,1,g,b,weights=w)
            reps = 100
            with P.Timer(device) as ts:
                for _ in range(reps):
                    DC.sample_mixture(means,lam,1,g,b,weights=w)
            with P.Timer(device) as tb:
                for _ in range(10):
                    DC.sample_mixture(means,lam,32,g,b,weights=w)
            row["arms"][arm] = dict(fit_seconds=fm["total_seconds"],
                fit_plus_shared_initialization_seconds=fm["total_seconds"]+(ti.seconds if arm.endswith("k8") else 0),
                single_draw_seconds=ts.seconds/reps, batch32_seconds_per_draw=tb.seconds/320,
                sample_teacher_nfe=0)
        rows.append(row)
    agg = {arm:{key:float(np.mean([r["arms"][arm][key] for r in rows]))
        for key in ("fit_seconds","fit_plus_shared_initialization_seconds", "single_draw_seconds", "batch32_seconds_per_draw")}
        for arm in ARMS}
    dump(dict(n_anchors=8, n_fit=16, rows=rows, methods=agg,
              shared_initialization_seconds_total=sum(r["shared_initialization_seconds"] for r in rows),
              description="Warm resident-model timings. EM fitting includes transforms; K=8 also includes "
              "the shared CPU k-means++ initialization when reported as fit_plus_shared_initialization. "
              "Sampling includes the Gaussian/DCT draw with resident parameters and basis; no checkpoint/fit I/O, "
              "feature extraction, teacher calls, or continuation is charged to a density draw.",
              provenance=Pv.snapshot(cfg,device)),root(cfg)/"TIMING.json")
    log("saved separate fitting and sampling timing benchmark")


def stage_report(cfg):
    s = json.loads((root(cfg) / "ENDPOINT_SUMMARY.json").read_text())
    c = json.loads((root(cfg) / "CONTINUATION.json").read_text())
    inv = json.loads((root(cfg) / "INVENTORY.json").read_text())
    timing = json.loads((root(cfg) / "TIMING.json").read_text())
    lines = ["# Pixel-space x_1000 → x_1100 transition experiment", "",
             f"Eight actual teacher-trajectory anchors; raw transition `[1000,1100)` contains exactly "
             f"{inv['interval']['n_updates']} predictor updates. Continuous VE sigma "
             f"{inv['interval']['continuous_sigma_start']:.6g} → {inv['interval']['continuous_sigma_end']:.6g}.", "",
             "Fit bank: 16 endpoints/anchor. Held-out banks A and B: 32 endpoints/anchor each, disjoint. "
             "All endpoint metrics use the same counts, DINO bandwidths, and SWD projections. "
             "NLL averages all 64 held-out raw endpoints. DINOv2 uses Tweedie-denoised endpoints, "
             "then the repository's [0,1] clipping, 224px bicubic resize, and ImageNet normalization.", "",
             "After the nested extension, the saved banks contain 224 fitting endpoints, 256 evaluation-A "
             "endpoints, and 256 evaluation-B endpoints: 736 raw teacher endpoints in total. "
             "Continuation produces 64 final images per method, 256 images across four methods.", "",
             f"Teacher: frozen `{cfg['teacher']['config']}`, EMA checkpoint SHA256 "
             f"`{inv['teacher']['checkpoint_sha256']}`. Float32 teacher inference, TF32 off, "
             "reverse-diffusion predictor, no corrector. Fits/densities and DCT transforms use float64. "
             "Each component retains all 196,608 image-mean coordinates. B and D share the existing "
             "48 radial bands/channel (144 total), with no channel mixing.", "",
             f"Grid times: {inv['interval']['t_start']:.9f} → {inv['interval']['t_end']:.9f}; "
             f"discrete sampler sigma {inv['interval']['discrete_sigma_start']:.9f} → "
             f"{inv['interval']['discrete_sigma_end']:.9f}. These differ slightly from continuous sigma "
             "used by the score network and Tweedie evaluation.", "",
             "| Arm | K | covariance | NLL nats/dim | DINO MMD² | floor | excess | SWD | fit s/anchor | sample ms/draw | effective K |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"iso_k1": ("A", "isotropic"), "dct_k1": ("B", "DCT bands"),
              "iso_k8": ("C", "isotropic/component"), "dct_k8": ("D", "DCT bands/component")}
    for arm in ARMS:
        r = s["methods"][arm]; lab, cov = labels[arm]
        lines.append(f"| {lab} ({arm}) | {r['K']} | {cov} | {r['nll_mean']:.6f} | {r['mmd2_mean']:.6f} | "
                     f"{r['floor_mmd2_mean']:.6f} | {r['excess_mean']:.6f} | {r['swd_mean']:.6f} | "
                     f"{r['fit_seconds_mean']:.3f} | {1000*r['sample_seconds_per_draw_mean']:.3f} | "
                     f"{r['effective_components_mean']:.2f} |")
    lines += ["", "## Paired decisions", "", "Left minus right; negative favors the left method.", "",
              "| Comparison | NLL | excess MMD² | SWD |", "|---|---:|---:|---:|"]
    for name, d in s["paired_differences_left_minus_right"].items():
        lines.append(f"| {name} | {ci_text(d['nll'])} | {ci_text(d['excess'])} | {ci_text(d['swd'])} |")
    lines += ["", "## Per-anchor results", "",
              "| anchor | arm | NLL | MMD² | teacher MMD² | excess | SWD | teacher SWD | entropy | effective K |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a, methods in s["per_anchor"].items():
        for arm in ARMS:
            m = methods[arm]
            met = m['metrics']['dinov2']
            lines.append(f"| {a} | {arm} | {m['nll']:.6f} | {met['mmd2_model']:.6f} | "
                         f"{met['mmd2_floor']:.6f} | {met['excess']:.6f} | "
                         f"{met['swd_model']:.6f} | {met['swd_floor']:.6f} | {m['weight_entropy']:.4f} | "
                         f"{m['effective_components']:.2f} |")
    st = s["stability"]
    lines += ["", "## K=8 stability and 16→64 diagnostic", "",
              f"Covariance collapse detected: **{st['unstable']}**. Nested 64-endpoint diagnostic run: "
              f"**{st['diagnostic_64_run']}**.", "", st.get("review_note", ""), "",
              "Weight entropy alone did not diagnose overfitting: components can hold non-negligible mass "
              "while memorizing one training endpoint and having every variance at its floor. "
              "`STABILITY.json` gives singleton indices and final floor occupancy for each fit."]
    if s["diagnostic_64"]:
        dg = s["diagnostic_64"]
        lines += ["", "Anchors 0 and 1 use fit[:64], retaining the exact original fit[:16]. "
                  "Both 32-sample evaluation banks, bandwidths, projections, and model draw streams stay fixed.", "",
                  "| arm | n=16 subset NLL | n=64 NLL | NLL change | excess change | SWD change | n=64 effective K |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            ch = dg["n64_minus_n16"][arm]["mean"]
            lines.append(f"| {arm} | {dg['n16_subset_methods'][arm]['nll_mean']:.6f} | "
                         f"{dg['methods'][arm]['nll_mean']:.6f} | {ch['nll']:+.6f} | "
                         f"{ch['excess']:+.6f} | {ch['swd']:+.6f} | "
                         f"{dg['methods'][arm]['effective_components_mean']:.2f} |")
        old_rank = sorted(ARMS,key=lambda a:dg['n16_subset_methods'][a]['nll_mean'])
        new_rank = sorted(ARMS,key=lambda a:dg['methods'][a]['nll_mean'])
        lines += ["", f"Subset NLL ranking at 16 endpoints: {' < '.join(old_rank)}. "
                  f"At 64 endpoints: {' < '.join(new_rank)}. "
                  "The K=1 DCT winner is unchanged; the K=8 covariance ranking favors DCT at 64. "
                  f"Additional endpoints materially improve K=8 NLL by "
                  f"{-dg['n64_minus_n16']['iso_k8']['mean']['nll']:.6f} (isotropic) and "
                  f"{-dg['n64_minus_n16']['dct_k8']['mean']['nll']:.6f} (DCT) nats/dim. "
                  "All four K=8 subset fits still contain floor-collapsed singleton components (one to three each). "
                  "The two-anchor subset is a sample-size diagnostic; its intervals cannot establish a population ranking."]
    lines += ["", "## Continuation", "",
              f"Best endpoint-NLL arm: `{c['best_arm']}`. Each method used {c['n_per_anchor']} draws per anchor "
              "and identical post-1100 suffix streams. `coarse_ancestral_1` is one ancestral step over the same interval.", "",
              "| method | FID (n=64) | precision | recall | pooled DINO excess | pooled DINO SWD | segment s | suffix s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, q in c["metrics"]["quality"].items():
        cm = c["metrics"]["conditional"][m]["dinov2"]; cost = c["costs"][m]
        lines.append(f"| {m} | {q['fid']:.2f} | {q['precision']:.3f} | {q['recall']:.3f} | "
                     f"{cm['excess']:.6f} | {cm['swd_model']:.6f} | {cost['segment_seconds']:.2f} | "
                     f"{cost['suffix_seconds']:.2f} |")
    lines += ["", "Continuation paired differences, best fit minus isotropic baseline, "
              "resampling the eight anchors (four images per bank/anchor):", ""]
    for metric,val in c["metrics"]["paired_best_minus_iso_k1"].items():
        lines.append(f"- {metric}: {ci_text(val)}")
    lines += ["", "The pooled feature sets are balanced across shared anchors, so their MMD values "
              "are descriptive; independent-observation inference applies to the per-anchor comparisons, "
              "whose bootstrap unit is the anchor. FID and P/R at 64 clustered images are also descriptive.", "",
              f"Matched grid: [`continuation/matched_grid.png`](continuation/matched_grid.png). "
              "Rows are anchors 0–7, first draw only with no image selection; the four `grid_<method>.png` "
              "files contain all 64 images per method in anchor/draw order.", "",
              "## Exact settings and commands", "",
              f"Variance floor: `{cfg['fitting']['variance_floor_frac']} × pooled K=1 band variance`; "
              f"near-empty effective sample mass threshold `{cfg['fitting']['near_empty_mass']}`; no variance shrinkage "
              f"(`nu={cfg['fitting']['shrinkage_nu']}`). K=8 uses {cfg['fitting']['restarts']} matched "
              f"k-means++ restarts, uniform initial weights, ML weight updates, at most "
              f"{cfg['fitting']['iterations']} EM iterations, and relative tolerance `{cfg['fitting']['tol']}`. "
              "All initial variances are the corresponding pooled K=1 MLE; C and D use identical pixel "
              "component means and initial weights per restart. Best restart maximizes the constrained training "
              "log-likelihood. The variance floor and stopping rule were fixed before scoring. Near-empty "
              "components retain their previous mean, reset variance to the pooled variance, and retain "
              "their learned ML weight. K=1 has the closed-form MLE with denominator n and needs no active floor.", "",
              "Seeds are reproducible 63-bit NumPy SeedSequence outputs. Cached anchor a is test trajectory "
              "`3,200,000+a`, with its original saved trajectory-noise seed. Endpoint seed is "
              "`seed_of(71000,a,pool_id,r)` with pool IDs fit=0, A=1, B=2; r starts at zero. "
              "K-means++ restart r uses CPU seed `1000*(72000+1000*a+nfit)+r`; chosen endpoint indices "
              "are shared exactly by C and D. Evaluation draws use `73000+1000*a+16` for both fit sizes. "
              "MMD/SWD use seed `80000+a`, teacher-only median bandwidth, 500 permutations and 256 fixed "
              "projections. Paired 95% bootstrap uses 10,000 resamples of the eight anchors. "
              "Continuation uses `seed_of(75000,stream,a,r)` with teacher segment=0, ancestral=1, "
              "shared suffix=2; model draw streams are 3 (best) and 4 (isotropic baseline).", "",
              "```bash", "# If the eight cached source teacher trajectories are absent:",
              "CUDA_VISIBLE_DEVICES=0 python -m gmmd.experiments.ibw_amortized anchors --split test --config exp5_ibw_amortized_10step_k8",
              "# Complete resumable experiment, including the pilot and conditional 64-endpoint diagnostic:",
              "CUDA_VISIBLE_DEVICES=0 bash run/exp7_pixel_jump_1000_1100.sh", "```", "",
              "Seed protocol and all exact resolved settings are in `INVENTORY.json`; endpoint, fitting, sampling, "
              "and continuation runtimes are separated in `ENDPOINT_SUMMARY.json` and `CONTINUATION.json`.", "",
              "## Measured cost", "",
              f"Endpoint collection (including any nested extension): {s['endpoint_acquisition']['score_network_examples']:,} "
              f"score-network examples, {s['endpoint_acquisition']['seconds']:.2f} synchronized GPU seconds "
              f"({s['endpoint_acquisition']['gpu_hours']:.3f} aggregate GPU-hours). Cached teacher prefixes are reused. "
              "The cost of collecting teacher targets is separate from numerical density fitting.", "",
              "| arm | numerical fit s/anchor including initialization | resident single draw ms | batch-32 ms/draw |",
              "|---|---:|---:|---:|"]
    for arm in ARMS:
        tt = timing['methods'][arm]
        lines.append(f"| {arm} | {tt['fit_plus_shared_initialization_seconds']:.4f} | "
                     f"{1000*tt['single_draw_seconds']:.4f} | {1000*tt['batch32_seconds_per_draw']:.4f} |")
    cont_seconds = sum(v['total_seconds'] for v in c['costs'].values())
    lines += ["", f"Continuation generation: {cont_seconds:.2f} synchronized aggregate GPU seconds "
              f"({cont_seconds/3600:.3f} GPU-hours) for 64 images per method. "
              "From each cached x_1000, the teacher uses 1,000 score evaluations/image; the ancestral "
              "replacement uses 901; either density replacement uses 900, plus zero for its draw. "
              "All methods include the original 900-step suffix and final noise removal. GPU contention "
              "varied across shards, so these runtimes are measured workload costs, not a controlled speed benchmark. "
              "One isotropic suffix attempt was interrupted before its timing/output was persisted; "
              "the table includes the completed rerun and excludes that unmeasured interrupted work.", "",
              f"Final continuation scoring took {c['scoring_seconds']:.2f} seconds. The sum of timed endpoint "
              f"collection, continuation generation, and final scoring is "
              f"{(s['endpoint_acquisition']['seconds']+cont_seconds+c['scoring_seconds'])/3600:.3f} "
              "aggregate GPU-worker hours; this excludes checkpoint/model loading, preliminary feature extraction, "
              "and the interrupted attempt. Separate fit/draw timings are above.", "",
              "Machine-readable tables: `per_anchor.csv`, `paired_per_anchor.csv`, `aggregate.csv`; "
              "`AUDIT.json` verifies source checkpoint/precision, unique bank seeds, nested data, fixed evaluation "
              "banks, matched restart indices, and matched suffix seeds. Focused verification: 27 tests passed, "
              "including bit-identical suffix checkpoint resumption with restored noise streams.", ""]
    lines += ["## Changed files", "",
              "- `gmmd/experiments/pixel_jump_1000_1100.py`: resumable collection, four-arm fitting, evaluation, "
              "nested diagnostic, continuation, timing, audit, and reports.",
              "- `gmmd/exp6/mle.py`: shared k-means++ restart indices and explicit near-empty handling, "
              "extending the existing learned-weight EM implementation.",
              "- `configs/exp7_pixel_jump_1000_1100.toml`: exact experiment settings and seed namespaces.",
              "- `run/exp7_pixel_jump_1000_1100.sh`: complete resumable commands with pilot gate.",
              "- `tests/test_pixel_jump_1000_1100.py`: matched initialization, weighted density, "
              "indexing/branching, ancestral jump, and suffix-resume checks.", ""]
    # Evidence-based decision: primary held-out NLL, checked against endpoint features and continuation.
    best = s["best_arm_by_mean_nll"]
    qbest = c["metrics"]["quality"]["best_fit"]
    qbase = c["metrics"]["quality"]["iso_k1"]
    lines += ["## Recommendation", "",
              f"Carry `{best}` into the next student experiment: it has the lowest aggregate held-out endpoint NLL. "
              f"Its continuation FID is {qbest['fid']:.2f} versus {qbase['fid']:.2f} for K=1 isotropic. "
              "The continuation does not establish a DCT advantage: paired feature intervals include zero, "
              "and the small-sample FID favors isotropic. Choose K=1 DCT provisionally from endpoint fit, "
              "and retain K=1 isotropic as the next student's matched control. "
              "K=8 lowers DINO excess at n=16 but worsens held-out NLL substantially; it puts mass into "
              "memorized endpoint components and narrows the remaining components, which penalizes fresh noisy "
              "endpoints. Tweedie denoising and the DINO embedding suppress much of the high-frequency noise "
              "that dominates raw-pixel density, so DINO can improve while NLL degrades. SWD provides weaker "
              "evidence for extra components. DCT improves K=1 endpoint NLL on every anchor; the absolute "
              "NLL gain is small. Treat the continuation metrics as a small matched check (eight anchors, "
              "64 images/method), and per-anchor fits as evidence about this transition approximation. "
              "The small endpoint banks and unconstrained full-image means limit what poor K=8 generalization "
              "says about the true number of conditional modes. No neural student was trained in this experiment.", ""]
    tables = {
        "aggregate.csv":[dict(arm=arm,**v) for arm,v in s["methods"].items()],
        "paired_per_anchor.csv":s["paired_per_anchor"],
        "per_anchor.csv":[dict(anchor=a,arm=arm,nll=m["nll"],
            weight_entropy=m["weight_entropy"],effective_components=m["effective_components"],
            weights=json.dumps(m["weights"]),**m["metrics"]["dinov2"])
            for a,ms in s["per_anchor"].items() for arm,m in ms.items()]}
    for name,rows in tables.items():
        buf=io.StringIO(); writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
        (root(cfg)/name).write_text(buf.getvalue())
    (root(cfg) / "REPORT.md").write_text("\n".join(lines))
    log(f"wrote {root(cfg) / 'REPORT.md'}")


def ablation_root(cfg):
    return _REPO / cfg["jump_ablation"]["output_dir"]


def ablation_config(cfg, length):
    """A separate output view that reuses the original fitting and scoring functions."""
    ac = cfg["jump_ablation"]
    if list(ac["lengths"]) != [30, 60, 100] or tuple(ac["arms"]) != ("iso_k1", "dct_k1"):
        raise ValueError("this controlled ablation requires lengths [30,60,100] and exactly the two K=1 arms")
    if (int(ac["n_fit"]), int(ac["n_eval_a"]), int(ac["n_eval_b"])) != (16,32,32):
        raise ValueError("this ablation requires 16 fit and 32/32 evaluation endpoints")
    if int(cfg["dct"]["n_radial"]) != 48 or int(cfg["anchors"]["n_anchors"]) != 8:
        raise ValueError("this ablation requires the original 48-band/channel basis and eight anchors")
    if int(length) not in ac["lengths"]:
        raise ValueError(f"invalid ablation length {length}")
    c = copy.deepcopy(cfg)
    c["output"]["dir"] = str(Path(ac["output_dir"])/f"jump{int(length):03d}")
    c["interval"] = dict(i_start=1000,i_end=1000+int(length))
    c["banks"].update(n_fit=16,n_eval_a=32,n_eval_b=32)
    c["evaluation"]["n_draws"] = 32
    c["name"] += f"_jump{int(length)}"
    return c


def metric_protocol_sha256():
    funcs = (featurize,compare_features,DC.mixture_logpdf,DC.sample_mixture,ML.fit_k1,
             Fe.dinov2_features,Fe._imagenet_batches,D.median_bandwidth,
             D.mmd_permutation_test,D.sliced_wasserstein)
    # Running with `python -m` names this module __main__; that is not a metric change.
    def module_name(f):
        return "gmmd.experiments.pixel_jump_1000_1100" if f.__module__=="__main__" else f.__module__
    source = "\n".join(f"{module_name(f)}.{f.__name__}\n"+inspect.getsource(f) for f in funcs)
    return hashlib.sha256(source.encode()).hexdigest()


def reuse_100_compatibility(cfg, teacher, a, original_inventory, original_audit, common_errors):
    """Reject stale/mismatched original artifacts; the 64-endpoint diagnostic is excluded."""
    errors = list(common_errors)
    try:
        xt = load_anchor(cfg,a)
        assert original_inventory["anchors"][a]["sha256"] == sha256_array(xt), "anchor bytes changed"
        rec = json.loads(eval_path(cfg,a,16).read_text())
        assert rec["n_fit"] == 16 and not rec["pilot"], "not the original n=16 evaluation"
        for key in ("teacher","anchors","dct","evaluation"):
            assert rec["provenance"]["config"][key] == cfg[key], f"{key} settings differ"
        assert rec["provenance"]["config"]["banks"]["seed_namespace"] == cfg["banks"]["seed_namespace"], "bank seed namespace changed"
        assert rec["interval"] == interval(cfg,teacher), "100-step interval changed"
        assert rec["shared_draw_seed"] == int(cfg["evaluation"]["draw_seed_base"])+1000*a+16, "draw seed changed"
        for p,n in (("fit",16),("eval_a",32),("eval_b",32)):
            x,seeds = load_bank(cfg,a,p)
            assert len(x)>=n and np.isfinite(x[:n]).all(), f"{p} bank missing/invalid"
            assert seeds[:n].tolist() == [endpoint_seed(cfg,a,p,r) for r in range(n)], f"{p} seeds differ"
            old = original_audit["anchors"][a]["banks"][p]
            key = "nested_first16_sha256" if p=="fit" else "sha256"
            assert sha256_array(x[:n]) == old[key], f"{p} endpoint bytes changed"
            if p!="fit":
                assert rec[f"{p}_seeds"] == seeds[:n].tolist(), f"{p} scoring seeds differ"
        assert feature_cache(cfg,a,False).exists(), "teacher feature cache missing"
        with np.load(feature_cache(cfg,a,False)) as z:
            assert z["A_dino"].shape == z["B_dino"].shape == (32,768), "feature counts differ"
        for arm in ("iso_k1","dct_k1"):
            fm = json.loads(fit_base(cfg,a,16,arm).with_suffix(".json").read_text())
            assert fm["K"] == 1 and fm["n_fit"] == 16 and fm["detail"]["closed_form"], "fit is not K=1 MLE"
            assert fm["detail"]["variance_denominator"] == "n (maximum likelihood)", "variance estimator differs"
            assert fm["endpoint_seeds"] == load_bank(cfg,a,"fit")[1][:16].tolist(), "fit endpoints differ"
            m=rec["methods"][arm]
            assert m["K"] == 1 and m["n_fit"] == 16, "wrong fitted arm"
            assert m["n_eval_per_bank"] == m["n_draws"] == 32, "evaluation counts differ"
            assert math.isfinite(m["nll"]), "nonfinite saved likelihood"
            with np.load(fit_base(cfg,a,16,arm).with_suffix(".npz")) as z:
                assert z["means"].shape == (1,196608) and (z["lam"]>0).all(), "invalid full-image fit"
        assert rec["methods"]["iso_k1"]["metrics"]["dinov2"]["bandwidth"] == rec["methods"]["dct_k1"]["metrics"]["dinov2"]["bandwidth"], "bandwidth differs by arm"
    except (OSError,KeyError,AssertionError,ValueError,IndexError) as exc:
        errors.append(str(exc))
    return dict(anchor=a,reuse=not errors,reasons=errors,
                fit_subset="original fit[:16] only; n=64 diagnostic excluded",
                source_evaluation=str(eval_path(cfg,a,16).relative_to(_REPO)))


def stage_ablate_inventory(cfg,device):
    teacher=build_teacher(cfg,device)
    if teacher.info["checkpoint_sha256"] != cfg["jump_ablation"]["teacher_checkpoint_sha256"]:
        raise RuntimeError("the live checkpoint is not the frozen original teacher")
    if cfg["teacher"]["allow_tf32"] or not cfg["teacher"]["use_ema"]:
        raise RuntimeError("the ablation requires the original full-FP32 EMA teacher")
    ivs={str(n):interval(ablation_config(cfg,n),teacher) for n in cfg["jump_ablation"]["lengths"]}
    common=[]; old_inv={}; old_audit={}
    try:
        old_inv=json.loads((root(cfg)/"INVENTORY.json").read_text())
        old_audit=json.loads((root(cfg)/"AUDIT.json").read_text())
        assert old_audit["passed"], "original artifact audit did not pass"
        assert old_inv["teacher"]["checkpoint_sha256"] == teacher.info["checkpoint_sha256"], "checkpoint differs"
        assert old_audit["source_sha256"]["gmmd/experiments/pixel_jump_1000_1100.py"] == cfg["jump_ablation"]["baseline_implementation_sha256"], "baseline code fingerprint differs"
        from gmmd.teachers.score_sde.teacher import file_sha256
        dino_path=Path(torch.hub.get_dir())/"checkpoints"/"dinov2_vitb14_pretrain.pth"
        assert file_sha256(dino_path) == old_audit["evaluation_assets_sha256"][str(dino_path)], "DINOv2 weights differ"
    except (OSError,KeyError,AssertionError) as exc:
        common.append(str(exc))
    metric_sha=metric_protocol_sha256()
    if metric_sha != cfg["jump_ablation"]["baseline_metric_sha256"]:
        common.append("sampling/likelihood/feature/metric definition fingerprint differs")
    reuse=[reuse_100_compatibility(cfg,teacher,a,old_inv,old_audit,common) for a in anchor_ids(cfg)]
    rec=dict(question="K=1 pixel-space jump-length ablation from identical x_1000 anchors",
             intervals=ivs,teacher=teacher.describe(),config=cfg,original_reuse=reuse,
             metric_protocol_sha256=metric_sha,metric_protocol_matches=metric_sha==cfg["jump_ablation"]["baseline_metric_sha256"],
             anchors=[dict(anchor=a,sha256=sha256_array(load_anchor(cfg,a)),
                           source=str(anchor_path(cfg,a).relative_to(_REPO))) for a in anchor_ids(cfg)],
             bank_counts=dict(fit=16,eval_a=32,eval_b=32),arms=["iso_k1","dct_k1"],
             seed_protocol="endpoint seed_of(71000,anchor,pool_id,draw); original per-row CUDA streams; "
             "model draws 73000+1000*anchor+16 and feature metrics 80000+anchor for every length",
             provenance=Pv.snapshot(cfg,device))
    dump(rec,ablation_root(cfg)/"INVENTORY.json")
    log(f"ablation inventory: {sum(r['reuse'] for r in reuse)}/8 original 100-step anchors compatible")
    for n,iv in ivs.items():
        log(f"jump {n}: [{iv['i_start']},{iv['i_end']}), sigma "
            f"{iv['continuous_sigma_end']:.9f} continuous, {iv['discrete_sigma_end']:.9f} discrete")
    return rec


def materialize_reused_100(cfg,a):
    c=ablation_config(cfg,100)
    for p,n in (("fit",16),("eval_a",32),("eval_b",32)):
        x,seeds=load_bank(cfg,a,p)
        dest=bank_path(c,a,p)
        if dest.exists():
            xx,ss=load_bank(c,a,p)
            if not np.array_equal(x[:n],xx) or not np.array_equal(seeds[:n],ss):
                raise RuntimeError(f"ablation copy no longer matches source: {dest}")
        else:
            savez(dest,x=x[:n],seeds=seeds[:n])
    for arm in ("iso_k1","dct_k1"):
        dest=fit_base(c,a,16,arm);dest.parent.mkdir(parents=True,exist_ok=True)
        for suffix in (".npz",".json"):
            if not dest.with_suffix(suffix).exists():
                shutil.copy2(fit_base(cfg,a,16,arm).with_suffix(suffix),dest.with_suffix(suffix))
    fc=feature_cache(c,a,False);fc.parent.mkdir(parents=True,exist_ok=True)
    if not fc.exists():
        shutil.copy2(feature_cache(cfg,a,False),fc)
    rec=json.loads(eval_path(cfg,a,16).read_text())
    rec["methods"]={arm:rec["methods"][arm] for arm in ("iso_k1","dct_k1")}
    rec["reused_from"]=str(eval_path(cfg,a,16).relative_to(_REPO))
    dump(rec,eval_path(c,a,16))


def snapshot_rollouts(teacher,x,targets,gens,batch_size=64,start=1000):
    """One shared teacher rollout with raw snapshots at each completed-update target."""
    current=int(start)
    for target in targets:
        target=int(target)
        if target<=current:
            raise ValueError("snapshot targets must be strictly increasing after update 1000")
        with P.Timer(x.device) as tm:
            x,_,nn=P.fine_steps(teacher,x,current,target,gens,batch_size)
        current=target
        yield target,x,nn,tm.seconds


def stage_ablate_banks(cfg,requested,device):
    manifest=json.loads((ablation_root(cfg)/"INVENTORY.json").read_text())
    teacher=build_teacher(cfg,device)
    if teacher.info["checkpoint_sha256"]!=manifest["teacher"]["checkpoint_sha256"]:
        raise RuntimeError("teacher changed since the ablation inventory")
    bs=int(cfg["teacher"]["batch_size"])
    ac=cfg["jump_ablation"]
    for a in anchor_ids(cfg,requested):
        reused=manifest["original_reuse"][a]["reuse"]
        if reused:
            materialize_reused_100(cfg,a)
        mp=ablation_root(cfg)/"collection"/f"anchor{a:03d}.json"
        if mp.exists() and json.loads(mp.read_text()).get("complete"):
            log(f"ablation anchor {a}: shared-prefix banks cached")
            continue
        specs=[(p,r,endpoint_seed(cfg,a,p,r)) for p,n in (("fit",16),("eval_a",32),("eval_b",32)) for r in range(n)]
        seeds=[v[2] for v in specs]
        x0=torch.as_tensor(load_anchor(cfg,a),device=device)
        x=x0[None].expand(80,*x0.shape).contiguous()
        gens=G.SeededGenerators(seeds,device)
        stop=1060 if reused else 1100
        targets=[1030,1060]+([] if reused else [1100])
        cp=ablation_root(cfg)/"collection"/f"anchor{a:03d}_rollout.pt"
        signature=dict(anchor_sha256=sha256_array(load_anchor(cfg,a)),seeds=seeds,
                       checkpoint=teacher.info["checkpoint_sha256"],stop=stop)
        start=1000; elapsed=0.;nfe=0
        if cp.exists():
            saved=torch.load(cp,map_location="cpu",weights_only=True)
            if saved["signature"]!=signature: raise RuntimeError(f"rollout checkpoint mismatch: {cp}")
            start=saved["next_i"];x=saved["x"].to(device);elapsed=saved["seconds"];nfe=saved["nfe"]
            for g,state in zip(gens.gens,saved["generator_states"]):g.set_state(state)
            log(f"ablation anchor {a}: resume at x_{start}")
        for target,x,nn,seconds in snapshot_rollouts(teacher,x,[t for t in targets if t>start],gens,bs,start):
            elapsed+=seconds;nfe+=nn;start=target
            cc=ablation_config(cfg,target-1000)
            y=x.detach().cpu().numpy()
            for p in POOLS:
                take=[j for j,s in enumerate(specs) if s[0]==p]
                savez(bank_path(cc,a,p),x=y[take],seeds=np.asarray([seeds[j] for j in take],np.int64))
            dump(dict(anchor=a,interval=manifest["intervals"][str(target-1000)],
                      anchor_sha256=signature["anchor_sha256"],n_fit=16,n_eval_a=32,n_eval_b=32,
                      shared_rollout_seeds=seeds,source="same per-draw rollout from x_1000; raw predictor state",
                      checkpoint_sha256=teacher.info["checkpoint_sha256"]),
                 root(cc)/"banks"/f"anchor{a:03d}"/"metadata.json")
            cp.parent.mkdir(parents=True,exist_ok=True)
            tmp=cp.with_suffix(".tmp.pt")
            torch.save(dict(signature=signature,next_i=target,x=x.detach().cpu(),seconds=elapsed,nfe=nfe,
                            generator_states=[g.get_state() for g in gens.gens]),tmp)
            os.replace(tmp,cp)
            log(f"ablation anchor {a}: saved x_{target}, cumulative {elapsed:.1f}s")
        verification=dict(required=reused,passed=True)
        verify_seconds=0.;verify_nfe=0
        if reused:
            idx=[int(j) for j in ac["prefix_verify_draw_indices"]]
            vg=G.SeededGenerators([seeds[j] for j in idx],device)
            for g,j in zip(vg.gens,idx):g.set_state(gens.gens[j].get_state())
            with P.Timer(device) as tm:
                replay,_,verify_nfe=P.fine_steps(teacher,x[idx].clone(),1060,1100,vg,bs)
            verify_seconds=tm.seconds
            full=np.concatenate([load_bank(ablation_config(cfg,100),a,p)[0] for p in POOLS])
            got=replay.cpu().numpy();ref=full[idx];diff=got-ref
            passed=np.allclose(got,ref,rtol=float(ac["prefix_verify_rtol"]),atol=float(ac["prefix_verify_atol"]))
            verification=dict(required=True,passed=bool(passed),draw_indices=idx,
                max_abs_error=float(np.abs(diff).max()),rmse=float(np.sqrt(np.mean(diff.astype(np.float64)**2))),
                atol=float(ac["prefix_verify_atol"]),rtol=float(ac["prefix_verify_rtol"]),
                note="same RNG states at x_1060; replay to cached x_1100. Different score batch shapes "
                "can produce FP32 rounding differences, so numerical agreement is checked explicitly.")
            if not passed:
                dump(dict(complete=False,prefix_verification=verification),mp)
                raise RuntimeError(f"100-step shared-prefix replay failed for anchor {a}: {verification}")
        dump(dict(anchor=a,complete=True,n_branches=80,targets=targets,seconds=elapsed,nfe=nfe,
                  prefix_verification_seconds=verify_seconds,prefix_verification_nfe=verify_nfe,
                  prefix_verification=verification,reused_100=reused,seed_order=specs,
                  provenance=Pv.snapshot(cfg,device)),mp)
        log(f"ablation anchor {a}: prefix verification {verification}")


def stage_ablate_fit(cfg,requested,device):
    for n in cfg["jump_ablation"]["lengths"]:
        log(f"ablation jump {n}: K=1 closed-form fits")
        stage_fit(ablation_config(cfg,n),requested,device,nfit=16,arms=("iso_k1","dct_k1"))


def stage_ablate_evaluate(cfg,requested,device):
    for n in cfg["jump_ablation"]["lengths"]:
        c=ablation_config(cfg,n)
        todo=[a for a in anchor_ids(cfg,requested) if not eval_path(c,a,16).exists()]
        if todo:
            log(f"ablation jump {n}: scoring anchors {todo} at its own endpoint time")
            with P.Timer(device) as tm:
                stage_evaluate(c,todo,device,nfit=16,arms=("iso_k1","dct_k1"))
            dump(dict(length=n,anchors=todo,seconds=tm.seconds),
                 ablation_root(cfg)/"scoring"/f"jump{n:03d}_{min(todo):03d}.json")
        else: log(f"ablation jump {n}: evaluation cached/reused")


def ablation_bootstrap(values,indices,alpha=0.05):
    values=np.asarray(values,dtype=np.float64)
    means=values[indices].mean(axis=1)
    return dict(mean=float(values.mean()),ci95=[float(np.quantile(means,alpha/2)),
                                              float(np.quantile(means,1-alpha/2))])


def stage_ablate_summarize(cfg):
    ar=ablation_root(cfg)
    manifest=json.loads((ar/"INVENTORY.json").read_text())
    assert metric_protocol_sha256()==manifest["metric_protocol_sha256"], "metric definitions changed during the run"
    lengths=[int(n) for n in cfg["jump_ablation"]["lengths"]]
    arms=("iso_k1","dct_k1"); aa=anchor_ids(cfg)
    records={n:[json.loads(eval_path(ablation_config(cfg,n),a,16).read_text()) for a in aa] for n in lengths}
    collections=[json.loads((ar/"collection"/f"anchor{a:03d}.json").read_text()) for a in aa]
    assert all(c["complete"] and c["prefix_verification"]["passed"] for c in collections)
    audits=[]; per_anchor=[]; dct_maps=set()
    for n in lengths:
        c=ablation_config(cfg,n)
        for a,r in zip(aa,records[n]):
            assert set(r["methods"])==set(arms), "the ablation must contain exactly two K=1 arms"
            assert r["interval"]==manifest["intervals"][str(n)]
            seeds_all=[];hashes={}
            for p,count in (("fit",16),("eval_a",32),("eval_b",32)):
                x,seeds=load_bank(c,a,p)
                assert x.shape==(count,3,256,256) and x.dtype==np.float32 and np.isfinite(x).all()
                assert seeds.tolist()==[endpoint_seed(cfg,a,p,j) for j in range(count)]
                seeds_all.extend(seeds.tolist());hashes[p]=sha256_array(x)
                if p!="fit":assert r[f"{p}_seeds"]==seeds.tolist()
            assert len(set(seeds_all))==80
            assert r["shared_draw_seed"]==int(cfg["evaluation"]["draw_seed_base"])+1000*a+16
            assert len({m["metrics"]["dinov2"]["bandwidth"] for m in r["methods"].values()})==1
            raw_fit=load_bank(c,a,"fit")[0].astype(np.float64)
            expected_mean=raw_fit.mean(axis=0).reshape(-1)
            expected_var=np.mean((raw_fit.reshape(16,-1)-expected_mean)**2)
            for arm,m in r["methods"].items():
                assert m["n_fit"]==16 and m["K"]==1 and m["n_eval_per_bank"]==m["n_draws"]==32
                assert math.isfinite(m["nll"]) and m["draws_finite"]
                fm=json.loads(fit_base(c,a,16,arm).with_suffix(".json").read_text())
                assert fm["detail"]["closed_form"] and fm["detail"]["variance_denominator"]=="n (maximum likelihood)"
                assert fm["basis"]["d"]==196608
                if arm=="dct_k1":
                    assert fm["basis"]["B"]==144
                    dct_maps.add(fm["basis"]["map_sha256"])
                with np.load(fit_base(c,a,16,arm).with_suffix(".npz")) as z:
                    assert z["means"].shape==(1,196608) and np.isfinite(z["means"]).all()
                    assert z["weights"].tolist()==[1.0] and (z["lam"]>0).all()
                    np.testing.assert_allclose(z["means"][0],expected_mean,rtol=1e-10,atol=1e-12)
                    if arm=="iso_k1":
                        np.testing.assert_allclose(z["lam"],expected_var,rtol=1e-12,atol=1e-12)
                met=m["metrics"]["dinov2"]
                per_anchor.append(dict(anchor=a,jump=n,covariance=arm.split('_')[0],
                    target_sigma=manifest["intervals"][str(n)]["continuous_sigma_end"],nll=m["nll"],
                    mmd2=met["mmd2_model"],teacher_mmd2=met["mmd2_floor"],excess=met["excess"],
                    swd=met["swd_model"],teacher_swd=met["swd_floor"],bandwidth=met["bandwidth"]))
            if n==100 and manifest["original_reuse"][a]["reuse"]:
                original=json.loads(eval_path(cfg,a,16).read_text())
                for arm in arms:assert r["methods"][arm]==original["methods"][arm]
            audits.append(dict(anchor=a,jump=n,bank_hashes=hashes,passed=True))
    assert len(dct_maps)==1, "DCT band layout changed across arms/lengths/anchors"
    rng=np.random.default_rng(int(cfg["evaluation"]["bootstrap_seed"]))
    indices=rng.integers(0,len(aa),(int(cfg["evaluation"]["n_boot"]),len(aa)))
    alpha=float(cfg["evaluation"]["alpha"])
    def vals(n,arm,metric):
        if metric=="nll":return np.asarray([r["methods"][arm]["nll"] for r in records[n]])
        if metric=="swd_excess":return vals(n,arm,"swd_model")-vals(n,arm,"swd_floor")
        return np.asarray([r["methods"][arm]["metrics"]["dinov2"][metric] for r in records[n]])
    rows=[]
    for n in lengths:
        for arm in arms:
            sm=method_summary([r["methods"][arm] for r in records[n]])
            rows.append(dict(jump=n,covariance=arm.split('_')[0],arm=arm,
                target_sigma=manifest["intervals"][str(n)]["continuous_sigma_end"],
                target_discrete_sigma=manifest["intervals"][str(n)]["discrete_sigma_end"],**sm))
    contrasts={}; contrast_rows=[]
    def contrast(name,terms,metrics):
        res={}
        for metric in metrics:
            d=sum(coef*vals(n,arm,metric) for coef,n,arm in terms)
            res[metric]=ablation_bootstrap(d,indices,alpha)
            for a,v in zip(aa,d):contrast_rows.append(dict(anchor=a,comparison=name,metric=metric,difference=float(v)))
        contrasts[name]=res
    for n in lengths:
        contrast(f"jump{n}_dct_minus_iso",[(1,n,"dct_k1"),(-1,n,"iso_k1")],("nll","excess","swd_model"))
    for n in (30,60):
        for arm in arms:
            contrast(f"{arm}_{n}_minus_100",[(1,n,arm),(-1,100,arm)],("excess","swd_model","swd_excess"))
    for arm in arms:
        contrast(f"{arm}_60_minus_30",[(1,60,arm),(-1,30,arm)],("excess","swd_model","swd_excess"))
    for n in (60,100):
        contrast(f"covariance_advantage_change_{n}_minus_30",[(1,n,"dct_k1"),(-1,n,"iso_k1"),
                 (-1,30,"dct_k1"),(1,30,"iso_k1")],("nll","excess","swd_model"))
    retained={}
    for arm in arms:
        numerator=vals(100,arm,"excess")-vals(60,arm,"excess")
        denominator=vals(100,arm,"excess")-vals(30,arm,"excess")
        nb=numerator[indices].mean(axis=1);db=denominator[indices].mean(axis=1)
        finite=np.abs(db)>1e-12;ratios=nb[finite]/db[finite]
        retained[arm]=dict(mean=float(numerator.mean()/denominator.mean()),
            ci95=[float(np.quantile(ratios,alpha/2)),float(np.quantile(ratios,1-alpha/2))],
            bootstrap_positive_denominator_fraction=float(np.mean(db>0)),
            excluded_near_zero_denominators=int((~finite).sum()),
            definition="(excess_100 - excess_60) / (excess_100 - excess_30), ratio of anchor means")
    cost=dict(teacher_rollout_seconds=sum(c["seconds"] for c in collections),
              teacher_rollout_nfe=sum(c["nfe"] for c in collections),
              prefix_verification_seconds=sum(c["prefix_verification_seconds"] for c in collections),
              prefix_verification_nfe=sum(c["prefix_verification_nfe"] for c in collections),
              scoring_seconds=sum(json.loads(p.read_text())["seconds"] for p in (ar/"scoring").glob("*.json")))
    reused=sum(r["reuse"] for r in manifest["original_reuse"])
    summary=dict(rows=rows,paired_differences=contrasts,per_anchor=per_anchor,
        paired_per_anchor=contrast_rows,cost=cost,original_100_anchors_reused=reused,
        fraction_of_30_step_improvement_retained_at_60=retained,
        bootstrap=dict(n_anchors=8,n_boot=len(indices),seed=int(cfg["evaluation"]["bootstrap_seed"]),
                       bootstrap_indices_sha256=sha256_array(indices),
                       rule="one common anchor-index matrix for all arms, lengths, metrics and contrasts"),
        intervals=manifest["intervals"],config=cfg)
    dump(summary,ar/"SUMMARY.json")
    dump(dict(passed=True,rows=audits,prefix_checks=[c["prefix_verification"] for c in collections],
              original_reuse=manifest["original_reuse"],original_100_metrics_exactly_preserved=True,
              excluded_64_endpoint_diagnostic=True,metric_protocol_sha256=metric_protocol_sha256(),
              dct_band_layout_sha256=next(iter(dct_maps)),
              source_sha256={f:hashlib.sha256((_REPO/f).read_bytes()).hexdigest() for f in (
                  "gmmd/experiments/pixel_jump_1000_1100.py","configs/exp7_pixel_jump_1000_1100.toml",
                  "tests/test_pixel_jump_1000_1100.py","run/exp7_jump_length_ablation.sh")}),ar/"AUDIT.json")
    for filename,table in (("summary.csv",rows),("per_anchor.csv",per_anchor),("paired_per_anchor.csv",contrast_rows)):
        buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
        (ar/filename).write_text(buf.getvalue())
    lines=["# Pixel-space jump-length ablation: 30, 60 and 100 predictor updates", "",
        "Same eight raw x_1000 teacher anchors; one separate closed-form K=1 MLE per anchor, length "
        "and covariance family. Each uses 16 fit endpoints and disjoint A/B evaluation banks of 32 each. "
        "Both arms share the same data, 32 model draws, teacher-only bandwidth and 256 SWD projections. "
        "DCT is the original orthonormal 48 radial bands per RGB channel (144 bands, no channel mixing); "
        "every mean retains all 196,608 pixel coordinates.", "",
        "## Six-row summary", "",
        "Equal-weight means over eight anchors. NLL is in raw-pixel nats/dim over all 64 held-out "
        "endpoints. Compare NLL between covariances at the same length; changing endpoint noise scales "
        "makes NLL across lengths unsuitable as the primary approximation-error measure.", "",
        "| updates | covariance | target σ | held-out NLL | DINO MMD² | teacher MMD² | excess MMD² | SWD (teacher reference) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['jump']} | {r['covariance']} | {r['target_sigma']:.6f} | {r['nll_mean']:.6f} | "
            f"{r['mmd2_mean']:.6f} | {r['floor_mmd2_mean']:.6f} | {r['excess_mean']:.6f} | "
            f"{r['swd_mean']:.6f} ({r['swd_floor_mean']:.6f}) |")
    lines += ["", "[Comparison figure](jump_length_comparison.png) · [PDF](jump_length_comparison.pdf). "
              "Bars show 95% anchor-bootstrap intervals; covariance panels show paired DCT-minus-isotropic gaps.", "",
              "Teacher-reference MMD² is the same-size unbiased U-statistic and may be slightly "
              "negative at finite sample size. Excess is model MMD² minus that reference. DINOv2 inputs "
              "are Tweedie-denoised at each endpoint's own time/continuous sigma using the original "
              "FP32, TF32-off pipeline; [0,1] clipping and feature normalization are unchanged.", "",
              "## Exact teacher intervals and coupled streams", "",
              "| updates | raw interval | target time | continuous target σ | discrete target σ |",
              "|---:|---|---:|---:|---:|"]
    for n in lengths:
        iv=manifest["intervals"][str(n)]
        lines.append(f"| {n} | [1000,{1000+n}) | {iv['t_end']:.9f} | "
                     f"{iv['continuous_sigma_end']:.9f} | {iv['discrete_sigma_end']:.9f} |")
    lines += ["", f"Frozen EMA checkpoint SHA256 `{manifest['teacher']['checkpoint_sha256']}`. "
        "The initial state is after exactly [0,1000) predictor updates. Each 80-branch rollout saves "
        "raw states after updates [1000,1030) and [1030,1060), retaining each CUDA generator's "
        "state between blocks. Original endpoint seeds are `seed_of(71000,anchor,pool_id,draw)` with "
        "fit=0, A=1, B=2. Model draws use `73000+1000*anchor+16`; MMD/SWD use `80000+anchor` "
        "at every length. The same random projections and model standard-normal streams are therefore "
        "also shared across lengths. Each length has its own teacher-only median bandwidth.", "",
        f"Original 100-step K=1 results reused at {reused}/8 anchors. Reuse checks cover the checkpoint, "
        "anchor bytes, original fit[:16], A/B bank hashes and seeds, count/settings compatibility, "
        "closed-form MLE, DCT layout, DINO weights and exact sampling/scoring source fingerprints. "
        "Copies are isolated in jump100; the original experiment is unchanged. The two-anchor n=64 "
        "diagnostic is excluded. Any failed reuse checks and regeneration reasons are in INVENTORY.json.", "",
        "One fit stream, one A stream and one B stream per anchor were continued from x_1060 to "
        "x_1100 with their saved RNG states and compared to the original raw endpoints. AUDIT.json "
        "records maximum error and RMSE. The tolerance allows normal FP32 rounding from different "
        "score-network batch shapes; toy-teacher tests verify exact bitwise split/prefix equality.", "",
        "## Paired differences and uncertainty", "",
        "Left minus right; negative favors the left method for error metrics. All 95% intervals use "
        "10,000 resamples of the eight anchors, with one common bootstrap index matrix for every "
        "comparison. Arms and lengths stay paired within each resampled anchor. Across-length NLL "
        "differences are deliberately omitted; covariance-advantage changes compare within-length NLL gaps.", "",
        "| comparison | NLL difference | excess MMD² difference | SWD difference | SWD-gap difference |", "|---|---:|---:|---:|---:|"]
    for name,d in contrasts.items():
        lines.append(f"| {name} | {ci_text(d['nll']) if 'nll' in d else '—'} | "
                     f"{ci_text(d['excess'])} | {ci_text(d['swd_model'])} | "
                     f"{ci_text(d['swd_excess']) if 'swd_excess' in d else '—'} |")
    lines += ["", "SWD-gap means model SWD minus same-length teacher-reference SWD. Its changes "
        "are an additional descriptive check: raw SWD changes across lengths also reflect changes "
        "in the endpoint feature distribution itself."]
    lines += ["", "## Does 60 retain most of the local fit quality of 30?", "",
        "The direct 60-minus-30 contrast answers the trade-off without comparing raw NLL at different noise levels:", ""]
    for arm in arms:
        d=contrasts[f"{arm}_60_minus_30"]
        lines.append(f"- {arm}: excess MMD² change {ci_text(d['excess'])}; SWD change {ci_text(d['swd_model'])}; "
                     f"SWD-gap change {ci_text(d['swd_excess'])}.")
    lines += ["", "As a descriptive measure of 'most', define the fraction of the 30-step improvement "
        "over the 100-step benchmark retained by 60 steps: "
        "`(excess_100 − excess_60)/(excess_100 − excess_30)`, using anchor means. "
        "The same paired bootstrap is used; values are not clipped to [0,100%].", ""]
    for arm in arms:
        v=retained[arm]
        lines.append(f"- {arm}: {100*v['mean']:.1f}% retained [95% CI "
                     f"{100*v['ci95'][0]:.1f}%, {100*v['ci95'][1]:.1f}%].")
    lines += ["", "No non-inferiority margin was specified, so an interval containing zero supports "
        "compatibility with similar quality at this sample size, not proof of equivalent quality. "
        "The report's continuation shortlist below weighs these measured changes against the twofold "
        "increase in teacher updates replaced.", "", "## Is DCT consistently beneficial, and does its advantage grow?", ""]
    for n in lengths:
        d=contrasts[f"jump{n}_dct_minus_iso"]
        lines.append(f"- {n} updates: DCT−isotropic NLL {ci_text(d['nll'])}; excess MMD² {ci_text(d['excess'])}; "
                     f"SWD {ci_text(d['swd_model'])}.")
    lines += ["", "The covariance-advantage-change contrasts above test growth directly: negative means "
        "the DCT-minus-isotropic error gap becomes more favorable to DCT as the jump gets longer. "
        "Eight anchors provide limited power; consistency across NLL, excess MMD² and SWD is stronger "
        "evidence than any single point estimate.", "",
        "## Decision and later continuation tests", "",
        "60 steps is a plausible efficiency/quality compromise on these local endpoint metrics: its "
        "point estimates retain about 81% of the 30-step excess-MMD reduction relative to 100 steps, "
        "while replacing twice as many teacher updates. Both 60-minus-30 excess-MMD intervals include "
        "zero, and both shorter lengths improve over 100 with paired intervals excluding zero. "
        "This supports taking 60 forward, not a claim of equivalence to 30. Raw SWD grows at 60, "
        "but most of that increase is also present in the teacher-reference SWD; the SWD-gap "
        "contrasts make that distinction explicit.", "",
        "DCT has its strongest joint support at 100 steps: lower held-out NLL on all eight anchors "
        "and lower mean excess MMD² with a paired interval below zero; the SWD difference remains "
        "uncertain. At 30 and 60, DCT worsens held-out NLL with intervals above zero. It gives a "
        "small excess-MMD benefit at 30, an uncertain benefit at 60, and no clear SWD advantage. "
        "Thus there is no covariance family that wins every metric at every length. The within-length "
        "NLL advantage moves toward DCT as length increases, with the change intervals excluding "
        "zero; the excess-MMD and SWD advantage-growth intervals still include zero.", "",
        "Recommend a 60-step isotropic K=1 continuation test as the main new candidate, with a "
        "30-step isotropic K=1 quality control. Keep the already-evaluated 100-step DCT K=1 result "
        "as the long-jump reference. If testing covariance downstream as well, add 60-step DCT as "
        "a secondary control rather than assuming its endpoint feature benefit will survive continuation. "
        "These are endpoint-fit recommendations; no new continuation or neural student was run.", "",
        "## Per-anchor results", "",
        "| anchor | updates | covariance | NLL | MMD² | teacher MMD² | excess | SWD | teacher SWD |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in per_anchor:
        lines.append(f"| {r['anchor']} | {r['jump']} | {r['covariance']} | {r['nll']:.6f} | {r['mmd2']:.6f} | "
            f"{r['teacher_mmd2']:.6f} | {r['excess']:.6f} | {r['swd']:.6f} | {r['teacher_swd']:.6f} |")
    lines += ["", "## Commands, saved artifacts and runtime", "", "```bash",
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -m gmmd.experiments.pixel_jump_1000_1100 --config exp7_pixel_jump_1000_1100 ablate", "```", "",
        "The run is resumable by anchor and saved rollout boundary. Individual stages are "
        "`ablate-inventory`, `ablate-banks --anchors ...`, `ablate-fit --anchors ...`, "
        "`ablate-evaluate --anchors ...`, and `ablate-summarize`. Separate GPU workers may process "
        "disjoint anchor sets after one inventory pass. No continuation or K=8 fitting is invoked.", "",
        "Actual execution used an inventory pass and an anchor-0 pilot on GPU 0, followed by "
        "these two disjoint workers and the final CPU summary:", "", "```bash",
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 bash run/exp7_jump_length_ablation.sh 2 4 6",
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3 bash run/exp7_jump_length_ablation.sh 1 3 5 7",
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m gmmd.experiments.pixel_jump_1000_1100 ablate-summarize", "```", "",
        f"New rollout work: {cost['teacher_rollout_nfe']:,} score-network examples, "
        f"{cost['teacher_rollout_seconds']:.2f} synchronized GPU-worker seconds. "
        f"Prefix verification: {cost['prefix_verification_nfe']:,} examples, {cost['prefix_verification_seconds']:.2f}s. "
        f"New scoring stages: {cost['scoring_seconds']:.2f}s. Eight anchors × 80 branches × two new "
        "lengths yield 1,280 new saved endpoints; 640 original 100-step endpoints are reused when "
        "all compatibility checks pass. The 30-step snapshot comes from the same 60-step rollout, "
        "so it adds storage but no additional teacher updates.", "",
        "`SUMMARY.json` and `summary.csv` contain aggregate results; `per_anchor.csv` and "
        "`paired_per_anchor.csv` contain the paired measurements. `INVENTORY.json` contains exact "
        "settings and reuse decisions; `AUDIT.json` certifies saved counts, seed coupling, prefix "
        "checks, exact 100-step metric reuse, and n=64 exclusion. The three `jumpXXX` directories "
        "contain raw banks, K=1 parameters, teacher features and per-anchor scores.", "",
        "Implementation changes: the existing `gmmd/experiments/pixel_jump_1000_1100.py` and "
        "`configs/exp7_pixel_jump_1000_1100.toml` are extended; tests are added to "
        "`tests/test_pixel_jump_1000_1100.py`; `run/exp7_jump_length_ablation.sh` supports a complete "
        "serial run or disjoint-anchor GPU workers. Original experiment outputs are preserved.", ""]
    lines += ["Verification: 29 focused tests passed, including shared-prefix equality at all three "
        "targets, exact update counts, the unchanged metric fingerprint, weighted Gaussian likelihood, "
        "DCT covariance sampling, and exact checkpoint/noise-stream resumption. The saved artifact "
        "audit passes for all 24 anchor-length pairs and all eight 100-step replay checks.", ""]
    (ar/"REPORT.md").write_text("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for arm,color,dx in (("iso_k1","#B05A26",-1),("dct_k1","#1C6983",1)):
        est=[ablation_bootstrap(vals(n,arm,"excess"),indices,alpha) for n in lengths]
        y=np.array([e["mean"] for e in est]);ci=np.array([e["ci95"] for e in est])
        axes[0].errorbar(np.array(lengths)+dx,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),
                         color=color,marker="o",capsize=3,label=arm)
    axes[0].set_ylabel("DINO excess MMD²");axes[0].legend(frameon=False)
    for ax,metric,label in ((axes[1],"excess","DCT − isotropic excess MMD²"),
                            (axes[2],"nll","DCT − isotropic NLL (nats/dim)")):
        est=[contrasts[f"jump{n}_dct_minus_iso"][metric] for n in lengths]
        y=np.array([e["mean"] for e in est]);ci=np.array([e["ci95"] for e in est])
        ax.errorbar(lengths,y,yerr=np.stack([y-ci[:,0],ci[:,1]-y]),marker="o",capsize=3,color="#1C6983")
        ax.axhline(0,color="0.5",linestyle="--",linewidth=.8);ax.set_ylabel(label)
    for ax in axes:
        ax.set_xticks(lengths);ax.set_xlabel("Teacher predictor updates replaced")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(ar/"jump_length_comparison.png",dpi=180)
    fig.savefig(ar/"jump_length_comparison.pdf")
    plt.close(fig)
    log(f"ablation summary and audit written: {ar/'REPORT.md'}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="exp7_pixel_jump_1000_1100")
    ap.add_argument("--device", default="cuda")
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("inventory")
    p = sub.add_parser("banks"); p.add_argument("--anchors", nargs="*", type=int); p.add_argument("--pilot", action="store_true")
    p = sub.add_parser("fit"); p.add_argument("--anchors", nargs="*", type=int); p.add_argument("--nfit", type=int, default=16); p.add_argument("--force", action="store_true")
    p = sub.add_parser("evaluate"); p.add_argument("--anchors", nargs="*", type=int); p.add_argument("--nfit", type=int, default=16); p.add_argument("--pilot", action="store_true")
    sub.add_parser("pilot-check"); sub.add_parser("diagnose"); sub.add_parser("summarize-endpoint")
    p = sub.add_parser("continuation")
    p.add_argument("--methods", nargs="*", choices=("teacher", "coarse_ancestral_1", "best_fit", "iso_k1"))
    p.add_argument("--no-score", action="store_true")
    sub.add_parser("audit"); sub.add_parser("timing"); sub.add_parser("continuation-features"); sub.add_parser("report")
    sub.add_parser("ablate-inventory"); sub.add_parser("ablate-summarize"); sub.add_parser("ablate")
    for stage in ("ablate-banks","ablate-fit","ablate-evaluate"):
        p=sub.add_parser(stage);p.add_argument("--anchors",nargs="*",type=int)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.stage == "inventory": stage_inventory(cfg, a.device)
    elif a.stage == "banks": stage_banks(cfg, a.anchors, a.device, a.pilot)
    elif a.stage == "fit": stage_fit(cfg, a.anchors, a.device, a.nfit, a.force)
    elif a.stage == "evaluate": stage_evaluate(cfg, a.anchors, a.device, a.nfit, a.pilot)
    elif a.stage == "pilot-check": stage_pilot_check(cfg)
    elif a.stage == "diagnose": stage_diagnose(cfg, a.device)
    elif a.stage == "summarize-endpoint": stage_summarize_endpoint(cfg)
    elif a.stage == "continuation": stage_continuation(cfg, a.device, a.methods, not a.no_score)
    elif a.stage == "audit": stage_audit(cfg)
    elif a.stage == "timing": stage_timing(cfg,a.device)
    elif a.stage == "continuation-features": stage_continuation_features(cfg,a.device)
    elif a.stage == "report": stage_report(cfg)
    elif a.stage == "ablate-inventory": stage_ablate_inventory(cfg,a.device)
    elif a.stage == "ablate-banks": stage_ablate_banks(cfg,a.anchors,a.device)
    elif a.stage == "ablate-fit": stage_ablate_fit(cfg,a.anchors,a.device)
    elif a.stage == "ablate-evaluate": stage_ablate_evaluate(cfg,a.anchors,a.device)
    elif a.stage == "ablate-summarize": stage_ablate_summarize(cfg)
    elif a.stage == "ablate":
        stage_ablate_inventory(cfg,a.device)
        stage_ablate_banks(cfg,None,a.device)
        stage_ablate_fit(cfg,None,a.device)
        stage_ablate_evaluate(cfg,None,a.device)
        stage_ablate_summarize(cfg)


if __name__ == "__main__":
    main()
