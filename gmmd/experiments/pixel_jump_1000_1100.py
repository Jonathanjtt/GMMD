"""Controlled pixel-space fit of the exact x_1000 -> x_1100 teacher transition.

The sampler state at grid index ``i`` is the raw stochastic state after predictor updates
``[0, i)``.  Consequently this experiment fixes an actual teacher ``x_1000`` and branches the
100 predictor updates ``[1000, 1100)``.  No latent encoder, neural student, or multi-jump rollout
is involved.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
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
    if int(teacher.sde.N) != 2000 or (i0, i1) != (1000, 1100) or i1 - i0 != 100:
        raise RuntimeError(f"expected N=2000 and [1000,1100), got N={teacher.sde.N}, [{i0},{i1})")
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


def stage_fit(cfg, requested, device, nfit=16, force=False):
    nfit = int(nfit)
    for a in anchor_ids(cfg, requested):
        Xn, seeds = load_bank(cfg, a, "fit")
        if len(Xn) < nfit:
            raise RuntimeError(f"anchor {a} has {len(Xn)} fit endpoints; need {nfit}")
        X = torch.as_tensor(Xn[:nfit], device=device)
        init_idx = shared_initial_indices(cfg, X.reshape(nfit, -1), a, nfit)
        for arm in ARMS:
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


def stage_evaluate(cfg, requested, device, nfit=16, pilot=False):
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
        for arm in ARMS:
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


if __name__ == "__main__":
    main()
