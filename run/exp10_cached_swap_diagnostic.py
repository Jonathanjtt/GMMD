"""Cached mean/covariance swap diagnostic for the Exp10 K=1 pilot.

This is intentionally separate from the preregistered evaluator and never rewrites
REPORT.md, PILOT_GATE.json, branch banks, statistics, or checkpoints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.exp6.student import DCTMixtureStudent


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "exp10_pixel_late400_k1"
DIAG = OUT / "diagnostic_k1_dct"
LOG2PI = math.log(2.0 * math.pi)


def load_net(path: Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DCTMixtureStudent.from_arch(ck["arch"])
    net.load_state_dict(ck["ema"])
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, ck


@torch.inference_mode()
def params(net, x, j):
    _, mean, loglam = net(x[None], j)
    return mean[0, 0].reshape(1, -1).double(), loglam[0, 0].double().exp()[None]


def fit(Y, basis):
    coef = basis.fwd(Y.reshape(len(Y), -1).double())
    mc, lam = ML.fit_k1(coef, basis, unbiased=False)
    return mc, lam.clamp_min(torch.finfo(torch.float64).tiny)


def score(TY, mean_coef, lam, basis):
    dev = TY - mean_coef
    band_ss = basis.band_sum(dev.square()).mean(0)
    nb = basis.n_b.double()
    d = basis.d
    constant = 0.5 * LOG2PI
    logdet = float(0.5 * (nb * lam[0].log()).sum() / d)
    residual = float(0.5 * (band_ss / lam[0]).sum() / d)
    nll = constant + logdet + residual
    return dict(nll=nll, constant=constant, logdet=logdet, residual=residual,
                residual_ratio=2.0 * residual,
                band_logdet=(0.5 * nb * lam[0].log() / d).cpu().numpy(),
                band_residual=(0.5 * band_ss / lam[0] / d).cpu().numpy())


def mean_metrics(mean_coef, TY, fit_lam, basis):
    score_mean = TY.mean(0, keepdim=True)
    delta = mean_coef - score_mean
    mse = float(delta.square().sum() / basis.d)
    band = basis.band_sum(delta.square())[0]
    penalty = float(0.5 * (band / fit_lam[0]).sum() / basis.d)
    return dict(rmse=math.sqrt(mse), mse=mse, fit_variance_nll_penalty=penalty)


def variance_calibration(lam, TY, basis):
    centered = TY - TY.mean(0, keepdim=True)
    empirical = basis.band_sum(centered.square()).sum(0) / (len(TY) * basis.n_b.double())
    ratio = empirical / lam[0]
    weighted = float((basis.n_b.double() * ratio).sum() / basis.d)
    return dict(centered_residual_ratio=weighted,
                geometric_variance_ratio=float(torch.exp((basis.n_b.double() * ratio.log()).sum() / basis.d)),
                band_ratio=ratio.cpu().numpy())


def serial(v):
    if isinstance(v, dict):
        return {k: serial(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [serial(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


def summarize_parent(values):
    x = np.asarray(values, np.float64)
    # Parent trajectories, not branches or folds, are the independent units.
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    se = sd / math.sqrt(len(x))
    t = 3.182446305284263  # 97.5% quantile, df=3
    return dict(mean=m, sd_parent=sd, se_parent=se, ci95_t=[m - t * se, m + t * se], n_parents=len(x))


def main(device="cuda"):
    dev = torch.device(device)
    basis = DC.DCTBasis((3, 256, 256), 48, device=dev, dtype=torch.float64)
    init, init_ck = load_net(OUT / "student/pilot_a0p0/ckpt_init.pt", dev)
    a0, a0_ck = load_net(OUT / "student/pilot_a0p0/ckpt_best.pt", dev)
    a01, a01_ck = load_net(OUT / "student/pilot_a0p1/ckpt_best.pt", dev)
    models = {"init": init, "student_a0": a0, "student_a0p1": a01}
    cached_eval = {
        tag: json.loads((OUT / "evaluation" / f"{tag}.json").read_text())
        for tag in ("pilot_a0p0", "pilot_a0p1")
    }

    result = dict(
        protocol=dict(
            parents=[0, 1, 2, 3], bank_branches=64,
            folds=[dict(fit=[0, 32], score=[32, 64]), dict(fit=[32, 64], score=[0, 32])],
            fit_branches_per_gaussian=32, score_branches_per_fold=32,
            endpoints={"4": "raw stochastic x after updates [1760,1800)",
                       "9": "official final predictor x_mean returned by update 1999"},
            pixel_units="native teacher/model float pixels (nominal [0,1], not clipped for NLL)",
            dct=basis.describe(), variance_estimator="band MLE, denominator n=32",
            fit_variance_bound="float64 tiny safety clamp only",
            network_variance_bound="lambda_ref * exp(6*tanh(delta/6)), hence lambda_ref*exp(+-6)",
            nll="absolute Gaussian NLL: mean over scoring branches, divided by d=196608",
        ),
        checkpoints=dict(init_step=int(init_ck["step"]), a0_step=int(a0_ck["step"]),
                         a0p1_step=int(a01_ck["step"])),
        intervals={}, reproduction={},
    )

    for j in (4, 9):
        reference_name = "init" if j == 4 else "student_a0"
        fold_rows = []
        reproduction_rows = []
        for n in range(4):
            with np.load(OUT / "banks/test" / f"traj{n:03d}_j{j:02d}.npz") as z:
                raw = np.asarray(z["x"], np.float32)
            with np.load(OUT / "anchors/test" / f"traj{n:03d}.npz") as z:
                anchor = np.asarray(z["states"][j], np.float32)
            Y = torch.as_tensor(raw, device=dev)
            TYall = basis.fwd(Y.reshape(64, -1).double())
            x = torch.as_tensor(anchor, device=dev)
            net_params = {name: params(net, x, j) for name, net in models.items()}

            rep = dict(parent=n, models={})
            for name, (m, lam) in net_params.items():
                rep["models"][name] = score(TYall, basis.fwd(m), lam, basis)["nll"]
            oracle = []
            for fit_sl, score_sl in ((slice(0, 32), slice(32, 64)), (slice(32, 64), slice(0, 32))):
                mc, fl = fit(Y[fit_sl], basis)
                oracle.append(score(TYall[score_sl], mc, fl, basis)["nll"])
            rep["oracle_crossfit"] = float(np.mean(oracle))
            reproduction_rows.append(rep)

            nm_pixel, nl = net_params[reference_name]
            nm = basis.fwd(nm_pixel)
            for fold, (fit_sl, score_sl) in enumerate(((slice(0, 32), slice(32, 64)),
                                                       (slice(32, 64), slice(0, 32)))):
                TY = TYall[score_sl]
                fm, fl = fit(Y[fit_sl], basis)
                combos = {
                    "network_mean__network_var": (nm, nl),
                    "fit_mean__network_var": (fm, nl),
                    "network_mean__fit_var": (nm, fl),
                    "fit_mean__fit_var": (fm, fl),
                }
                scored = {}
                for name, (m, lam) in combos.items():
                    q = score(TY, m, lam, basis)
                    q["mean"] = mean_metrics(m, TY, fl, basis)
                    q["variance"] = variance_calibration(lam, TY, basis)
                    scored[name] = q
                effects = {
                    "mean_swap_at_network_var": scored["fit_mean__network_var"]["nll"] - scored["network_mean__network_var"]["nll"],
                    "mean_swap_at_fit_var": scored["fit_mean__fit_var"]["nll"] - scored["network_mean__fit_var"]["nll"],
                    "variance_swap_at_network_mean": scored["network_mean__fit_var"]["nll"] - scored["network_mean__network_var"]["nll"],
                    "variance_swap_at_fit_mean": scored["fit_mean__fit_var"]["nll"] - scored["fit_mean__network_var"]["nll"],
                }
                fold_rows.append(dict(parent=n, fold=fold, fit=list(range(*fit_sl.indices(64))),
                                      score=list(range(*score_sl.indices(64))), combos=scored, effects=effects))

        # Average folds within each parent before uncertainty across the four independent parents.
        combo_names = list(fold_rows[0]["combos"])
        effect_names = list(fold_rows[0]["effects"])
        summary = {"combos": {}, "effects": {}}
        for name in combo_names:
            summary["combos"][name] = {}
            for metric in ("nll", "constant", "logdet", "residual", "residual_ratio"):
                pv = [np.mean([r["combos"][name][metric] for r in fold_rows if r["parent"] == n]) for n in range(4)]
                summary["combos"][name][metric] = summarize_parent(pv)
            for group, metric in (("mean", "rmse"), ("mean", "fit_variance_nll_penalty"),
                                  ("variance", "centered_residual_ratio"),
                                  ("variance", "geometric_variance_ratio")):
                pv = [np.mean([r["combos"][name][group][metric] for r in fold_rows if r["parent"] == n]) for n in range(4)]
                summary["combos"][name][f"{group}_{metric}"] = summarize_parent(pv)
        for name in effect_names:
            pv = [np.mean([r["effects"][name] for r in fold_rows if r["parent"] == n]) for n in range(4)]
            summary["effects"][name] = summarize_parent(pv)

        # Rank bandwise NLL changes for each paired swap, pooled equally over folds/parents.
        comparisons = {
            "mean_swap_at_network_var": ("fit_mean__network_var", "network_mean__network_var"),
            "mean_swap_at_fit_var": ("fit_mean__fit_var", "network_mean__fit_var"),
            "variance_swap_at_network_mean": ("network_mean__fit_var", "network_mean__network_var"),
            "variance_swap_at_fit_mean": ("fit_mean__fit_var", "fit_mean__network_var"),
        }
        band_effects = {}
        for label, (a, b) in comparisons.items():
            delta = np.mean([
                np.asarray(r["combos"][a]["band_logdet"]) + np.asarray(r["combos"][a]["band_residual"])
                - np.asarray(r["combos"][b]["band_logdet"]) - np.asarray(r["combos"][b]["band_residual"])
                for r in fold_rows
            ], axis=0)
            order = np.argsort(np.abs(delta))[::-1][:12]
            band_effects[label] = [dict(channel=int(i // 48), radial_band=int(i % 48), delta_nll=float(delta[i])) for i in order]

        result["intervals"][str(j)] = dict(network_reference=reference_name, folds=fold_rows,
                                                  summary=summary, top_band_effects=band_effects)
        result["reproduction"][str(j)] = reproduction_rows

    # Compare recomputation with the immutable cached pilot reports.
    checks = []
    for tag, model_name in (("pilot_a0p0", "student_a0"), ("pilot_a0p1", "student_a0p1")):
        for j in (4, 9):
            rows = result["reproduction"][str(j)]
            recomputed = {
                "init": float(np.mean([r["models"]["init"] for r in rows])),
                "student": float(np.mean([r["models"][model_name] for r in rows])),
                "oracle_crossfit": float(np.mean([r["oracle_crossfit"] for r in rows])),
            }
            cached = cached_eval[tag]["summary"][str(j)]["nll"]
            checks.append(dict(tag=tag, j=j, recomputed=recomputed, cached=cached,
                               max_abs=float(max(abs(recomputed[k] - cached[k]) for k in recomputed))))
    result["reproduction_checks"] = checks

    DIAG.mkdir(parents=True, exist_ok=True)
    (DIAG / "cached_swap_analysis.json").write_text(json.dumps(serial(result), indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(DIAG / "cached_swap_analysis.json"),
                      "checks": checks,
                      "summaries": {j: result["intervals"][j]["summary"] for j in ("4", "9")}},
                     indent=2, default=serial))


if __name__ == "__main__":
    main()
