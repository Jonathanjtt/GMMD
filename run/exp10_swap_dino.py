"""Matched-draw DINO/pixel discrepancy for the cached Exp10 four-way swaps."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from gmmd.exp5 import metrics as MT
from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.exp6.student import DCTMixtureStudent
from gmmd.exp10 import common as C


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "exp10_pixel_late400_k1"
DIAG = OUT / "diagnostic_k1_dct"


def load_net(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DCTMixtureStudent.from_arch(ck["arch"])
    net.load_state_dict(ck["ema"])
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.inference_mode()
def params(net, x, j):
    _, mean, loglam = net(x[None], j)
    return mean[0, 0].reshape(1, -1).double(), loglam[0, 0].double().exp()[None]


def fit(Y, basis):
    coef = basis.fwd(Y.reshape(len(Y), -1).double())
    mc, lam = ML.fit_k1(coef, basis, unbiased=False)
    return basis.inv(mc), lam.clamp_min(torch.finfo(torch.float64).tiny)


def draw(mean, lam, basis, n, seed):
    g = torch.Generator(device=mean.device).manual_seed(int(seed))
    y, _ = DC.sample_mixture(mean, lam, n, g, basis)
    return y.reshape(n, *basis.image_shape).float().cpu()


def parent_stat(values):
    x = np.asarray(values, np.float64)
    m = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(len(x))
    t = 3.182446305284263
    return dict(mean=m, sd_parent=sd, se_parent=se,
                ci95_t=[m - t * se, m + t * se], n_parents=len(x))


def main(device="cuda"):
    c = C.cfg()
    dev = torch.device(device)
    teacher = C.build_teacher(c, dev)
    parts = C.late_intervals(teacher, c)
    ce = C.c5cfg(c)["evaluation"]
    basis = DC.DCTBasis((3, 256, 256), 48, device=dev, dtype=torch.float64)
    init = load_net(OUT / "student/pilot_a0p0/ckpt_init.pt", dev)
    a0 = load_net(OUT / "student/pilot_a0p0/ckpt_best.pt", dev)
    intervals = {}
    for j, net, refname in ((4, init, "init"), (9, a0, "student_a0")):
        rows = []
        for n in range(4):
            with np.load(C.bank_path(c, "test", n, j)) as z:
                Y = torch.as_tensor(np.asarray(z["x"], np.float32), device=dev)
            anchor = C.load_anchor_states(c, "test", n)[j]
            nm, nl = params(net, torch.as_tensor(anchor, device=dev), j)
            for fold, (fit_sl, score_sl) in enumerate(((slice(0, 32), slice(32, 64)),
                                                       (slice(32, 64), slice(0, 32)))):
                fm, fl = fit(Y[fit_sl], basis)
                combos = {
                    "network_mean__network_var": (nm, nl),
                    "fit_mean__network_var": (fm, nl),
                    "network_mean__fit_var": (nm, fl),
                    "fit_mean__fit_var": (fm, fl),
                }
                score = Y[score_sl].cpu()
                fA = MT.featurize(teacher, parts[j], score[:16], ce, device=dev)
                fB = MT.featurize(teacher, parts[j], score[16:], ce, device=dev)
                seed = 191000 + 1000 * j + 10 * n + fold
                metrics = {}
                for label, (mean, lam) in combos.items():
                    # Resetting the same generator seed pairs component selection and Gaussian noise.
                    sample = draw(mean, lam, basis, 16, seed)
                    feat = MT.featurize(teacher, parts[j], sample, ce, device=dev)
                    metrics[label] = MT.compare(fA, fB, feat, ce, seed=seed)
                rows.append(dict(parent=n, fold=fold,
                                 fit_indices=list(range(*fit_sl.indices(64))),
                                 score_indices=list(range(*score_sl.indices(64))),
                                 score_halves=16, model_draws=16, matched_draw_seed=seed,
                                 metrics=metrics))
        labels = list(rows[0]["metrics"])
        summary = {}
        for label in labels:
            summary[label] = {}
            for rep in ("dinov2", "pixel"):
                summary[label][rep] = {}
                for metric in ("excess", "mmd2_model", "mmd2_floor", "dispersion_model",
                               "dispersion_ref", "dispersion_floor"):
                    per_parent = [np.mean([r["metrics"][label][rep][metric]
                                          for r in rows if r["parent"] == n]) for n in range(4)]
                    summary[label][rep][metric] = parent_stat(per_parent)
                if rep == "dinov2":
                    for metric in ("swd_model", "swd_floor"):
                        per_parent = [np.mean([r["metrics"][label][rep][metric]
                                              for r in rows if r["parent"] == n]) for n in range(4)]
                        summary[label][rep][metric] = parent_stat(per_parent)
        intervals[str(j)] = dict(network_reference=refname, rows=rows, summary=summary)
    out = dict(protocol=dict(model_draws_per_fold=16, reference_halves_per_fold=[16, 16],
                             matched_gaussian_noise_across_combinations=True,
                             folds="same 32/32 fit-score folds as NLL swaps",
                             caveat="DINO MMD uses only 16 images per set; parent-level n=4"),
               new_score_network_work=dict(j4_tweedie_examples=4 * 2 * (32 + 4 * 16),
                                           j9_tweedie_examples=0,
                                           note="j9 endpoints and draws are terminal images; j4 DINO features require Tweedie denoising"),
               intervals=intervals)
    C.dump(out, DIAG / "matched_draw_dino.json")
    print(json.dumps(dict(output=str(DIAG / "matched_draw_dino.json"),
                          new_score_network_work=out["new_score_network_work"],
                          summary={j: intervals[j]["summary"] for j in intervals}), indent=2))


if __name__ == "__main__":
    main()
