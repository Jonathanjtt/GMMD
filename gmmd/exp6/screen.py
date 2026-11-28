"""Development screen of 2026-10-27, re-run with saved metadata (exp6 Stage 0).

    python -m gmmd.exp6.screen                     # CPU, ~1-2 min

For each development condition (test trajectories 0-3 x intervals 0-9 = 40 conditions; these are
DEVELOPMENT data from now on), the two cached teacher reference sets A and B (32 fp32 200-step
rollouts each) are used crosswise: a K = 1 Gaussian is fitted to one set and scored on the other
(both directions, averaged), in two families --

    iso : mean + one variance (mean unbiased per-coordinate variance)
    dct : mean + one unbiased variance per band (gmmd.exp6.dct, 48 radial bands x 3 channels)

and the held-out NLL difference dct - iso is reported in 1e-3 nats/dim.  A finite-sample held-out
comparison at n = 32, NOT a capacity ceiling of either family.  Also per octave of radial frequency:
the teacher's variance share relative to an isotropic share.

The original script (``outputs/exp6_dct_fisher/dev_screen/spectral_screen_2026-10-27.py``, scipy
DCT) is the reference; this re-implementation uses the exp6 basis and must reproduce it.
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp6 import common as C
from gmmd.exp6 import dct as DC

DEV_SPLIT, DEV_TRAJS = "test", (0, 1, 2, 3)


def _nll_rows(X, Y, basis):
    """K = 1 fits on X (n, d) coefficients, mean per-dim NLL on Y: (iso, dct)."""
    n = X.shape[0]
    m = X.mean(0, keepdim=True)
    bv = basis.band_sum((X - m) ** 2) .sum(0) / (basis.n_b * (n - 1))              # (B,)
    a = float(bv @ basis.n_b) / basis.d
    dev = Y - m
    nll_d = -DC.gauss_logpdf_coef(dev, bv, basis) / basis.d
    nll_i = 0.5 * (math.log(2 * math.pi) + math.log(a) + (dev ** 2).sum(1) / (basis.d * a))
    return float(nll_i.mean()), float(nll_d.mean()), bv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="exp6_dct_fisher")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    c5 = C.cfg5(cfg)
    basis = DC.DCTBasis((3, 256, 256), int(cfg["bands"]["n_radial"]), dtype=torch.float64)
    ky, kx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    octave = np.minimum(np.floor(np.log2(np.maximum(np.sqrt(ky ** 2 + kx ** 2), 1))).astype(int), 8)
    rows = []
    for n in DEV_TRAJS:
        for j in range(int(c5["partition"]["n_intervals"])):
            p = C5.ref_path(c5, DEV_SPLIT, n, j)
            with np.load(p) as z:
                A = basis.fwd(torch.as_tensor(z["A"].astype(np.float64)).reshape(32, -1))
                B = basis.fwd(torch.as_tensor(z["B"].astype(np.float64)).reshape(32, -1))
                seeds = z["seeds"].tolist()
            res, shares = [], []
            for X, Y in ((A, B), (B, A)):
                iso, dct, _ = _nll_rows(X, Y, basis)
                res.append((iso, dct))
                v = ((X - X.mean(0)) ** 2).sum(0).reshape(3, 256, 256) / 31
                tot = float(v.sum())
                shares.append([float(v[:, octave == o].sum()) / tot / ((octave == o).sum() * 3 / basis.d)
                               for o in range(9)])
            iso, dct = np.mean(res, 0)
            rows.append(dict(split=DEV_SPLIT, n=n, j=j, nll_iso=float(iso), nll_dct=float(dct),
                             dct_minus_iso_1e3=1e3 * float(dct - iso),
                             octave_share_over_iso=np.mean(shares, 0).tolist(), ref_seeds=seeds,
                             ref_file=str(p.relative_to(C5._REPO))))
            C.log(f"screen test traj {n} j {j}: dct - iso {rows[-1]['dct_minus_iso_1e3']:+.2f} e-3 nats/dim")
    per_j = {}
    for j in sorted({r["j"] for r in rows}):
        v = np.array([r["dct_minus_iso_1e3"] for r in rows if r["j"] == j])
        per_j[str(j)] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), n=len(v),
                             octave_share_over_iso=np.mean([r["octave_share_over_iso"] for r in rows
                                                            if r["j"] == j], 0).tolist())
    out = dict(purpose="development screen that chose the DCT family (2026-10-27); these 40 conditions "
                       "are development data and must never be called untouched test data",
               development_conditions=dict(split=DEV_SPLIT, trajectories=list(DEV_TRAJS),
                                           intervals=list(range(10)), reference_sets=["A", "B"]),
               protocol="K = 1 fit on one 32-rollout reference set, held-out NLL on the other, both ways; "
                        "unbiased variances; finite-sample comparison, not a capacity ceiling",
               basis=basis.describe(), per_interval=per_j, rows=rows, git=C5.git_state())
    C5.dump(out, C.out_dir(cfg) / "dev_screen" / "spectral_screen.json")
    for j, v in per_j.items():
        print(f"j{j}: dct - iso {v['mean']:+8.2f} (sd {v['sd']:.2f}) e-3 nats/dim")


if __name__ == "__main__":
    main()
