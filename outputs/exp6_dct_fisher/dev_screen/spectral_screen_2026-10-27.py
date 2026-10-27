"""Held-out NLL of the teacher's 200-step rollouts under a Gaussian whose covariance is diagonal in the
orthonormal 2-D DCT basis with one variance per (channel, radial-frequency band): fit on set A, score on
set B, both ways; relative to the isotropic Gaussian fitted the same way (1e-3 nats/dim).  Also: the
fraction of the teacher's variance in each octave band vs the isotropic share, and the band variance
relative to the background (median band)."""
import glob, numpy as np
from scipy.fft import dctn
O = "/home/juntingwu/.gmmd/outputs/exp5_ibw_amortized_10step_k8/refs/test"
fy, fx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
rad = np.sqrt(fy ** 2 + fx ** 2)
NB = 48
band = np.minimum((rad / rad.max() * NB).astype(int), NB - 1)            # (256, 256)
octv = np.minimum(np.floor(np.log2(np.maximum(rad, 1))).astype(int), 8)   # 0..8
def coef(X):
    return dctn(X.reshape(-1, 3, 256, 256), axes=(2, 3), norm="ortho")
def band_var(C, m):
    v = ((C - m) ** 2).sum(0) / (len(C) - 1)                               # (3, 256, 256)
    out = np.zeros((3, NB))
    for c in range(3):
        out[c] = np.bincount(band.ravel(), v[c].ravel(), NB) / np.bincount(band.ravel(), minlength=NB)
    return out, v
rows = {}
for f in sorted(glob.glob(f"{O}/traj00[0-3]_j*.npz")):
    j = int(f.split("_j")[1].split(".")[0])
    with np.load(f) as z: A, B = coef(z["A"].astype(np.float64)), coef(z["B"].astype(np.float64))
    res = []
    for X, Y in ((A, B), (B, A)):
        m = X.mean(0); bv, v = band_var(X, m)
        lam = bv[:, band]                                                  # (3, 256, 256)
        a = v.mean()
        d = lam.size
        nll_s = 0.5 * (np.log(2 * np.pi) + np.log(lam).mean() + (((Y - m) ** 2) / lam).reshape(len(Y), -1).mean(1))
        nll_i = 0.5 * (np.log(2 * np.pi) + np.log(a) + ((Y - m) ** 2).reshape(len(Y), -1).mean(1) / a)
        share = np.array([v[:, octv == o].sum() for o in range(9)]) / v.sum()
        iso_share = np.array([(octv == o).sum() * 3 for o in range(9)]) / d
        res.append(np.concatenate([[1e3 * (nll_s - nll_i).mean()], share / iso_share,
                                   [np.log(lam).mean() - np.log(a)]]))
    rows.setdefault(j, []).append(np.mean(res, 0))
print("j | spectral-diag NLL - iso (1e-3 nats/dim) | variance share / isotropic share by octave 0..8 (low -> high freq) | mean log(band var / mean var)")
for j in sorted(rows):
    v = np.mean(rows[j], 0)
    print(f"{j} | {v[0]:+8.2f} | " + " ".join(f"{x:6.2f}" for x in v[1:10]) + f" | {v[10]:+.3f}")
