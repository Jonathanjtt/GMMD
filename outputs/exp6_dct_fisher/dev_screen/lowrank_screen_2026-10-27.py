"""Forward-KL capacity screen of a I + Q C Q^T (PPCA, ML closed form) and a smoothed diagonal on the
teacher's cached 200-step rollouts: fit on reference set A (32), held-out NLL on set B (32), both ways.
Units: 1e-3 nats/dim relative to the isotropic Gaussian fitted the same way."""
import glob, sys, numpy as np
O = "/home/juntingwu/.gmmd/outputs/exp5_ibw_amortized_10step_k8/refs/test"
R = [4, 8, 16, 24]
def fit(X):
    m = X.mean(0); Xc = X - m; n, d = X.shape
    G = Xc @ Xc.T / (n - 1); lam, V = np.linalg.eigh(G); lam, V = lam[::-1], V[:, ::-1]
    Q = (Xc.T @ V) / np.sqrt(np.maximum(lam, 1e-30) * (n - 1))        # (d, n) unit PCs
    return m, lam, Q, lam.sum()
def nll(Y, m, lam, Q, tot, r, d):
    a = (tot - lam[:r].sum()) / (d - r)
    Yc = Y - m; P = Yc @ Q[:, :r]
    maha = (Yc ** 2).sum(1) / a - (P ** 2 * (1 / a - 1 / lam[:r])).sum(1)
    return 0.5 * (np.log(2 * np.pi) + (np.log(lam[:r]).sum() + (d - r) * np.log(a)) / d + maha / d)
def diag_nll(Y, X, k=8):
    m = X.mean(0); v = X.var(0, ddof=1).reshape(3, 256, 256)
    v = v.reshape(3, 256 // k, k, 256 // k, k).mean((2, 4)).repeat(k, 1).repeat(k, 2).reshape(-1)
    return 0.5 * (np.log(2 * np.pi) + np.log(v).mean() + ((Y - m) ** 2 / v).mean(1))
rows = {}
for f in sorted(glob.glob(f"{O}/traj00[0-3]_j*.npz")):
    j = int(f.split("_j")[1].split(".")[0])
    with np.load(f) as z: A = z["A"].reshape(32, -1).astype(np.float64); B = z["B"].reshape(32, -1).astype(np.float64)
    d = A.shape[1]; out = []
    for X, Y in ((A, B), (B, A)):
        m, lam, Q, tot = fit(X)
        iso = nll(Y, m, lam, Q, tot, 0, d).mean()
        out.append([1e3 * (nll(Y, m, lam, Q, tot, r, d).mean() - iso) for r in R]
                   + [1e3 * (diag_nll(Y, X).mean() - iso), lam[:16].sum() / tot, lam[0] / (tot / d)])
    rows.setdefault(j, []).append(np.mean(out, 0))
print("j | held-out NLL vs isotropic (1e-3 nats/dim): r=" + "/".join(map(str, R)) + " | 8x8-smoothed diagonal | var frac in top-16 PCs | top eigval / mean per-coord var")
for j in sorted(rows):
    v = np.mean(rows[j], 0)
    print(f"{j} | " + " / ".join(f"{x:+.2f}" for x in v[:4]) + f" | {v[4]:+.2f} | {v[5]:.3f} | {v[6]:.0f}")
