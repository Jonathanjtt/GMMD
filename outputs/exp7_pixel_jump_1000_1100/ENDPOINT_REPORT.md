# Completed endpoint comparison: x_1000 → x_1100

Eight fixed teacher anchors; 16 fit endpoints and two disjoint 32-endpoint held-out banks per anchor. Exactly 100 predictor updates are replaced. Lower is better for all metrics.

| arm | NLL nats/dim | DINO MMD² | teacher MMD² | excess MMD² | SWD | effective K |
|---|---:|---:|---:|---:|---:|---:|
| iso_k1 | 1.365306 | 0.026815 | -0.000250 | 0.027066 | 0.215815 | 1.000 |
| dct_k1 | 1.365277 | 0.022114 | -0.000250 | 0.022365 | 0.208806 | 1.000 |
| iso_k8 | 1.437403 | 0.017174 | -0.000250 | 0.017424 | 0.213488 | 5.810 |
| dct_k8 | 1.439922 | 0.015585 | -0.000250 | 0.015836 | 0.210346 | 5.855 |

Paired differences (left minus right), with 95% anchor-bootstrap intervals:

| comparison | NLL | excess MMD² | SWD |
|---|---:|---:|---:|
| B_dct_k1_minus_A_iso_k1 | -0.000029 [-0.000041, -0.000018] | -0.004701 [-0.008772, -0.000177] | -0.007009 [-0.012909, +0.000096] |
| D_dct_k8_minus_C_iso_k8 | +0.002519 [+0.000045, +0.007423] | -0.001588 [-0.003353, +0.000231] | -0.003142 [-0.006063, -0.000344] |
| C_iso_k8_minus_A_iso_k1 | +0.072097 [+0.052976, +0.098780] | -0.009642 [-0.018009, -0.002958] | -0.002327 [-0.012572, +0.005635] |
| D_dct_k8_minus_B_dct_k1 | +0.074645 [+0.054672, +0.101296] | -0.006529 [-0.013522, -0.000137] | +0.001540 [-0.009072, +0.011078] |

The nested 64-endpoint diagnostic on anchors 0 and 1 materially improves K=8 NLL but retains K=1 DCT as the winner. It changes the K=8 covariance ranking to favor DCT. Singleton covariance collapse remains at 64 endpoints; exact counts are in STABILITY.json.

| arm | subset n=16 NLL | subset n=64 NLL | difference |
|---|---:|---:|---:|
| iso_k1 | 1.364064 | 1.337554 | -0.026510 |
| dct_k1 | 1.364024 | 1.337486 | -0.026538 |
| iso_k8 | 1.462911 | 1.356638 | -0.106272 |
| dct_k8 | 1.462992 | 1.350944 | -0.112048 |

Raw-pixel NLL and denoised DINO metrics disagree on K=8: the mixture memorizes fit endpoints and uses variance floors, while denoising and feature extraction suppress much of the noise that dominates pixel likelihood. Held-out NLL favors K=1 DCT.

Per-anchor measurements, entropy, weights, paired differences, seed protocols, and runtime are in [ENDPOINT_SUMMARY.json](ENDPOINT_SUMMARY.json). The final continuation decision and matched grids are written to REPORT.md after all four continuations complete.
