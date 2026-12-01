# Actual reverse-transition student: held-out result

All16 disjoint test roots retained. Same native1000-step prefix is charged to every method. Teacher39 matches39 suffix score calls. Teacher1000 is the original native continuation. No speed claim.

| Method | Paired SSIM | Paired DINO | DINO MMD² | Diversity / native | Teacher calls |
|---|---:|---:|---:|---:|---:|
| k1_first | 0.5340 | 0.7393 | 0.03709 | 0.930 | 1039 |
| k1_rank | 0.5420 | 0.7287 | 0.03713 | 0.910 | 1039 |
| k4_first | 0.4571 | 0.7375 | 0.04398 | 0.916 | 1039 |
| k4_rank | 0.5173 | 0.7260 | 0.04428 | 0.907 | 1039 |
| teacher39 | 0.5482 | 0.7282 | 0.00655 | 0.968 | 1039 |
| teacher1000 | 1.0000 | 1.0000 | 0.00434 | 1.000 | 2000 |

K4 minus K1 conditional normalized NLL / coordinate: -0.015346 (lower is better).
K4 minus K1 conditional feature energy: {'mean': 0.008507093414664268, 'bootstrap95': [0.0042111537108818695, 0.013629649470870694]}.

Paired SSIM rewards conditional means; use conditional density/energy and actual images alongside it.8 validation roots and16 test roots are exploratory.

![First8 roots](report/first8.png)
![Second8 roots](report/second8.png)
