# Matched objective fine-tuning

All16 old roots retained; original full-dimensional GMM, matched extra4000 steps and identical validation selection. Same39 suffix teacher calls. This is an exploratory reused-root comparison.

| Method | SSIM | DINO cosine | DINO MMD² |
|---|---:|---:|---:|
| teacher39 | 0.54817 | 0.72817 | 0.00655 |
| teacher1000 | 1.00000 | 1.00000 | 0.00434 |
| base_k1_first | 0.56972 | 0.73085 | 0.03221 |
| base_k1_rank | 0.57654 | 0.72915 | 0.03212 |
| base_k4_first | 0.55605 | 0.73673 | 0.03508 |
| base_k4_rank | 0.58537 | 0.72974 | 0.03042 |
| nll_k1_first | 0.53979 | 0.72928 | 0.03585 |
| nll_k1_rank | 0.54953 | 0.73115 | 0.03542 |
| nll_k4_first | 0.55605 | 0.73673 | 0.03508 |
| nll_k4_rank | 0.58537 | 0.72974 | 0.03042 |
| energy_k1_first | 0.52416 | 0.73380 | 0.03622 |
| energy_k1_rank | 0.54214 | 0.73279 | 0.03428 |
| energy_k4_first | 0.51351 | 0.73122 | 0.04095 |
| energy_k4_rank | 0.53937 | 0.72877 | 0.03646 |

## Fixed-condition held-endpoint diagnostic

| Objective/K | Conditional DINO energy | Pixel NLL/d | Pool16 variance ratio |
|---|---:|---:|---:|
| nll_k1 | 0.20922 | 1.45639 | 0.227 |
| nll_k4 | 0.19525 | 1.44866 | 0.214 |
| energy_k1 | 0.20527 | 1.45458 | 0.462 |
| energy_k4 | 0.20742 | 1.44852 | 0.500 |
