# Fixed-condition direct GMM diagnosis

Four fixed Exp7 root states,three times each.32 fitting,16 validation and16 new independent test continuations. Existing4 endpoints reused in training. Every native coordinate retained. Per-condition fitting does not establish generalization or acceleration.

| Method | Test conditional energy ↓ | Test NLL / coordinate ↓ | Variance ratio at16x pooling |
|---|---:|---:|---:|
| pixel_diag_k1 | 0.16837 | 1.46739 | 0.185 |
| pixel_diag_k4 | 0.12373 | 1.52255 | 0.291 |
| pixel_factor_k1 | 0.16310 | 1.46710 | 0.213 |
| pixel_factor_k4 | 0.12141 | 1.52196 | 0.323 |
| haar_diag_k1 | 0.19764 | 1.39755 | 0.607 |
| haar_diag_k4 | 0.16300 | 1.45300 | 0.662 |
| haar_shared_detail_k4 | 0.18451 | 1.39843 | 0.662 |
| nn_k1 | 0.20156 | 1.45820 | 0.209 |
| nn_k4 | 0.21686 | 1.45207 | 0.220 |
| nn20k_k1 | 0.19826 | 1.45362 | 0.217 |
| nn20k_k4 | 0.19525 | 1.44866 | 0.214 |
| teacher_train | 0.00284 | — | 1.002 |

Validation-selected direct variant: **pixel_factor_k4**. Relative reduction of the positive old-NN/teacher-baseline energy gap: 0.44598770005764315.

Four-root bootstrap intervals are descriptive. Teacher32-vs-test16 energy need not be exactly zero in a finite sample. Held-out likelihood and feature distance answer different questions.

See paired_energy_differences in quality.json and all12 report images.
