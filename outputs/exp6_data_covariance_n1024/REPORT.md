# Exp6 continuation: more teacher data and richer covariance

The earlier teacher expansion is complete: its 1,024-image bank was audited. No teacher samples were regenerated in this continuation. The exact original64 codes/features were reused. Training768 / validation128 / test128 are disjoint.

The VQ size curves keep PCA16 and K=4 fixed. Spherical, diagonal and full covariance are matched at each training size. K=1 is a validation control. Full covariance is restricted to PCA dimensions ≤64.

PCA is refitted on each training subset. Consequently the size curves measure the total effect of data on the PCA-plus-GMM pipeline, not the effect of mixture-fitting sample count with a frozen PCA basis. Within each size, all covariance families share exactly the same PCA transform.

PCA/normalization use each training subset only. All ranks and model choices were saved before test evaluation. Test errors below average three independent generated128 batches against the same test128 references. The reported SD reflects generation randomness; it is not a population confidence interval.

![Data and covariance](report/data_covariance_curve.png)

## Does more data help the fixed-rank mixture?

| Covariance | n64 test MMD² | n768 test MMD² | n64 SWD | n768 SWD |
|---|---:|---:|---:|---:|
| spherical | 0.22359 | 0.34155 | 0.8116 | 1.0747 |
| diag | 0.22467 | 0.34098 | 0.8134 | 1.0736 |
| full | 0.20998 | 0.33871 | 0.7781 | 1.0702 |

Same-count teacher128/test128 comparison: DINO MMD² -0.00060; SWD 0.1911. This is a finite-sample comparison, not a theoretical floor.

## Does the less destructive representation help?

![Reconstruction](report/pca_reconstruction.png)

| Representation | n | rank | Validation SSIM | Validation PSNR |
|---|---:|---:|---:|---:|
| vq_f4 | 64 | 16 | 0.4464 | 15.68 |
| vq_f4 | 64 | 32 | 0.4538 | 15.98 |
| vq_f4 | 128 | 16 | 0.4618 | 16.27 |
| vq_f4 | 128 | 32 | 0.4725 | 16.70 |
| vq_f4 | 128 | 64 | 0.4803 | 16.96 |
| vq_f4 | 256 | 16 | 0.4655 | 16.50 |
| vq_f4 | 256 | 32 | 0.4826 | 17.15 |
| vq_f4 | 256 | 64 | 0.4950 | 17.61 |
| vq_f4 | 512 | 16 | 0.4681 | 16.69 |
| vq_f4 | 512 | 32 | 0.4897 | 17.54 |
| vq_f4 | 512 | 64 | 0.5079 | 18.21 |
| vq_f4 | 768 | 16 | 0.4710 | 16.75 |
| vq_f4 | 768 | 32 | 0.4934 | 17.70 |
| vq_f4 | 768 | 64 | 0.5170 | 18.54 |
| kl_f8 | 768 | 16 | 0.4593 | 16.79 |
| kl_f8 | 768 | 32 | 0.4813 | 17.86 |
| kl_f8 | 768 | 64 | 0.5020 | 18.74 |

![Same six validation faces through native and PCA representations](report/reconstruction_examples.png)


## Native K16: component occupancy and training resemblance

The old KL K16 model had 11 singleton components from 32 fitting images. The following models use 768 fitting images. The old test metrics used a different reference set and are not directly compared numerically.

| Representation | Covariance | Singleton components | Singleton weight | Effective components | Test MMD² | Nearest training cosine | Matched NN gap |
|---|---|---:|---:|---:|---:|---:|---:|
| vq_f4 | spherical | 1 | 0.0013 | 11.71 | 0.39282 | 0.4352 | -0.0031 |
| vq_f4 | diag | 1 | 0.0013 | 11.65 | 0.36857 | 0.4612 | -0.0064 |
| kl_f8 | spherical | 0 | 0.0000 | 13.74 | 0.45527 | 0.2968 | 0.0136 |
| kl_f8 | diag | 0 | 0.0000 | 15.00 | 0.41686 | 0.3231 | 0.0018 |

## Validation-selected full-data candidates

- vq_f4: `vq_f4_n768_r64_diag_k16`; test MMD² 0.27702 ± 0.00413; SWD 0.9524.

![Unselected first eight draws and nearest training images](models/vq_f4_n768_r64_diag_k16/test_seed720001.png)

- kl_f8: `kl_f8_n768_r64_full_k16`; test MMD² 0.24715 ± 0.00462; SWD 0.9406.

![Unselected first eight draws and nearest training images](models/kl_f8_n768_r64_full_k16/test_seed720001.png)

## Costs, interpretation and limits

Selected-model mixture fit CPU seconds: 0.011–2.792. Decoder GPU ms/image: 17.33–19.84. Compute timings exclude transfers, feature extraction, metrics and I/O; full-covariance draws include a Cholesky factorization.

Inspect the grids before calling any method satisfactory. Lower MMD can coexist with blurred, distorted or training-like images. Nearest-training cosine alone is not a copy detector; its absolute value also depends on training-bank size. The NN gap instead compares equally sized training/held-out candidate banks for each evaluated model.

More data and directional covariance are tested here. Student amortization is deferred until the underlying distribution model is useful. A teacher/GMM hybrid remains a separate transition experiment: the clean unconditional latent GMM cannot directly replace a conditional noisy-state transition. Exp5’s j3–j5 target swaps motivate retaining teacher steps at mid noise, but this has not been revalidated for latent models.

See `report/results.csv`, `protocol.json`, `validation_complete.json` and `test_complete.json` for numerical details. Saved PCA/GMM parameters and generation batches support exact reuse.
