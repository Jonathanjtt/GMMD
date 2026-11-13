# No-PCA VQ local covariance pilot

VQ f4 remains frozen. All 12,288 coordinates are retained. No PCA, teacher generation, encoding or student training was performed.

## Purpose and new concept

A diagonal Gaussian samples each latent coordinate independently after choosing a component. This pilot allows nearby latent positions and their three channels to vary together. The 4x4 and 8x8 blocks correspond to 48 and 192 coordinates. Blocks are nonoverlapping; cross-block residual correlations remain zero. Each mixture component still has its own global mean and coordinate variances.

To avoid estimating a covariance from tiny components, correlation matrices are pooled across all 768 training residuals, separately at each spatial block, and shared across the 16 components. Ledoit-Wolf shrinkage pulls unstable estimates toward a diagonal matrix. Each block is normalized to correlation form so baseline coordinate variances remain unchanged. This is a covariance-only extension of the saved diagonal GMM, not a joint EM refit.

[Estimator documentation](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html)

## Validation (128 generated / 128 reference)

| Model | DINO MMD² | DINO SWD | New covariance fit CPU s |
|---|---:|---:|---:|
| Diagonal (reused) | 0.38154 | 1.1937 | 0 (reused) |
| Local block4 | 0.33334 | 0.9971 | 11.209 |
| Local block8 | 0.33730 | 0.9817 | 3.209 |

![First eight validation draws, no cherry picking](report/validation_comparison.png)

Block4 was selected by validation DINO MMD² before this pilot’s test generation.

## Visual diagnostic: component means

These 16 images decode the saved component centres with no random perturbation. They are a visual diagnostic, not random draws or a generation-quality metric. Compare their structure with the random samples to distinguish a weak centre from damaged perturbations.

![All component means, no random noise](component_means.png)

## Test: same existing 128 references, three independent 128-draw seeds

| Model | DINO MMD² mean ± MC SD | DINO SWD mean ± MC SD |
|---|---:|---:|
| Diagonal (reused) | 0.36857 ± 0.00505 | 1.1664 ± 0.0025 |
| Local block4 | 0.31450 ± 0.00100 | 0.9730 ± 0.0066 |

## Costs

| Model | CPU draw ms/image | GPU decode ms/image |
|---|---:|---:|
| Diagonal (reused) | 0.161 | 19.753 |
| Local block4 | 0.294 | 19.554 |

The saved diagonal baseline ran on L40S; this pilot’s GPU is recorded in runtime JSON. These are observed timings rather than a repeated speed benchmark. Timings exclude feature extraction and I/O.

![Metrics](report/metrics.png)

![First eight test draws](report/test_comparison.png)

## Limits

The original 768/128/128 split is reused. Test references were inspected in earlier experiments; this is not a fresh blind holdout. MC SD measures generation randomness, not dataset uncertainty. DINO metrics alone do not establish good image quality. The same component IDs and base Gaussian noise seeds are used for covariance comparisons; old diagonal outputs are reused unchanged. The method has local correlation and no residual correlation across block boundaries. All numerical values and outputs are saved; interpret the displayed samples before claiming success.
