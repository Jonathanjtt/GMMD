# Exp6: no-PCA local covariance continuation

The preceding data/covariance study is preserved in
`outputs/exp6_data_covariance_n1024/`. Its frozen VQ f4 reconstruction is good
(validation SSIM 0.9147), but its native-latent diagonal GMM still produces
damaged images. This continuation tests local correlations without discarding
any of the 12,288 latent coordinates.

## Exact change

Reuse the saved native VQ f4 diagonal K=16 GMM fitted on 768 teacher images.
Keep its means, weights and coordinate variances. Assign the training codes to
their most likely saved component and standardize the residuals by that
component's standard deviations. At each spatial block, estimate a correlation
matrix from all 768 residuals, shared across components. Use Ledoit-Wolf
shrinkage, then normalize the matrix diagonal to one. The sampled covariance is
`diag(std_k) @ block_correlation @ diag(std_k)`.

The two candidates use nonoverlapping 4x4 or 8x8 latent blocks, including all
three channels: 48 or 192 coordinates per block. All coordinates are retained.
Each component still has its own whole-face mean and its own variances.
Residual correlations across block boundaries remain zero. This is a
covariance extension of the old GMM, not a new joint EM optimum.

CPU fitting is complete and cached: block4 took 11.21 seconds and block8 took
3.21 seconds on this run. Their average shrinkage coefficients were 0.0335
and 0.0578. These are fitting statistics, **not generation-quality results**.
Four scientific sampler tests passed. GPU smoke22940461 and full22940487
both completed with exit0:0 on L40S (46s and1:14). The saved-result audit
passed. Validation selected block4; test DINO MMD² improved from0.36857 to
0.31450 and SWD from1.1664 to0.9730. Images remain visibly damaged. Read
`REPORT.md` and `INTERPRETATION.md`; quantitative improvement is not a claim
of satisfactory generation.

## Evaluation and reuse

- Train768 / validation128 / test128, unchanged and disjoint.
- First decode 8 validation images for block4. Save those exact outputs and
  reuse them in the full 128-image validation batch.
- Compare block4/block8 by validation DINO MMD², then lock the choice before
  generating test samples from the selected candidate.
- Test uses three independent seeds with 128 samples each. Reuse existing
  diagonal baseline outputs, metrics, teacher references and features.
- Decode all 16 component centres without random perturbation for a separate
  visual diagnostic. These are not random samples.
- Save MMD², SWD, nearest-training comparisons, timings and unselected first
  eight sample grids. Audit the saved metrics and variance-preservation
  property without repeating GPU decoding or fitting.

The original test split was inspected in earlier studies. This is a reused
holdout, not a new blind test. The error bars measure sampling randomness,
not uncertainty over the image population. No teacher samples, VQ encoder
passes, PCA fits or student training are needed.

## Resume

Use the existing `.venv` and `run/exp6_local_covariance.sbatch` environment.
The stages are `fit`, `smoke`, `validate`, `test`, `report`, `all`.
`fit` needs only CPU. `all` reuses fitted correlations, saved smoke pieces and
completed evaluation batches. Do not launch a duplicate while a listed job is
pending or running. The sbatch script runs a saved-result audit after `all`.

Large arrays remain local. Code, protocol, fitting summaries, execution state
and eventual selected figures should be preserved on the exp6 branch.

## Why a larger NN is a different experiment

The diagonal K=16 mixture already has 393,231 free parameters: weights,
component means and variances. More parameters do not automatically supply
spatial coordination or enough independent training examples. An amortized
student trained to copy weak GMM targets can reproduce their weaknesses.
A neural density model would instead learn the distribution directly. A
small convolutional normalizing flow is one possible later comparison: it
shares parameters across spatial positions and models dependencies between
coordinates. It has not been implemented or trained in this continuation.
First inspect the local-covariance images and component-centre diagnostic.
