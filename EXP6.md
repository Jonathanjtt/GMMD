**Exp6 — autoencoder reconstruction and latent-GMM feasibility**

Resume research from branch **`exp6`**. The next experiment is increasing the
number of independent teacher images and measuring how GMM fitting and decoded
quality change with sample count. All experiments below are already complete;
reuse their outputs rather than repeating the 64-image pilot.

Start with [current status](outputs/exp6_latent_feasibility/CURRENT_STATUS.md),
[Phase 2A report](outputs/exp6_latent_feasibility/AUTOENCODER_F4_REPORT.md),
[Phase 2B interpretation](outputs/exp6_latent_feasibility/phase2b_balance/INTERPRETATION.md),
and [full numerical tables](outputs/exp6_latent_feasibility/phase2b_balance/REPORT.md).

The native f4 VQ autoencoder reconstructs the teacher images better than the
continuous KL f8 VAE: validation PSNR 32.39 versus 29.42 dB, SSIM 0.906 versus
0.818, paired DINO cosine 0.955 versus 0.939. It is a VQ model, not a continuous
KL VAE; its actual codebook quantization path was evaluated. Architecture and
training differ as well as compression, so compression alone is not isolated.

Phase 2B tested both representations with K=1,4,8,16, in native latent space
and whitened PCA space. The 64-image bank uses 32 train / 16 validation / 16
test images. Training-only PCA16 drops f4 validation SSIM to 0.426. Native
isotropic mixtures generate corrupted draws and near-training examples.
Validation selects native KL f8 K=16, with test DINO MMD² 0.13036 and SWD
0.8883, versus the train-teacher/test-teacher reference comparison −0.00804
and 0.4477. VQ f4/PCA16/K=16 gives 0.13359 and 0.7788. These tiny, already
inspected samples do not establish a reliable winner. No satisfactory novel
generation tradeoff has been found yet.

![Reconstruction/GMM tradeoff](outputs/exp6_latent_feasibility/phase2b_balance/report/test_gmm_metrics.png)

**What is saved on this branch**

| Artifact | Purpose |
|---|---|
| `gmmd/experiments/latent_*.py`, `run/*exp6*`, Exp6 launchers | Existing reconstruction, GMM, audit and reporting code |
| `outputs/exp6_latent_feasibility/teacher_images.npz` and `manifest.json` | Exact 64-image uint8 teacher bank, image hashes, seeds and original splits |
| `resume_cache/kl_f8.npz`, `resume_cache/vq_f4.npz` | Exact original latents, DINO features and per-image metrics; VQ includes prequantized/quantized codes and code indices |
| `resume_cache/source_teacher_grid.png` | Original full-resolution lossless Exp5 teacher mosaic and its provenance hash |
| `phase2b_balance/**/{pca,gmm}.npz`, `phase2b_balance_native/**/gmm.npz` | Fitted PCA transforms and all 16 GMM parameter sets |
| JSON/CSV reports, audits, job records, selected PNG/PDF figures | Complete numerical results and representative visual evidence |
| `github_artifacts.json` | Size/SHA-256 inventory of the published Exp6 artifacts |

Paths in the table after the first row are relative to
`outputs/exp6_latent_feasibility/`. Full reconstruction and generated-image
`arrays.npz`/`*_samples.npz`, downloaded models, Python environments, duplicate
Exp5 snapshots and raw scheduler logs remain local. None is deleted. Existing
full-array audit/report commands need those local arrays; published audit
results record their completed checks. Compact caches are sufficient to reuse
the original teacher codes/features when extending the data bank; they omit
full reconstructed images. Do not claim that a fresh clone contains those
large raw arrays.

**Next session: increase teacher sample count**

1. Check out `exp6` and read the saved results first. Obtain the existing clean
   teacher chunk arrays before considering new sampling. The original source
   is likely `atlas:/home/juntingwu/.gmmd/outputs/exp4_interval_replacement/generation/teacher/chunk000.npz`
   through `chunk015.npz`, documenting 1,024 images with seeds 1,000,000–1,001,023.
   Atlas is not resolvable here; the user will provide a reachable path later.
   [Evidence and search record](outputs/exp6_latent_feasibility/cache_search_vq_f4/SEARCH_REPORT.md).
2. Validate chunk metadata (`method=teacher`), uint8 NHWC `images`, shape
   256×256×3, finiteness, seed uniqueness and duplicates. `x_s` is an intermediate
   state and is not a clean unconditional draw. Cross-check the known first 64
   images. All 16 chunks should add 960 distinct teacher images, not 1,024 new
   images. Do not count GMM-generated samples as teacher data.
3. Save the expanded bank, manifest and new outputs under a **new run directory**.
   Preserve every 64-image baseline. Reuse existing cached codes/features for
   matching image hashes; encode only newly recovered teacher images with the
   same frozen model revision and preprocessing.
4. Create fresh disjoint validation/test draws from newly recovered images;
   keep the already-inspected pilot images in training. Freeze validation/test
   across training-size comparisons. As a practical pilot, use fixed 128/128
   validation/test images and nested training subsets of 64,128,256,512,768 if
   all 1,024 images are available. The old 32-image results remain contextual,
   since the new holdout/reference sets differ.
5. Generalize the current driver before launching: it intentionally hardcodes
   `np.arange(64)`, the original bank/splits, rank ceiling, sample budget and
   output paths. Add an explicit bank/cache/output configuration rather than
   overwriting files or merely changing one sample count.
6. Separate representation loss from fitting loss again. Fit PCA/normalization
   on each training subset only; use validation to choose rank and regularization.
   Start with K=1/4 and a few affordable ranks, then K=8/16 if supported.
   Compare covariance shrinkage/diagonal or low-rank-plus-diagonal models against
   the spherical baseline. More data may permit a less destructive basis but
   does not guarantee Gaussian latent geometry.
7. Keep MMD bandwidths/projections and generated/reference sample counts fixed
   across the size comparison. Select settings on validation only. Report test
   MMD², SWD, visual grids/nearest training examples, component occupancy, fitting
   time, mixture draw time and decoder time, with a same-size teacher reference
   comparison and uncertainty/repeated draws for any claimed improvement.

**Environment and execution**

The local runtime is `.venv` plus isolated `.runtime/vae-deps`; package versions
are in [environment.json](outputs/exp6_latent_feasibility/environment.json).
Frozen model identities and weight hashes are in the saved Phase 2A results.
VQ download code pins `CompVis/ldm-celebahq-256` revision
`03978f22272a3c2502da709c3940e227c9714bdd`; KL uses
`stabilityai/sd-vae-ft-mse` revision `31f26fdeee1355a5c34592e401dd41e45d25a493`.
Dependencies and model weights are not vendored on this branch.

The supplied Slurm launchers are configured for this checkout on NYU Torch:
account `torch_pr_1164_courant`, partition `l40s_public`, one L40S, fp32/TF32 off,
batch 4. Adapt the repository path/account when running elsewhere. Use a smoke
job before any expanded run. Existing outputs have overwrite guards; do not
resubmit the completed default runs just to verify a checkout.

VQ jobs 21649699/21649744 and GMM jobs 21650101/21650160/21650191 all completed
with exit `0:0`. No experiments remain running. No new teacher generation,
commit to `main`, or change to unrelated Exp3 artifacts is part of this snapshot.
