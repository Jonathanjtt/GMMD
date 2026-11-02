**Phase 2B conclusion: the tested settings do not yet give a satisfactory reconstruction–GMM balance.**

The less compressed f4 autoencoder is a useful reconstruction baseline. It
does not by itself make a Gaussian mixture a good clean-image generator.
This pilot completed both native-space and PCA-space K=1,4,8,16 fits for
the existing continuous KL f8 VAE and the new VQ f4 autoencoder, using the
same 32 fitting images, 16 validation images and 16 independent test images.
No teacher images were regenerated. All outputs are exploratory because the
bank is tiny and these test images were previously inspected in Phase 2A.

The reconstruction bottleneck is now clear:

| Representation | Native validation PSNR / SSIM / DINO | After training-only PCA to 16 dimensions |
|---|---|---|
| Continuous KL f8 | 29.42 dB / 0.818 / 0.939 | 15.16 dB / 0.411 / 0.362 |
| VQ f4, actual quantized decoder | 32.39 dB / 0.906 / 0.955 | 14.67 dB / 0.426 / 0.353 |

Rank 16 was selected on validation reconstruction SSIM within the eligible
4/8/16 choices for each model. Rank 31 was also inspected as a diagnostic:
although it spans effectively all training variance, validation SSIM is only
0.416 for KL and 0.434 for VQ. Thus a PCA basis from 32 images misses much
of the unseen faces' detail. Low-rank PCA makes mixture estimation cheap by
discarding information that the autoencoder otherwise preserves. The f4
model's superior native reconstruction is largely lost at this step.
An additional [PCA integrity check](pca_integrity.json) verifies that rank 31
recovers training latents to numerical precision and that whitening is correct;
the poor validation round trips are not caused by a scale or reshape error.

The Gaussian family also remains a bottleneck:

- Native-space K=1 gives poor DINO test MMD²: 0.4841 (KL) and 0.4136 (VQ).
  K=4/8 improves some scores but leaves heavily corrupted/averaged faces.
- The lowest validation DINO MMD² selects **native KL f8, K=16**. Its
  independent test MMD² is **0.13036**, SWD **0.8883**. The same-size
  train-teacher versus test-teacher reference comparison is **−0.00804**
  and **0.4477**, respectively. The negative MMD² is a valid finite-sample
  unbiased estimate, not a negative population distance.
- **VQ f4 + PCA16 + K=16** gives test DINO MMD² **0.13359**, SWD **0.7788**.
  Its validation MMD² (0.12054) is close to the selected model's 0.11710.
  These single-draw estimates at n=16 do not establish a reliable winner.
  Visually it offers some more coherent face-like draws than native isotropic
  sampling, but also blurred, distorted and training-like outputs.
- The native K=16 grids mix recognizable near-training faces with strongly
  corrupted samples. Eleven of KL's 16 components have a single hard-assigned
  training image, together carrying about 34.4% mixture weight; VQ has twelve
  singleton components carrying 37.5%. Their variances hit the fixed 0.05
  floor. This is substantial overfitting evidence, not successful generation
  of diverse unseen faces. Nearest-neighbor grids illustrate the issue; no
  exact-copy claim is made from a cosine metric alone.
- Selected native KL K=16 has pooled-pixel test MMD² 0.00047, despite clearly
  bad images in the grid. Low-resolution pixel agreement is insufficient to
  establish semantic image quality; DINO and visual inspection expose errors.

Fit and inference costs are small: mixture fitting took approximately
0.003–0.113 CPU seconds per model (three starts), while decoding took about
16.7 ms/image for KL and 19.1 ms/image for VQ, including VQ quantization.
CPU mixture draws and inverse transforms are recorded separately. These
numbers exclude transfers, metric computation and I/O and are not an
end-to-end deployment benchmark. Computation is not the present bottleneck.

The useful working point for **reconstruction** is f4. No tested point is
adequate for **novel unconditional GMM generation** yet. Keep f4 as the
reconstruction reference; do not adopt PCA16 or the nominal K=16 metric
winner as a production generator. The next informative experiment is to
repeat a small rank/covariance comparison with the recovered 1,024-image
teacher bank: larger training-only ranks, shrinkage/diagonal or low-rank-plus-
diagonal covariance, and modest K=1/4 first. More data would enable a less
destructive basis and more than one or two examples per component; it does
not guarantee Gaussian latent geometry. If PCA round trips still lose too
much detail, a learned compact global latent representation is the next
representation question. Further K sweeps on the current 32 fitting images
are unlikely to resolve that distinction.

Smoke job **21650101** completed in 63 s; full PCA/control job **21650160**
in 93 s; native extension **21650191** in 56 s. All exited `0:0`.
The extension reused completed PCA studies and native K=1 controls.
[Saved-array audit](audit.json) passed for all 16 mixtures and all 1,024
generated images, including independent validation/test sampling seeds and
recomputed MMD²/SWD. These generated images do **not** enlarge the teacher bank.

[Full tables and protocol](REPORT.md),
[PCA tradeoff figure](report/pca_reconstruction_tradeoff.png),
[K-versus-metrics figure](report/test_gmm_metrics.png),
[CSV](report/results.csv),
[PCA16 VQ K=16 examples](vq_f4/vq_f4_pca16_k16/test_samples.png), and
[native KL K=16 examples](../phase2b_balance_native/kl_f8/kl_f8_native_k16/test_samples.png)
are saved. Each example grid uses unselected first draws and includes the
nearest training image in DINO space. The [original cache location](../cache_search_vq_f4/SEARCH_REPORT.md)
remains pending a reachable path from the user.
