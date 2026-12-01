**Less compressed autoencoder comparison — 2 November 2026**

The frozen f4 VQ autoencoder improves reconstruction on the same 64 teacher
images and passes the existing validation screen. The original KL f8 results
were reused without rerunning them. All existing inputs/results were preserved.

| Split / model | PSNR dB | SSIM | Paired DINO cosine |
|---|---:|---:|---:|
| Validation (16), KL f8 | 29.419 | 0.8183 | 0.9390 |
| Validation (16), VQ f4 | 32.395 | 0.9061 | 0.9551 |
| Test (16), KL f8 | 28.933 | 0.8236 | 0.9550 |
| Test (16), VQ f4 | 32.019 | 0.9114 | 0.9651 |

Validation changes are +2.976 dB PSNR, +0.0878 SSIM and +0.0160 DINO cosine.
PSNR and SSIM improve for every one of the 64 images; DINO does not improve for
every image. Validation fifth-percentile PSNR is 30.271 dB. The same screen
(mean PSNR >=28, fifth percentile >=24, mean SSIM >=.85, mean DINO >=.95) now
passes. Visual review finds better fine detail, with residual smoothing/local
changes; see [visual review](phase2a_vq_f4/visual_review.json).

Model: `CompVis/ldm-celebahq-256`, revision
`03978f22272a3c2502da709c3940e227c9714bdd`, VQModel subfolder only.
Its public weight SHA-256 was verified. Inputs use the same RGB 256x256
preprocessing, mapped to [-1,1]. The actual nearest-codebook quantization path
is used before decoding; it was checked against the library decoder in the
GPU smoke test. No diffusion latent scaling or image resizing is applied.
This is a VQ autoencoder, not a continuous KL VAE. The change also alters
architecture/training/regularization, so the gain cannot be attributed to
compression alone. [Official CompVis repository](https://github.com/CompVis/latent-diffusion).

Native latent shape is 3x64x64 = 12,288 scalar values, compared with the old
4x32x32 = 4,096. It is a 16x reduction from pixels rather than 48x. On L40S,
fp32 with TF32 off, batch 4: encoder 9.85 ms/image, quantizer 1.34 ms/image,
decoder excluding quantizer 18.27 ms/image. The complete decode path is
19.62 ms/image; encoding plus quantized decoding is 29.46 ms/image versus
25.32 for KL f8, about 16% more compute. These are warmed synchronized
compute timings, excluding transfers, metrics and I/O. Model loading was
1.08 s; loading times are cache-sensitive and are not a speedup claim.
Stage-isolated peak allocated CUDA memory was 0.974 GiB; the old peak was
measured across different stages and cannot support a memory comparison.

Smoke job 21649699 completed in 48 s, exit 0. Full job 21649744 completed in
61 s, exit 0. Only optional xFormers warnings were logged. Saved-artifact
checks recomputed all metrics, verified cached original DINO embeddings are
identical across models, checked finite latent/code arrays and valid codebook
indices, and matched input/model hashes. [Comparison audit](autoencoder_comparison_f4/comparison.json)
passed. [Per-image CSV](autoencoder_comparison_f4/paired_metrics.csv),
[paired figure](autoencoder_comparison_f4/paired_reconstruction_metrics.png),
[PDF](autoencoder_comparison_f4/paired_reconstruction_metrics.pdf),
[validation images](phase2a_vq_f4/val_comparison.png),
[face details](phase2a_vq_f4/validation_face_details.png), and
[full results](phase2a_vq_f4/results.json) are saved.

The original 64-image bank remains small and the existing test images have
already been inspected, so this is an exploratory comparison. The continued
[cache search](cache_search_vq_f4/SEARCH_REPORT.md) identified the likely
original location on `atlas` but recovered no additional images. The user
will provide a reachable path later if available.

The user has now explicitly requested a bounded Phase 2B balance pilot on
the available data. [Protocol](phase2b_balance_protocol.json): compare cached
KL f8 and VQ f4 codes, separate train-only PCA reconstruction loss from GMM
sampling loss, use regularized K=1,4,8,16 fits and independent generated/teacher
held-out comparisons. The prior Phase 2B deferral remains historical; see the
new pilot outputs for the current decision.
