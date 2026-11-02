**Phase 2B exploratory balance pilot — 2 November 2026**

The current user explicitly requested continuing to Phase 2B on the existing small bank. No teacher sampling was performed.

32 teacher images fit PCA/GMMs, 16 select the rank and model on validation, and 16 evaluate the final outputs. The already-inspected test bank makes this exploratory, not a fresh confirmatory study.

Both cached autoencoders were tested: continuous KL f8 posterior means and VQ f4 continuous prequantization codes. VQ decoding includes nearest-codebook quantization. PCA is whitened and fitted on training only. Ranks 4/8/16 are eligible; rank 31 is a reconstruction diagnostic. The highest validation roundtrip SSIM chooses rank per autoencoder. GMMs use spherical covariance, covariance floor 0.05, three starts and at most 200 iterations. PCA fits use whitened coordinates; native-space fits use one training RMS scale. After the rank-4 smoke showed PCA reconstruction blur, native K=4,8,16 were added as a separate extension, reusing completed native K=1 controls and PCA studies.

| Representation | Native dim | Selected PCA dim | Validation PCA PSNR / SSIM / DINO | Test PCA PSNR / SSIM / DINO | PCA fit s |
|---|---:|---:|---|---|---:|
| kl_f8 | 4096 | 16 | 15.1636 / 0.4111 / 0.3624 | 14.3377 / 0.3811 / 0.3497 | 0.093 |
| vq_f4 | 12288 | 16 | 14.6750 / 0.4260 / 0.3534 | 14.0201 / 0.3966 / 0.3495 | 0.028 |

| Method | Fit s | Validation DINO MMD² | Test DINO MMD² | Test DINO SWD | Test pixel MMD² | Test pixel SWD |
|---|---:|---:|---:|---:|---:|---:|
| kl_f8_pca16_k1 | 0.060 | 0.21923 | 0.24543 | 0.9173 | -0.00178 | 0.0859 |
| kl_f8_pca16_k4 | 0.011 | 0.21518 | 0.20594 | 0.8712 | 0.00855 | 0.0982 |
| kl_f8_pca16_k8 | 0.008 | 0.18424 | 0.17514 | 0.8315 | 0.02534 | 0.1081 |
| kl_f8_pca16_k16 | 0.005 | 0.12811 | 0.19678 | 0.8934 | 0.01560 | 0.0988 |
| kl_f8_native_k1 | 0.007 | 0.46769 | 0.48408 | 1.4842 | 0.04035 | 0.1082 |
| vq_f4_pca16_k1 | 0.003 | 0.23811 | 0.24843 | 0.9629 | 0.00489 | 0.0935 |
| vq_f4_pca16_k4 | 0.008 | 0.20736 | 0.21303 | 0.9161 | 0.00812 | 0.0974 |
| vq_f4_pca16_k8 | 0.007 | 0.18549 | 0.22562 | 0.9542 | 0.01985 | 0.1129 |
| vq_f4_pca16_k16 | 0.006 | 0.12054 | 0.13359 | 0.7788 | -0.00369 | 0.0910 |
| vq_f4_native_k1 | 0.017 | 0.40986 | 0.41356 | 1.2858 | 0.07201 | 0.1672 |
| kl_f8_native_k4 | 0.113 | 0.36148 | 0.38392 | 1.3133 | 0.02220 | 0.0993 |
| kl_f8_native_k8 | 0.014 | 0.33387 | 0.33190 | 1.1967 | 0.02203 | 0.1058 |
| kl_f8_native_k16 | 0.018 | 0.11710 | 0.13036 | 0.8883 | 0.00047 | 0.0990 |
| vq_f4_native_k4 | 0.024 | 0.38401 | 0.37499 | 1.1971 | 0.03333 | 0.1283 |
| vq_f4_native_k8 | 0.029 | 0.33725 | 0.22990 | 0.9860 | 0.00802 | 0.1103 |
| vq_f4_native_k16 | 0.042 | 0.14933 | 0.15137 | 0.8217 | 0.01594 | 0.1110 |

The validation DINO MMD² rule selects **kl_f8_native_k16** across both families; test scores do not enter this choice. The model family was expanded after the rank-4 smoke test, so this is an exploratory selection.

| Teacher reference control | DINO MMD² | DINO SWD | Pixel MMD² | Pixel SWD |
|---|---:|---:|---:|---:|
| teacher_train32_vs_val16 | -0.00763 | 0.4411 | -0.00587 | 0.0860 |
| teacher_train32_vs_test16 | -0.00804 | 0.4477 | -0.00523 | 0.0882 |
| teacher_val_vs_test_different_sample_count | -0.00739 | 0.5156 | 0.00461 | 0.1043 |

The train32-versus-test16 control matches generated/reference sample counts and also serves as a training-bank memorization benchmark. It is one finite-sample comparison, not an established lower bound. The val16-versus-test16 control has a different sample count. Negative unbiased MMD² estimates are possible and are not clipped. Gaussian-kernel bandwidths use training teacher features only; SWD uses 128 fixed random unit projections (seed 725). Feature units differ, so DINO SWD and pixel SWD are not directly comparable.

| Method | Draw CPU ms/image | Inverse transform CPU ms/image | Decode GPU ms/image | Nearest training DINO cosine |
|---|---:|---:|---:|---:|
| kl_f8_pca16_k1 | 0.0042 | 0.0125 | 16.677 | 0.5117 |
| kl_f8_pca16_k4 | 0.0050 | 0.0137 | 16.696 | 0.5643 |
| kl_f8_pca16_k8 | 0.0047 | 0.0132 | 16.710 | 0.5881 |
| kl_f8_pca16_k16 | 0.0048 | 0.0129 | 16.713 | 0.6069 |
| kl_f8_native_k1 | 0.0507 | 0.0070 | 16.719 | 0.2046 |
| vq_f4_pca16_k1 | 0.0042 | 0.0196 | 19.104 | 0.5226 |
| vq_f4_pca16_k4 | 0.0051 | 0.0242 | 19.126 | 0.5526 |
| vq_f4_pca16_k8 | 0.0050 | 0.0226 | 19.145 | 0.5344 |
| vq_f4_pca16_k16 | 0.0050 | 0.0239 | 19.140 | 0.6574 |
| vq_f4_native_k1 | 0.1366 | 0.0183 | 19.215 | 0.3303 |
| kl_f8_native_k4 | 0.0554 | 0.0091 | 16.684 | 0.2659 |
| kl_f8_native_k8 | 0.0515 | 0.0081 | 16.707 | 0.3132 |
| kl_f8_native_k16 | 0.0526 | 0.0082 | 16.728 | 0.5175 |
| vq_f4_native_k4 | 0.1445 | 0.0195 | 19.104 | 0.3862 |
| vq_f4_native_k8 | 0.1665 | 0.0154 | 19.116 | 0.5226 |
| vq_f4_native_k16 | 0.1481 | 0.0191 | 19.140 | 0.6176 |

Costs are warmed decoder/DINO fp32 on L40S, TF32 disabled, batch 4; PCA/GMM and draws are CPU float64. GPU decoding excludes transfers, metrics and I/O. VQ decode includes quantization. No encoder inference was rerun: cached codes were reused. PCA/model-load costs are in results.json.

K=16 has only two training images per component on average; component assignments, variances, convergence flags and warnings are saved. Native reconstruction quality does not imply that low-rank PCA codes retain it or that Gaussian samples stay on the decoder's image manifold. Visual quality and PCA reconstruction loss must be assessed alongside distribution metrics. These tiny samples cannot establish a reliable winning K or competitive generation quality.

[PCA reconstruction tradeoff](report/pca_reconstruction_tradeoff.png), [test distribution metrics](report/test_gmm_metrics.png), [all generated grids](report/all_test_sample_grids.png), [CSV](report/results.csv), and [complete combined results](combined_results.json) are saved. Every method also has validation/test sample arrays, nearest-training-image grids and fitted mixture parameters, in this directory or the sibling `phase2b_balance_native` extension. The [f4 reconstruction comparison](../AUTOENCODER_F4_REPORT.md) and [teacher cache search](../cache_search_vq_f4/SEARCH_REPORT.md) provide context. No new clean teacher images were recovered; the original atlas path remains pending user follow-up.
