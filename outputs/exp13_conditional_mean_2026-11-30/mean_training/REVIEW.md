# Exp13 completed review — 30 November 2026

Both matched 6000-update fits and validation completed successfully. Jobs 25180628/25180629 took 3:31/3:34; validation 25180630 took 17:13 and finished at 19:06 China time (11:06 UTC). Queue empty at completion check. This is a real, partial mean-learning improvement, but no useful quality-preserving accelerator yet.

The cached-artifact audit in `review/audit.json` passes: frozen sources and all 320 label hashes match, best-checkpoint hashes and selection against all 64 validation roots match, every logged evaluation includes all 256 train/64 val roots and their eight endpoints, and pooled covariance moments remain unchanged. All 16 final grids and all 16 conditional grids, including all four stored preview draws at both 0/16 repair steps, were inspected using the complete contact sheets in `review/`.

| Model | Selected additional updates | Val native excess mean MSE | Val pool16 excess mean MSE | Final DINO MMD² | Final paired cosine |
|---|---:|---:|---:|---:|---:|
| Original K1 | 0 | 0.018276 | 0.015101 | 0.096889 | 0.480520 |
| Actual-branch mean training | 3000 | 0.011532 | 0.008356 | 0.087072 | 0.477323 |
| Projected-proxy mean training | 2000 | 0.010443 | 0.007268 | 0.076926 | 0.505726 |
| Same-budget teacher1616 | — | — | — | −0.009346 | 0.618277 |

The proxy arm reduces validation native excess mean error by 42.9% and pool16 error by 51.9%. Its MMD² estimate falls by 20.6% relative to original K1. The actual-branch control also learns a better mean, so the useful result is not specific to the proxy labels. Both use the original high-frequency mean and covariance; this is not a full GMM likelihood fit. The raw, unprojected teacher proxy failed and remains a failed diagnostic.

Images still show double contours, blended faces and malformed eyes/mouths; improvements in background/color and some roots do not recover teacher quality. After 16 repair steps conditional energy is 0.618914 for proxy versus 0.637561 initially. The descriptive paired-root interval for that difference is [−0.04538,+0.00583]. Proxy final cosine improves by 0.02521 with interval [−0.01127,+0.06147]. These small exposed-validation samples do not establish a reliable generation-quality gain. Teacher1616 remains visibly cleaner; its negative unbiased MMD² is a near-zero finite-sample estimate, not a negative distance.

Training longer unchanged is not supported: proxy selects step 2000 and branches step 3000. Later training improves training mean error while validation plateaus/worsens. Train mean error at proxy step 6000 is 0.004538 versus selected 0.007101, but validation is 0.011037 versus selected 0.010443.

The covariance was deliberately frozen. Validation pooled variance ratios at 16/64/256 remain 0.35038/0.32879/1.28765 at every step. This identifies an unresolved calibration defect, not proof that covariance is the sole cause of image artifacts. The mean also remains imperfect. Rank/data/capacity limitations are not separated by this result.

The next bounded control freezes the selected projected-proxy mean and trains covariance alone, comparing native versus the already specified composite likelihood with identical initialization/data/draws/budget. This removes the mean/covariance tradeoff observed in Exp12 without an objective-weight sweep. First require empirical covariance fitting on four training roots; only then release full-data fits, and only calibrated validation checkpoints get image generation. All original protocols, checkpoints and failures remain intact.

Limits: 16 repeatedly exposed validation roots, no fresh test. Inference currently requires two small student forwards, one full RGB Gaussian draw and 1616 teacher calls. Cached teacher timing cannot establish latency improvement. This review uses no new transitions, test data or four-jump training.
