# Pixel-space x_1000 → x_1100 transition experiment

Eight actual teacher-trajectory anchors; raw transition `[1000,1100)` contains exactly 100 predictor updates. Continuous VE sigma 1.8607 → 1.10277.

Fit bank: 16 endpoints/anchor. Held-out banks A and B: 32 endpoints/anchor each, disjoint. All endpoint metrics use the same counts, DINO bandwidths, and SWD projections. NLL averages all 64 held-out raw endpoints. DINOv2 uses Tweedie-denoised endpoints, then the repository's [0,1] clipping, 224px bicubic resize, and ImageNet normalization.

After the nested extension, the saved banks contain 224 fitting endpoints, 256 evaluation-A endpoints, and 256 evaluation-B endpoints: 736 raw teacher endpoints in total. Continuation produces 64 final images per method, 256 images across four methods.

Teacher: frozen `ve/celebahq_256_ncsnpp_continuous`, EMA checkpoint SHA256 `3abcb7d219a80b9929e8b5a93b184fa55c428063c33a21000266741b091bd424`. Float32 teacher inference, TF32 off, reverse-diffusion predictor, no corrector. Fits/densities and DCT transforms use float64. Each component retains all 196,608 image-mean coordinates. B and D share the existing 48 radial bands/channel (144 total), with no channel mixing.

Grid times: 0.499754906 → 0.449730366; discrete sampler sigma 1.860602260 → 1.102709174. These differ slightly from continuous sigma used by the score network and Tweedie evaluation.

| Arm | K | covariance | NLL nats/dim | DINO MMD² | floor | excess | SWD | fit s/anchor | sample ms/draw | effective K |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (iso_k1) | 1 | isotropic | 1.365306 | 0.026815 | -0.000250 | 0.027066 | 0.215815 | 0.027 | 0.077 | 1.00 |
| B (dct_k1) | 1 | DCT bands | 1.365277 | 0.022114 | -0.000250 | 0.022365 | 0.208806 | 0.032 | 0.035 | 1.00 |
| C (iso_k8) | 8 | isotropic/component | 1.437403 | 0.017174 | -0.000250 | 0.017424 | 0.213488 | 0.088 | 0.037 | 5.81 |
| D (dct_k8) | 8 | DCT bands/component | 1.439922 | 0.015585 | -0.000250 | 0.015836 | 0.210346 | 0.101 | 0.050 | 5.85 |

## Paired decisions

Left minus right; negative favors the left method.

| Comparison | NLL | excess MMD² | SWD |
|---|---:|---:|---:|
| B_dct_k1_minus_A_iso_k1 | -0.000029 [-0.000041, -0.000018] | -0.004701 [-0.008772, -0.000177] | -0.007009 [-0.012909, +0.000096] |
| C_iso_k8_minus_A_iso_k1 | +0.072097 [+0.052976, +0.098780] | -0.009642 [-0.018009, -0.002958] | -0.002327 [-0.012572, +0.005635] |
| D_dct_k8_minus_B_dct_k1 | +0.074645 [+0.054672, +0.101296] | -0.006529 [-0.013522, -0.000137] | +0.001540 [-0.009072, +0.011078] |
| D_dct_k8_minus_C_iso_k8 | +0.002519 [+0.000045, +0.007423] | -0.001588 [-0.003353, +0.000231] | -0.003142 [-0.006063, -0.000344] |

## Per-anchor results

| anchor | arm | NLL | MMD² | teacher MMD² | excess | SWD | teacher SWD | entropy | effective K |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | iso_k1 | 1.360541 | 0.015528 | -0.002877 | 0.018405 | 0.231723 | 0.198923 | -0.0000 | 1.00 |
| 0 | dct_k1 | 1.360489 | 0.009325 | -0.002877 | 0.012202 | 0.215217 | 0.198923 | -0.0000 | 1.00 |
| 0 | iso_k8 | 1.402615 | 0.011549 | -0.002877 | 0.014426 | 0.239291 | 0.198923 | 1.6462 | 5.19 |
| 0 | dct_k8 | 1.402605 | 0.009894 | -0.002877 | 0.012771 | 0.233321 | 0.198923 | 1.6462 | 5.19 |
| 1 | iso_k1 | 1.367588 | 0.019374 | 0.000491 | 0.018883 | 0.190767 | 0.161842 | -0.0000 | 1.00 |
| 1 | dct_k1 | 1.367558 | 0.015274 | 0.000491 | 0.014783 | 0.182482 | 0.161842 | -0.0000 | 1.00 |
| 1 | iso_k8 | 1.523206 | 0.022365 | 0.000491 | 0.021873 | 0.197967 | 0.161842 | 1.8735 | 6.51 |
| 1 | dct_k8 | 1.523378 | 0.020436 | 0.000491 | 0.019945 | 0.194775 | 0.161842 | 1.8735 | 6.51 |
| 2 | iso_k1 | 1.362405 | 0.021627 | 0.001152 | 0.020475 | 0.261744 | 0.231964 | -0.0000 | 1.00 |
| 2 | dct_k1 | 1.362353 | 0.020287 | 0.001152 | 0.019135 | 0.262946 | 0.231964 | -0.0000 | 1.00 |
| 2 | iso_k8 | 1.417928 | 0.010397 | 0.001152 | 0.009245 | 0.260278 | 0.231964 | 1.7480 | 5.74 |
| 2 | dct_k8 | 1.437579 | 0.013401 | 0.001152 | 0.012249 | 0.264234 | 0.231964 | 1.8080 | 6.10 |
| 3 | iso_k1 | 1.364563 | 0.027828 | 0.010416 | 0.017412 | 0.224436 | 0.196613 | -0.0000 | 1.00 |
| 3 | dct_k1 | 1.364526 | 0.023086 | 0.010416 | 0.012670 | 0.215632 | 0.196613 | -0.0000 | 1.00 |
| 3 | iso_k8 | 1.439073 | 0.027341 | 0.010416 | 0.016925 | 0.235403 | 0.196613 | 1.8080 | 6.10 |
| 3 | dct_k8 | 1.439156 | 0.025254 | 0.010416 | 0.014838 | 0.231054 | 0.196613 | 1.8080 | 6.10 |
| 4 | iso_k1 | 1.367704 | 0.057473 | -0.006674 | 0.064146 | 0.185738 | 0.120316 | -0.0000 | 1.00 |
| 4 | dct_k1 | 1.367695 | 0.042723 | -0.006674 | 0.049397 | 0.172795 | 0.120316 | -0.0000 | 1.00 |
| 4 | iso_k8 | 1.409958 | 0.022727 | -0.006674 | 0.029401 | 0.152103 | 0.120316 | 1.6462 | 5.19 |
| 4 | dct_k8 | 1.409998 | 0.019946 | -0.006674 | 0.026619 | 0.150332 | 0.120316 | 1.6462 | 5.19 |
| 5 | iso_k1 | 1.363221 | 0.014285 | 0.001423 | 0.012863 | 0.191900 | 0.177563 | -0.0000 | 1.00 |
| 5 | dct_k1 | 1.363186 | 0.005383 | 0.001423 | 0.003960 | 0.175281 | 0.177563 | -0.0000 | 1.00 |
| 5 | iso_k8 | 1.438858 | 0.005813 | 0.001423 | 0.004390 | 0.195938 | 0.177563 | 1.8080 | 6.10 |
| 5 | dct_k8 | 1.438934 | 0.000219 | 0.001423 | -0.001204 | 0.185112 | 0.177563 | 1.8080 | 6.10 |
| 6 | iso_k1 | 1.370756 | 0.025408 | 0.001711 | 0.023697 | 0.203421 | 0.169021 | -0.0000 | 1.00 |
| 6 | dct_k1 | 1.370747 | 0.019489 | 0.001711 | 0.017778 | 0.195395 | 0.169021 | -0.0000 | 1.00 |
| 6 | iso_k8 | 1.446257 | 0.019131 | 0.001711 | 0.017420 | 0.198502 | 0.169021 | 1.8080 | 6.10 |
| 6 | dct_k8 | 1.446346 | 0.015539 | 0.001711 | 0.013828 | 0.194604 | 0.169021 | 1.8080 | 6.10 |
| 7 | iso_k1 | 1.365671 | 0.032998 | -0.007646 | 0.040644 | 0.236792 | 0.171229 | -0.0000 | 1.00 |
| 7 | dct_k1 | 1.365660 | 0.041348 | -0.007646 | 0.048994 | 0.250701 | 0.171229 | -0.0000 | 1.00 |
| 7 | iso_k8 | 1.421330 | 0.018065 | -0.007646 | 0.025711 | 0.228421 | 0.171229 | 1.7153 | 5.56 |
| 7 | dct_k8 | 1.421381 | 0.019995 | -0.007646 | 0.027641 | 0.229336 | 0.171229 | 1.7153 | 5.56 |

## K=8 stability and 16→64 diagnostic

Covariance collapse detected: **True**. Nested 64-endpoint diagnostic run: **True**.

Post-run inspection added all-band floor collapse to the numerical/weight criteria. Convergence and entropy alone missed singleton covariance collapse. The 64-endpoint subset [0,1] was already specified in the config; evaluation banks are unchanged.

Weight entropy alone did not diagnose overfitting: components can hold non-negligible mass while memorizing one training endpoint and having every variance at its floor. `STABILITY.json` gives singleton indices and final floor occupancy for each fit.

Anchors 0 and 1 use fit[:64], retaining the exact original fit[:16]. Both 32-sample evaluation banks, bandwidths, projections, and model draw streams stay fixed.

| arm | n=16 subset NLL | n=64 NLL | NLL change | excess change | SWD change | n=64 effective K |
|---|---:|---:|---:|---:|---:|---:|
| iso_k1 | 1.364064 | 1.337554 | -0.026510 | -0.001635 | -0.001977 | 1.00 |
| dct_k1 | 1.364024 | 1.337486 | -0.026538 | +0.000702 | +0.003579 | 1.00 |
| iso_k8 | 1.462911 | 1.356638 | -0.106272 | -0.002046 | -0.008435 | 5.10 |
| dct_k8 | 1.462992 | 1.350944 | -0.112048 | -0.007022 | -0.018431 | 4.63 |

Subset NLL ranking at 16 endpoints: dct_k1 < iso_k1 < iso_k8 < dct_k8. At 64 endpoints: dct_k1 < iso_k1 < dct_k8 < iso_k8. The K=1 DCT winner is unchanged; the K=8 covariance ranking favors DCT at 64. Additional endpoints materially improve K=8 NLL by 0.106272 (isotropic) and 0.112048 (DCT) nats/dim. All four K=8 subset fits still contain floor-collapsed singleton components (one to three each). The two-anchor subset is a sample-size diagnostic; its intervals cannot establish a population ranking.

## Continuation

Best endpoint-NLL arm: `dct_k1`. Each method used 8 draws per anchor and identical post-1100 suffix streams. `coarse_ancestral_1` is one ancestral step over the same interval.

| method | FID (n=64) | precision | recall | pooled DINO excess | pooled DINO SWD | segment s | suffix s |
|---|---:|---:|---:|---:|---:|---:|---:|
| best_fit | 115.28 | 0.969 | 0.016 | 0.000255 | 0.263137 | 0.05 | 1592.99 |
| coarse_ancestral_1 | 113.58 | 0.953 | 0.016 | -0.000628 | 0.248881 | 2.32 | 1770.09 |
| iso_k1 | 113.09 | 0.953 | 0.047 | -0.000836 | 0.266158 | 0.03 | 1591.07 |
| teacher | 109.37 | 0.938 | 0.047 | 0.000000 | 0.269318 | 221.17 | 2023.79 |

Continuation paired differences, best fit minus isotropic baseline, resampling the eight anchors (four images per bank/anchor):

- excess: -0.008273 [-0.034317, +0.017270]
- swd_model: +0.001581 [-0.028810, +0.034970]

The pooled feature sets are balanced across shared anchors, so their MMD values are descriptive; independent-observation inference applies to the per-anchor comparisons, whose bootstrap unit is the anchor. FID and P/R at 64 clustered images are also descriptive.

Matched grid: [`continuation/matched_grid.png`](continuation/matched_grid.png). Rows are anchors 0–7, first draw only with no image selection; the four `grid_<method>.png` files contain all 64 images per method in anchor/draw order.

## Exact settings and commands

Variance floor: `0.0001 × pooled K=1 band variance`; near-empty effective sample mass threshold `1e-06`; no variance shrinkage (`nu=0.0`). K=8 uses 5 matched k-means++ restarts, uniform initial weights, ML weight updates, at most 100 EM iterations, and relative tolerance `1e-08`. All initial variances are the corresponding pooled K=1 MLE; C and D use identical pixel component means and initial weights per restart. Best restart maximizes the constrained training log-likelihood. The variance floor and stopping rule were fixed before scoring. Near-empty components retain their previous mean, reset variance to the pooled variance, and retain their learned ML weight. K=1 has the closed-form MLE with denominator n and needs no active floor.

Seeds are reproducible 63-bit NumPy SeedSequence outputs. Cached anchor a is test trajectory `3,200,000+a`, with its original saved trajectory-noise seed. Endpoint seed is `seed_of(71000,a,pool_id,r)` with pool IDs fit=0, A=1, B=2; r starts at zero. K-means++ restart r uses CPU seed `1000*(72000+1000*a+nfit)+r`; chosen endpoint indices are shared exactly by C and D. Evaluation draws use `73000+1000*a+16` for both fit sizes. MMD/SWD use seed `80000+a`, teacher-only median bandwidth, 500 permutations and 256 fixed projections. Paired 95% bootstrap uses 10,000 resamples of the eight anchors. Continuation uses `seed_of(75000,stream,a,r)` with teacher segment=0, ancestral=1, shared suffix=2; model draw streams are 3 (best) and 4 (isotropic baseline).

```bash
# If the eight cached source teacher trajectories are absent:
CUDA_VISIBLE_DEVICES=0 python -m gmmd.experiments.ibw_amortized anchors --split test --config exp5_ibw_amortized_10step_k8
# Complete resumable experiment, including the pilot and conditional 64-endpoint diagnostic:
CUDA_VISIBLE_DEVICES=0 bash run/exp7_pixel_jump_1000_1100.sh
```

Seed protocol and all exact resolved settings are in `INVENTORY.json`; endpoint, fitting, sampling, and continuation runtimes are separated in `ENDPOINT_SUMMARY.json` and `CONTINUATION.json`.

## Measured cost

Endpoint collection (including any nested extension): 73,600 score-network examples, 2463.13 synchronized GPU seconds (0.684 aggregate GPU-hours). Cached teacher prefixes are reused. The cost of collecting teacher targets is separate from numerical density fitting.

| arm | numerical fit s/anchor including initialization | resident single draw ms | batch-32 ms/draw |
|---|---:|---:|---:|
| iso_k1 | 0.0145 | 0.1217 | 0.0102 |
| dct_k1 | 0.0165 | 0.2749 | 0.0197 |
| iso_k8 | 0.7476 | 0.1205 | 0.0070 |
| dct_k8 | 0.7650 | 0.2748 | 0.0201 |

Continuation generation: 7201.49 synchronized aggregate GPU seconds (2.000 GPU-hours) for 64 images per method. From each cached x_1000, the teacher uses 1,000 score evaluations/image; the ancestral replacement uses 901; either density replacement uses 900, plus zero for its draw. All methods include the original 900-step suffix and final noise removal. GPU contention varied across shards, so these runtimes are measured workload costs, not a controlled speed benchmark. One isotropic suffix attempt was interrupted before its timing/output was persisted; the table includes the completed rerun and excludes that unmeasured interrupted work.

Final continuation scoring took 31.50 seconds. The sum of timed endpoint collection, continuation generation, and final scoring is 2.693 aggregate GPU-worker hours; this excludes checkpoint/model loading, preliminary feature extraction, and the interrupted attempt. Separate fit/draw timings are above.

Machine-readable tables: `per_anchor.csv`, `paired_per_anchor.csv`, `aggregate.csv`; `AUDIT.json` verifies source checkpoint/precision, unique bank seeds, nested data, fixed evaluation banks, matched restart indices, and matched suffix seeds. Focused verification: 27 tests passed, including bit-identical suffix checkpoint resumption with restored noise streams.

## Changed files

- `gmmd/experiments/pixel_jump_1000_1100.py`: resumable collection, four-arm fitting, evaluation, nested diagnostic, continuation, timing, audit, and reports.
- `gmmd/exp6/mle.py`: shared k-means++ restart indices and explicit near-empty handling, extending the existing learned-weight EM implementation.
- `configs/exp7_pixel_jump_1000_1100.toml`: exact experiment settings and seed namespaces.
- `run/exp7_pixel_jump_1000_1100.sh`: complete resumable commands with pilot gate.
- `tests/test_pixel_jump_1000_1100.py`: matched initialization, weighted density, indexing/branching, ancestral jump, and suffix-resume checks.

## Recommendation

Carry `dct_k1` into the next student experiment: it has the lowest aggregate held-out endpoint NLL. Its continuation FID is 115.28 versus 113.09 for K=1 isotropic. The continuation does not establish a DCT advantage: paired feature intervals include zero, and the small-sample FID favors isotropic. Choose K=1 DCT provisionally from endpoint fit, and retain K=1 isotropic as the next student's matched control. K=8 lowers DINO excess at n=16 but worsens held-out NLL substantially; it puts mass into memorized endpoint components and narrows the remaining components, which penalizes fresh noisy endpoints. Tweedie denoising and the DINO embedding suppress much of the high-frequency noise that dominates raw-pixel density, so DINO can improve while NLL degrades. SWD provides weaker evidence for extra components. DCT improves K=1 endpoint NLL on every anchor; the absolute NLL gain is small. Treat the continuation metrics as a small matched check (eight anchors, 64 images/method), and per-anchor fits as evidence about this transition approximation. The small endpoint banks and unconstrained full-image means limit what poor K=8 generalization says about the true number of conditional modes. No neural student was trained in this experiment.
