# Pixel-space jump-length ablation: 30, 60 and 100 predictor updates

Same eight raw x_1000 teacher anchors; one separate closed-form K=1 MLE per anchor, length and covariance family. Each uses 16 fit endpoints and disjoint A/B evaluation banks of 32 each. Both arms share the same data, 32 model draws, teacher-only bandwidth and 256 SWD projections. DCT is the original orthonormal 48 radial bands per RGB channel (144 bands, no channel mixing); every mean retains all 196,608 pixel coordinates.

## Six-row summary

Equal-weight means over eight anchors. NLL is in raw-pixel nats/dim over all 64 held-out endpoints. Compare NLL between covariances at the same length; changing endpoint noise scales makes NLL across lengths unsuitable as the primary approximation-error measure.

| updates | covariance | target σ | held-out NLL | DINO MMD² | teacher MMD² | excess MMD² | SWD (teacher reference) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 30 | iso | 1.590447 | 1.274693 | 0.008234 | -0.000141 | 0.008375 | 0.139693 (0.132428) |
| 30 | dct | 1.590447 | 1.274721 | 0.007881 | -0.000141 | 0.008022 | 0.139701 (0.132428) |
| 60 | iso | 1.359447 | 1.399635 | 0.014717 | 0.002808 | 0.011909 | 0.176794 (0.167187) |
| 60 | dct | 1.359447 | 1.399651 | 0.013596 | 0.002808 | 0.010788 | 0.176897 (0.167187) |
| 100 | iso | 1.102773 | 1.365306 | 0.026815 | -0.000250 | 0.027066 | 0.215815 (0.178434) |
| 100 | dct | 1.102773 | 1.365277 | 0.022114 | -0.000250 | 0.022365 | 0.208806 (0.178434) |

[Comparison figure](jump_length_comparison.png) · [PDF](jump_length_comparison.pdf). Bars show 95% anchor-bootstrap intervals; covariance panels show paired DCT-minus-isotropic gaps.

Teacher-reference MMD² is the same-size unbiased U-statistic and may be slightly negative at finite sample size. Excess is model MMD² minus that reference. DINOv2 inputs are Tweedie-denoised at each endpoint's own time/continuous sigma using the original FP32, TF32-off pipeline; [0,1] clipping and feature normalization are unchanged.

## Exact teacher intervals and coupled streams

| updates | raw interval | target time | continuous target σ | discrete target σ |
|---:|---|---:|---:|---:|
| 30 | [1000,1030) | 0.484747529 | 1.590447307 | 1.590361238 |
| 60 | [1000,1060) | 0.469740182 | 1.359446883 | 1.359370947 |
| 100 | [1000,1100) | 0.449730366 | 1.102772832 | 1.102709174 |

Frozen EMA checkpoint SHA256 `3abcb7d219a80b9929e8b5a93b184fa55c428063c33a21000266741b091bd424`. The initial state is after exactly [0,1000) predictor updates. Each 80-branch rollout saves raw states after updates [1000,1030) and [1030,1060), retaining each CUDA generator's state between blocks. Original endpoint seeds are `seed_of(71000,anchor,pool_id,draw)` with fit=0, A=1, B=2. Model draws use `73000+1000*anchor+16`; MMD/SWD use `80000+anchor` at every length. The same random projections and model standard-normal streams are therefore also shared across lengths. Each length has its own teacher-only median bandwidth.

Original 100-step K=1 results reused at 8/8 anchors. Reuse checks cover the checkpoint, anchor bytes, original fit[:16], A/B bank hashes and seeds, count/settings compatibility, closed-form MLE, DCT layout, DINO weights and exact sampling/scoring source fingerprints. Copies are isolated in jump100; the original experiment is unchanged. The two-anchor n=64 diagnostic is excluded. Any failed reuse checks and regeneration reasons are in INVENTORY.json.

One fit stream, one A stream and one B stream per anchor were continued from x_1060 to x_1100 with their saved RNG states and compared to the original raw endpoints. AUDIT.json records maximum error and RMSE. The tolerance allows normal FP32 rounding from different score-network batch shapes; toy-teacher tests verify exact bitwise split/prefix equality.

## Paired differences and uncertainty

Left minus right; negative favors the left method for error metrics. All 95% intervals use 10,000 resamples of the eight anchors, with one common bootstrap index matrix for every comparison. Arms and lengths stay paired within each resampled anchor. Across-length NLL differences are deliberately omitted; covariance-advantage changes compare within-length NLL gaps.

| comparison | NLL difference | excess MMD² difference | SWD difference | SWD-gap difference |
|---|---:|---:|---:|---:|
| jump30_dct_minus_iso | +0.000027 [+0.000024, +0.000031] | -0.000353 [-0.000599, -0.000121] | +0.000007 [-0.000591, +0.000648] | — |
| jump60_dct_minus_iso | +0.000016 [+0.000011, +0.000021] | -0.001121 [-0.002716, +0.000260] | +0.000102 [-0.002166, +0.002680] | — |
| jump100_dct_minus_iso | -0.000029 [-0.000041, -0.000018] | -0.004701 [-0.008664, -0.000082] | -0.007009 [-0.012941, +0.000174] | — |
| iso_k1_30_minus_100 | — | -0.018691 [-0.026857, -0.012485] | -0.076122 [-0.081768, -0.069016] | -0.030116 [-0.039383, -0.021317] |
| dct_k1_30_minus_100 | — | -0.014343 [-0.020988, -0.007491] | -0.069105 [-0.079451, -0.057931] | -0.023099 [-0.034106, -0.011755] |
| iso_k1_60_minus_100 | — | -0.015157 [-0.019692, -0.010327] | -0.039021 [-0.046766, -0.030493] | -0.027774 [-0.037434, -0.016357] |
| dct_k1_60_minus_100 | — | -0.011577 [-0.016009, -0.007420] | -0.031910 [-0.041387, -0.022726] | -0.020662 [-0.028761, -0.012262] |
| iso_k1_60_minus_30 | — | +0.003534 [-0.003080, +0.009264] | +0.037101 [+0.029129, +0.044858] | +0.002342 [-0.011002, +0.013406] |
| dct_k1_60_minus_30 | — | +0.002766 [-0.002944, +0.007525] | +0.037196 [+0.030025, +0.044515] | +0.002437 [-0.009182, +0.011975] |
| covariance_advantage_change_60_minus_30 | -0.000011 [-0.000016, -0.000007] | -0.000768 [-0.002288, +0.000509] | +0.000095 [-0.002055, +0.002533] | — |
| covariance_advantage_change_100_minus_30 | -0.000057 [-0.000069, -0.000045] | -0.004348 [-0.008350, +0.000260] | -0.007016 [-0.013295, +0.000310] | — |

SWD-gap means model SWD minus same-length teacher-reference SWD. Its changes are an additional descriptive check: raw SWD changes across lengths also reflect changes in the endpoint feature distribution itself.

## Does 60 retain most of the local fit quality of 30?

The direct 60-minus-30 contrast answers the trade-off without comparing raw NLL at different noise levels:

- iso_k1: excess MMD² change +0.003534 [-0.003080, +0.009264]; SWD change +0.037101 [+0.029129, +0.044858]; SWD-gap change +0.002342 [-0.011002, +0.013406].
- dct_k1: excess MMD² change +0.002766 [-0.002944, +0.007525]; SWD change +0.037196 [+0.030025, +0.044515]; SWD-gap change +0.002437 [-0.009182, +0.011975].

As a descriptive measure of 'most', define the fraction of the 30-step improvement over the 100-step benchmark retained by 60 steps: `(excess_100 − excess_60)/(excess_100 − excess_30)`, using anchor means. The same paired bootstrap is used; values are not clipped to [0,100%].

- iso_k1: 81.1% retained [95% CI 59.4%, 123.0%].
- dct_k1: 80.7% retained [95% CI 56.3%, 135.7%].

No non-inferiority margin was specified, so an interval containing zero supports compatibility with similar quality at this sample size, not proof of equivalent quality. The report's continuation shortlist below weighs these measured changes against the twofold increase in teacher updates replaced.

## Is DCT consistently beneficial, and does its advantage grow?

- 30 updates: DCT−isotropic NLL +0.000027 [+0.000024, +0.000031]; excess MMD² -0.000353 [-0.000599, -0.000121]; SWD +0.000007 [-0.000591, +0.000648].
- 60 updates: DCT−isotropic NLL +0.000016 [+0.000011, +0.000021]; excess MMD² -0.001121 [-0.002716, +0.000260]; SWD +0.000102 [-0.002166, +0.002680].
- 100 updates: DCT−isotropic NLL -0.000029 [-0.000041, -0.000018]; excess MMD² -0.004701 [-0.008664, -0.000082]; SWD -0.007009 [-0.012941, +0.000174].

The covariance-advantage-change contrasts above test growth directly: negative means the DCT-minus-isotropic error gap becomes more favorable to DCT as the jump gets longer. Eight anchors provide limited power; consistency across NLL, excess MMD² and SWD is stronger evidence than any single point estimate.

## Decision and later continuation tests

60 steps is a plausible efficiency/quality compromise on these local endpoint metrics: its point estimates retain about 81% of the 30-step excess-MMD reduction relative to 100 steps, while replacing twice as many teacher updates. Both 60-minus-30 excess-MMD intervals include zero, and both shorter lengths improve over 100 with paired intervals excluding zero. This supports taking 60 forward, not a claim of equivalence to 30. Raw SWD grows at 60, but most of that increase is also present in the teacher-reference SWD; the SWD-gap contrasts make that distinction explicit.

DCT has its strongest joint support at 100 steps: lower held-out NLL on all eight anchors and lower mean excess MMD² with a paired interval below zero; the SWD difference remains uncertain. At 30 and 60, DCT worsens held-out NLL with intervals above zero. It gives a small excess-MMD benefit at 30, an uncertain benefit at 60, and no clear SWD advantage. Thus there is no covariance family that wins every metric at every length. The within-length NLL advantage moves toward DCT as length increases, with the change intervals excluding zero; the excess-MMD and SWD advantage-growth intervals still include zero.

Recommend a 60-step isotropic K=1 continuation test as the main new candidate, with a 30-step isotropic K=1 quality control. Keep the already-evaluated 100-step DCT K=1 result as the long-jump reference. If testing covariance downstream as well, add 60-step DCT as a secondary control rather than assuming its endpoint feature benefit will survive continuation. These are endpoint-fit recommendations; no new continuation or neural student was run.

## Per-anchor results

| anchor | updates | covariance | NLL | MMD² | teacher MMD² | excess | SWD | teacher SWD |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | 30 | dct | 1.272762 | -0.000561 | -0.003740 | 0.003178 | 0.160467 | 0.156397 |
| 0 | 30 | iso | 1.272740 | -0.000466 | -0.003740 | 0.003274 | 0.158836 | 0.156397 |
| 1 | 30 | dct | 1.275388 | -0.001459 | 0.002146 | -0.003605 | 0.108069 | 0.116357 |
| 1 | 30 | iso | 1.275367 | -0.001544 | 0.002146 | -0.003690 | 0.107461 | 0.116357 |
| 2 | 30 | dct | 1.273732 | 0.013550 | 0.006613 | 0.006938 | 0.190335 | 0.176719 |
| 2 | 30 | iso | 1.273699 | 0.014596 | 0.006613 | 0.007984 | 0.191686 | 0.176719 |
| 3 | 30 | dct | 1.274648 | 0.010825 | 0.008869 | 0.001956 | 0.141128 | 0.144087 |
| 3 | 30 | iso | 1.274627 | 0.011284 | 0.008869 | 0.002414 | 0.141628 | 0.144087 |
| 4 | 30 | dct | 1.275783 | 0.020191 | 0.000598 | 0.019593 | 0.100795 | 0.090136 |
| 4 | 30 | iso | 1.275757 | 0.020738 | 0.000598 | 0.020141 | 0.100210 | 0.090136 |
| 5 | 30 | dct | 1.274211 | 0.001180 | -0.006560 | 0.007740 | 0.136290 | 0.131900 |
| 5 | 30 | iso | 1.274173 | 0.001137 | -0.006560 | 0.007697 | 0.136449 | 0.131900 |
| 6 | 30 | dct | 1.276462 | 0.005424 | -0.000642 | 0.006066 | 0.126449 | 0.119524 |
| 6 | 30 | iso | 1.276433 | 0.005945 | -0.000642 | 0.006587 | 0.127347 | 0.119524 |
| 7 | 30 | dct | 1.274781 | 0.013900 | -0.008409 | 0.022309 | 0.154075 | 0.124303 |
| 7 | 30 | iso | 1.274752 | 0.014183 | -0.008409 | 0.022592 | 0.153931 | 0.124303 |
| 0 | 60 | dct | 1.396309 | 0.006019 | 0.002362 | 0.003657 | 0.195834 | 0.198272 |
| 0 | 60 | iso | 1.396305 | 0.005884 | 0.002362 | 0.003522 | 0.191382 | 0.198272 |
| 1 | 60 | dct | 1.401451 | 0.000453 | -0.001688 | 0.002141 | 0.130318 | 0.138042 |
| 1 | 60 | iso | 1.401438 | 0.001515 | -0.001688 | 0.003203 | 0.131718 | 0.138042 |
| 2 | 60 | dct | 1.397833 | 0.021282 | 0.002816 | 0.018466 | 0.246571 | 0.211879 |
| 2 | 60 | iso | 1.397825 | 0.021942 | 0.002816 | 0.019126 | 0.247402 | 0.211879 |
| 3 | 60 | dct | 1.399181 | 0.015737 | 0.012941 | 0.002796 | 0.183405 | 0.180969 |
| 3 | 60 | iso | 1.399165 | 0.017542 | 0.012941 | 0.004601 | 0.186424 | 0.180969 |
| 4 | 60 | dct | 1.401274 | 0.030477 | -0.001032 | 0.031509 | 0.139034 | 0.111171 |
| 4 | 60 | iso | 1.401253 | 0.036309 | -0.001032 | 0.037341 | 0.142544 | 0.111171 |
| 5 | 60 | dct | 1.398412 | 0.005934 | 0.012266 | -0.006332 | 0.161360 | 0.188487 |
| 5 | 60 | iso | 1.398391 | 0.004002 | 0.012266 | -0.008264 | 0.154817 | 0.188487 |
| 6 | 60 | dct | 1.403101 | 0.008557 | 0.000343 | 0.008214 | 0.158380 | 0.147054 |
| 6 | 60 | iso | 1.403080 | 0.010873 | 0.000343 | 0.010530 | 0.161795 | 0.147054 |
| 7 | 60 | dct | 1.399650 | 0.020308 | -0.005546 | 0.025854 | 0.200271 | 0.161620 |
| 7 | 60 | iso | 1.399625 | 0.019667 | -0.005546 | 0.025213 | 0.198272 | 0.161620 |
| 0 | 100 | dct | 1.360489 | 0.009325 | -0.002877 | 0.012202 | 0.215217 | 0.198923 |
| 0 | 100 | iso | 1.360541 | 0.015528 | -0.002877 | 0.018405 | 0.231723 | 0.198923 |
| 1 | 100 | dct | 1.367558 | 0.015274 | 0.000491 | 0.014783 | 0.182482 | 0.161842 |
| 1 | 100 | iso | 1.367588 | 0.019374 | 0.000491 | 0.018883 | 0.190767 | 0.161842 |
| 2 | 100 | dct | 1.362353 | 0.020287 | 0.001152 | 0.019135 | 0.262946 | 0.231964 |
| 2 | 100 | iso | 1.362405 | 0.021627 | 0.001152 | 0.020475 | 0.261744 | 0.231964 |
| 3 | 100 | dct | 1.364526 | 0.023086 | 0.010416 | 0.012670 | 0.215632 | 0.196613 |
| 3 | 100 | iso | 1.364563 | 0.027828 | 0.010416 | 0.017412 | 0.224436 | 0.196613 |
| 4 | 100 | dct | 1.367695 | 0.042723 | -0.006674 | 0.049397 | 0.172795 | 0.120316 |
| 4 | 100 | iso | 1.367704 | 0.057473 | -0.006674 | 0.064146 | 0.185738 | 0.120316 |
| 5 | 100 | dct | 1.363186 | 0.005383 | 0.001423 | 0.003960 | 0.175281 | 0.177563 |
| 5 | 100 | iso | 1.363221 | 0.014285 | 0.001423 | 0.012863 | 0.191900 | 0.177563 |
| 6 | 100 | dct | 1.370747 | 0.019489 | 0.001711 | 0.017778 | 0.195395 | 0.169021 |
| 6 | 100 | iso | 1.370756 | 0.025408 | 0.001711 | 0.023697 | 0.203421 | 0.169021 |
| 7 | 100 | dct | 1.365660 | 0.041348 | -0.007646 | 0.048994 | 0.250701 | 0.171229 |
| 7 | 100 | iso | 1.365671 | 0.032998 | -0.007646 | 0.040644 | 0.236792 | 0.171229 |

## Commands, saved artifacts and runtime

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -m gmmd.experiments.pixel_jump_1000_1100 --config exp7_pixel_jump_1000_1100 ablate
```

The run is resumable by anchor and saved rollout boundary. Individual stages are `ablate-inventory`, `ablate-banks --anchors ...`, `ablate-fit --anchors ...`, `ablate-evaluate --anchors ...`, and `ablate-summarize`. Separate GPU workers may process disjoint anchor sets after one inventory pass. No continuation or K=8 fitting is invoked.

Actual execution used an inventory pass and an anchor-0 pilot on GPU 0, followed by these two disjoint workers and the final CPU summary:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 bash run/exp7_jump_length_ablation.sh 2 4 6
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3 bash run/exp7_jump_length_ablation.sh 1 3 5 7
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m gmmd.experiments.pixel_jump_1000_1100 ablate-summarize
```

New rollout work: 38,400 score-network examples, 1296.33 synchronized GPU-worker seconds. Prefix verification: 960 examples, 146.73s. New scoring stages: 258.18s. Eight anchors × 80 branches × two new lengths yield 1,280 new saved endpoints; 640 original 100-step endpoints are reused when all compatibility checks pass. The 30-step snapshot comes from the same 60-step rollout, so it adds storage but no additional teacher updates.

`SUMMARY.json` and `summary.csv` contain aggregate results; `per_anchor.csv` and `paired_per_anchor.csv` contain the paired measurements. `INVENTORY.json` contains exact settings and reuse decisions; `AUDIT.json` certifies saved counts, seed coupling, prefix checks, exact 100-step metric reuse, and n=64 exclusion. The three `jumpXXX` directories contain raw banks, K=1 parameters, teacher features and per-anchor scores.

Implementation changes: the existing `gmmd/experiments/pixel_jump_1000_1100.py` and `configs/exp7_pixel_jump_1000_1100.toml` are extended; tests are added to `tests/test_pixel_jump_1000_1100.py`; `run/exp7_jump_length_ablation.sh` supports a complete serial run or disjoint-anchor GPU workers. Original experiment outputs are preserved.

Verification: 29 focused tests passed, including shared-prefix equality at all three targets, exact update counts, the unchanged metric fingerprint, weighted Gaussian likelihood, DCT covariance sampling, and exact checkpoint/noise-stream resumption. The saved artifact audit passes for all 24 anchor-length pairs and all eight 100-step replay checks.
