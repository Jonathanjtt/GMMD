# Exp11 completed-result review — 2026-11-30

Current conclusion: conditional learning occurred, but these checkpoints are **not a successful quality-preserving accelerator**. All64 test grids and all16 validation grids (all four saved preview draws at both endpoints) were inspected. Many GMM outputs have substantial smoothing, double contours, color/texture artifacts and facial deformation. Native teacher outputs are substantially cleaner. No four-jump training is justified yet. This finding concerns this implementation and training run, not the viability of multi-GMM in general.

## Stage and scheduler evidence

All ten original jobs completed with exit0: readiness25133282; data collection25133344–25133347; neural training25133349/25133350; validation25133356; test25133358; audit/finalize25133361. Confirmed with squeue/sacct, execution manifests, stdout/stderr and actual artifacts. Test25133358 took2:39:05; it was not cancelled by the utilization warning. No original experiment job remains running. Test stderr contains optional xFormers warnings, not a failed generation.

- **Data collection:** 256 independent training roots ×8 reverse-teacher endpoints =2048 targets;64 validation roots ×8 =512 targets. Native800-step prefixes and384-step actual reverse-teacher continuations. Teacher frozen, no VQ or forward-noised endpoint substitutes. The320 saved data files match their collection hashes; all2560 branch seeds are unique in the original audit.
- **Train:** ordinary exact native-coordinate mixture NLL/D, full network gradients, width32/rank4; K1/K4 have909003/911244 parameters. Both ran10000 updates. Initialization uses training data only. Actual best checkpoints selected by full64-root validation NLL are step2000/3000, not the final step.
- **Validation:** all64 roots for likelihood/moments; first16 roots ×8 draws for endpoint DINO energy, with/without16 native steps. The gate compares a weak Gaussian reference and endpoint-specific projected images; passing it is permission for the registered test, not a certificate of acceleration.
- **Test:** locked64 independent root seeds, one complete output per method/root; native2000, localized-coarse teacher1616, K1, K4. No checkpoint or setting selected from these outputs. All800 prefix calls are charged; GMM +16-step repair +800-step suffix totals1616 teacher calls.
- **Diagnostic:** synthetic readiness is16×16, width8 and fresh targets; production initialization passes K1/K4, random-initialized K4 fails its density gap. It proves recoverability of that small synthetic task only. New cached-data review25166145 uses train/validation only, no teacher calls or fitting. New budget-control25166411 is a validation diagnostic, not training, test, or transition-data collection.

Original source hashes, frozen source copies and selected checkpoint hashes verified; six density/gradient/sampling/initialization/conditioning tests pass again. The original audit checks integrity, not generative quality.

## Full curves and selected checkpoints

|Metric|K1|K4|
|---|---:|---:|
|Selected update|2000|3000|
|Full training NLL/D|1.497151|1.496033|
|Full validation NLL/D|1.497397|1.497453|
|Validation Gaussian-reference NLL/D|1.575248|1.575248|
|Validation mean MSE, including finite-branch noise|0.163400|0.171563|
|Validation marginal variance ratio|1.00409|1.00898|
|Final10000-step train NLL/D|1.493921|1.493891|
|Final10000-step val NLL/D|1.497887|1.498184|

Both improve substantially from initialization, then improve train likelihood without improving validation. Simply extending the same fit is unsupported. The matched train/val curves are in `training_curves.png`, with values in `saved_metrics_review.json` and the original complete histories. Best/latest checkpoints were both loaded and evaluated in the new CPU review.

K4-minus-K1 validation NLL/D is+0.0000552, paired-root descriptive95% interval[-0.0000438,+0.0001507]. No demonstrated likelihood advantage for K4. Training the same backbone with four components does not establish four meaningful teacher transition modes.

## Conditional learning and a specific distribution failure

`conditional_diagnostic.json` analytically pools the model's full diagonal + low-rank + between-component covariance; compares to unbiased branch variance; and subtracts branch-mean estimation noise from mean MSE. It covers all256 train and64 validation roots. Per-root covariance estimates have only8 targets, so interpret aggregated effects, not individual-root ratios.

For the selected checkpoints, validation excess mean MSE is0.01828(K1)/0.02644(K4), compared with0.15163 for the normalization reference. This is about87.9%/82.6% removal of the reference mean-error estimate. Shuffling the state condition raises validation NLL/D from1.49740 to1.53158(K1), and1.49745 to1.52989(K4); mean MSE rises from0.16340/0.17156 to0.34149/0.34267. Thus the networks learned real input dependence and substantial conditional-mean information, not just an unconditional variance adjustment. This is not full conditional-density recovery.

|Spatial averaging window|K1 val variance / teacher|K4 val variance / teacher|
|---|---:|---:|
|1×1(native marginal)|1.004|1.009|
|16×16|0.350|0.675|
|64×64|0.329|1.730|
|256×256(global channel averages)|1.288|9.587|

These are means of conditional per-root ratios. Native-pixel variance is dominated by noise and looks calibrated, while structured variation is not. K1 misses intermediate/coarse spatial covariance. K4 adds variation but misallocates much of it to very broad color/brightness changes. The same failures occur on training roots:16×16 ratios0.355/0.684; global-color ratios1.276/9.665. They cannot be explained solely by new-root generalization. Latest10000-step checkpoints still show scale-dependent errors; neither selected nor last checkpoint establishes conditional distribution learning.

K4 is not simply reduced to one component: mean conditional effective component count is3.10, maximum weight averages0.464 and branch responsibility entropy is0.0175. Multiple occupied components do not demonstrate useful semantic modes. Component variation and low-rank covariance are uncalibrated in the relevant spatial projections.

**What is established:** these trained distributions have wrong conditional means/correlations at scales that affect generation; the native-dimensional scalar NLL and marginal variance gate miss this.16 teacher updates do not erase the errors, and even the final800-step teacher continuation leaves visible artifacts.

**What is not established:** adequacy of256 roots/8 branches; convergence to the best rank4 conditional-GMM solution; sufficiency of the small backbone; or a universal GMM capacity limit. Data, amortization, optimization and covariance-family effects are not causally separated by this pilot. Synthetic success at a smaller dimension does not settle them. Do not label the cause merely “not enough steps,” “not enough data,” or “GMM impossible.”

## K4 and16-step teacher continuation

Conditional DINO energy before→after repair: K1 0.65468→0.63818; K4 0.66538→0.63358. K4 improvement is−0.03180, root-bootstrap descriptive95% interval[−0.04585,−0.01808]. K1 improvement−0.01650 has interval[−0.03674,+0.00306]. These compare projected distributions at different noise endpoints with corresponding teacher references; they do not prove contraction against a common target. The final-image experiment does not separately ablate repair versus the remaining800-step continuation.

After repair K4-minus-K1 energy is−0.00461, interval[−0.04488,+0.03219]. Test cosine advantage+0.01011 has interval[−0.01497,+0.03470]; paired-root U-MMD² difference−0.00215 has interval[−0.01410,+0.00937]. No robust K4 advantage is established.

## Single-interval generated quality, diversity and time

|Method|Calls|Seconds/image|Paired DINO cosine|Original MMD²|DINO spread|
|---|---:|---:|---:|---:|---:|
|Native teacher|2000|66.467|1.000|reference|1.27148|
|Original localized-coarse baseline|1616|53.665|0.36870|0.25478|0.97209|
|K1 + teacher|1616 +1 student|53.679|0.47958|0.10406|1.23178|
|K4 + teacher|1616 +1 student|53.685|0.48969|0.10197|1.20067|

Native-relative speed is~1.238×, or19.24% lower latency. GMM incurs little additional latency over the same-budget baseline. Feature spread is~96.9%/94.4% of teacher for K1/K4, but global spread cannot certify conditional diversity or compensate for visibly poor samples.

All64 generated grids are represented without seed rejection in `test_contact_1.png`–`test_contact_8.png`; validation contact sheets include all four saved draws. Native outputs are much sharper and cleaner; many GMM outputs are blurred/doubled and deformed. The original baseline has severe colored speckle across the test set. Its1616 calls are800 native prefix +16 coarse steps over400 grid steps +800 native suffix: it concentrates the entire reduction into a stride25 bottleneck. This is not a representative demonstration that GMM beats every reasonable1616-call teacher schedule.

Original MMD uses a shared-prefix teacher sample and a standard independent-sample estimator. `saved_metrics_review.json` additionally excludes within-root cross pairs and uses root-paired bootstrap for descriptive uncertainty. This changes MMD² to0.25606/0.10656/0.10442 and does not change the conclusion. Shared prefixes and64 roots limit population interpretation.

## Necessary next work and decision boundaries

Budget-control25166411 completed0:0 in22:22, all16 roots and four groups saved.
All16 image comparisons were inspected; all group protocol hashes, finite images/features,
result completeness and frozen source hashes were verified. The distributed1616-call
teacher produces clear images without the original baseline's colored speckle;
both frozen GMMs retain substantial blur/doubling/deformation. Contact sheets are
`budget_validation/contact_group_1.png`–`contact_group_4.png`.

|Validation diagnostic metric|Distributed teacher1616|K1|K4|
|---|---:|---:|---:|
|DINO cosine to cached native reference|0.61828|0.48052|0.42349|
|Unbiased MMD²|−0.00935|0.09689|0.11303|
|DINO spread(native reference1.31423)|1.24790|1.19149|1.16090|

Negative unbiased MMD² is a finite-sample estimate near zero, not evidence of being
better than the reference. These16 exposed validation roots are exploratory, not a
fresh test. Timed tails are all~19.8 seconds/image with batches of4; cached native
reference work cannot be excluded from nominal end-to-end cost. This control does
not establish end-to-end latency equivalence. It does show that the original positive
comparison relied on a weak baseline: current learned jumps have no demonstrated
quality advantage over reasonably distributed same-budget teacher sampling.

1. Completed cached diagnostic25166145 establishes where learning fails without collecting or retraining anything.
2. Completed validation control25166411 is registered in `budget_validation/protocol.json`: same cached native800 prefix,816 reasonably distributed teacher steps over800→2000, maximum stride2. Frozen K1/K4 and a cached native-reference continuation were compared on16 existing validation roots, one final draw/root. This adds no test-driven tuning, new training targets, or inference sweep. Tail times are not full generation times: cached work is explicitly charged in nominal total budgets.
3. Do not start four-jump training from a positive relative gate alone. Before choosing a training change, use the completed covariance/mean review and the budget control to identify the failure that needs fixing. Any training control must isolate a stated factor, preserve initial checkpoints/data, use complete train/validation metrics, and assess conditional calibration rather than NLL alone. Root count, branch count and architecture/objective changes must not be confounded in one trial. Old test roots are an exposed benchmark now; future final model comparisons need fresh locked test roots.
4. Only after a single learned jump is adequately calibrated and preserves image quality, train the400-step four-block schedule with model-produced inputs represented in collection/training. Charge4 GMM +464 teacher calls, retain the final400 native teacher steps, and evaluate error accumulation against a reasonable equal-budget teacher. No such chain is currently trained or validated.

All original data, protocols, frozen sources, checkpoints and failed synthetic trials are preserved. New evidence lives in this sibling review directory; the original revision2 packet is unchanged.
