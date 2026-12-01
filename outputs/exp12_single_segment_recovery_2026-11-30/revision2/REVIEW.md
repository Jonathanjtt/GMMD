# Completed Exp12 review — 2026-11-30

No useful single-segment accelerator was obtained. All7 current-revision jobs completed0:0: empirical check25170406(5:42), four6000-update fits25170407–25170410(8:11/10:42/13:51/17:15), validation25170411(10:18), CPU audit25170739(0:33). Queue was empty at review. No transition recollection, test reads or four-jump training occurred. All selected checkpoints, complete train/val curves and frozen sources passed the integrity audit.

## Full-data training result

Both objective arms select minimum full64-root validation composite score with their initial checkpoint eligible. All logged train metrics cover256 roots×8 endpoints; validation64×8. New training starts from the same per-K Exp11 best weights, resetting AdamW. Architecture, covariance rank4, data, batches, draws and budget match within each K. The objective is the sole training intervention; selection differs from original Exp11 but is identical between the paired arms.

|Selected model|Additional step|Val native NLL/D|Val composite|Val excess mean MSE|Val pooled calibration error|Generation gate|
|---|---:|---:|---:|---:|---:|---|
|Initial K1|0|1.497397|3.51925|0.018276|0.84304|reference|
|Native K1|3000|1.497682|2.72239|0.017660|0.78547|fail|
|Composite K1|5000|1.580201|0.85755|0.018061|0.71945|fail|
|Initial K4|0|1.497453|3.28291|0.026439|1.04592|reference|
|Native K4|6000|1.497753|2.64051|0.025250|0.82455|pass|
|Composite K4|5000|1.498047|0.72977|0.053941|1.06157|fail|

Excess mean error subtracts empirical branch variance/8; on training roots this is descriptive because the predictor was fitted to those same samples. On validation roots it remains a finite-target, checkpoint-selected diagnostic. It is not an exact population risk.

The fixed4-training-root fit passed, but its empirical success did not establish full-data distribution recovery. Composite K1 improves large-area means while worsening native NLL by0.0828, beyond the frozen0.02 allowance. Its pooled conditional variance ratios at16/64/256 are2.25/1.22/3.35: calibration is still wrong. Composite K4 preserves native likelihood but its native-coordinate mean error increases on TRAIN and VAL; final-step val excess error reaches0.08596, vs0.02644 initially. At the selected step it is0.05394;16/64/256 variance ratios3.34/1.72/4.63. Lower composite score alone therefore did not establish correct means, covariance or a useful mixture.

These are actual training failures, not a missing scheduler job or crashed evaluation. The density/gradient/projection tests pass; no software-arithmetic failure is shown by these results. A scalar objective permits tradeoffs among scales/components that are unacceptable for the intended predictive distribution. This does not prove that every weighting, optimizer, backbone, data budget or GMM covariance family fails. Do not launch another objective-weight sweep without isolating the unresolved mean/covariance issue.

## Conditional and final-image validation

Only native-K4 met the frozen generation gate. The two composite models and native-K1 were not generated; their image quality was **not measured**. Do not assert that their ungenerated images were observed to be worse.

All16 conditional grids at both endpoints/all4 saved preview branches, and all16 final grids, were inspected. Native-K4 still has smoothing, double contours and facial artifacts, similar to the frozen initial GMMs. Native teacher and distributed same-budget teacher are substantially cleaner. Contact sheets and complete curves are in `review/`.

|Validation metric|Initial K4|Native-K4 continuation|Reasonable teacher1616|
|---|---:|---:|---:|
|Conditional DINO energy after16 native steps|0.63233|0.63168|not evaluated conditionally here|
|Final DINO MMD²|0.11303|0.11187|−0.00935(near-zero finite-sample estimate)|
|Final paired DINO cosine|0.42349|0.43798|0.61828|
|Final DINO spread|1.16090|1.15385|1.24790|

Conditional-energy difference after repair is−0.00065 with root-bootstrap descriptive95% interval[−0.03013,+0.03225]. Final cosine difference+0.01449 has interval[−0.01977,+0.04521]. No convincing improvement over the initial K4; no same-budget quality advantage. These are16 already-exposed validation roots,not a fresh population test. Same-budget teacher reference images were cached; cross-job tail times cannot establish latency differences.

## Next justified step

First isolate mean learning from covariance/mode compensation. A bounded Exp13 probe uses the SAME320 cached states, one frozen teacher score evaluation each, to construct an unclipped VE-bridge/Tweedie mean proxy. It is an offline label diagnostic, not a replacement for measured stochastic transition targets, not an inference change and not an accelerator. For this learned-score finite-step sampler the proxy is not assumed exact: compare its mean error against the existing8 independent teacher endpoints/root. If it is substantially better than the current K1 on all64 validation roots, a matched mean-only learning control is justified. Otherwise retain the negative result and do not use the proxy as ground truth.

The next question is whether a better conditional mean can be learned with the existing inputs/data/network, before allowing covariance to hide mean errors. Data sufficiency, conditional-network capacity and covariance expressivity remain unresolved; this experiment does not establish a universal multi-GMM limit. All original data, frozen protocols/sources, checkpoints and failed runs remain intact.
