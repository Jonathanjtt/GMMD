# Exp13: bounded conditional-mean investigation

Completed review: `mean_training/REVIEW.md`. Both6000-update fits and validation
completed0:0. Selected proxy/branches steps2000/3000. Proxy validation native
excess mean MSE0.018276->0.010443(42.9% reduction), final MMD²0.096889->0.076926.
All conditional/final grids reviewed; images still mix faces and deform features;
same-budget teacher is cleaner. No quality-preserving accelerator obtained.
Sources/labels/selection/cached artifacts audited in `mean_training/review/`.
Next automated batch is Exp14 `batch2/`: empirical covariance fits, paired rank4/16
full fits, gated images and one automatic report. The mean remains fixed.

The offline score-derived raw bridge mean FAILED its frozen validation gate.
It is not a valid native-pixel mean target: validation excess mean MSE is
0.094811 versus original K1 0.018276. Preserve `probe_result.json` and its
protocol/sources/320 labels unchanged. Job25179863 completed0:0 in1:42.
This stage used one frozen teacher score on each cached256 train/64 val state;
it did not collect stochastic transitions, train a model or read test data.

The same diagnostic shows a specific useful component: at pool16, proxy excess
mean MSE is0.000646 versus original K1 0.015101. This motivates a NEW exploratory
mean-only control in `mean_training/`, separately registered after the raw failure.
It does not retroactively pass or change the failed raw-proxy protocol.

Let P average disjoint16x16 blocks and U lift each average back to its block.
The control uses mean=original+U(Plearned-Poriginal). It exactly preserves the
original high-frequency mean and full RGB diagonal-plus-rank4 covariance.
The empirical orthogonal identity is
MSE(hybrid,y)=MSE(original,y)+MSE(Pproxy,Py)-MSE(Poriginal,Py).
Measured proxy replacement would give native excess MSE0.003821,79% below
the original, without assuming the raw proxy is a true conditional mean.
This is a label feasibility calculation, NOT a trained model or generation result.

Two matched K1 mean networks start from the same Exp11 checkpoint and run6000
updates: actual independent teacher endpoint labels versus projected proxy labels.
Only pool16 mean squared error is optimized. The same roots, optimizer, architecture,
update budget and branch/root draws are used. Full256 train/64 validation roots,
all8 actual branches/root, are measured every1000 updates; validation actual native
mean MSE selects checkpoints, with initialization eligible. Both native and pool16
noise-corrected validation mean MSE must improve15% to permit generation.
The original high-frequency mean and covariance cannot adapt in this experiment.

Eligible models receive8-draw conditional validation at1184 and after16 native
teacher repair steps;16 final validation images continue through the same800 native
teacher suffix. Reuse cached original K1/K4 and native/reasonable1616-call teacher
comparisons with identical noise streams. Full generation still costs1616 teacher
calls and now TWO small student network forwards, one Gaussian draw. This is not
a final compressed accelerator. Inspect conditional distributions, images, DINO,
MMD, spread and timings; a mean-metric gain alone is not success.

No new transition trajectories, inference sweep, test reads or four-jump training.
Pool16 and the projected design were selected using already exposed validation
diagnostics; a final population claim needs a fresh locked test. Failures remain
recorded. Run `.venv/bin/python run/exp13_status.py`; job IDs are stored immediately
in `mean_training/submission.json`. Frozen training settings/sources/label hashes
are in `mean_training/protocol.json`.
