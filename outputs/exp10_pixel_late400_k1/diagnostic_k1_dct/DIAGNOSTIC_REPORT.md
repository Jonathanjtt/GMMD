# Exp10 K=1 DCT pilot: mean–covariance diagnostic

## Conclusion

The j4 cross-fit failure is a finite-sample **mean** failure against a strong teacher initialization,
not a DCT-variance failure. With the other parameter fixed, replacing the initialized mean by the
32-branch per-anchor mean costs `+0.01561` to `+0.01602` NLL/dimension, whereas replacing only the
variances costs `+0.00021` to `+0.00062`. Increasing the fixed-bank fit from 32 to 128 branches
reduces the per-anchor penalty monotonically, but the 128-branch fit is still worse than
initialization by `+0.003817` (`95%` parent-level t interval `[+0.003699,+0.003935]`).

At j9 the answer is the reverse: the frozen alpha=0 student's mean is better than the 32-branch
per-anchor mean, but its variances are too large. Replacing only its variances improves NLL by
`-0.02726`; replacing only its mean by the fit mean worsens NLL by `+0.01212`. Thus the student's
`0.01270` NLL/dimension gap to the original cross-fit comparator is entirely attributable to its
DCT band variances; its mean more than closes the gap.

## Protocol audit and reproduction

Each held-out parent has a cached 64-branch bank. The original comparator is rotating 32/32
cross-fit: branches `0:32` fit one Gaussian and score on `32:64`, then `32:64` fit a second Gaussian
and score on `0:32`. The effective fitting count is therefore **32**, not 64. The four held-out
parents are the uncertainty units; folds and branches are repeated measurements within a parent.

- j4 scores the native float32 raw stochastic state after predictor updates `[1760,1800)`; j9
  scores the separately returned update-1999 `x_mean`. The retained j9 `raw_x` is audit-only.
- All scores use native, unclipped teacher pixel units, an orthonormal per-channel 2-D DCT-II,
  48 radial bands per RGB channel (144 total), and absolute Gaussian NLL averaged over scoring
  branches and divided by `d = 3*256*256 = 196608`.
- Per-anchor means and band variances are closed-form MLEs. Variance uses denominator `n`, with no
  shrinkage or practical floor (only float64 `tiny`; no hits). The initialized mean is the exact
  teacher-EMA first-order Tweedie/coarse ancestral mean `x + g_j s_theta(x,t_j)`. Its variance is
  the per-band median of the eight training-parent 64-branch MLEs.
- Network variance is `lambda_ref * exp(6*tanh(delta/6))`, bounded by `exp(+-6)`. Held-out trained
  offsets are only `[-0.119,+0.100]` (alpha=0) and `[-0.102,+0.100]` (alpha=0.1), so no bound is active.

Recomputed NLLs agree with the immutable pilot JSON to at most `6.5e-6`. Original aggregate absolute
NLL/dimension is: j4 `init -2.635411`, `alpha=0 -2.635390`, `alpha=0.1 -2.635353`, cross-fit
`-2.619179`; j9 `init -4.354639`, `alpha=0 -4.360785`, `alpha=0.1 -4.358224`, cross-fit `-4.373489`.
The signed j4 fit-minus-init gap is **`+0.016232`** (fit is worse).

Per-parent paired deltas `(model - init)` in parent order 0--3 are:

- j4 alpha=0: `[-0.000045,-0.000072,+0.000064,+0.000134]`; alpha=0.1:
  `[-0.000038,-0.000068,+0.000067,+0.000268]`; fit:
  `[+0.016176,+0.016169,+0.016319,+0.016263]`.
- j9 alpha=0: `[-0.002679,-0.005398,-0.011271,-0.005236]`; alpha=0.1:
  `[-0.004419,-0.005654,-0.005604,+0.001337]`; fit:
  `[+0.005196,+0.006258,-0.045456,-0.041395]`.

## Cached four-way swaps

`logdet` and `residual` are the variance-dependent terms in
`NLL/d = 0.5 log(2*pi) + logdet + residual`; the omitted common constant is `0.918939`.
Mean RMSE is against the scoring-fold mean. Variance ratio is scoring-fold centered empirical
variance divided by predicted variance, coefficient-count weighted; one is calibrated. DINO excess
uses matched Gaussian noise with 16 model draws and 16/16 reference halves per fold.

| interval | mean | variances | NLL/dim | logdet | residual | mean RMSE | variance ratio | DINO excess |
|---|---|---|---:|---:|---:|---:|---:|---:|
| j4 | network (init) | network | -2.635410 | -4.057454 | 0.503105 | 0.003073 | 0.9747 | 0.01680 |
| j4 | fit | network | -2.619799 | -4.057454 | 0.518717 | 0.004334 | 0.9747 | 0.02322 |
| j4 | network (init) | fit | -2.635197 | -4.070346 | 0.516211 | 0.003073 | 1.0001 | 0.01392 |
| j4 | fit | fit | -2.619179 | -4.070346 | 0.532229 | 0.004334 | 1.0001 | 0.02043 |
| j9 | network (alpha=0) | network | -4.360792 | -5.709062 | 0.429332 | 0.000601 | 0.8295 | 0.33696 |
| j9 | fit | network | -4.348675 | -5.709062 | 0.441449 | 0.000808 | 0.8295 | 0.33766 |
| j9 | network (alpha=0) | fit | -4.388055 | -5.824624 | 0.517630 | 0.000601 | 1.0001 | 0.28068 |
| j9 | fit | fit | -4.373489 | -5.824624 | 0.532197 | 0.000808 | 1.0001 | 0.27952 |

Parent-level paired 95% t intervals make the j4 attribution unambiguous: mean swap at network
variance `+0.01561 [0.01532,0.01590]`, variance swap at network mean
`+0.000214 [0.000134,0.000293]`. At j9, mean swap at network variance is
`+0.01212 [0.00624,0.01799]`; variance swap at network mean is `-0.02726`, but its interval
`[-0.06829,+0.01377]` is wide because terminal variances differ greatly across only four parents.
The decomposition itself is direct: fit variance lowers j9 logdet by `-0.11556` and raises the
network-mean residual by `+0.08830`, netting `-0.02726`.

The largest j4 mean penalties occur consistently in radial bands 30--33 in all RGB channels. The
largest j9 variance gains occur mainly in bands 32--38 (strongest in channel 0, present across RGB).
Matched-draw DINO is directionally consistent: j4 fit means worsen excess (`0.01680 -> 0.02322`),
whereas j9 fit variances improve it (`0.33696 -> 0.28068`). This is secondary evidence because each
MMD set has only 16 images.

## j4 fixed-bank branch-count extension

For this follow-up, cached branches `0:32` are one fixed scoring bank for every row. Nested fitting
uses cached branches `32:64`, followed by new branches `64:160`. Thus every fit is disjoint from the
same score bank. Network rows are rescored on that bank.

| model / fit count | absolute NLL/dim | NLL minus init (95% parent t interval) | mean RMSE | variance ratio |
|---|---:|---:|---:|---:|
| initialized network | -2.635343 | 0 | 0.003069 | 0.9749 |
| trained alpha=0 | -2.635324 | +0.000019 [-0.000129,+0.000167] | 0.003069 | 0.9561 |
| trained alpha=0.1 | -2.635287 | +0.000056 [-0.000182,+0.000294] | 0.003068 | 0.9512 |
| fit n=8 | -2.559544 | +0.075799 [+0.075406,+0.076192] | 0.006848 | 1.1073 |
| fit n=16 | -2.601089 | +0.034254 [+0.033994,+0.034514] | 0.005307 | 1.0336 |
| fit n=32 | -2.619063 | +0.016280 [+0.016170,+0.016390] | 0.004334 | 1.0005 |
| fit n=64 | -2.627509 | +0.007834 [+0.007683,+0.007985] | 0.003749 | 0.9844 |
| fit n=96 | -2.630208 | +0.005135 [+0.004986,+0.005283] | 0.003534 | 0.9793 |
| fit n=128 | -2.631526 | +0.003817 [+0.003699,+0.003935] | 0.003423 | 0.9767 |

This is direct evidence that finite-sample mean estimation explains the original j4 reversal: the
fit improves monotonically as its mean RMSE falls, while its variance ratio has already converged
near the initialized model's value. It is also direct evidence that 128 branches are still
insufficient to beat the initialization on this scoring bank. It does not prove the population MLE
is worse: an exploratory `a + b/n` fit over n=32--128 predicts a remaining `+0.00167` penalty at 256
and a slightly negative asymptote, but that extrapolation is a hypothesis, not a measured result.

No 256 collection was made because the prespecified 128 result is not statistically inconclusive.
If later desired, extending 128 to 256 would add 128 branches per parent: 20,480 teacher score
examples, about 1,040 summed GPU-seconds (roughly 10 minutes on the same two-GPU allocation), and
0.375 GiB of raw endpoints. It would test the extrapolated convergence, not alter the 128 conclusion.

## Work and limitations

New work is isolated here: 384 j4 branches, 15,360 teacher score examples, 778.8 summed GPU-seconds,
and 768 extra j4 Tweedie score examples for matched-DINO features; j9 DINO required no teacher call.
The diagnostic directory is about 290 MiB. There was no student training, full-bank collection, or
end-to-end generation. The original `REPORT.md`, `PILOT_GATE.json`, banks, stats, and checkpoints
were not changed; their report/gate SHA-256 hashes remain `58f3a99c...` and `c77df346...`.

The main limitation is four held-out parents. Branch-level precision is high, but branch and fold
replicates are not independent; all intervals above use parent-level uncertainty with `df=3`.
Machine-readable per-parent/fold results are in `cached_swap_analysis.json`,
`matched_draw_dino.json`, and `j4_extension/sample_size_analysis.json`.
