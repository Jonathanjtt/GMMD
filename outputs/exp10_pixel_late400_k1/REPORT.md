# Exp10: final-400 K=1 DCT Gaussian jump student

## Decision

**Pilot gate: FAIL. Do not collect the full 64/8/8 × 10-interval bank or train the main student.**

Both loss arms improved held-out conditional means and DINOv2 discrepancy at the two pilot
intervals, but neither recovered the required 75% of the initialization-to-cross-fit-oracle NLL
gap at both intervals.  The full-bank runner remains guarded by `PILOT_GATE.json` and was not run.

## Frozen protocol

- Teacher: repository NCSN++ VE sampler, 2,000 predictor updates, fp32 teacher evaluation.
- Replacement: ten jumps `[1600,1640), ..., [1960,2000)` in RGB pixel space.
- Student: one shared time-conditioned K=1 network, teacher-EMA initialization,
  `mu = x + g_j h_theta`, and 144 input-conditioned DCT band variances
  `log lambda = log lambda_ref + 6 tanh(delta/6)` (48 radial bands per channel).
- Pilot intervals: j4 `[1760,1800)` and j9 `[1960,2000)`.
- Pilot splits: 8 train, 4 validation, 4 held-out test trajectories; every trajectory supplies
  both boundaries.
- Supervision: 64 independently seeded exact 40-update teacher branches per condition.
- Terminal supervision: update 1999's `x_mean`, the sampler's official noise-removed image.
  The stochastic post-update `x` is retained only as audit data; no extra terminal teacher call.
- Loss arms: exact sufficient-statistic Gaussian NLL/KL with mean auxiliary alpha in `{0, 0.1}`.
- Training: paired initialization and minibatch stream, batch 8, 3,000-step cap, EMA 0.999,
  validation every 250 steps, stop after four non-improving evaluations.

## Data integrity and teacher cost

Every saved bank has shape `(64, 3, 256, 256)`, 64 unique seeds, finite endpoints, and exactly
`64 * 40 = 2,560` teacher score examples.  Every DCT statistic has a full-image mean and 144
strictly positive float64 MLE variances with denominator 64; there were zero variance-floor hits.
The x1800 replay audit was bitwise exact (`max_abs_error = 0.0`).

| work | conditions/calls | teacher score examples |
|---|---:|---:|
| train branch banks | 16 × 2,560 | 40,960 |
| validation branch banks | 8 × 2,560 | 20,480 |
| held-out test branch banks | 8 × 2,560 | 20,480 |
| anchor continuation x1600→x1960 | 44 trajectories × 360 | 15,840 |
| evaluation Tweedie features at j4 | 2 arms × 4 conditions × 128 images | 1,024 |
| **new pilot total** |  | **98,784** |

The x1600 states for all pilot trajectories came from the existing Exp5 cache, so no new
0→1600 prefix calls were needed.  The cached x1800 states supplied the exact replay audit.
The 1000→1100 endpoint banks were not transition-compatible and were not reused.

Branch collection took 2,261.7 s (train), 900.0 s (validation), and 819.3 s (test), summed over
the two GPUs.  The completed output occupies 6.1 GiB across 233 files.

## Training

| arm | best step | best validation KL/pixel | train wall time | parameters |
|---|---:|---:|---:|---:|
| alpha = 0 | 2,750 | 0.0159077 | 5,010.5 s | 66,076,709 |
| alpha = 0.1 | 2,500 | 0.0158894 | 3,826.1 s | 66,076,709 |

The two arms had identical initialization metrics and matched minibatch order.  Alpha 0.1 was
slightly better at every matched validation checkpoint, but held-out gate metrics—not validation
KL—determine scale-up.

## Held-out single-jump results

NLL is per RGB pixel dimension; lower is better.  Mean error is the DCT target-variance-normalized
mean loss.  DINO is excess MMD squared above the teacher-vs-teacher floor; lower is better.

### j4: 1760→1800

The 32/32 cross-fit oracle NLL (`-2.619179`) was worse than initialization (`-2.635411`).  Hence
there is no positive init→oracle gap to recover, and the recovery check is deliberately undefined
and failing.

| arm | student NLL | mean error init→student | DINO excess init→student | gap check |
|---|---:|---:|---:|---|
| alpha = 0 | -2.635390 | 0.016009→0.016004 | 0.015121→0.011659 | fail: gap undefined |
| alpha = 0.1 | -2.635353 | 0.016009→0.015988 | 0.015121→0.012145 | fail: gap undefined |

Both students are fractionally worse than initialization in NLL at j4 despite passing the mean
and DINO checks.  The cross-fit result also shows that a 32-branch fit half cannot reliably improve
on the teacher initialization in this high-dimensional conditional at this boundary.

### j9: 1960→2000

Initialization NLL is `-4.354639`; cross-fit oracle NLL is `-4.373489`.

| arm | student NLL | oracle-gap recovery | mean error init→student | DINO excess init→student |
|---|---:|---:|---:|---:|
| alpha = 0 | -4.360785 | **32.6%** | 0.025401→0.019237 | 0.351407→0.323724 |
| alpha = 0.1 | -4.358224 | **19.0%** | 0.025401→0.018812 | 0.351407→0.325545 |

Alpha 0.1 gives the better conditional mean, consistent with the earlier finding that mean
estimation drove most of the branch-count benefit.  Alpha 0 gives substantially better total NLL,
showing that the auxiliary mean term trades against the learned covariance enough to reduce
overall density recovery.  Neither is close to the preregistered 75% threshold.

## Gate checks

| arm | j4 NLL gap | j4 mean | j4 DINO | j9 NLL gap | j9 mean | j9 DINO | pass |
|---|---|---|---|---|---|---|---|
| alpha = 0 | fail | pass | pass | fail (32.6%) | pass | pass | **no** |
| alpha = 0.1 | fail | pass | pass | fail (19.0%) | pass | pass | **no** |

Formal artifact: `PILOT_GATE.json` (`passed=false`, `selected=null`).

## Interpretation and next decision

The result does not justify scaling the current 64-branch, teacher-state-only design to all ten
late intervals.  There are two distinct limitations:

1. The 32/32 cross-fit oracle is not a usable positive target at j4, so more held-out branches or
   a prespecified shrinkage/cross-condition oracle is needed to measure recovery there.
2. At the terminal jump, where the oracle gap is well-defined, the neural student recovers only
   19–33% of it.  This is an amortization/covariance-learning problem, not merely a DINO failure.

A next experiment should be chosen explicitly before more teacher work.  The most diagnostic
option is to increase branches on these same held-out pilot conditions (for example 128 or 256)
and refit the cross-fit oracle without changing the trained students.  If the terminal recovery
remains low, the next change should target the student objective/architecture or student-generated
states rather than collecting the full ten-interval bank.

## Verification

- Relevant regression suite: `41 passed, 1 skipped`.
- Focused Exp10 suite after final changes: included in the regression result.
- Scripts: `bash -n` clean.
- Patches: `git diff --check` clean.
- Gate and both evaluation reports parse as strict JSON (undefined ratios are `null`).
- Work was isolated on branch `exp10-pixel-late400-k1` in
  `/tmp/gmmd-exp10-pixel-late400-k1`; dirty root source-worktree files were not modified.
