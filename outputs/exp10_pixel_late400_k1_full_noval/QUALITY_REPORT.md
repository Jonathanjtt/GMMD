# Exp10 neural-network and generated-image quality report

## Bottom line

The full K=1 DCT network is numerically healthy and fits its 640 training conditions consistently,
but its out-of-sample quality is not established: this run deliberately collected no validation or
test banks. The ten final EMA samples are sharp, diverse face images with no collapse, but a paired
control shows that training barely changes the strong teacher-EMA initialization. On the same ten
held-out x1600 prefixes and the same Gaussian stream, final versus initialized output has `54.04 dB`
PSNR, `0.000984` mean absolute RGB error on `[0,1]`, and exactly equal uint8 values in `75.2%` of
channels. The two grids are visually indistinguishable.

The defensible conclusion is therefore:

- **Network fit:** stable on the training targets; generalization unmeasured.
- **Image appearance:** good in this ten-image diagnostic, with one conspicuous occlusion/structure
  failure and a mild smoothness warning.
- **Effect of training:** no visible improvement over initialization in this paired sample.
- **Attribution:** most visible quality is inherited from the exact 1,600-step teacher prefix and
  strong initialization, not demonstrated to come from the 6,000-step student training.

## What was evaluated

The final sampler uses the exact teacher for predictor updates `[0,1600)`, then replaces the last
400 teacher updates by ten learned 40-update K=1 DCT Gaussian jumps. The sample set uses eight
cached test prefixes and two cached validation prefixes, all held out from the full run's 64-parent
training split. Each model receives the same ordered random-normal stream. The final checkpoint is
the step-6,000 EMA; the paired control is the corresponding step-0 initialization.

This removes 400 of 2,000 teacher score evaluations per image, but it does **not** make the entire
sampler a ten-forward generator. The recorded 24.9-second sampling time excludes the cached teacher
prefix and is not an end-to-end latency measurement.

## Neural-network quality

### Training fit

The full no-validation run completed all 6,000 optimizer updates over 64 parents, ten late
intervals, and 64 teacher branches per condition. It has 66.1M parameters and no finite-value,
seed, replay, or variance-floor failures. The aggregate training KL above the per-anchor MLE is
`0.007842` per dimension; interval means lie in the narrow range `0.007541--0.007881`.

| diagnostic | result | interpretation |
|---|---:|---|
| optimizer steps | 6,000 | completed as configured |
| training conditions | 640 | 64 parents x 10 intervals |
| branches per condition | 64 | fixed sufficient-statistic targets |
| aggregate KL above MLE | 0.007842/dim | low and finite, but training-only |
| by-jump KL range | 0.007541--0.007881/dim | no interval-specific optimization failure |
| validation/test banks | 0 / 0 | no full-run generalization estimate |

This supports an optimization/stability claim, not a held-out-quality claim. The earlier pilot is
useful context but is not a score for this larger model: with only eight training parents, it failed
the preregistered gate, recovering `32.6%` of the terminal j9 initialization-to-cross-fit NLL gap
for alpha=0. The follow-up diagnostic attributed the j4 oracle reversal to finite-sample mean
estimation and the j9 gap primarily to variance calibration. Increasing the full run to 64 training
parents may help, but the no-validation design does not measure whether it did.

### Did training visibly change the sampler?

| paired final-minus-init diagnostic, n=10 | value |
|---|---:|
| RGB MAE on `[0,1]` | 0.000984 |
| RGB RMSE on `[0,1]` | 0.001986 |
| PSNR | 54.04 dB |
| maximum channel difference | 0.01961 (5/255) |
| exactly equal uint8 channels | 75.19% |
| per-image PSNR range | 51.77--55.13 dB |

These are paired descriptive measurements, not perceptual-quality metrics. Their value is causal:
the input prefixes and random draws are held fixed, so they show that the learned parameter update
has very little effect on these outputs.

![Initialized EMA, final EMA, and 20x absolute difference for the first five paired prefixes](QUALITY_COMPARISON_FIRST5.png)

## Generated-image quality

![Ten final EMA samples](samples_final_ema_10/grid.png)

### Visual assessment

All ten outputs are recognizable, high-resolution face photographs. Identity, pose, hair, glasses,
teeth, and most face/background boundaries are coherent. The small set spans multiple genders,
poses, skin tones, hairstyles, expressions, and backgrounds; there is no obvious duplicate or
mode-collapse pattern.

The main visible failure is sample 9 (bottom row, fourth image): a large blurred foreground face or
occluder covers the right side, while the subject's upper-head/hair region has an implausible,
crown-like structure. Because the same feature appears in the initialized output, it is not caused
by the 6,000-step update. Several backgrounds and fine facial regions are also smoother than a
full-resolution teacher sample would ideally be, though the images remain convincing at normal
viewing size.

### Low-order image statistics

| set | n | mean intensity | contrast | Laplacian RMS detail |
|---|---:|---:|---:|---:|
| initialized EMA, paired prefixes | 10 | 0.41855 | 0.25692 | 0.07354 |
| final EMA, paired prefixes | 10 | 0.41854 | 0.25691 | 0.07275 |
| historical exact teacher | 1,024 | 0.41792 | 0.25745 | 0.08945 |

Final-sample intensity and contrast are within `0.3%` of the historical 1,024-image teacher means.
Laplacian RMS is `18.7%` lower, directionally consistent with smoother fine detail. The teacher row
is a different, much larger seed set, so this is a scale check rather than a paired hypothesis test.
The final and initialized rows are essentially identical, reinforcing that training did not alter
these appearance statistics.

## Evidence limits

No FID, precision, or recall is reported. Estimating those metrics from ten correlated prefixes
would be misleading, and visual selection cannot establish population quality. The sample prefixes
also already contain 80% of the exact teacher trajectory, so good global composition and identity
are partly inherited before the student is invoked. Finally, the full run has training NLL only;
its earlier held-out pilot used a smaller training set and cannot substitute for a full-run test.

The next conclusive evaluation should use at least 1,024 fresh, shared xT seeds and compare exact
teacher, initialized EMA, and final EMA under identical preprocessing. Report FID and precision /
recall with paired-bootstrap final-minus-init and final-minus-teacher intervals, plus synchronized
end-to-end latency. In parallel, collect held-out endpoint banks at all ten intervals to determine
whether the low training KL generalizes.

## Artifacts

- `QUALITY_METRICS.json`: machine-readable paired pixel and image-statistic results.
- `QUALITY_COMPARISON_FIRST5.png`: init/final/20x-difference visualization.
- `samples_final_ema_10/`: ten final PNGs, grid, seeds, checkpoint, and cost metadata.
- `samples_init_ema_10/`: matched initialization control.
- `RESULT.json` and `REPORT.md`: full-run training protocol and results.
- `../exp10_pixel_late400_k1/diagnostic_k1_dct/DIAGNOSTIC_REPORT.md`: held-out pilot
  mean/variance attribution.
