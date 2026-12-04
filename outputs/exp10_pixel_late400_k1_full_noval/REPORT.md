# Exp10 full late-400 K=1 DCT training (no validation)

> Generated-image and network-quality assessment: [QUALITY_REPORT.md](QUALITY_REPORT.md).

## Result

Completed **6,000** optimizer updates. The deliverable is the final EMA checkpoint:

`/tmp/gmmd-exp10-pixel-late400-k1/outputs/exp10_pixel_late400_k1_full_noval/student/full_noval_a0p0/ckpt_final.pt`

The two-interval pilot and 75% gate were intentionally bypassed. No validation or test banks were collected,
and there was no validation-based checkpoint selection.

## Training NLL by jump

| jump | interval | absolute train NLL/dim | KL above per-anchor MLE | mean term |
|---:|---|---:|---:|---:|
| 0 | 1600->1640 | -1.810992 | 0.007871 | 0.007928 |
| 1 | 1640->1680 | -2.017134 | 0.007875 | 0.007932 |
| 2 | 1680->1720 | -2.222557 | 0.007874 | 0.007932 |
| 3 | 1720->1760 | -2.427430 | 0.007873 | 0.007930 |
| 4 | 1760->1800 | -2.631673 | 0.007877 | 0.007934 |
| 5 | 1800->1840 | -2.835421 | 0.007873 | 0.007930 |
| 6 | 1840->1880 | -3.038696 | 0.007875 | 0.007932 |
| 7 | 1880->1920 | -3.241798 | 0.007881 | 0.007938 |
| 8 | 1920->1960 | -3.444812 | 0.007879 | 0.007935 |
| 9 | 1960->2000 | -4.341595 | 0.007541 | 0.007589 |

## Work

- Reused: 32 anchors, 16 branch banks, and 16 sufficient-stat records from the compatible pilot.
- Newly collected branch work: 624 banks and 1,597,440 teacher score examples.
- Newly reconstructed anchor work: 11,520 teacher score examples.
- Teacher GPU time recorded by synchronized stages: 65463.3 summed GPU-seconds.
- Training GPU time: 6506.2 seconds.
- Logical artifact size: 35.42 GiB.

## Integrity

All 40,960 branch seeds are unique; all endpoint and statistic arrays are finite; x1800 replay max error is 0.0; variance floor hits are 0.
The first nine targets are raw stochastic endpoints; j9 uses update-1999 `x_mean` and retains `raw_x` only for audit.
