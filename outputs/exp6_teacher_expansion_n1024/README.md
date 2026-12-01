**Teacher expansion — authorized 3 November 2026**

Target: reuse the exact original 64 clean teacher images and generate 960 new
independent images, for 1,024 total. No original image, latent cache or GMM
result is overwritten. This expansion does not itself refit the GMM.

The same CelebA-HQ 256 EMA checkpoint is used with all 2,000 predictor-only
reverse-diffusion steps, final noise removal and fp32/TF32 disabled. Exp4's
CPU-seeded prior and prefix/segment/suffix CUDA streams are reused, with
boundaries 0/800/840/2000. The full-trajectory primitives were restored from
the existing pinned Exp5 branch, not replaced by a new sampler.

Original prior seeds: 1,000,000–1,000,063. New seeds: 1,000,064–1,001,023.
The first 4 new images are a full sampling/quality/timing pilot. They count
toward the final total and will not be sampled again. The remaining work is
15 disjoint 64-image shards, skipping already completed seeds. Each shard uses
one GPU; the submitted array will limit simultaneous tasks to two.

`protocol.json` pins the source bank/checkpoint hashes and sampler settings.
`samples/batch*.npz` contains uint8 NHWC final `images`, prior `seeds` and a
JSON provenance record. Sidecar JSON contains settings, timing, GPU, image
hashes and ranges; PNG grids permit visual checking. These are teacher outputs,
not VAE reconstructions or GMM draws.

Checkpoint files in `state/` preserve image states and every per-image RNG
state every 100 steps and at stage boundaries. Retrying the same shard with
the same batch size resumes unfinished trajectories and skips completed
images. Progress/ETA is in `progress/shard*.json`. Per-shard locks prevent two
jobs generating the same seed range concurrently. Completed batch NPZs are
immutable; do not delete them to restart a job.

```bash
PYTHONPATH=.runtime/vae-deps:. .venv/bin/python -m gmmd.experiments.teacher_expansion status
# Only if resuming a failed/missing shard; first inspect the saved job states:
sbatch --array=<missing_shard_indices>%2 run/exp6_teacher_generate.sbatch --batch 64
```

After all 960 new images complete, the CPU finalizer will validate seed
coverage, per-image hashes and image uniqueness, then write
`teacher_images_1024.npz` and `manifest.json`. The combined bank is NCHW,
with all 64 original images byte-identical at indices 0–63. A fixed seed
20261103 splits the newly generated images into fresh validation128/test128
and training704; the original 64 join training, giving train768/val128/test128.
The old bank and original 32/16/16 splits remain unchanged.

The next GMM experiment should reuse existing latent/features for matching
old image hashes, encode only new images, and use nested training subsets
with fixed fresh validation/test references. Generalize the original
64-image GMM driver explicitly before invoking it; do not overwrite baseline
results or assume more images alone make PCA/GMM quality satisfactory.

Full-sampling parity, per-image RNG batching and exact interruption/resume
were checked by `tests/test_teacher_expansion.py` on an analytic CPU teacher.
The H200 pilot job `21715354` completed successfully: 182.82 seconds for four
images (45.70 seconds/image), with all four images visually checked. The
68 available images have unique hashes. Original/new mean image contrast is
0.2500/0.2526 and mean absolute luminance gradient is 0.02493/0.02496. These
four-image checks validate the sampling implementation; they do not estimate
distributional image quality. See `pilot_audit.json`, `pilot_original_vs_new.png`
and `samples/batch1000064_1000067.png`.

Production array `21716092` submits shards 0–14 with concurrency two on
`h200_courant`. Shard 0 skips the four completed pilot images and generates
60; the other 14 shards generate 64 each. CPU finalizer `21716129` depends on
successful completion of the entire array. The original pending public-queue
pilot `21714746` was cancelled without starting or generating any images.
Both first production tasks (`21716179`/`21716180`) passed 100 steps and wrote
resumable checkpoints with no errors. Their initial rate projects about
40 minutes per shard; allow several hours plus queue delays for all shards.

The four-image pilot NPZ and grid are small versioned recovery inputs.
Production arrays, intermediate states and production grids remain local;
the final 1,024-image bank is not intended for ordinary Git storage.

```bash
squeue -j 21716092,21716129
sacct -j 21715354,21716092,21716129 --format=JobID,State,Elapsed,ExitCode
```

`execution.json` records a timestamped state snapshot; the status command and
per-shard progress files show subsequent progress. Completed counts must not
be inferred from the target or submitted job count. No completed trial should
be rerun just to regenerate a report.
