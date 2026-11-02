**Teacher cache search, continued 2 November 2026**

The clean unconditional bank available in this checkout remains **64 unique
teacher images**. No new teacher generation was performed. This search found
the original experiment machine and project path, which narrows the next
recovery step substantially.

Exp4's committed `outputs/exp4_interval_replacement/metrics_pilot.json`
records hostname **`atlas`**, an H200 NVL GPU, and the executable path
`/home/juntingwu/.gmmd/gmmd/experiments/interval_replacement.py`.
The later supplementary metrics also record `atlas`. Combined with Exp5's
configured relative teacher directory, the expected original cache is:

```text
atlas:/home/juntingwu/.gmmd/outputs/exp4_interval_replacement/generation/teacher/chunk000.npz
...
atlas:/home/juntingwu/.gmmd/outputs/exp4_interval_replacement/generation/teacher/chunk015.npz
```

The absolute cache location is inferred from the recorded project path and
relative config; its present existence on `atlas` has not been checked.
[Extracted provenance](original_host_provenance.json) pins the source commit
and records the evidence. `atlas` did not resolve through this cluster's DNS,
including a check outside the network sandbox. No SSH connection or remote
filesystem search was therefore possible through that hostname. The original
home directory is not mounted here.

The 16 tracked teacher JSON chunk records each document 64 images, totaling
**1,024** images. In the original generation code, the NPZs contain final
uint8 NHWC `images`, intermediate `x_s`, and `seeds`. Only `images` are the
clean teacher bank; `x_s` must not be substituted. Expected prior seeds are
1,000,000 through 1,001,023. The existing 64-image bank is the first chunk,
so recovering all chunks should yield **960 additional images**, after
checking seed and pixel duplicates.

Additional checks during this continuation:

- Rechecked the local configured location, scratch/home project trees,
  hidden `.gmmd` directory names, project runtime caches and archives,
  saved candidate inventories, worktrees, and project-related shell/session
  history. No larger clean teacher arrays were found.
- Searched all reachable Git object history for candidate teacher/chunk/Exp4/
  Exp5 NPZ/NPY/archive files: none. The checked-in ignore rules exclude raw
  output arrays. [Candidate result](git_raw_array_candidates.txt).
- Checked the public GitHub remote: the same `main`, Exp4 and Exp5 branch tips;
  no releases or release assets, and zero CI artifacts. No new remote data
  source was found.
- Inspected the original Exp4 figure generator. `grid_teacher_pilot.png`
  contains the same first 64 images and is bilinearly resized from 2048² to
  1024². It neither supplies additional seeds nor preserves original pixels.
  The existing full-resolution Exp5 mosaic remains the appropriate source.
- Larger local Exp1/Exp3 arrays remain conditional intermediate-state pools;
  their metadata was already saved in [cache_metadata.json](../cache_metadata.json).
  They were not added to the unconditional bank.

The next useful recovery action is obtaining a reachable address/mount for
`atlas`, or copying its original teacher chunk directory into a **new** local
directory. Preserve the current bank and all original chunks. Before using a
recovered bank, check `images` shape/dtype, seed uniqueness, chunk counts and
method metadata, then verify the known first 64 images. For a subsequent
comparison, keep already-inspected pilot images out of a fresh test split.
