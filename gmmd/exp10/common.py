"""Shared protocol, paths, clocks, and atomic IO for Exp10."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5.grid import Interval, seed_of

REPO = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def cfg(name="exp10_pixel_late400_k1"):
    return load_config(name, {})


def out_dir(c):
    return REPO / c["output"]["dir"]


def source_root(c):
    return Path(c["sources"]["exp5_output"])


def c5cfg(c):
    return load_config(c["exp5"]["config"], {})


def split_id(split):
    return SPLITS.index(split)


def split_ids(c, split, pilot=False):
    key = f"pilot_{split}" if pilot else f"n_{split}"
    return list(range(int(c["splits"][key])))


def xT_seed(c, split, n):
    return int(c["splits"][f"{split}_base"]) + int(n)


def is_cached(c, split, n):
    return int(n) < int(c["splits"][f"cached_{split}"])


def source_anchor_path(c, split, n):
    return source_root(c) / "anchors" / split / f"traj{int(n):03d}.npz"


def anchor_path(c, split, n):
    return out_dir(c) / "anchors" / split / f"traj{int(n):03d}.npz"


def bank_path(c, split, n, j):
    return out_dir(c) / "banks" / split / f"traj{int(n):03d}_j{int(j):02d}.npz"


def stats_path(c, split, n, j):
    return out_dir(c) / "stats" / split / f"traj{int(n):03d}_j{int(j):02d}.npz"


def build_teacher(c, device="cuda"):
    return C5.build_teacher(c5cfg(c), device, tf32=False)


def late_intervals(teacher, c):
    N = int(teacher.sde.N)
    start, end, jump = (int(c["late"][k]) for k in ("step_start", "step_end", "jump"))
    if (N, start, end, jump) != (2000, 1600, 2000, 40):
        raise ValueError(f"expected N=2000 and [1600,2000) by 40, got {(N,start,end,jump)}")
    ds = teacher.sde.discrete_sigmas.detach().double().cpu().numpy()
    grid = teacher._grid
    ans = []
    for j, s0 in enumerate(range(start, end, jump)):
        s1 = s0 + jump
        terminal = s1 == N
        gend = N - 1 if terminal else s1
        t0, t1 = float(grid[s0]), float(grid[gend])
        sig0, sig1 = teacher.sigma(t0), teacher.sigma(t1)
        gap = sig0 ** 2 - sig1 ** 2
        ans.append(Interval(
            j=j, step_start=s0, step_end=s1, n_steps=jump, terminal=terminal,
            grid_end_state=gend, t_start=t0, t_end_state=t1,
            sigma_start=sig0, sigma_end_state=sig1, gap=gap,
            v_anc=(sig1 ** 2 * gap / sig0 ** 2),
            mean_gap=(sig0 ** 2 if terminal else gap),
            discrete_sigma_start=float(ds[N - 1 - s0]),
            discrete_sigma_end=(0.0 if terminal else float(ds[N - 1 - s1])),
        ))
    return ans


def load_source_state(c, split, n, boundary):
    with np.load(source_anchor_path(c, split, n)) as z:
        idx = np.flatnonzero(z["grid_index"] == int(boundary))
        if len(idx) != 1:
            raise RuntimeError(f"source {split}/{n} has no unique x_{boundary}")
        return np.asarray(z["states"][int(idx[0])], np.float32)


def load_anchor_states(c, split, n):
    with np.load(anchor_path(c, split, n)) as z:
        expected = np.arange(1600, 2000, 40)
        if not np.array_equal(z["boundary"], expected):
            raise RuntimeError(f"late anchor boundary mismatch for {split}/{n}")
        return np.asarray(z["states"], np.float32)


def branch_seed(c, split, n, j, r):
    return seed_of(int(c["collection"]["seed_namespace"]), split_id(split), int(n), int(j), int(r))


def late_traj_seed(c, split, n):
    return seed_of(int(c["collection"]["late_trajectory_seed_namespace"]),
                   split_id(split), int(n), xT_seed(c, split, n))


def sha256_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def _json_default(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, Path): return str(x)
    raise TypeError(type(x).__name__)


def dump(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n")
    os.replace(tmp, path)


def savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def claim(path):
    path = Path(path)
    try:
        path.mkdir(parents=True)
        return True
    except FileExistsError:
        return False


def release(path):
    try:
        Path(path).rmdir()
    except OSError:
        pass


def validate(c):
    if int(c["collection"]["n_branches"]) != 64:
        raise ValueError("fixed protocol requires 64 branches")
    if int(c["bands"]["n_radial"]) != 48:
        raise ValueError("fixed protocol requires 48 radial bands per channel")
    if int(c["student_late"]["n_components"]) != 1:
        raise ValueError("fixed protocol requires K=1")
    if c["late"]["terminal_target"] != "official_final_predictor_mean":
        raise ValueError("terminal target must preserve official noise removal")
