"""Resumable late-boundary construction, 64-way teacher branching, and K=1 sufficient statistics."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from gmmd import pipeline as P
from gmmd.exp5 import grid as G
from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.exp10 import common as C


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_inventory(c, device="cuda"):
    C.validate(c)
    teacher = C.build_teacher(c, device)
    parts = C.late_intervals(teacher, c)
    cached = {s: sum(C.is_cached(c, s, n) for n in C.split_ids(c, s)) for s in C.SPLITS}
    ntr = sum(len(C.split_ids(c, s)) for s in C.SPLITS)
    nbranches = int(c["collection"]["n_branches"])
    d = int(np.prod(teacher.image_shape))
    record = dict(
        question="replace predictor updates [1600,2000) with ten K=1 DCT Gaussian jumps",
        state_convention="boundary b is the raw state after updates [0,b); terminal b=2000 is the final predictor mean",
        intervals=[asdict(p) for p in parts], teacher=teacher.describe(), config=c,
        splits={s: C.split_ids(c, s) for s in C.SPLITS}, cached_x1600=cached,
        branch_score_examples=ntr * len(parts) * nbranches * 40,
        endpoint_bytes=ntr * len(parts) * nbranches * d * 4,
        terminal_note="update 1999 returns raw x and x_mean; x_mean is supervision and official output; raw x is audit-only",
    )
    C.dump(record, C.out_dir(c) / "INVENTORY.json")
    _log(f"inventory: {ntr} trajectories, {record['branch_score_examples']:,} branch examples")


def _source_group(c, split, ids):
    """Expand cached requests to the original batches, preserving exact x1800 replay."""
    out = set()
    for n in ids:
        if not C.is_cached(c, split, n):
            out.add(n)
        elif split == "train":
            a = (int(n) // 32) * 32
            out.update(range(a, min(a + 32, int(c["splits"]["cached_train"]))))
        else:
            out.update(range(int(c["splits"][f"cached_{split}"])))
    return sorted(out)


def _advance(gens, image_shape, n):
    """Advance the exact CUDA stream without materialising n discarded image tensors.

    CUDA Philox exposes its offset.  Measure the offset consumed by one image-shaped draw on the
    installed torch build, restore the starting offset, then jump by n identical calls.  The
    x1800 replay audit below verifies this optimization against the cached original trajectory.
    """
    with torch.no_grad():
        for g in gens.gens:
            start = g.get_offset()
            torch.randn(tuple(image_shape), generator=g, device=gens.device)
            stride = g.get_offset() - start
            if stride <= 0:
                raise RuntimeError("CUDA generator offset did not advance")
            g.set_offset(start + int(n) * stride)


def _save_anchor_group(c, teacher, split, ids, states, seconds, nfe, replay_error):
    boundaries = np.arange(1600, 2000, 40, dtype=np.int64)
    for k, n in enumerate(ids):
        p = C.anchor_path(c, split, n)
        C.savez(p, states=states[:, k].numpy(), boundary=boundaries)
        C.dump(dict(split=split, n=n, xT_seed=C.xT_seed(c, split, n),
                    source_cached=C.is_cached(c, split, n), trajectory_seed=int(G.seed_of(51, C.xT_seed(c, split, n))),
                    nfe=int(nfe // len(ids)), seconds=float(seconds / len(ids)),
                    replay_x1800_max_abs=None if replay_error is None else float(replay_error[k]),
                    hashes=[C.sha256_array(x.numpy()) for x in states[:, k]],
                    terminal_boundary_excluded=True), p.with_suffix(".json"))


def stage_anchors(c, split, requested, device="cuda"):
    ids = _source_group(c, split, requested or C.split_ids(c, split))
    pending = [n for n in ids if not C.anchor_path(c, split, n).exists()]
    if not pending:
        _log(f"anchors {split}: cached")
        return
    # Preserve original cached batching. New validation trajectories form their own group.
    groups = []
    cached = [n for n in pending if C.is_cached(c, split, n)]
    fresh = [n for n in pending if not C.is_cached(c, split, n)]
    if cached:
        if split == "train":
            for a in (0, 32):
                g = [n for n in cached if a <= n < a + 32]
                if g: groups.append(g)
        else:
            groups.append(cached)
    if fresh: groups.append(fresh)
    teacher = C.build_teacher(c, device)
    bs = int(C.c5cfg(c)["teacher"]["batch_size"])
    for grp in groups:
        seeds = [C.xT_seed(c, split, n) for n in grp]
        gens = G.SeededGenerators([G.seed_of(51, s) for s in seeds], device)
        t0, nfe = time.perf_counter(), 0
        if all(C.is_cached(c, split, n) for n in grp):
            x = torch.stack([torch.as_tensor(C.load_source_state(c, split, n, 1600)) for n in grp]).to(device)
            _advance(gens, teacher.image_shape, 1600)
        else:
            x = G.prior_from_seeds(teacher.image_shape, teacher.sde.sigma_max, seeds, device)
            x, _, nn = P.fine_steps(teacher, x, 0, 1600, gens, bs)
            nfe += nn
        states = [x.detach().cpu()]
        replay = None
        for target in range(1640, 2000, 40):
            x, _, nn = P.fine_steps(teacher, x, target - 40, target, gens, bs)
            nfe += nn
            states.append(x.detach().cpu())
            if target == 1800 and all(C.is_cached(c, split, n) for n in grp):
                src = torch.stack([torch.as_tensor(C.load_source_state(c, split, n, 1800)) for n in grp])
                replay = (states[-1] - src).abs().reshape(len(grp), -1).amax(1).numpy()
        states = torch.stack(states)
        _save_anchor_group(c, teacher, split, grp, states, time.perf_counter() - t0, nfe, replay)
        _log(f"anchors {split} {grp[0]}..{grp[-1]}: {nfe:,} examples; replay max {None if replay is None else replay.max():}")


def _branch_one(c, teacher, parts, split, n, j, device):
    path = C.bank_path(c, split, n, j)
    if path.exists():
        return
    lock = path.with_suffix(".lock")
    if not C.claim(lock):
        return
    try:
        R = int(c["collection"]["n_branches"])
        iv = parts[j]
        anchor = C.load_anchor_states(c, split, n)[j]
        seeds = [C.branch_seed(c, split, n, j, r) for r in range(R)]
        signature = dict(split=split, n=int(n), j=int(j), anchor_sha256=C.sha256_array(anchor), seeds=seeds,
                         interval=[iv.step_start, iv.step_end], terminal=iv.terminal,
                         checkpoint=teacher.info["checkpoint_sha256"])
        x = torch.as_tensor(anchor, device=device)[None].expand(R, *anchor.shape).contiguous()
        gens = G.SeededGenerators(seeds, device)
        cp = path.with_suffix(".pt")
        current, seconds, nfe, x_mean = iv.step_start, 0.0, 0, x
        if cp.exists():
            z = torch.load(cp, map_location="cpu", weights_only=True)
            if z["signature"] != signature:
                raise RuntimeError(f"checkpoint signature mismatch: {cp}")
            current, seconds, nfe = int(z["next_i"]), float(z["seconds"]), int(z["nfe"])
            x, x_mean = z["x"].to(device), z["x_mean"].to(device)
            for g, state in zip(gens.gens, z["generator_states"]): g.set_state(state)
        every = int(c["collection"]["checkpoint_every"])
        for target in range(current + every, iv.step_end + 1, every):
            with P.Timer(device) as tm:
                x, x_mean, nn = P.fine_steps(teacher, x, current, target, gens,
                                             int(C.c5cfg(c)["teacher"]["batch_size"]))
            current, seconds, nfe = target, seconds + tm.seconds, nfe + nn
            tmp = cp.with_suffix(".tmp.pt")
            torch.save(dict(signature=signature, next_i=current, x=x.detach().cpu(), x_mean=x_mean.detach().cpu(),
                            seconds=seconds, nfe=nfe, generator_states=[g.get_state() for g in gens.gens]), tmp)
            os.replace(tmp, cp)
        target = x_mean if iv.terminal else x
        arrays = dict(x=target.detach().cpu().numpy().astype(np.float32), seeds=np.asarray(seeds, np.int64))
        if iv.terminal and c["collection"]["retain_terminal_raw_state"]:
            arrays["raw_x"] = x.detach().cpu().numpy().astype(np.float32)
        C.savez(path, **arrays)
        C.dump(dict(signature=signature, nfe=nfe, seconds=seconds, target=("x_mean" if iv.terminal else "raw_state"),
                    target_sha256=C.sha256_array(arrays["x"]), raw_sha256=C.sha256_array(arrays["raw_x"]) if "raw_x" in arrays else None,
                    finite=bool(np.isfinite(arrays["x"]).all())), path.with_suffix(".json"))
        cp.unlink(missing_ok=True)
        _log(f"bank {split}/{n}/j{j}: {nfe:,} examples in {seconds:.1f}s")
    finally:
        C.release(lock)


def stage_banks(c, split, requested, intervals, device="cuda"):
    ids = requested or C.split_ids(c, split)
    js = intervals if intervals else list(range(10))
    missing_anchors = [n for n in ids if not C.anchor_path(c, split, n).exists()]
    if missing_anchors:
        raise FileNotFoundError(f"collect anchors first: {split} {missing_anchors}")
    teacher = C.build_teacher(c, device)
    parts = C.late_intervals(teacher, c)
    for n in ids:
        for j in js:
            _branch_one(c, teacher, parts, split, int(n), int(j), device)


def _stats_one(c, split, n, j, device):
    out = C.stats_path(c, split, n, j)
    if out.exists(): return
    with np.load(C.bank_path(c, split, n, j)) as z:
        x = np.asarray(z["x"], np.float32)
    X = torch.as_tensor(x, device=device).reshape(len(x), -1).double()
    basis = DC.DCTBasis(x.shape[1:], int(c["bands"]["n_radial"]), device=device, dtype=torch.float64)
    mean = X.mean(0, keepdim=True)
    coef = basis.fwd(X)
    _, lam = ML.fit_k1(coef, basis, unbiased=False)
    tiny = torch.finfo(torch.float64).tiny
    hits = int((lam < tiny).sum())
    lam = lam.clamp_min(tiny)
    C.savez(out, mean=mean.float().cpu().numpy(), lam=lam.cpu().numpy())
    C.dump(dict(split=split, n=n, j=j, n_endpoints=len(x), bank_sha256=C.sha256_array(x),
                mean_sha256=C.sha256_array(mean.float().cpu().numpy()), variance_mle_denominator=len(x),
                floor=float(tiny), floor_hits=hits, basis=basis.describe()), out.with_suffix(".json"))


def stage_stats(c, split, requested, intervals, device="cuda"):
    ids = requested or C.split_ids(c, split)
    js = intervals if intervals else list(range(10))
    for n in ids:
        for j in js:
            if not C.bank_path(c, split, n, j).exists():
                raise FileNotFoundError(C.bank_path(c, split, n, j))
            _stats_one(c, split, int(n), int(j), device)
