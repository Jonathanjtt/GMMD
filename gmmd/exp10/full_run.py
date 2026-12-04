"""Isolation, cache reuse, full-data audit, and reporting for the ungated late-400 run."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from gmmd.exp10 import common as C


def _source_output(c):
    p = Path(c["sources"]["pilot_output"])
    return p if p.is_absolute() else C.REPO / p


def _link_one(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.stat().st_size != dst.stat().st_size:
            raise RuntimeError(f"existing reuse target has wrong size: {dst}")
        return False
    os.link(src, dst)
    return True


def prepare(c):
    """Hard-link immutable compatible pilot training artifacts into the separate output."""
    C.validate(c)
    src, dst = _source_output(c), C.out_dir(c)
    if src.resolve() == dst.resolve():
        raise ValueError("full output must differ from pilot output")
    inv = json.loads((src / "INVENTORY.json").read_text())
    old = inv["config"]
    for path in (("late", "step_start"), ("late", "step_end"), ("late", "jump"),
                 ("late", "terminal_target"), ("collection", "n_branches"),
                 ("collection", "seed_namespace"), ("bands", "n_radial")):
        a, b = old, c
        for key in path:
            a, b = a[key], b[key]
        if a != b:
            raise RuntimeError(f"pilot reuse mismatch at {'.'.join(path)}: {a!r} != {b!r}")
    dst.mkdir(parents=True, exist_ok=True)
    reused = {"anchors": [], "banks": [], "stats": []}
    for kind in reused:
        root = src / kind / "train"
        if not root.exists():
            continue
        for p in sorted(root.iterdir()):
            if p.suffix not in (".npz", ".json"):
                continue
            q = dst / kind / "train" / p.name
            _link_one(p, q)
            if p.suffix == ".npz":
                reused[kind].append(p.stem)
    record = dict(source=str(src), destination=str(dst), method="hard links; source artifacts immutable",
                  compatible_protocol_verified=True, reused=reused,
                  reused_counts={k: len(v) for k, v in reused.items()},
                  pilot_report_sha256=C.sha256_array(np.frombuffer((src / "REPORT.md").read_bytes(), dtype=np.uint8)),
                  pilot_gate_sha256=C.sha256_array(np.frombuffer((src / "PILOT_GATE.json").read_bytes(), dtype=np.uint8)))
    C.dump(record, dst / "CACHE_REUSE.json")
    C.dump(dict(name=c["name"], output=str(dst), full_run=c["full_run"],
                protocol=dict(train_parents=64, jumps=10, branches_per_anchor=64,
                              teacher_prefix=[0, 1600], student_replacement=[1600, 2000],
                              jump_length=40, validation_collected=False,
                              gate_used=False, checkpoint_selection="final_ema")),
           dst / "FULL_RUN_PROTOCOL.json")
    print(json.dumps(record["reused_counts"], sort_keys=True))
    return record


def audit(c):
    """Read every training artifact and certify shapes, seeds, endpoints, and sufficient stats."""
    C.validate(c)
    root = C.out_dir(c)
    reuse = json.loads((root / "CACHE_REUSE.json").read_text())
    reused_banks = set(reuse["reused"]["banks"])
    reused_anchors = set(reuse["reused"]["anchors"])
    all_seeds, checkpoints = set(), set()
    branch_seconds = branch_nfe = new_bank_count = floor_hits = 0
    anchor_seconds = anchor_nfe = 0
    replay = []
    endpoint_counts = {"raw_state": 0, "x_mean": 0}

    for n in range(64):
        ap = C.anchor_path(c, "train", n)
        with np.load(ap) as z:
            states = np.asarray(z["states"], np.float32)
            boundary = np.asarray(z["boundary"])
        if states.shape != (10, 3, 256, 256) or not np.array_equal(boundary, np.arange(1600, 2000, 40)):
            raise RuntimeError(f"anchor shape/boundary mismatch: {ap}")
        if not np.isfinite(states).all():
            raise RuntimeError(f"nonfinite anchor: {ap}")
        am = json.loads(ap.with_suffix(".json").read_text())
        if am["replay_x1800_max_abs"] != 0.0:
            raise RuntimeError(f"x1800 replay mismatch: {ap}: {am['replay_x1800_max_abs']}")
        replay.append(float(am["replay_x1800_max_abs"]))
        if ap.stem not in reused_anchors:
            anchor_nfe += int(am["nfe"])
            anchor_seconds += float(am["seconds"])

        anchor_hashes = [C.sha256_array(states[j]) for j in range(10)]
        for j in range(10):
            bp = C.bank_path(c, "train", n, j)
            with np.load(bp) as z:
                x = np.asarray(z["x"], np.float32)
                seeds = np.asarray(z["seeds"], np.int64)
                raw_x = np.asarray(z["raw_x"], np.float32) if "raw_x" in z.files else None
            if x.shape != (64, 3, 256, 256) or seeds.shape != (64,) or not np.isfinite(x).all():
                raise RuntimeError(f"bank shape/finite mismatch: {bp}")
            expected = np.asarray([C.branch_seed(c, "train", n, j, r) for r in range(64)], np.int64)
            if not np.array_equal(seeds, expected) or len(np.unique(seeds)) != 64:
                raise RuntimeError(f"bank seed mismatch: {bp}")
            overlap = all_seeds.intersection(seeds.tolist())
            if overlap:
                raise RuntimeError(f"global branch seed collision: {bp}")
            all_seeds.update(seeds.tolist())
            bm = json.loads(bp.with_suffix(".json").read_text())
            if bm["signature"]["anchor_sha256"] != anchor_hashes[j]:
                raise RuntimeError(f"bank/anchor mismatch: {bp}")
            expected_target = "x_mean" if j == 9 else "raw_state"
            if bm["target"] != expected_target:
                raise RuntimeError(f"endpoint convention mismatch: {bp}")
            if (j == 9) != (raw_x is not None):
                raise RuntimeError(f"terminal raw-state retention mismatch: {bp}")
            if raw_x is not None and (raw_x.shape != x.shape or not np.isfinite(raw_x).all()):
                raise RuntimeError(f"terminal raw_x mismatch: {bp}")
            endpoint_counts[expected_target] += 1
            checkpoints.add(bm["signature"]["checkpoint"])
            if bp.stem not in reused_banks:
                new_bank_count += 1
                branch_nfe += int(bm["nfe"])
                branch_seconds += float(bm["seconds"])

            sp = C.stats_path(c, "train", n, j)
            with np.load(sp) as z:
                mean = np.asarray(z["mean"])
                lam = np.asarray(z["lam"])
            if mean.shape != (1, 3 * 256 * 256) or lam.shape != (1, 144):
                raise RuntimeError(f"stats shape mismatch: {sp}")
            if not np.isfinite(mean).all() or not np.isfinite(lam).all() or not (lam > 0).all():
                raise RuntimeError(f"invalid sufficient statistics: {sp}")
            sm = json.loads(sp.with_suffix(".json").read_text())
            if int(sm["n_endpoints"]) != 64 or int(sm["variance_mle_denominator"]) != 64:
                raise RuntimeError(f"stats denominator mismatch: {sp}")
            floor_hits += int(sm["floor_hits"])

    if len(all_seeds) != 64 * 10 * 64 or len(checkpoints) != 1:
        raise RuntimeError("global seed or teacher checkpoint audit failed")
    leftovers = [str(p) for p in (root / "banks" / "train").glob("*.pt")]
    locks = [str(p) for p in (root / "banks" / "train").glob("*.lock")]
    if leftovers or locks:
        raise RuntimeError(f"unfinished collection artifacts: {leftovers + locks}")
    result = dict(ok=True, anchors=64, banks=640, stats=640, unique_branch_seeds=len(all_seeds),
                  teacher_checkpoint_sha256=next(iter(checkpoints)), replay_x1800_max=max(replay),
                  endpoint_counts=endpoint_counts, variance_floor_hits=floor_hits,
                  cache_reuse=reuse["reused_counts"], new_anchor_score_examples=anchor_nfe,
                  new_anchor_gpu_seconds=anchor_seconds, new_bank_count=new_bank_count,
                  new_branch_score_examples=branch_nfe, new_branch_gpu_seconds=branch_seconds,
                  total_new_teacher_score_examples=anchor_nfe + branch_nfe,
                  validation_banks=0, test_banks=0)
    C.dump(result, root / "DATA_AUDIT.json")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def _apparent_bytes(root):
    return sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file())


def finalize(c):
    root = C.out_dir(c)
    audit_data = json.loads((root / "DATA_AUDIT.json").read_text())
    tag = c["full_run"]["tag"]
    summary_path = root / "student" / tag / "train_summary.json"
    train = json.loads(summary_path.read_text())
    if not train["completed"] or int(train["steps"]) != 6000:
        raise RuntimeError("training is not complete")
    result = dict(protocol=json.loads((root / "FULL_RUN_PROTOCOL.json").read_text()),
                  data=audit_data, training=train, artifact_bytes=_apparent_bytes(root),
                  final_checkpoint=train["final_checkpoint"])
    C.dump(result, root / "RESULT.json")
    lines = [
        "# Exp10 full late-400 K=1 DCT training (no validation)", "",
        "## Result", "",
        f"Completed **{train['steps']:,}** optimizer updates. The deliverable is the final EMA checkpoint:", "",
        f"`{train['final_checkpoint']}`", "",
        "The two-interval pilot and 75% gate were intentionally bypassed. No validation or test banks were collected,",
        "and there was no validation-based checkpoint selection.", "", "## Training NLL by jump", "",
        "| jump | interval | absolute train NLL/dim | KL above per-anchor MLE | mean term |", "|---:|---|---:|---:|---:|",
    ]
    for j in range(10):
        row = train["metrics"]["by_jump"][str(j)]
        lines.append(f"| {j} | {1600+40*j}->{1640+40*j} | {row['absolute_nll']:.6f} | {row['kl']:.6f} | {row['mean']:.6f} |")
    lines += ["", "## Work", "",
              f"- Reused: {audit_data['cache_reuse']['anchors']} anchors, {audit_data['cache_reuse']['banks']} branch banks, "
              f"and {audit_data['cache_reuse']['stats']} sufficient-stat records from the compatible pilot.",
              f"- Newly collected branch work: {audit_data['new_bank_count']} banks and "
              f"{audit_data['new_branch_score_examples']:,} teacher score examples.",
              f"- Newly reconstructed anchor work: {audit_data['new_anchor_score_examples']:,} teacher score examples.",
              f"- Teacher GPU time recorded by synchronized stages: "
              f"{audit_data['new_anchor_gpu_seconds'] + audit_data['new_branch_gpu_seconds']:.1f} summed GPU-seconds.",
              f"- Training GPU time: {train['training_seconds']:.1f} seconds.",
              f"- Logical artifact size: {result['artifact_bytes'] / 2**30:.2f} GiB.", "",
              "## Integrity", "",
              f"All {audit_data['unique_branch_seeds']:,} branch seeds are unique; all endpoint and statistic arrays are finite; "
              f"x1800 replay max error is {audit_data['replay_x1800_max']}; variance floor hits are {audit_data['variance_floor_hits']}.",
              "The first nine targets are raw stochastic endpoints; j9 uses update-1999 `x_mean` and retains `raw_x` only for audit.", ""]
    (root / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps(dict(report=str(root / "REPORT.md"), checkpoint=train["final_checkpoint"],
                          steps=train["steps"], artifact_bytes=result["artifact_bytes"]), indent=2))
    return result
