"""exp6 pilot aggregation: per-interval tables, budget curves, paired cluster-bootstrap contrasts,
the predeclared selection rule and the Gate L / G checks (``outputs/exp6_dct_fisher/preregistration.md``).

    python -m gmmd.exp6.run report --split val [--tag pilot]

Inference unit: the TRAJECTORY.  The ten conditions of one trajectory are its successive interval
start states, so they are not independent; every contrast is first averaged within a trajectory
over the intervals of a block (equal interval weights) and the trajectory means are resampled with
replacement (cluster bootstrap, ``n_boot`` resamples, percentile 95 % interval).  With 4
trajectories per set the interval is crude; per-trajectory values and per-condition sign counts are
always reported next to it.
"""

from __future__ import annotations

import json

import numpy as np

from gmmd.exp5 import common as C5
from gmmd.exp6 import common as C
from gmmd.exp6.evaluate import eval_path

BLOCKS = dict(early=(0, 1, 2), mid=(3, 4, 5), late=(6, 7, 8), primary=(6, 7, 8), exact=tuple(range(9)))

METRICS = {
    "nll": lambda r: r.get("nll"),
    "nll_j9_surrogate": lambda r: r.get("nll_j9_surrogate"),
    "dino_excess": lambda r: r.get("stage_a", {}).get("dinov2", {}).get("excess"),
    "pixel_excess": lambda r: r.get("stage_a", {}).get("pixel", {}).get("excess"),
    "pixel_dispersion_ratio": lambda r: (r["stage_a"]["pixel"]["dispersion_model"] / r["stage_a"]["pixel"]["dispersion_ref"]
                                         if "stage_a" in r else None),
    "bias2_over_tau": lambda r: r.get("bias2_over_tau"),
    "band_total": lambda r: r.get("band_summary", {}).get("total"),
    "band_log_rms": lambda r: r.get("band_summary", {}).get("log_rms"),
    "band_low": lambda r: r.get("band_summary", {}).get("low"),
    "band_mid": lambda r: r.get("band_summary", {}).get("mid"),
    "band_high": lambda r: r.get("band_summary", {}).get("high"),
    "contrast_ratio": lambda r: r.get("detail", {}).get("contrast_ratio"),
    "laplacian_ratio": lambda r: r.get("detail", {}).get("laplacian_ratio"),
    "overshoot": lambda r: r.get("detail", {}).get("overshoot"),
    "overshoot_teacher": lambda r: r.get("detail", {}).get("overshoot_teacher"),
    "finite": lambda r: (float(r.get("detail", {}).get("finite", True))
                         * float(r.get("source", {}).get("stopped_early") in (None, "None"))),
}


def load(cfg, split, spec, trajs, js=range(10)):
    out = {}
    for n in trajs:
        for j in js:
            p = eval_path(cfg, split, spec, n, j)
            if p.exists():
                out[(n, j)] = json.loads(p.read_text())
    return out


def values(recs, metric):
    f = METRICS[metric]
    return {k: f(r) for k, r in recs.items() if f(r) is not None}


def cluster_contrast(vx, vy, trajs, js, n_boot=10000, seed=0):
    """Paired contrast mean_J (x - y): per-trajectory block means, cluster bootstrap over trajectories."""
    per_traj, signs = [], []
    for n in trajs:
        ds = [vx[(n, j)] - vy[(n, j)] for j in js if (n, j) in vx and (n, j) in vy]
        if len(ds) != len(js):
            return None
        per_traj.append(float(np.mean(ds)))
        signs += ds
    per_traj = np.asarray(per_traj)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_traj), size=(int(n_boot), len(per_traj)))
    boots = per_traj[idx].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(estimate=float(per_traj.mean()), ci95=[float(lo), float(hi)], per_trajectory=per_traj.tolist(),
                n_trajectories=len(per_traj), n_conditions=len(signs), n_negative=int(np.sum(np.asarray(signs) < 0)),
                n_positive=int(np.sum(np.asarray(signs) > 0)))


def interval_table(recs_by_spec, metric):
    """{spec: {j: mean over trajectories}}."""
    out = {}
    for spec, recs in recs_by_spec.items():
        v = values(recs, metric)
        out[spec] = {j: float(np.mean([x for (n, jj), x in v.items() if jj == j]))
                     for j in sorted({jj for (_, jj) in v})}
    return out


def select_c(cfg, recs_by_spec, candidates, trajs, n_boot):
    """Predeclared selection among C (config, snapshot): the lowest mean held-out NLL over j0-j8
    (equal weights), then the SMALLEST oracle budget whose paired cluster-bootstrap 95 % CI of
    (its j0-j8 mean NLL - the best's) has lower bound <= 0; ties in budget -> the larger step."""
    js = BLOCKS["exact"]
    means = {}
    for s in candidates:
        v = values(recs_by_spec[s], "nll")
        if all((n, j) in v for n in trajs for j in js):
            means[s] = float(np.mean([v[(n, j)] for n in trajs for j in js]))
    if not means:
        return None
    best = min(means, key=means.get)
    vb = values(recs_by_spec[best], "nll")

    def budget(s):
        name, it = s.split(":", 1)[1].split("@")
        step = float(name.split("_h")[1].replace("p", "."))
        return (int(it), -step)
    ok = []
    for s in sorted(means, key=budget):
        c = cluster_contrast(values(recs_by_spec[s], "nll"), vb, trajs, js, n_boot)
        if c is not None and c["ci95"][0] <= 0:
            ok.append((s, c))
    sel = ok[0][0] if ok else best
    return dict(best=best, best_mean_nll=means[best], selected=sel, mean_nll=means,
                rule="lowest j0-j8 mean NLL, then smallest budget not significantly worse (CI lower bound <= 0)")


def stage_report(cfg, a):
    c5 = C.cfg5(cfg)
    pr = cfg["pilot"]
    split = a.split
    trajs = a.trajs if a.trajs else ([int(t) for t in pr["confirm_trajs"]] if split == "test" else
                                     [n for n, _ in C5.split_seeds(c5, split)])
    specs = list(a.specs) if a.specs else list(pr["report_specs"])
    recs = {s: load(cfg, split, s, trajs) for s in specs}
    nb = int(pr["n_boot"])
    out = dict(split=split, trajectories=trajs, specs=specs, n_conditions={s: len(r) for s, r in recs.items()},
               tables={m: interval_table(recs, m) for m in METRICS})
    A = pr["baseline_spec"]
    contrasts = {}
    for s in specs:
        if s == A or not recs.get(s):
            continue
        row = {}
        for b, js in BLOCKS.items():
            for m in ("nll", "dino_excess", "pixel_excess", "bias2_over_tau", "band_log_rms", "contrast_ratio",
                      "laplacian_ratio", "overshoot"):
                c = cluster_contrast(values(recs[s], m), values(recs[A], m), trajs, js, nb)
                if c is not None:
                    row[f"{b}:{m}"] = c
        c = cluster_contrast(values(recs[s], "nll_j9_surrogate"), values(recs[A], "nll_j9_surrogate"), trajs, (9,), nb)
        if c is not None:
            row["j9:nll_j9_surrogate"] = c
        contrasts[s] = row
    out["contrasts_vs_baseline"] = contrasts
    c_cands = [s for s in specs if s.startswith("fisher:dct")]
    if split == pr["selection_split"] and c_cands:
        out["selection"] = select_c(cfg, recs, c_cands, trajs, nb)
    C5.dump(out, C.out_dir(cfg) / "pilot" / f"report_{split}{('_' + a.tag) if a.tag else ''}.json")
    _print(out, A)


def _print(out, A):
    t = out["tables"]["nll"]
    print("held-out NLL (nats/dim), mean over trajectories, j0..j8")
    for s, row in t.items():
        print(f"{s:28s} " + " ".join(f"{row.get(j, float('nan')):.5f}" for j in range(9)))
    for s, row in out["contrasts_vs_baseline"].items():
        for k in ("early:nll", "mid:nll", "late:nll", "j9:nll_j9_surrogate", "exact:dino_excess"):
            if k in row:
                c = row[k]
                print(f"{s:28s} - {A}: {k:22s} {1e3 * c['estimate'] if 'nll' in k else c['estimate']:+.3f} "
                      f"[{1e3 * c['ci95'][0] if 'nll' in k else c['ci95'][0]:+.3f}, "
                      f"{1e3 * c['ci95'][1] if 'nll' in k else c['ci95'][1]:+.3f}]{' e-3' if 'nll' in k else ''} "
                      f"neg {c['n_negative']}/{c['n_conditions']}")
    if "selection" in out:
        print("selection:", json.dumps({k: v for k, v in out["selection"].items() if k != "mean_nll"}))
