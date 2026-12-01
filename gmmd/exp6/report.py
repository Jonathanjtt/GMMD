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


# ======================================================================================
# preregistered gates (preregistration.md, sections 6-8)
# ======================================================================================
MARGIN_PRIMARY = -2.0e-3          # j6-j8 mean NLL difference C - A: point <= this and CI upper < 0
NI_EARLY = NI_MID = 0.1e-3        # CI upper of C - A at j0-j2 and at j3-j5
NI_DINO = 0.02                    # CI upper of the j0-j8 DINOv2 stage-A excess difference
NI_OVERSHOOT = 0.005              # j0-j8 mean overshoot difference


def _gate_one(rep, spec, recs):
    c = rep["contrasts_vs_baseline"].get(spec, {})
    need = ("late:nll", "early:nll", "mid:nll", "exact:dino_excess", "exact:overshoot")
    if any(k not in c for k in need):
        return dict(complete=False, missing=[k for k in need if k not in c])
    fin = [v for v in values(recs, "finite").values()]
    L1 = c["late:nll"]["estimate"] <= MARGIN_PRIMARY and c["late:nll"]["ci95"][1] < 0
    L2 = c["early:nll"]["ci95"][1] <= NI_EARLY and c["mid:nll"]["ci95"][1] <= NI_MID
    L3 = (all(f == 1.0 for f in fin) and c["exact:dino_excess"]["ci95"][1] <= NI_DINO
          and c["exact:overshoot"]["estimate"] <= NI_OVERSHOOT)
    G1 = c["mid:nll"]["ci95"][1] < 0
    return dict(complete=True, L1_primary=bool(L1), L2_noninferiority=bool(L2), L3_protected=bool(L3),
                gate_L=bool(L1 and L2 and L3), G1_mid_improvement=bool(G1), finite_all=all(f == 1.0 for f in fin),
                numbers={k: c[k] for k in need})


def stage_gates(cfg, a):
    """Gate L / G1 from the val and confirmation reports for the selected C (``--specs <selected>``,
    default: the val report's selection)."""
    od = C.out_dir(cfg) / "pilot"
    val = json.loads((od / "report_val.json").read_text())
    sel = a.specs[0] if a.specs else val["selection"]["selected"]
    pr = cfg["pilot"]
    c5 = C.cfg5(cfg)
    vtr = [n for n, _ in C5.split_seeds(c5, "val")]
    ctr = [int(t) for t in pr["confirm_trajs"]]
    out = dict(selected=sel, baseline=pr["baseline_spec"],
               thresholds=dict(margin_primary=MARGIN_PRIMARY, ni_early=NI_EARLY, ni_mid=NI_MID, ni_dino=NI_DINO,
                               ni_overshoot=NI_OVERSHOOT),
               val=_gate_one(val, sel, load(cfg, "val", sel, vtr)))
    tp = od / "report_test.json"
    if tp.exists():
        test = json.loads(tp.read_text())
        out["confirmation"] = _gate_one(test, sel, load(cfg, "test", sel, ctr))
        v, t = out["val"], out["confirmation"]
        if v.get("complete") and t.get("complete"):
            out["gate_L"] = bool(v["gate_L"] and t["gate_L"])
            out["G1"] = bool(v["G1_mid_improvement"] and t["G1_mid_improvement"])
    C5.dump(out, od / "gates.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("val", "confirmation")}, indent=1))
    for k in ("val", "confirmation"):
        if k in out and out[k].get("complete"):
            print(k, {x: out[k][x] for x in ("L1_primary", "L2_noninferiority", "L3_protected", "gate_L",
                                              "G1_mid_improvement")})


# ======================================================================================
# POST-HOC analyses (not preregistered; reported separately and labelled as such)
# ======================================================================================
METRICS["overshoot_dev_teacher"] = lambda r: (abs(r["detail"]["overshoot"] - r["detail"]["overshoot_teacher"])
                                              if "detail" in r else None)
MEAN_PENALTY_32 = 0.5 / 32          # analytic held-out cost of a mean estimated from 32 samples (nats/dim)


def stage_posthoc(cfg, a):
    """(1) overshoot as distance from the TEACHER's own overshoot of its denoised states (the
    preregistered rule measured the difference from A, which counts approaching the teacher as harm
    where A under-disperses); (2) D's K = 1 fits with the analytic mean-estimation cost removed."""
    c5 = C.cfg5(cfg)
    pr = cfg["pilot"]
    split = a.split
    trajs = a.trajs if a.trajs else ([int(t) for t in pr["confirm_trajs"]] if split == "test" else
                                     [n for n, _ in C5.split_seeds(c5, split)])
    A = pr["baseline_spec"]
    sel = a.specs[0] if a.specs else json.loads((C.out_dir(cfg) / "pilot" / "report_val.json").read_text())["selection"]["selected"]
    recA, recC = load(cfg, split, A, trajs), load(cfg, split, sel, trajs)
    nb = int(pr["n_boot"])
    out = dict(split=split, trajectories=trajs, selected=sel, label="POST-HOC (not preregistered)")
    for b in ("early", "mid", "late", "exact"):
        out[f"overshoot_dev_teacher:{b}"] = cluster_contrast(values(recC, "overshoot_dev_teacher"),
                                                             values(recA, "overshoot_dev_teacher"), trajs, BLOCKS[b], nb)
    for s in ("mle:dct_k1", "mle:iso_k1"):
        rec = load(cfg, split, s, trajs)
        if not rec:
            continue
        vd = {k: v - MEAN_PENALTY_32 for k, v in values(rec, "nll").items()}
        for b in ("early", "mid", "late"):
            out[f"{s}_corrected_vs_A:{b}"] = cluster_contrast(vd, values(recA, "nll"), trajs, BLOCKS[b], nb)
            out[f"{s}_corrected_vs_selected:{b}"] = cluster_contrast(vd, values(recC, "nll"), trajs, BLOCKS[b], nb)
    C5.dump(out, C.out_dir(cfg) / "pilot" / f"posthoc_{split}.json")
    for k, v in out.items():
        if isinstance(v, dict) and "estimate" in v:
            sc = 1e3 if "mle" in k else 1.0
            print(f"{k:45s} {sc * v['estimate']:+.4f} [{sc * v['ci95'][0]:+.4f}, {sc * v['ci95'][1]:+.4f}]"
                  f"{' e-3' if sc > 1 else ''} neg {v['n_negative']}/{v['n_conditions']}")
