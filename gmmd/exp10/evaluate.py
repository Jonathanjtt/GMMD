"""Held-out local evaluation and the preregistered two-interval pilot gate."""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from gmmd.exp5 import metrics as MT
from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.exp6.student import DCTMixtureStudent
from gmmd.exp10 import common as C
from gmmd.exp10.train import alpha_tag


def _load_net(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DCTMixtureStudent.from_arch(ck["arch"])
    net.load_state_dict(ck["ema"]); net.to(device).eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net, ck


@torch.no_grad()
def _params(net, x, j):
    logits, mean, loglam = net(x[None], j)
    assert net.K == 1 and torch.equal(logits, torch.zeros_like(logits))
    return mean[0, 0].reshape(1, -1), loglam[0, 0].double().exp()[None]


def _nll(Y, mean, lam, basis):
    return float(-DC.mixture_logpdf(Y.reshape(len(Y), -1).double(), mean, lam, basis).mean() / basis.d)


def _oracle_crossfit(Y, basis):
    vals = []
    for a, b in ((slice(0, 32), slice(32, 64)), (slice(32, 64), slice(0, 32))):
        coef = basis.fwd(Y[a].reshape(32, -1).double())
        mc, lam = ML.fit_k1(coef, basis, unbiased=False)
        vals.append(_nll(Y[b], basis.inv(mc), lam, basis))
    return float(np.mean(vals))


def _mean_error(pred, target, lam, basis):
    d = basis.fwd((pred - target).double())
    num = float((d * d).sum())
    den = float((basis.n_b.double() * lam[0].double()).sum())
    return num / den


def _draw(mean, lam, basis, n, seed):
    g = torch.Generator(device=mean.device).manual_seed(int(seed))
    y, _ = DC.sample_mixture(mean, lam.to(mean.dtype), n, g, basis)
    return y.reshape(n, *basis.image_shape).float()


def _image_stats(x):
    x = np.asarray(x, np.float64)
    lap = (-4 * x[:, :, 1:-1, 1:-1] + x[:, :, :-2, 1:-1] + x[:, :, 2:, 1:-1]
           + x[:, :, 1:-1, :-2] + x[:, :, 1:-1, 2:])
    return dict(mean=float(x.mean()), brightness_sd=float(x.mean((1, 2, 3)).std(ddof=1)),
                near_black=int((x.mean((1, 2, 3)) < 0.10).sum()), laplacian_rms=float(np.sqrt(np.mean(lap * lap))))


def evaluate_tag(c, tag, pilot=True, device="cuda"):
    dev = torch.device(device)
    js = [int(v) for v in (c["student_late"]["pilot_intervals"] if pilot else range(10))]
    ckroot = C.out_dir(c) / "student" / tag
    net, ck = _load_net(ckroot / "ckpt_best.pt", dev)
    init, _ = _load_net(ckroot / "ckpt_init.pt", dev)
    teacher = C.build_teacher(c, dev)
    ce = C.c5cfg(c)["evaluation"]
    parts = C.late_intervals(teacher, c)
    basis = DC.DCTBasis(tuple(net.image_shape), 48, device=dev, dtype=torch.float64)
    rows = []
    for n in C.split_ids(c, "test", pilot=pilot):
        anchors = C.load_anchor_states(c, "test", n)
        for j in js:
            with np.load(C.bank_path(c, "test", n, j)) as z: raw = np.asarray(z["x"], np.float32)
            Y = torch.as_tensor(raw, device=dev)
            x = torch.as_tensor(anchors[j], device=dev)
            sm, sl = _params(net, x, j); im, il = _params(init, x, j)
            student_nll, init_nll = _nll(Y, sm, sl, basis), _nll(Y, im, il, basis)
            oracle_nll = _oracle_crossfit(Y, basis)
            with np.load(C.stats_path(c, "test", n, j)) as z:
                tm = torch.as_tensor(z["mean"], device=dev).reshape(1, -1)
                tl = torch.as_tensor(z["lam"], device=dev)
            seed = C.branch_seed(c, "test", n, j, 1000)
            sd, idraw = _draw(sm, sl, basis, int(c["evaluation_late"]["n_model"]), seed), \
                        _draw(im, il, basis, int(c["evaluation_late"]["n_model"]), seed)
            A, B = Y[:32].cpu(), Y[32:].cpu()
            fA = MT.featurize(teacher, parts[j], A, ce, device=dev)
            fB = MT.featurize(teacher, parts[j], B, ce, device=dev)
            fs = MT.featurize(teacher, parts[j], sd.cpu(), ce, device=dev)
            fi = MT.featurize(teacher, parts[j], idraw.cpu(), ce, device=dev)
            row = dict(n=n, j=j, interval=[parts[j].step_start, parts[j].step_end],
                       nll=dict(student=student_nll, init=init_nll, oracle_crossfit=oracle_nll),
                       oracle_gap_fraction=((init_nll - student_nll) / (init_nll - oracle_nll)
                                            if init_nll > oracle_nll else None),
                       mean_error=dict(student=_mean_error(sm, tm, tl, basis), init=_mean_error(im, tm, tl, basis)),
                       discrepancy=dict(student=MT.compare(fA, fB, fs, ce, seed=180000 + 100*n+j),
                                        init=MT.compare(fA, fB, fi, ce, seed=180000 + 100*n+j)))
            if parts[j].terminal:
                row["images"] = dict(student=_image_stats(sd.cpu()), init=_image_stats(idraw.cpu()), teacher=_image_stats(raw))
            rows.append(row)
    summary = {}
    for j in js:
        rr = [r for r in rows if r["j"] == j]
        nll = {k: float(np.mean([r["nll"][k] for r in rr]))
               for k in ("student", "init", "oracle_crossfit")}
        oracle_gap = nll["init"] - nll["oracle_crossfit"]
        summary[str(j)] = dict(
            n_conditions=len(rr), interval=rr[0]["interval"],
            nll=nll,
            oracle_gap_defined=bool(oracle_gap > 0),
            oracle_gap_fraction=((nll["init"] - nll["student"]) / oracle_gap
                                 if oracle_gap > 0 else None),
            mean_error={k: float(np.mean([r["mean_error"][k] for r in rr])) for k in ("student", "init")},
            dinov2_excess={k: float(np.mean([r["discrepancy"][k]["dinov2"]["excess"] for r in rr]))
                            for k in ("student", "init")},
            dinov2_swd={k: float(np.mean([r["discrepancy"][k]["dinov2"]["swd_model"] for r in rr]))
                        for k in ("student", "init")},
        )
    out = dict(tag=tag, checkpoint_step=int(ck["step"]), pilot=pilot, rows=rows, summary=summary)
    C.dump(out, C.out_dir(c) / "evaluation" / f"{tag}.json")
    return out


def pilot_gate(c, device="cuda"):
    threshold = float(c["pilot_gate"]["oracle_gap_fraction"])
    candidates = []
    for alpha in c["student_late"]["mean_aux_weights"]:
        tag = alpha_tag(float(alpha), True)
        path = C.out_dir(c) / "evaluation" / f"{tag}.json"
        result = json.loads(path.read_text()) if path.exists() else evaluate_tag(c, tag, True, device)
        for row in result["rows"]:
            v = row.get("oracle_gap_fraction")
            if v is not None and not math.isfinite(float(v)):
                row["oracle_gap_fraction"] = None
        checks = {}
        for j, s in result["summary"].items():
            # Recompute from aggregate NLLs so older cached reports with a NaN-propagating mean
            # of per-condition ratios are interpreted correctly.  A cross-fit oracle that is not
            # better than initialization provides no positive recovery gap and fails the gate.
            nll = s["nll"]
            oracle_gap = float(nll["init"] - nll["oracle_crossfit"])
            gap_fraction = ((float(nll["init"] - nll["student"]) / oracle_gap)
                            if oracle_gap > 0 else None)
            s["oracle_gap_defined"] = bool(oracle_gap > 0)
            s["oracle_gap_fraction"] = gap_fraction
            checks[j] = dict(
                gap=bool(gap_fraction is not None and math.isfinite(gap_fraction)
                         and gap_fraction >= threshold),
                mean=bool(s["mean_error"]["student"] < s["mean_error"]["init"]),
                dino=bool(s["dinov2_excess"]["student"] <= s["dinov2_excess"]["init"]),
            )
        passed = all(all(v.values()) for v in checks.values())
        fractions = [v["oracle_gap_fraction"] for v in result["summary"].values()]
        score = (min(float(v) for v in fractions)
                 if all(v is not None and math.isfinite(float(v)) for v in fractions) else None)
        candidates.append(dict(tag=tag, alpha=float(alpha), passed=passed, score=score, checks=checks,
                               summary=result["summary"]))
        C.dump(result, path)
    eligible = [x for x in candidates if x["passed"]]
    selected = max(eligible, key=lambda x: x["score"])["tag"] if eligible else None
    out = dict(passed=selected is not None, selected=selected, threshold=threshold, candidates=candidates,
               rule="both pilot intervals: >=75% oracle-gap recovery, lower normalized mean error, DINO excess no worse than init")
    C.dump(out, C.out_dir(c) / "PILOT_GATE.json")
    return out
