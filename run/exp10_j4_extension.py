"""Collect and score an isolated fixed-score j4 branch-count extension.

Original banks are never edited.  Cached branches 0:32 are the fixed scoring bank,
cached branches 32:64 begin every nested fitting bank, and new branches 64:160
extend the fitting bank to 128 observations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from gmmd import pipeline as P
from gmmd.exp5 import grid as G
from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.exp6.student import DCTMixtureStudent
from gmmd.exp10 import common as C


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "exp10_pixel_late400_k1"
DIAG = OUT / "diagnostic_k1_dct" / "j4_extension"
LOG2PI = math.log(2.0 * math.pi)


def extra_path(parent):
    return DIAG / f"traj{int(parent):03d}_branches064_159.npz"


def load_net(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = DCTMixtureStudent.from_arch(ck["arch"])
    net.load_state_dict(ck["ema"])
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.inference_mode()
def net_params(net, anchor, device):
    x = torch.as_tensor(anchor, device=device)[None]
    _, mean, loglam = net(x, 4)
    return mean[0, 0].reshape(1, -1).double(), loglam[0, 0].double().exp()[None]


def collect(parents, device):
    c = C.cfg()
    teacher = C.build_teacher(c, device)
    checkpoint = teacher.info["checkpoint_sha256"]
    for n in parents:
        path = extra_path(n)
        if path.exists():
            print(f"parent {n}: cached {path}", flush=True)
            continue
        DIAG.mkdir(parents=True, exist_ok=True)
        anchor = C.load_anchor_states(c, "test", n)[4]
        rs = list(range(64, 160))
        seeds = [C.branch_seed(c, "test", n, 4, r) for r in rs]
        with np.load(C.bank_path(c, "test", n, 4)) as z:
            old_seeds = np.asarray(z["seeds"], np.int64)
        if len(set(seeds) & set(old_seeds.tolist())):
            raise RuntimeError("new branch seeds overlap cached bank")
        x = torch.as_tensor(anchor, device=device)[None].expand(len(rs), *anchor.shape).contiguous()
        gens = G.SeededGenerators(seeds, device)
        with P.Timer(device) as tm:
            x, _, nfe = P.fine_steps(teacher, x, 1760, 1800, gens,
                                     int(C.c5cfg(c)["teacher"]["batch_size"]))
        arr = x.detach().cpu().numpy().astype(np.float32)
        C.savez(path, x=arr, seeds=np.asarray(seeds, np.int64), branch_index=np.asarray(rs, np.int64))
        C.dump(dict(parent=int(n), j=4, interval=[1760, 1800], target="raw_state",
                    cached_score_indices=[0, 32], cached_fit_indices=[32, 64],
                    new_branch_indices=[64, 160], n_new=len(rs), nfe=int(nfe),
                    seconds=float(tm.seconds), peak_gpu_gb=float(tm.peak_gb),
                    checkpoint_sha256=checkpoint, anchor_sha256=C.sha256_array(anchor),
                    endpoint_sha256=C.sha256_array(arr), finite=bool(np.isfinite(arr).all()),
                    seeds=seeds), path.with_suffix(".json"))
        print(f"parent {n}: {nfe:,} score examples, {tm.seconds:.1f}s, {tm.peak_gb:.1f} GiB", flush=True)


def fit_score(Tfit, Tscore, basis):
    mc, lam = ML.fit_k1(Tfit, basis, unbiased=False)
    lam = lam.clamp_min(torch.finfo(torch.float64).tiny)
    dev = Tscore - mc
    ss = basis.band_sum(dev.square()).mean(0)
    nb, d = basis.n_b.double(), basis.d
    logdet = float(0.5 * (nb * lam[0].log()).sum() / d)
    residual = float(0.5 * (ss / lam[0]).sum() / d)
    score_mean = Tscore.mean(0, keepdim=True)
    rmse = float(torch.sqrt((mc - score_mean).square().sum() / d))
    centered = Tscore - score_mean
    empirical = basis.band_sum(centered.square()).sum(0) / (len(Tscore) * nb)
    var_ratio = float((nb * empirical / lam[0]).sum() / d)
    return dict(nll=0.5 * LOG2PI + logdet + residual, logdet=logdet, residual=residual,
                residual_ratio=2 * residual, mean_rmse=rmse, centered_variance_ratio=var_ratio)


def score_network(mean, lam, Tscore, basis):
    mc = basis.fwd(mean)
    dev = Tscore - mc
    ss = basis.band_sum(dev.square()).mean(0)
    nb, d = basis.n_b.double(), basis.d
    logdet = float(0.5 * (nb * lam[0].log()).sum() / d)
    residual = float(0.5 * (ss / lam[0]).sum() / d)
    score_mean = Tscore.mean(0, keepdim=True)
    centered = Tscore - score_mean
    empirical = basis.band_sum(centered.square()).sum(0) / (len(Tscore) * nb)
    return dict(nll=0.5 * LOG2PI + logdet + residual, logdet=logdet, residual=residual,
                residual_ratio=2 * residual,
                mean_rmse=float(torch.sqrt((mc - score_mean).square().sum() / d)),
                centered_variance_ratio=float((nb * empirical / lam[0]).sum() / d))


def stat(values):
    x = np.asarray(values, np.float64)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(len(x))
    t = 3.182446305284263
    return dict(mean=mean, sd_parent=sd, se_parent=se,
                ci95_t=[mean - t * se, mean + t * se], n_parents=len(x))


def analyze(device):
    missing = [str(extra_path(n)) for n in range(4) if not extra_path(n).exists()]
    if missing:
        raise FileNotFoundError("missing extension banks: " + ", ".join(missing))
    c = C.cfg()
    dev = torch.device(device)
    basis = DC.DCTBasis((3, 256, 256), 48, device=dev, dtype=torch.float64)
    init = load_net(OUT / "student/pilot_a0p0/ckpt_init.pt", dev)
    a0 = load_net(OUT / "student/pilot_a0p0/ckpt_best.pt", dev)
    a01 = load_net(OUT / "student/pilot_a0p1/ckpt_best.pt", dev)
    ns = [8, 16, 32, 64, 96, 128]
    rows = []
    collection = []
    for n in range(4):
        with np.load(C.bank_path(c, "test", n, 4)) as z:
            cached = np.asarray(z["x"], np.float32)
            cached_seeds = np.asarray(z["seeds"], np.int64)
        with np.load(extra_path(n)) as z:
            extra = np.asarray(z["x"], np.float32)
            extra_seeds = np.asarray(z["seeds"], np.int64)
        meta = json.loads(extra_path(n).with_suffix(".json").read_text())
        collection.append(meta)
        if len(np.unique(np.r_[cached_seeds, extra_seeds])) != 160:
            raise RuntimeError(f"parent {n}: branch seeds are not unique")
        score = torch.as_tensor(cached[:32], device=dev)
        fits = torch.as_tensor(np.concatenate([cached[32:64], extra]), device=dev)
        Tscore = basis.fwd(score.reshape(32, -1).double())
        Tfits = basis.fwd(fits.reshape(128, -1).double())
        anchor = C.load_anchor_states(c, "test", n)[4]
        for name, net in (("init", init), ("student_a0", a0), ("student_a0p1", a01)):
            mean, lam = net_params(net, anchor, dev)
            rows.append(dict(parent=n, kind="network", label=name, n_fit=None,
                             metrics=score_network(mean, lam, Tscore, basis)))
        for nfit in ns:
            rows.append(dict(parent=n, kind="per_anchor_fit", label=f"fit_n{nfit}", n_fit=nfit,
                             metrics=fit_score(Tfits[:nfit], Tscore, basis)))

    summary = {}
    labels = ["init", "student_a0", "student_a0p1"] + [f"fit_n{n}" for n in ns]
    for label in labels:
        rr = [r for r in rows if r["label"] == label]
        summary[label] = {k: stat([r["metrics"][k] for r in rr]) for k in rr[0]["metrics"]}
        # Paired difference from initialization on the same 32 scoring branches.
        init_by_parent = {r["parent"]: r["metrics"]["nll"] for r in rows if r["label"] == "init"}
        summary[label]["nll_minus_init"] = stat([r["metrics"]["nll"] - init_by_parent[r["parent"]] for r in rr])
    for a, b in zip(ns[:-1], ns[1:]):
        av = {r["parent"]: r["metrics"]["nll"] for r in rows if r["label"] == f"fit_n{a}"}
        bv = {r["parent"]: r["metrics"]["nll"] for r in rows if r["label"] == f"fit_n{b}"}
        summary[f"paired_fit_n{b}_minus_n{a}"] = stat([bv[n] - av[n] for n in range(4)])
    out = dict(protocol=dict(interval=[1760, 1800], endpoint="raw stochastic x after 40 updates",
                             score_bank="cached branches 0:32, fixed for every row",
                             nested_fit_bank="cached branches 32:64 followed by new branches 64:160",
                             fit_sizes=ns, independent_unit="held-out parent trajectory", n_parents=4),
               new_teacher_work=dict(n_conditions=4, new_branches_per_condition=96,
                                     updates_per_branch=40,
                                     score_network_examples=sum(int(x["nfe"]) for x in collection),
                                     summed_seconds=sum(float(x["seconds"]) for x in collection),
                                     collection=collection), rows=rows, summary=summary)
    DIAG.mkdir(parents=True, exist_ok=True)
    C.dump(out, DIAG / "sample_size_analysis.json")
    print(json.dumps(dict(output=str(DIAG / "sample_size_analysis.json"),
                          new_teacher_work=out["new_teacher_work"], summary=summary), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("collect", "analyze"))
    ap.add_argument("--parents", nargs="*", type=int, default=list(range(4)))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.stage == "collect":
        collect(a.parents, a.device)
    else:
        analyze(a.device)


if __name__ == "__main__":
    main()
