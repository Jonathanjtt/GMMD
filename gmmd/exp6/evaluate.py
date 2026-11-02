"""exp6 stage-A evaluation: fitted conditional mixtures vs the teacher's cached 200-step references.

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.run eval --split val --specs ibw:frozen@25 fisher:dct_h0p5@25 ...

Candidates (``--specs``):

* ``ibw:<exp5 variant>@<it>``   an exp5 isotropic IBW fit (``frozen``, ``prior_free`` snapshots,
                                ``prior_free_fine``, ``frozen_r1``) -- candidate A and its curve;
* ``fisher:<exp6 variant>@<it>`` an exp6 joint-Fisher fit (iso: candidate B; dct: candidate C);
* ``mle:dct_k8`` / ``mle:dct_k1`` / ``mle:iso_k1``   candidate D and its K = 1 diagnostics, fitted
                                on one reference set and scored on the other (both ways).

Per (condition, candidate), all in strict fp32 / fp64 except the j9 banks (TF32, as the student's
terminal targets are built):

M1  ``nll``: mean held-out NLL per dimension (nats) of the 64 fp32 teacher rollouts (sets A and B)
    under the EXACT fitted mixture density, j = 0..8.  At j = 9 a score-based fit lives at the
    sigma_min state and its pushforward through the teacher's noise removal has no density, so
    ``nll_j9_surrogate`` = NLL of the teacher's final images under the K = 1 maximum-likelihood
    projection, in the candidate's own family, of 256 pushforward draws T(z) (predeclared secondary).
    D at j = 9 is scored directly.
M2  ``stage_a``: exp5's sample discrepancy (32 draws; DINOv2 on Tweedie-denoised states and 8x pooled
    pixels; excess MMD^2 over the ref-B-vs-ref-A floor; permutation p; dispersion).  Draws use one
    seed per condition shared by all candidates (paired).
M3  ``bias2_over_tau`` (squared distance of the mixture mean from the teacher's sample mean per
    coordinate, minus the sample mean's own noise tau/n, over tau) and ``band_ratio`` (mixture
    variance -- within plus between components -- over the teacher's unbiased variance, in each of
    the 144 DCT bands, whatever the candidate's family) with summaries.
M4  ``detail``: contrast and 3x3-Laplacian RMS of the Tweedie-denoised draws over the teacher's
    (ratios of means), overshoot (fraction of denoised values outside [0, 1]), mean intensity,
    non-finite draws.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import torch

from gmmd import features as Fe
from gmmd.exp5 import common as C5
from gmmd.exp5 import grid as G
from gmmd.exp5 import ibw_targets as IT
from gmmd.exp5 import metrics as MT
from gmmd.exp5.diag_detail import detail_stats
from gmmd.exp6 import common as C
from gmmd.exp6 import dct as DC
from gmmd.exp6 import mle as ML
from gmmd.exp6.fitting import fit_path

NS_EVAL6, NS_BANK6 = 96, 97
N_DRAWS, N_BANK = 32, 256
RADIAL_GROUPS = dict(low=(0, 3), mid=(3, 12), high=(12, 48))      # radial band index ranges (of 48)

__all__ = ["stage_eval", "eval_path", "parse_spec"]


def eval_path(cfg, split, spec, n, j):
    tag = spec.replace(":", "__").replace("@", "_it")
    return C.out_dir(cfg) / "evals" / split / tag / f"traj{n:03d}_j{j}.json"


def parse_spec(spec):
    kind, rest = spec.split(":", 1)
    if kind in ("mle", "student", "student5"):
        return kind, rest, None
    name, it = rest.split("@")
    return kind, name, int(it)


def _load_fit(cfg, c5, spec, split, n, j, dev):
    """``(family, means (K, d) float32, lam (K, B) float64, source meta)`` of a fitted candidate."""
    kind, name, it = parse_spec(spec)
    if kind == "ibw":
        p = C5.fit_path(c5, split, name, n, j)
        meta = json.loads(p.with_suffix(".json").read_text())
        key = "means" if it == int(meta["n_iterations"]) else f"snap{it}_means"
        with np.load(p) as z:
            if key not in z.files:
                raise KeyError(f"{p}: no snapshot at {it} iterations")
            m, v = z[key], z[key.replace("means", "variances")]
        src = dict(path=str(p.relative_to(C5._REPO)), iterations=it, stopped_early=meta.get("stopped_early"),
                   oracle_calls=it * int(meta["n_components"]) * int(meta["n_grad_samples"]),
                   seconds_full=meta.get("cost", {}).get("fit_seconds"))
        return "iso", torch.as_tensor(m).to(dev), torch.as_tensor(v, dtype=torch.float64)[:, None].to(dev), src
    p = fit_path(cfg, split, name, n, j)
    meta = json.loads(p.with_suffix(".json").read_text())
    key = "means" if it == int(meta["n_iterations"]) else f"snap{it}_means"
    with np.load(p) as z:
        if key not in z.files:
            raise KeyError(f"{p}: no snapshot at {it} iterations")
        m, lam = z[key], z[key.replace("means", "lam")]
        cf = z["clip_frac"][:it]
    src = dict(path=str(p.relative_to(C5._REPO)), iterations=it, stopped_early=meta.get("stopped_early"),
               oracle_calls=it * int(meta["n_components"]) * int(meta["n_grad_samples"]),
               seconds_per_iteration=meta["cost"]["fit_seconds"] / int(meta["n_iterations"]),
               clip_frac_mean_to_it=float(np.nanmean(cf)), clip_frac_last10=float(np.nanmean(cf[-10:])))
    return meta["family"], torch.as_tensor(m).to(dev), torch.as_tensor(lam, dtype=torch.float64).to(dev), src


def _featurize(teacher, iv, y, ce, bs, dev):
    """exp5's featurisation (identical computation), also returning the denoised states."""
    y = torch.as_tensor(y, dtype=torch.float32)
    with IT.tf32(False):
        den = y if iv.terminal else torch.cat([teacher.tweedie_denoise(y[i:i + bs].to(dev), iv.t_end_state).cpu()
                                               for i in range(0, len(y), bs)])
        fd = Fe.extract(ce["feature"], den.numpy(), device=dev, batch_size=32)
    fp = Fe.extract("pixel", y.numpy(), downsample=int(ce["pixel_downsample"]))
    return (fd, fp), den


def _band_summary(ratio, n_b, R):
    r = np.asarray(ratio)
    w = np.asarray(n_b, float)
    radial = np.arange(len(r)) % R
    out = dict(total=float((w * r).sum() / w.sum()),
               log_rms=float(np.sqrt((w * np.log(r) ** 2).sum() / w.sum())))
    for g, (lo, hi) in RADIAL_GROUPS.items():
        sel = (radial >= lo) & (radial < hi)
        out[g] = float((w[sel] * r[sel]).sum() / w[sel].sum())
    return out


class _Teacher:
    """Per-condition teacher statistics (cached): sample mean, tau, band variances, denoised detail."""

    def __init__(self, cfg, c5, teacher, iv, split, n, dct, ce, bs, dev):
        cache = C.out_dir(cfg) / "evals" / split / "_teacher" / f"traj{n:03d}_j{iv.j}.npz"
        with np.load(C5.ref_path(c5, split, n, iv.j)) as z:
            self.Y = torch.as_tensor(np.concatenate([z["A"], z["B"]])).reshape(64, -1).to(dev).double()
            R = int(c5["evaluation"]["n_ref"])
            self.refA, self.refB = (z["dino"][:R], z["pixel"][:R]), (z["dino"][R:], z["pixel"][R:])
        self.halves = (self.Y[:32], self.Y[32:])
        self.stats = {}
        for name, Y in (("all", self.Y), ("A", self.halves[0]), ("B", self.halves[1])):
            mean = Y.mean(0)
            Yc = dct.fwd((Y - mean).float()).double()
            self.stats[name] = dict(mean=mean, n=len(Y), tau=float(((Y - mean) ** 2).sum(0).mean() / (len(Y) - 1)),
                                    band=dct.band_sum(Yc ** 2).sum(0) / (dct.n_b.double() * (len(Y) - 1)))
        if cache.exists():
            with np.load(cache) as z:
                self.contrast, self.lap = z["contrast"], z["lap"]
                self.over, self.intensity = float(z["over"]), float(z["intensity"])
        else:
            y = self.Y.float().reshape(64, *teacher.image_shape)
            if iv.terminal:
                den = y
            else:
                with IT.tf32(False):
                    den = torch.cat([teacher.tweedie_denoise(y[i:i + bs], iv.t_end_state) for i in range(0, 64, bs)])
            self.contrast, self.lap = detail_stats(den)
            self.over = float(((den < 0) | (den > 1)).float().mean())
            self.intensity = float(den.clamp(0, 1).mean())
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, contrast=self.contrast, lap=self.lap, over=self.over, intensity=self.intensity)


def _moments_m3(mean, band_total, ts, dct, R):
    d = dct.d
    bias2 = (float(((ts["mean"] - mean.double()) ** 2).sum()) / d - ts["tau"] / ts["n"]) / ts["tau"]
    ratio = (band_total / ts["band"]).cpu().numpy()
    return dict(bias2_over_tau=bias2, band_ratio=ratio.tolist(), band_summary=_band_summary(ratio, dct.n_b_np, R))


def _mixture_band_total(means, lam, family, dct, w=None):
    """Total variance (within + between components; weights ``w``, default equal) in each DCT band."""
    K = means.shape[0]
    w = (torch.full((K,), 1.0 / K, dtype=torch.float64, device=means.device) if w is None
         else torch.as_tensor(w, dtype=torch.float64, device=means.device))
    mbar = (w[:, None] * means.double()).sum(0)
    between = (w[:, None] * dct.band_sum(dct.fwd((means.double() - mbar).float()).double() ** 2)).sum(0) / dct.n_b.double()
    within = ((w[:, None] * lam.double()).sum(0) if family == "dct"
              else (w * lam.double().reshape(-1)).sum() * torch.ones(dct.B, device=lam.device, dtype=torch.float64))
    return mbar, within + between


_STUDENTS = {}


def _load_student(cfg, c5, kind, tag, x, iv, dev):
    """A student's mixture at start state ``x`` (C, H, W) for interval ``iv`` (TF32 forward, as when
    sampling): ``(family, means (K, d), lam (K, B), weights (K,), source)``."""
    key = (kind, tag)
    if key not in _STUDENTS:
        if kind == "student":
            from gmmd.exp6.sampler import DCTStudentSampler
            S = DCTStudentSampler(C.out_dir(cfg) / "student" / tag / "ckpt_best.pt", device=dev)
        else:
            from gmmd.exp5.sampler import StudentSampler
            S = StudentSampler(C5.out_dir(c5) / "student" / tag / "ckpt_best.pt", device=dev)
        _STUDENTS[key] = S
    S = _STUDENTS[key]
    with torch.inference_mode(), IT.tf32(True):
        logits, means, second = S.net(x[None].to(dev), iv.j)
    K = means.shape[1]
    means = means.reshape(K, -1).float().clone()
    w = torch.softmax(logits[0].double(), -1)
    if kind == "student":
        fam, lam = "dct", second[0].double().exp()
    else:
        fam, lam = "iso", second[0].double().exp()[:, None]
    return fam, means, lam, w, dict(checkpoint=S.ckpt_path, step=S.step, weights=w.tolist())


def _draw_metrics(cfg, c5, teacher, iv, tch, means, lam, basis_f, seed, ce, bs, dev, push_terminal, compare_seed,
                  weights=None):
    g = torch.Generator(device=dev).manual_seed(int(seed))
    y, _ = DC.sample_mixture(means, lam.to(means.dtype), N_DRAWS, g, basis_f, weights=weights)
    finite = bool(torch.isfinite(y).all())
    y = y.reshape(N_DRAWS, *teacher.image_shape)
    if push_terminal:
        with IT.tf32(False):
            y, _ = G.terminal_denoise(teacher, y, bs)
    (fd, fp), den = _featurize(teacher, iv, y.cpu(), ce, bs, dev)
    row = MT.compare(tch.refA, tch.refB, (fd, fp), ce, seed=compare_seed)   # exp5's seed convention n*100+j
    c, lap = detail_stats(den)
    detail = dict(contrast_ratio=float(c.mean() / tch.contrast.mean()), laplacian_ratio=float(lap.mean() / tch.lap.mean()),
                  overshoot=float(((den < 0) | (den > 1)).float().mean()), overshoot_teacher=tch.over,
                  intensity=float(den.clamp(0, 1).mean()), intensity_teacher=tch.intensity, finite=finite)
    return row, detail


def evaluate_one(cfg, c5, teacher, iv, split, n, spec, tch, dct, iso, dev):
    ce = c5["evaluation"]
    bs = int(cfg["fisher"]["batch_size"])
    R = int(cfg["bands"]["n_radial"])
    kind, name, it = parse_spec(spec)
    seed = G.seed_of(NS_EVAL6, C5.sid(split), n, iv.j)
    out = dict(spec=spec, split=split, n=n, j=iv.j, terminal=iv.terminal, draw_seed=seed)
    t0 = time.perf_counter()
    if kind == "mle":
        fam, K = name.split("_")
        basis_f = dct if fam == "dct" else iso
        K = int(K[1:])
        fits, nll_halves, m3 = [], [], []
        for h, (fit_on, score_on, held) in enumerate(((0, 1, "B"), (1, 0, "A"))):
            Yf = basis_f.fwd(tch.halves[fit_on].float()).double()
            if K == 1:
                mc, lam = ML.fit_k1(Yf, basis_f)
                info = dict(K=1, closed_form=True)
            else:
                mc, lam, info = ML.fit_em(Yf, basis_f, K, restarts=int(cfg["mle"]["restarts"]),
                                          iterations=int(cfg["mle"]["iterations"]), nu=float(cfg["mle"]["shrinkage_nu"]),
                                          floor_frac=float(cfg["mle"]["floor_frac"]), seed=G.seed_of(98, n, iv.j, h))
            means = basis_f.inv(mc.float()).float()                                    # pixel space
            lq = DC.mixture_logpdf(tch.halves[score_on], means, lam, basis_f)
            nll_halves.append(float(-lq.mean() / basis_f.d))
            mbar, tot = _mixture_band_total(means, lam, fam, dct)
            m3.append(_moments_m3(mbar, tot, tch.stats[held], dct, R))
            fits.append((means, lam, info))
        out["nll"] = float(np.mean(nll_halves))
        out["nll_halves"] = nll_halves
        out["bias2_over_tau"] = float(np.mean([m["bias2_over_tau"] for m in m3]))
        out["band_ratio"] = np.mean([m["band_ratio"] for m in m3], 0).tolist()
        out["band_summary"] = _band_summary(out["band_ratio"], dct.n_b_np, R)
        out["mle_info"] = [f[2] for f in fits]
        if fam == "dct":                                     # draws from the fit on set B, compared with set A
            means, lam, _ = fits[1]
            out["stage_a"], out["detail"] = _draw_metrics(cfg, c5, teacher, iv, tch, means, lam, basis_f, seed, ce,
                                                          bs, dev, push_terminal=False, compare_seed=n * 100 + iv.j)
            out["stage_a_note"] = "draws from the fit on reference set B, compared with set A (floor B vs A)"
    elif kind in ("student", "student5"):
        x = C5.load_anchor(c5, split, n, iv.j)
        fam, means, lam, w, src = _load_student(cfg, c5, kind, name, x, iv, dev)
        basis_f = dct if fam == "dct" else iso
        out["family"], out["source"] = fam, src
        lq = DC.mixture_logpdf(tch.Y, means, lam, basis_f, log_weights=torch.log(w))
        out["nll"] = float(-lq.mean() / basis_f.d)                 # exact at every interval: students emit j9 images
        out["nll_halves"] = [float(-lq[:32].mean() / basis_f.d), float(-lq[32:].mean() / basis_f.d)]
        mbar, tot = _mixture_band_total(means, lam, fam, dct, w)
        out.update(_moments_m3(mbar, tot, tch.stats["all"], dct, R))
        out["stage_a"], out["detail"] = _draw_metrics(cfg, c5, teacher, iv, tch, means, lam, basis_f, seed, ce, bs,
                                                      dev, push_terminal=False, compare_seed=n * 100 + iv.j,
                                                      weights=w.float())
    else:
        fam, means, lam, src = _load_fit(cfg, c5, spec, split, n, iv.j, dev)
        basis_f = dct if fam == "dct" else iso
        out["family"], out["source"] = fam, src
        if not iv.terminal:
            lq = DC.mixture_logpdf(tch.Y, means, lam, basis_f)
            out["nll"] = float(-lq.mean() / basis_f.d)
            out["nll_halves"] = [float(-lq[:32].mean() / basis_f.d), float(-lq[32:].mean() / basis_f.d)]
            mbar, tot = _mixture_band_total(means, lam, fam, dct)
            out.update(_moments_m3(mbar, tot, tch.stats["all"], dct, R))
        else:
            g = torch.Generator(device=dev).manual_seed(G.seed_of(NS_BANK6, C5.sid(split), n, iv.j))
            z, _ = DC.sample_mixture(means, lam.to(means.dtype), N_BANK, g, basis_f)
            with IT.tf32(bool(cfg["precision"]["fit_tf32"])):
                bank, _ = G.terminal_denoise(teacher, z.reshape(N_BANK, *teacher.image_shape), bs)
            bank = bank.reshape(N_BANK, -1).double()
            mc, lam1 = ML.fit_k1(basis_f.fwd(bank.float()).double(), basis_f)
            m1 = basis_f.inv(mc.float()).float()
            out["nll_j9_surrogate"] = float(-DC.mixture_logpdf(tch.Y, m1, lam1, basis_f).mean() / basis_f.d)
            bmean = bank.mean(0)
            Bc = dct.fwd((bank - bmean).float()).double()
            btot = dct.band_sum(Bc ** 2).sum(0) / (dct.n_b.double() * (N_BANK - 1))
            out.update(_moments_m3(bmean, btot, tch.stats["all"], dct, R))
            out["m3_note"] = "j9: moments of 256 pushforward draws T(z), z ~ fit (sigma_min state)"
        out["stage_a"], out["detail"] = _draw_metrics(cfg, c5, teacher, iv, tch, means, lam, basis_f, seed, ce, bs,
                                                      dev, push_terminal=iv.terminal, compare_seed=n * 100 + iv.j)
    out["seconds"] = time.perf_counter() - t0
    return out


def stage_eval(cfg, a):
    c5 = C.cfg5(cfg)
    split = a.split
    trajs = a.trajs if a.trajs else [n for n, _ in C5.split_seeds(c5, split)]
    js = a.intervals if a.intervals else list(range(int(c5["partition"]["n_intervals"])))
    todo = [(n, j, s) for n in trajs for j in js for s in a.specs if not eval_path(cfg, split, s, n, j).exists()]
    todo = [t for k, t in enumerate(todo) if k % a.n_shards == a.shard]
    C.log(f"exp6 eval {split}: {len(todo)} (condition, candidate) evaluations")
    if not todo:
        return
    dev = torch.device(a.device)
    teacher = C5.build_teacher(c5, dev, tf32=False)
    parts = C5.partition(c5, teacher)
    dct = C.basis_for("dct", cfg, teacher.image_shape, dev)
    iso = C.basis_for("iso", cfg, teacher.image_shape, dev)
    ce = c5["evaluation"]
    by_cond = {}
    for n, j, s in todo:
        by_cond.setdefault((n, j), []).append(s)
    for (n, j), specs in sorted(by_cond.items(), key=lambda t: (t[0][1], t[0][0])):
        iv = parts[j]
        tch = _Teacher(cfg, c5, teacher, iv, split, n, dct, ce, int(cfg["fisher"]["batch_size"]), dev)
        for s in specs:
            p = eval_path(cfg, split, s, n, j)
            try:
                res = evaluate_one(cfg, c5, teacher, iv, split, n, s, tch, dct, iso, dev)
            except (FileNotFoundError, KeyError) as e:
                C.log(f"skip {s} traj {n} j {j}: {type(e).__name__}: {e}")
                continue
            res.update(git=C5.git_state())
            C5.dump(res, p)
            C.log(f"eval {split} traj {n} j {j} {s}: nll {res.get('nll', res.get('nll_j9_surrogate', float('nan'))):.5f} "
                  f"dino excess {res.get('stage_a', {}).get('dinov2', {}).get('excess', float('nan')):+.4f} "
                  f"bias2/tau {res.get('bias2_over_tau', float('nan')):.4f} band total {res['band_summary']['total']:.3f} "
                  f"({res['seconds']:.1f}s)")
        del tch
        torch.cuda.empty_cache()
