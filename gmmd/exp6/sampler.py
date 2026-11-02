"""exp6 standalone sampler (DCT band-diagonal student), generation and FID.

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.sampler generate --ckpt-tag dct_endpoints --n 1024
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.sampler generate --exp5-tag ablation_endpoints --n 5120
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.sampler fid --tag n1024 --n 1024 \
        --methods teacher exp6:student_dct_endpoints exp5:student:ablation_endpoints ...

Per image (exp5's sampler, :class:`gmmd.exp5.sampler.StudentSampler`, with the DCT draw): the teacher's
prior ``x_T = sigma_max z`` (CPU generator seeded by the image seed); for j = 0..9 ONE network evaluation
``(x, j) -> (mu_1..K, lambda_1..K)``, ONE component ``k ~ Uniform{1..K}`` (fixed weights) and fresh pixel
noise ``eps`` from the image's own generator (``seed_of(71, image seed)``, as exp5), then
``x <- mu_k + T^T (sqrt(lambda_k) * T eps)``.  No teacher exists in the process; the record certifies 10
network evaluations and 10 draws per image, 0 teacher score evaluations, 0 teachers constructed, 0 IBW or
joint-Fisher iterations, inference mode, no gradients.

Generated images: ``outputs/exp6_dct_fisher/generation/<name>/chunk<c>.npz`` (exp5's format: uint8 images
with upstream preprocessing, seeds; chunks of 64 with exp5's seeds 1,000,000 + 64 c + k).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5.grid import SeededGenerators, prior_from_seeds
from gmmd.exp5.sampler import StudentSampler
from gmmd.exp6 import common as C
from gmmd.exp6 import fisher as FI
from gmmd.exp6.student import DCTMixtureStudent

__all__ = ["dct_draw", "DCTStudentSampler", "main"]


def dct_draw(mean, loglam, eps, basis):
    """``mean`` (B, C, H, W), ``loglam`` (B, n_bands), pixel noise ``eps`` (B, C, H, W) ->
    ``mean + T^T (exp(loglam / 2)[band] * T eps)``."""
    B = mean.shape[0]
    sd = basis.expand(torch.exp(0.5 * loglam.float()))                                   # (B, d)
    y = basis.fwd(eps.reshape(B, -1).float())
    return mean + basis.inv(sd * y).reshape(mean.shape).to(mean.dtype)


class DCTStudentSampler(StudentSampler):
    def __init__(self, ckpt, device="cuda", precision="tf32", weights="ema", n_radial=48):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.ckpt_path = str(ckpt)
        self.meta = ck["meta"]
        self.net = DCTMixtureStudent.from_arch(ck["arch"])
        self.net.load_state_dict(ck[weights])
        self.net.to(device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.precision, self.weights, self.final_noise = precision, weights, True
        self.n_intervals = self.net.n_intervals
        self.image_shape = tuple(self.net.image_shape)
        self.sigma_max = float(self.meta["sigma_max"])
        self.step = int(ck.get("step", -1))
        self.basis = C.basis_for("dct", {"bands": {"n_radial": n_radial}}, self.image_shape, self.device)
        if self.basis.B != self.net.n_bands:
            raise ValueError(f"band map has {self.basis.B} bands, network {self.net.n_bands}")

    @torch.inference_mode()
    def _batch(self, seeds, keep=False):
        x = prior_from_seeds(self.image_shape, self.sigma_max, seeds, self.device)
        gens = SeededGenerators(self.draw_seeds(seeds), self.device)
        B = len(seeds)
        comps, ents, states = [], [], [x.cpu()] if keep else None
        draws = 0
        idx = torch.arange(B, device=x.device)
        for j in range(self.n_intervals):
            logits, means, loglam = self.net(x, j)                    # ONE network evaluation
            p = torch.softmax(logits.float(), -1)                     # uniform (fixed weights)
            ents.append((-(p * p.clamp_min(1e-30).log()).sum(-1)).cpu())
            k = torch.stack([torch.multinomial(p[b], 1, generator=gens.gens[b])[0] for b in range(B)])
            eps = gens.randn(self.image_shape)
            x = dct_draw(means[idx, k], loglam[idx, k], eps, self.basis)   # ONE mixture draw
            draws += B
            comps.append(k.cpu())
            if keep:
                states.append(x.cpu())
        return x, torch.stack(comps, 1), torch.stack(ents, 1), draws, states

    def sample(self, seeds, batch_size=64, keep_intermediates=False):
        f0 = FI.FISHER_ITERATIONS[0]
        out, rec = super().sample(seeds, batch_size=batch_size, keep_intermediates=keep_intermediates)
        rec["fisher_iterations"] = FI.FISHER_ITERATIONS[0] - f0
        rec["family"] = "dct band-diagonal, fixed weights 1/K"
        rec["verified"] = bool(rec["verified"] and rec["fisher_iterations"] == 0)
        return out, rec


# ======================================================================================
# generation and FID
# ======================================================================================
def _gen_dir(cfg, name):
    return C.out_dir(cfg) / "generation" / name


def stage_generate(cfg, a, sampler=None, name=None):
    from gmmd import fid as FID
    c5 = C.cfg5(cfg)
    gc = c5["generation"]
    ch = int(gc["chunk"])
    if sampler is not None:
        S = sampler
    elif a.ckpt_tag:
        name = name or f"student_{a.ckpt_tag}"
        S = DCTStudentSampler(C.out_dir(cfg) / "student" / a.ckpt_tag / f"ckpt_{a.which}.pt", device=a.device)
    else:
        name = name or f"exp5_student_{a.exp5_tag}"
        S = StudentSampler(C5.out_dir(c5) / "student" / a.exp5_tag / f"ckpt_{a.which}.pt", device=a.device)
    root = _gen_dir(cfg, name)
    root.mkdir(parents=True, exist_ok=True)
    for c in range(int(a.n) // ch):
        p = root / f"chunk{c:03d}.npz"
        if p.exists():
            continue
        seeds = [int(gc["xT_seed_base"]) + c * ch + k for k in range(ch)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out, rec = S.sample(seeds, batch_size=ch, keep_intermediates=False)
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        if not rec["verified"]:
            raise RuntimeError(f"instrumentation check FAILED: {rec}")
        x0 = out["images"]
        rng = dict(min=float(x0.min()), max=float(x0.max()), frac_clipped=float(((x0 < 0) | (x0 > 1)).float().mean()),
                   finite=bool(torch.isfinite(x0).all()))
        C5.save_npz_atomic(p, images=FID.to_uint8_upstream(x0), seeds=np.asarray(seeds),
                           components=out["components"].numpy())
        C5.dump(dict(method=name, chunk=c, n=len(seeds), seconds=secs, record=rec, range=rng,
                     gpu=torch.cuda.get_device_name(0)), p.with_suffix(".json"))
        C.log(f"generate {name} chunk {c}: {secs:.1f}s; range [{rng['min']:.3f}, {rng['max']:.3f}]; verified {rec['verified']}")


def _load_images(cfg, c5, method, n):
    from gmmd.exp5 import evaluation as E5
    if method.startswith("exp6:"):
        chunks = sorted(_gen_dir(cfg, method[5:]).glob("chunk*.npz"))
        im, sd = [], []
        for p in chunks:
            with np.load(p) as z:
                im.append(z["images"])
                sd.append(z["seeds"])
            if sum(len(s) for s in sd) >= n:
                break
        im, sd = np.concatenate(im)[:n], np.concatenate(sd)[:n]
        if len(im) < n:
            raise RuntimeError(f"{method}: only {len(im)} images")
        return im, sd
    return E5._images(c5, method[5:] if method.startswith("exp5:") else method, n)


def stage_fid(cfg, a):
    from gmmd import fid as FID
    from gmmd.exp5 import evaluation as E5
    from gmmd.experiments.interval_replacement import reference_features
    from torch_fidelity.metric_fid import fid_features_to_statistics
    c5 = C.cfg5(cfg)
    n = int(a.n)
    ref = reference_features(c5, a.device)
    ref_stats = fid_features_to_statistics(torch.as_tensor(ref["fid"].astype(np.float64)))
    rng = np.random.default_rng(int(c5["fid"]["pr_subset_seed"]))
    real_idx = rng.choice(len(ref["prc"]), n, replace=False)
    imgs, seeds0 = {}, None
    for m in a.methods:
        im, s = _load_images(cfg, c5, m, n)
        if seeds0 is None:
            seeds0 = s
        elif not np.array_equal(s, seeds0):
            raise RuntimeError(f"{m}: x_T seeds differ; the paired bootstrap needs the same seeds")
        imgs[m] = im
    out = dict(tag=a.tag, n_images=n, n_reference=int(len(ref["fid"])), reference_splits=c5["fid"]["reference_splits"],
               fid_extractor="inception-v3-compat/2048", pr_extractor="vgg16/fc2_relu", pr_k=int(c5["fid"]["pr_k"]),
               preprocessing="sampler float output -> clip(x*255, 0, 255).astype(uint8), identical for every method",
               collapse_definition="mean intensity < 0.10 ([0, 1] scale; exp5's)", methods={})
    feats = {}
    for m, im in imgs.items():
        feats[m] = FID.extract(im, "fid", a.device)
        f_prc = FID.extract(im, "prc", a.device)
        st = E5.image_stats(im)
        st["near_black"] = int((im.reshape(len(im), -1).astype(np.float64).mean(1) / 255.0 < 0.10).sum())
        out["methods"][m] = dict(fid=FID.fid(feats[m], ref_stats),
                                 **FID.precision_recall(f_prc, ref["prc"][real_idx], k=int(c5["fid"]["pr_k"]), device=a.device),
                                 image_stats=st)
        C.log(f"fid {a.tag} {m}: FID {out['methods'][m]['fid']:.2f} P {out['methods'][m]['precision']:.3f} "
              f"R {out['methods'][m]['recall']:.3f} near-black {st['near_black']} (n = {n})")
    boot, out["pairwise_diff_ci95"] = FID.bootstrap_fid(feats, ref_stats, int(c5["fid"]["n_boot"]), 0,
                                                        baseline=a.methods[0], pairwise=True)
    for m in imgs:
        out["methods"][m]["bootstrap"] = boot[m]
    out["real_subset_fid_same_n"] = FID.fid(ref["fid"][rng.choice(len(ref["fid"]), n, replace=False)], ref_stats)
    C5.dump(out, C.out_dir(cfg) / f"fid_{a.tag}.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["generate", "fid"])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--ckpt-tag", default=None)
    ap.add_argument("--exp5-tag", default=None)
    ap.add_argument("--which", default="best")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--methods", nargs="*", default=[])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    (stage_generate if a.stage == "generate" else stage_fid)(cfg, a)


if __name__ == "__main__":
    main()
