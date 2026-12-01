"""POST-HOC diagnostic (student_report.md): which part of the chain carries the FID gap between the DCT student
with the content term (lw_den, 83.3) and exp5's isotropic endpoint student (74.3)?

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.diag_hybrid check
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.diag_hybrid generate --masks 0000001111 1111110000 1111000000 0000000001
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.diag_hybrid spectrum --methods exp5:student:ablation_endpoints ...

The standalone sampler's loop with exp5's isotropic student at the intervals where ``mask[j] == "1"`` (its
isotropic draw) and lw_den elsewhere (its DCT draw), with the same prior and the same per-image generators as
both standalone samplers: each student draws one component (K = 8 for both) and one pixel noise per interval from
the image's own generator, so mask 0000000000 reproduces lw_den's images and 1111111111 exp5's (``check``).
10 network evaluations per image in total; no teacher.  Images go to ``generation/hybrid_lw_den_iso<mask>/``
for the FID stage.

``spectrum``: per radial-band group (0-2 global, 3-11 structure, 12-23 mid detail, 24-47 fine detail) the mean
power and the across-image variance of the final images' DCT coefficients, as ratios to the teacher's 1,024
images.  Writes pilot/diag_hybrid_spectrum.json.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5.grid import SeededGenerators, prior_from_seeds
from gmmd.exp5.sampler import StudentSampler
from gmmd.exp6 import common as C
from gmmd.exp6 import fisher as FI
from gmmd.exp6.sampler import DCTStudentSampler, _load_images, dct_draw, stage_generate

BAND_GROUPS = {"global (0-2)": (0, 3), "structure (3-11)": (3, 12), "mid detail (12-23)": (12, 24),
               "fine detail (24-47)": (24, 48)}


class _Pair(torch.nn.Module):
    """Both students behind exp5's instrumentation counters (evaluations summed over the two networks)."""

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    @property
    def n_forward(self):
        return self.a.n_forward + self.b.n_forward

    @property
    def n_calls(self):
        return self.a.n_calls + self.b.n_calls


class HybridSampler(StudentSampler):
    def __init__(self, dct_ckpt, iso_ckpt, mask, device="cuda"):
        self.d = DCTStudentSampler(dct_ckpt, device=device)
        self.i = StudentSampler(iso_ckpt, device=device)
        if len(mask) != self.d.n_intervals or set(mask) - {"0", "1"}:
            raise ValueError(f"mask must be {self.d.n_intervals} characters of 0/1, got {mask!r}")
        if (self.i.n_intervals, self.i.image_shape, self.i.sigma_max) != (self.d.n_intervals, self.d.image_shape,
                                                                         self.d.sigma_max):
            raise ValueError("the two students disagree on the chain")
        self.mask = mask
        self.net = _Pair(self.d.net, self.i.net)
        self.ckpt_path = f"{dct_ckpt} | iso at mask {mask}: {iso_ckpt}"
        self.device, self.precision, self.weights, self.final_noise = self.d.device, "tf32", "ema", True
        self.n_intervals, self.image_shape, self.sigma_max = self.d.n_intervals, self.d.image_shape, self.d.sigma_max
        self.step = -1

    @torch.inference_mode()
    def _batch(self, seeds, keep=False):
        x = prior_from_seeds(self.image_shape, self.sigma_max, seeds, self.device)
        gens = SeededGenerators(self.draw_seeds(seeds), self.device)
        B = len(seeds)
        comps, ents, states = [], [], [x.cpu()] if keep else None
        idx = torch.arange(B, device=x.device)
        for j in range(self.n_intervals):
            iso = self.mask[j] == "1"
            logits, means, second = (self.i if iso else self.d).net(x, j)      # ONE network evaluation
            p = torch.softmax(logits.float(), -1)
            ents.append((-(p * p.clamp_min(1e-30).log()).sum(-1)).cpu())
            k = torch.stack([torch.multinomial(p[b], 1, generator=gens.gens[b])[0] for b in range(B)])
            eps = gens.randn(self.image_shape)
            if iso:
                x = means[idx, k] + (0.5 * second[idx, k]).exp().view(B, 1, 1, 1) * eps
            else:
                x = dct_draw(means[idx, k], second[idx, k], eps, self.d.basis)
            comps.append(k.cpu())
            if keep:
                states.append(x.cpu())
        return x, torch.stack(comps, 1), torch.stack(ents, 1), B * self.n_intervals, states

    def sample(self, seeds, batch_size=64, keep_intermediates=False):
        f0 = FI.FISHER_ITERATIONS[0]
        out, rec = super().sample(seeds, batch_size=batch_size, keep_intermediates=keep_intermediates)
        rec["fisher_iterations"] = FI.FISHER_ITERATIONS[0] - f0
        rec["family"] = f"hybrid: exp5 isotropic at mask {self.mask}, DCT lw_den elsewhere"
        rec["verified"] = bool(rec["verified"] and rec["fisher_iterations"] == 0)
        return out, rec


def _make(cfg, a, mask):
    c5 = C.cfg5(cfg)
    return HybridSampler(C.out_dir(cfg) / "student" / a.dct_tag / "ckpt_best.pt",
                         C5.out_dir(c5) / "student" / a.iso_tag / "ckpt_best.pt", mask, device=a.device)


def stage_check(cfg, a):
    from gmmd import fid as FID
    c5 = C.cfg5(cfg)
    seeds = [int(c5["generation"]["xT_seed_base"]) + k for k in range(64)]
    for mask, ref in (("0" * 10, f"exp6:student_{a.dct_tag}"), ("1" * 10, f"exp5:student:{a.iso_tag}")):
        out, rec = _make(cfg, a, mask).sample(seeds, batch_size=64)
        im = FID.to_uint8_upstream(out["images"])
        ref_im, ref_sd = _load_images(cfg, c5, ref, 64)
        assert np.array_equal(ref_sd, np.asarray(seeds))
        diff = np.abs(im.astype(np.int16) - ref_im.astype(np.int16))
        print(f"mask {mask} vs {ref}: verified {rec['verified']}, evals/image {rec['network_evals_per_image']}, "
              f"max |diff| {diff.max()} (uint8), fraction of differing values {(diff > 0).mean():.2e}")


def stage_generate_hybrids(cfg, a):
    for mask in a.masks:
        ns = argparse.Namespace(ckpt_tag=None, exp5_tag=None, which="best", n=a.n, device=a.device)
        stage_generate(cfg, ns, sampler=_make(cfg, a, mask), name=f"hybrid_{a.dct_tag}_iso{mask}")
        torch.cuda.empty_cache()


def stage_spectrum(cfg, a):
    c5 = C.cfg5(cfg)
    dev = torch.device(a.device)
    dct = C.basis_for("dct", cfg, (3, 256, 256), dev)
    R = int(cfg["bands"]["n_radial"])
    radial = (torch.arange(dct.B) % R).numpy()
    res = {}
    for m in ["teacher"] + list(a.methods):
        im, _ = _load_images(cfg, c5, m, a.n)
        x = torch.as_tensor(im).permute(0, 3, 1, 2).reshape(len(im), -1)
        S1 = S2 = 0.0
        for i in range(0, len(x), 128):
            c = dct.fwd(x[i:i + 128].to(dev).float() / 255.0).double()
            S1, S2 = S1 + c.sum(0), S2 + (c ** 2).sum(0)
        n = len(x)
        mean, ms = S1 / n, S2 / n
        bp = (dct.band_sum(ms[None].float()) / dct.n_b).double()[0].cpu().numpy()                         # power
        bv = (dct.band_sum(((ms - mean ** 2) * n / (n - 1))[None].float()) / dct.n_b).double()[0].cpu().numpy()
        res[m] = dict(power=[float(bp[radial == r].mean()) for r in range(R)],
                      variance=[float(bv[radial == r].mean()) for r in range(R)])
    t = res["teacher"]
    for m in a.methods:
        for q in ("power", "variance"):
            r = np.asarray(res[m][q]) / np.asarray(t[q])
            res[m][f"{q}_ratio_groups"] = {g: float(r[lo:hi].mean()) for g, (lo, hi) in BAND_GROUPS.items()}
        print(f"{m[:40]:40s} power " + " ".join(f"x{v:.2f}" for v in res[m]["power_ratio_groups"].values())
              + " | variance " + " ".join(f"x{v:.2f}" for v in res[m]["variance_ratio_groups"].values()))
    C5.dump(dict(label="POST-HOC", n_images=a.n, band_groups=BAND_GROUPS, definition=__doc__, rows=res),
            C.out_dir(cfg) / "pilot" / "diag_hybrid_spectrum.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["check", "generate", "spectrum"])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--dct-tag", default="lw_den")
    ap.add_argument("--iso-tag", default="ablation_endpoints")
    ap.add_argument("--masks", nargs="*", default=["0000001111", "1111110000", "1111000000", "0000000001"])
    ap.add_argument("--methods", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    {"check": stage_check, "generate": stage_generate_hybrids, "spectrum": stage_spectrum}[a.stage](cfg, a)


if __name__ == "__main__":
    main()
