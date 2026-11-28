"""POST-HOC diagnostic: where along the ten-step chain does a student lose the teacher's global diversity?

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.diag_diversity [--n 256]

At every interval boundary b = 1..9 (the start state of interval b, noise level sigma_b) and at the final
image (b = 10), the states of 256 student chains (x_T seeds 1,000,000+, identical for every student) are
compared with the TEACHER's own trajectory states at the same boundary (exp5's cached anchors: train, val and
test trajectories, 76 independent x_T; final images: exp4's 1,024 teacher images).  Each state is
Tweedie-denoised by the fp32 teacher at its boundary time (the final images are used as they are), then
summarised across images by

* brightness: the SD over images of each image's mean pixel value (global brightness), and its mean;
* low-frequency dispersion: the root-mean-square deviation (over images) of the lowest-frequency DCT
  coefficients (radial bands 0-2 of every channel, ~1.3 k coefficients incl. the DC terms), per coefficient.

Ratios student / teacher < 1 mean the student's images are more alike than the teacher's at that point.
Students: exp5's isotropic endpoint student, exp6's DCT endpoint student, and the DCT student with only the
active component drawn at j0-j2 (gmmd/exp6/diag_components.py).  Writes pilot/diag_chain_diversity.json.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5 import ibw_targets as IT
from gmmd.exp5.sampler import StudentSampler
from gmmd.exp6 import common as C
from gmmd.exp6.diag_components import MaskedDCTSampler
from gmmd.exp6.sampler import DCTStudentSampler

MASK_ACTIVE = {0: [0, 1, 2, 3, 4, 5, 6], 1: [0, 1, 2, 3, 4, 6, 7], 2: [0, 2, 3, 4, 5, 6, 7]}


def _summ(den, dct, low_idx):
    """den (n, C, H, W) float -> (brightness SD, brightness mean, low-frequency RMS dispersion)."""
    x = den.float()
    b = x.reshape(len(x), -1).mean(1)
    co = dct.fwd(x.reshape(len(x), -1).to(dct.device))[:, low_idx].double()
    disp = float(((co - co.mean(0)) ** 2).mean().sqrt())
    return float(b.std()), float(b.mean()), disp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--students", nargs="+", default=["exp5:ablation_endpoints", "dct:dct_endpoints", "mask:dct_endpoints"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    c5 = C.cfg5(cfg)
    dev = torch.device(a.device)
    teacher = C5.build_teacher(c5, dev, tf32=False)
    parts = C5.partition(c5, teacher)
    dct = C.basis_for("dct", cfg, teacher.image_shape, dev)
    low_idx = torch.nonzero((dct.band % int(cfg["bands"]["n_radial"])) < 3).flatten()
    bs = 64

    def denoise(states, b):
        if b == 10:
            return states
        out = []
        with IT.tf32(False), torch.no_grad():
            for i in range(0, len(states), bs):
                out.append(teacher.tweedie_denoise(states[i:i + bs].to(dev), parts[b].t_start).cpu())
        return torch.cat(out)

    # teacher states at boundaries 1..9 from every cached trajectory; final images from exp4
    T = {b: [] for b in range(1, 10)}
    for split in ("train", "val", "test"):
        for n, _ in C5.split_seeds(c5, split):
            with np.load(C5.anchor_path(c5, split, n)) as z:
                for b in range(1, 10):
                    T[b].append(torch.as_tensor(z["states"][b]))
    from gmmd.exp5 import evaluation as E5
    timg, _ = E5._images(c5, "teacher", 1024)
    rows = {"teacher": {}}
    for b in range(1, 10):
        rows["teacher"][b] = _summ(denoise(torch.stack(T[b]), b), dct, low_idx)
    rows["teacher"][10] = _summ(torch.as_tensor(timg).permute(0, 3, 1, 2).float() / 255.0, dct, low_idx)
    C.log(f"teacher: {len(T[1])} trajectories")

    seeds = list(range(1_000_000, 1_000_000 + a.n))
    def make_sampler(spec):
        kind, tag = spec.split(":")
        if kind == "exp5":
            return StudentSampler(C5.out_dir(c5) / "student" / tag / "ckpt_best.pt", device=dev)
        if kind == "mask":
            return MaskedDCTSampler(C.out_dir(cfg) / "student" / tag / "ckpt_best.pt", device=dev, excl=MASK_ACTIVE)
        return DCTStudentSampler(C.out_dir(cfg) / "student" / tag / "ckpt_best.pt", device=dev)
    samplers = {s: (lambda s=s: make_sampler(s)) for s in a.students}
    for name, make in samplers.items():
        S = make()
        out, rec = S.sample(seeds, batch_size=64, keep_intermediates=True)
        st = out["states"]                                                   # (n, 11, C, H, W): x_T, then after j0..j9
        rows[name] = {b: _summ(denoise(st[:, b].float(), b), dct, low_idx) for b in range(1, 11)}
        C.log(f"{name}: done (verified {rec['verified']})")
        del S, out, st
        torch.cuda.empty_cache()
    res = dict(label="POST-HOC", n_student_chains=a.n, n_teacher_trajectories=len(T[1]), definition=__doc__, rows={
        k: {str(b): dict(brightness_sd=v[0], brightness_mean=v[1], lowfreq_dispersion=v[2]) for b, v in r.items()}
        for k, r in rows.items()})
    C5.dump(res, C.out_dir(cfg) / "pilot" / f"diag_chain_diversity{('_' + a.tag) if a.tag else ''}.json")
    sig = [parts[b].sigma_start for b in range(1, 10)] + [0.0]
    print(f"{'boundary':>8} {'sigma':>7} | " + " | ".join(f"{k[:26]:>26}" for k in rows))
    for b in range(1, 11):
        print(f"{b:>8} {sig[b - 1]:7.3f} | " + " | ".join(
            f"bSD {rows[k][b][0]:.3f} mu {rows[k][b][1]:.2f} lf {rows[k][b][2]:.3f}" if k == "teacher" else
            f"bSD x{rows[k][b][0] / rows['teacher'][b][0]:.2f} lf x{rows[k][b][2] / rows['teacher'][b][2]:.2f} mu {rows[k][b][1]:.2f}"
            for k in rows))


if __name__ == "__main__":
    main()
