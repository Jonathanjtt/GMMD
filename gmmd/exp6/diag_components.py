"""POST-HOC diagnostics of the DCT endpoint student's near-black collapses (student_report.md).

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.diag_components exclude --tag dct_endpoints --comps 2 6 --js 0 1
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.diag_components resp --js 0 1 2 3

* ``exclude``: the standalone sampler with the listed components never drawn at the listed intervals (the
  others renormalised) -- same x_T and per-image generators; a DIAGNOSTIC, not a method (the components were
  chosen after seeing which ones lead to dark images).  Images go to
  ``generation/student_<tag>_excl<comps>_j<js>/`` for the FID stage.
* ``resp``: on the held-out test trajectories 4-7, the posterior responsibilities of each student's
  components for the 64 fp32 teacher rollouts of the interval (which components the teacher's samples are
  actually explained by), next to how often the sampler draws each component (its weight), and each
  component mean's average intensity after Tweedie... (raw mean pixel value of the component mean).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5 import ibw_targets as IT
from gmmd.exp6 import common as C
from gmmd.exp6 import dct as DC
from gmmd.exp6.sampler import DCTStudentSampler, stage_generate


class MaskedDCTSampler(DCTStudentSampler):
    """``excl``: {interval: [components never drawn there]} (the others renormalised)."""

    def __init__(self, *args, excl=None, **kw):
        super().__init__(*args, **kw)
        self.excl = {int(j): list(v) for j, v in (excl or {}).items()}
        orig = self.net.forward

        def forward(x, j, _orig=orig):
            logits, means, loglam = _orig(x, j)
            jj = int(torch.as_tensor(j).reshape(-1)[0])
            if jj in self.excl:
                logits = logits.clone()
                logits[:, self.excl[jj]] = -float("inf")
            return logits, means, loglam
        self.net.forward = forward


def stage_exclude(cfg, a):
    if a.mask:            # "0:0123456,1:0123467" -> {0: [0..6], 1: [...]}
        excl = {int(t.split(":")[0]): [int(c) for c in t.split(":")[1]] for t in a.mask.split(",")}
        name = f"student_{a.tag}_mask_" + "_".join(f"j{j}x{''.join(map(str, v))}" for j, v in excl.items())
    else:
        excl = {j: list(a.comps) for j in a.js}
        name = f"student_{a.tag}_excl{''.join(map(str, a.comps))}_j{''.join(map(str, a.js))}"
    S = MaskedDCTSampler(C.out_dir(cfg) / "student" / a.tag / "ckpt_best.pt", device=a.device, excl=excl)
    ns = argparse.Namespace(ckpt_tag=a.tag, exp5_tag=None, which="best", n=a.n, device=a.device)
    stage_generate(cfg, ns, sampler=S, name=name)
    print(name)


def stage_resp(cfg, a):
    from gmmd.exp5.sampler import StudentSampler
    c5 = C.cfg5(cfg)
    dev = torch.device(a.device)
    dct = C.basis_for("dct", cfg, (3, 256, 256), dev)
    iso = C.basis_for("iso", cfg, (3, 256, 256), dev)
    studs = {"dct_endpoints": DCTStudentSampler(C.out_dir(cfg) / "student" / "dct_endpoints" / "ckpt_best.pt", device=dev),
             "exp5_ablation_endpoints": StudentSampler(C5.out_dir(c5) / "student" / "ablation_endpoints" / "ckpt_best.pt",
                                                       device=dev)}
    out = {}
    for name, S in studs.items():
        fam, basis = ("dct", dct) if name.startswith("dct") else ("iso", iso)
        rows = {}
        for j in a.js:
            R_, W_, I_ = [], [], []
            for n in a.trajs:
                x = C5.load_anchor(c5, "test", n, j).to(dev)
                with np.load(C5.ref_path(c5, "test", n, j)) as z:
                    Y = torch.as_tensor(np.concatenate([z["A"], z["B"]])).reshape(64, -1).to(dev).double()
                with torch.inference_mode(), IT.tf32(True):
                    logits, means, second = S.net(x[None], j)
                K = means.shape[1]
                m = means.reshape(K, -1).float()
                lam = second[0].double().exp() if fam == "dct" else second[0].double().exp()[:, None]
                lw = torch.log_softmax(logits[0].double(), -1)
                Tx, Tm = basis.fwd(Y.float()).double(), basis.fwd(m).double()
                comp = torch.stack([DC.gauss_logpdf_coef(Tx - Tm[k], lam[k], basis) for k in range(K)], -1)   # (64, K)
                R_.append(torch.softmax(comp + lw, -1).mean(0).cpu().numpy())
                W_.append(torch.softmax(logits[0].double(), -1).cpu().numpy())
                I_.append(m.reshape(K, 3, -1).mean((1, 2)).cpu().numpy())
            rows[str(j)] = dict(responsibility=np.mean(R_, 0).tolist(), weight=np.mean(W_, 0).tolist(),
                                mean_pixel_of_component_mean=np.mean(I_, 0).tolist())
            print(f"{name} j{j}: resp {np.round(np.mean(R_, 0), 3).tolist()} | weight {np.round(np.mean(W_, 0), 3).tolist()} "
                  f"| comp-mean pixel {np.round(np.mean(I_, 0), 2).tolist()}")
        out[name] = rows
    C5.dump(dict(label="POST-HOC", split="test", trajectories=a.trajs, intervals=a.js, rows=out),
            C.out_dir(cfg) / "pilot" / "diag_component_responsibilities.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["exclude", "resp"])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--tag", default="dct_endpoints")
    ap.add_argument("--comps", type=int, nargs="*", default=[2, 6])
    ap.add_argument("--js", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--mask", default=None, help='per-interval exclusions, e.g. "0:0123456,1:0123467"')
    ap.add_argument("--trajs", type=int, nargs="*", default=[4, 5, 6, 7])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    (stage_exclude if a.stage == "exclude" else stage_resp)(cfg, a)


if __name__ == "__main__":
    main()
