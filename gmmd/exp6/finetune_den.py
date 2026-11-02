"""exp6 addendum B: fine-tune the DCT endpoint student with LEARNED mixture weights, with or without a
denoised-space (content) likelihood at the high-noise intervals j0-j3 (preregistration.md, addendum B).

    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.finetune_den targets            # teacher-denoised targets, once
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.finetune_den train --tag lw --alpha 0
    CUDA_VISIBLE_DEVICES=0 python -m gmmd.exp6.finetune_den train --tag lw_den --alpha 1

Content targets: for every training endpoint ``x_s`` of intervals j <= 3 (exp5's E = 4 fp32 rollouts) and every
validation reference (set A), ``y = E_teacher[x_0 | x_s]`` -- the fp32 teacher's Tweedie denoiser at the end-state
time.  Given the start state, ``E[y | x_t] = E[x_0 | x_t]``, and the distribution of ``y`` is the CONTENT the
teacher's interval leads to (which face / brightness / layout), invisible in the raw state at high noise.

Content likelihood: the student's component k has mean ``mu_k = x + gap h_k``, i.e. an implied clean-image
prediction ``x0_k = x + sigma_t^2 h_k`` (Tweedie's formula with h_k in the role of the score).  At j <= 3,

    L_den = -(1/n_inc) log sum_k pi_k N_DCT(y; x0_k, nu_j) over the content coefficients (radial bands 0-11),

``nu_j`` fixed per DCT band: the median over training pairs of the endpoints' unbiased spread of ``y`` in that band
(no learned variance in content space).  Total loss = raw-space standardised NLL (all intervals, unchanged) +
alpha * L_den (pairs with j <= 3).  Both runs start from student/dct_endpoints/ckpt_best.pt (EMA) with a new,
zero-initialised logits head (learned weights, uniform at the start), run 2,000 steps with identical data order and
draws (seed 0), exp5's learning rates (trunk 2e-5, head 2e-4), warm-up 100, cosine to 0.1, EMA 0.999, clip 1;
the FINAL EMA weights are evaluated (no checkpoint selection).
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from gmmd.config import load_config
from gmmd.exp5 import common as C5
from gmmd.exp5 import ibw_targets as IT
from gmmd.exp5.student import count_parameters
from gmmd.exp5.train import PairData, _append, _ema_update
from gmmd.exp6 import common as C
from gmmd.exp6.student import DCTMixtureStudent, dct_standardized_nll

HIGH = (0, 1, 2, 3)


def target_path(cfg, split, n, j):
    return C.out_dir(cfg) / "den_targets" / split / f"traj{n:03d}_j{j}.npz"


def stage_targets(cfg, a):
    c5 = C.cfg5(cfg)
    dev = torch.device(a.device)
    teacher = C5.build_teacher(c5, dev, tf32=False)
    parts = C5.partition(c5, teacher)
    nI = int(c5["partition"]["n_intervals"])
    for split, kind, variant in (("train", "endpoints", "endpoints"), ("val", "endpoints", "refs")):
        data = PairData(c5, [(split, variant, [n for n, _ in C5.split_seeds(c5, split)])], nI, dev, kind=kind)
        for r in data.pairs:
            if r["j"] not in HIGH:
                continue
            p = target_path(cfg, split, r["n"], r["j"])
            if p.exists():
                continue
            iv = parts[r["j"]]
            Y = r["bank"].reshape(-1, *teacher.image_shape).float()
            with IT.tf32(False), torch.no_grad():
                den = torch.cat([teacher.tweedie_denoise(Y[i:i + 64], iv.t_end_state) for i in range(0, len(Y), 64)])
            C5.save_npz_atomic(p, y=den.reshape(len(Y), -1).cpu().numpy().astype(np.float32), t_end_state=iv.t_end_state)
        C.log(f"content targets {split}: done")


def _attach_targets(cfg, data, split, dev):
    for r in data.pairs:
        if r["j"] in HIGH:
            with np.load(target_path(cfg, split, r["n"], r["j"])) as z:
                r["y"] = torch.as_tensor(z["y"]).to(dev)


def _content_log_nu(data, basis):
    out = {}
    for j in HIGH:
        rows = []
        for i in data.by_j[j]:
            Y = data.pairs[i]["y"].float()
            Yc = basis.fwd(Y - Y.mean(0, keepdim=True)).double()
            rows.append((basis.band_sum(Yc ** 2).sum(0) / (basis.n_b.double() * (len(Y) - 1))).cpu().numpy())
        out[j] = torch.as_tensor(np.log(np.median(np.stack(rows), 0)), dtype=torch.float32)
    return out


def _batch(data, B, M, gen, cpu_rng):
    """exp5's PairData.batch (same RNG consumption), also returning the drawn row indices."""
    js = cpu_rng.choice(data.intervals, size=B)
    idx = [int(cpu_rng.choice(data.by_j[j])) for j in js]
    rows = [torch.randint(0, len(data.pairs[i]["bank"]), (M,), device=data.device, generator=gen) for i in idx]
    x = torch.stack([data.pairs[i]["x"] for i in idx])
    z = torch.stack([data.pairs[i]["bank"][k] for i, k in zip(idx, rows)])
    j = torch.as_tensor([data.pairs[i]["j"] for i in idx], device=data.device)
    return x, j, z, idx, rows


CONTENT_RADIAL_BANDS = 12      # radial bands 0-11 of every channel: where the content is at j0-j3


def content_index(basis, R=48):
    return torch.nonzero((basis.band % R) < CONTENT_RADIAL_BANDS).flatten()


def content_nll(student, x, j, means, logits, y, log_nu, basis, inc):
    """L_den per (pair, row) over the content coefficients ``inc`` (radial bands 0-11): x (b, d), j (b,) all
    <= 3, means (b, K, d), y (b, M, d) -> (b, M) nats per included coefficient.  Above band 11 the teacher's
    denoised states at j0-j3 are dominated by amplified score error (colour noise), not content."""
    b, M = y.shape[0], y.shape[1]
    K = means.shape[1]
    sig2 = (student.sigma_start[j] ** 2 / student.mean_gap[j]).view(b, 1, 1)                # sigma_t^2 / gap
    x0 = x[:, None] + sig2 * (means - x[:, None])                                          # x + sigma_t^2 h_k
    c = x0.detach().mean(1)                                                                # translation invariance
    Ty = basis.fwd((y - c[:, None]).reshape(b * M, -1)).reshape(b, M, -1)[..., inc]
    T0 = basis.fwd((x0 - c[:, None]).reshape(b * K, -1)).reshape(b, K, -1)[..., inc]
    lnu = torch.stack([log_nu[int(jj)] for jj in j.tolist()]).to(x.device)[:, basis.band[inc]]   # (b, n_inc)
    s_ = torch.exp(0.5 * lnu)
    u, mu = Ty / s_[:, None], T0 / s_[:, None]
    quad = torch.stack([((u - mu[:, k:k + 1]) ** 2).sum(-1) for k in range(K)], -1)       # (b, M, K)
    n_inc = len(inc)
    lq = torch.logsumexp(-0.5 * quad + torch.log_softmax(logits.float(), -1)[:, None, :], -1) \
        - 0.5 * (n_inc * math.log(2 * math.pi) + lnu.sum(-1))[:, None]
    return -lq / n_inc


def stage_train(cfg, a):
    c5 = C.cfg5(cfg)
    cs = c5["student"]
    dev = torch.device(a.device)
    tf = bool(cfg["precision"]["student_tf32"])
    torch.backends.cudnn.allow_tf32 = tf
    torch.backends.cuda.matmul.allow_tf32 = tf
    out = C.out_dir(cfg) / "student" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    nI = int(c5["partition"]["n_intervals"])
    train = PairData(c5, [("train", "endpoints", [n for n, _ in C5.split_seeds(c5, "train")])], nI, dev, kind="endpoints")
    val = PairData(c5, [("val", "refs", [n for n, _ in C5.split_seeds(c5, "val")])], nI, dev, kind="endpoints")
    _attach_targets(cfg, train, "train", dev)
    _attach_targets(cfg, val, "val", dev)
    basis = C.basis_for("dct", cfg, (3, 256, 256), dev)
    log_nu = _content_log_nu(train, basis)
    inc = content_index(basis, int(cfg["bands"]["n_radial"]))
    src = torch.load(C.out_dir(cfg) / "student" / a.init_tag / "ckpt_best.pt", map_location="cpu", weights_only=False)
    arch = dict(src["arch"], learn_weights=True)
    student = DCTMixtureStudent.from_arch(arch)
    missing, unexpected = student.load_state_dict(src["ema"], strict=False)
    if unexpected or set(missing) - {"head_logits.weight", "head_logits.bias"}:
        raise RuntimeError(f"init load: missing {missing}, unexpected {unexpected}")
    student.net.all_modules[0].W.requires_grad_(False)
    student.to(dev).train()
    ema = DCTMixtureStudent.from_arch(arch).to(dev)
    ema.load_state_dict(student.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    head_names = {n for n, _ in student.named_parameters()
                  if n.startswith("head") or n.startswith("embed.")
                  or any(n.startswith(f"net.all_modules.{i}.") for i in student._out_idx)}
    trunk = [p for n, p in student.named_parameters() if p.requires_grad and n not in head_names]
    headp = [p for n, p in student.named_parameters() if p.requires_grad and n in head_names]
    opt = torch.optim.AdamW([dict(params=trunk, lr=float(cs["lr"])), dict(params=headp, lr=float(cs["lr_head"]))],
                            betas=(0.9, 0.999), weight_decay=float(cs["weight_decay"]))
    base_lrs = [g["lr"] for g in opt.param_groups]
    gen = torch.Generator(device=dev).manual_seed(int(a.seed) + 12345)
    cpu_rng = np.random.default_rng(int(a.seed) + 777)
    B, M, steps, warm = int(cs["batch_pairs"]), int(cs["samples_per_pair"]), int(a.steps), 100
    curves = out / "curves.jsonl"
    meta = dict(src["meta"], tag=a.tag, init_from=f"student/{a.init_tag}/ckpt_best.pt (step {src.get('step')})",
                alpha=float(a.alpha), learn_weights=True, content_intervals=list(HIGH),
                content_log_nu={str(j): v.tolist() for j, v in log_nu.items()}, content_radial_bands=CONTENT_RADIAL_BANDS,
                n_content_coefficients=int(len(inc)), git=C5.git_state())
    C.log(f"finetune {a.tag}: alpha {a.alpha}; {len(train)} train pairs; {count_parameters(student)} parameters; "
          f"{steps} steps")

    @torch.no_grad()
    def evaluate(model):
        model.eval()
        g = torch.Generator(device=dev).manual_seed(999)
        raw, den = {}, {}
        for s in range(0, len(val), 8):
            idx = list(range(s, min(s + 8, len(val))))
            x = torch.stack([val.pairs[i]["x"] for i in idx])
            j = torch.as_tensor([val.pairs[i]["j"] for i in idx], device=dev)
            rows = [torch.randint(0, len(val.pairs[i]["bank"]), (16,), device=dev, generator=g) for i in idx]
            z = torch.stack([val.pairs[i]["bank"][k] for i, k in zip(idx, rows)])
            logits, means, loglam = model(x, j)
            xf, mf = x.reshape(len(idx), -1), means.reshape(len(idx), model.K, -1)
            nll = dct_standardized_nll(z, xf, mf, loglam, model.log_lamref[j], basis, logits=logits)
            for k, i in enumerate(idx):
                raw.setdefault(val.pairs[i]["j"], []).append(float(nll[k].mean()))
            hi = [k for k, i in enumerate(idx) if val.pairs[i]["j"] in HIGH]
            if hi:
                y = torch.stack([val.pairs[idx[k]]["y"][rows[k]] for k in hi])
                cn = content_nll(model, xf[hi], j[hi], mf[hi], logits[hi], y, log_nu, basis, inc)
                for kk, k in enumerate(hi):
                    den.setdefault(val.pairs[idx[k]]["j"], []).append(float(cn[kk].mean()))
        model.train()
        return dict(raw={str(k): float(np.mean(v)) for k, v in sorted(raw.items())},
                    raw_mean=float(np.mean([np.mean(v) for v in raw.values()])),
                    content={str(k): float(np.mean(v)) for k, v in sorted(den.items())},
                    content_mean=float(np.mean([np.mean(v) for v in den.values()])))

    ev = evaluate(ema)
    _append(curves, dict(step=0, val=ev))
    C.log(f"step 0 val raw {ev['raw_mean']:.4f} content {ev['content_mean']:.4f}")
    t0, run = time.perf_counter(), []
    for step in range(1, steps + 1):
        frac = (step - 1) / steps
        mult = min(1.0, step / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g_, b in zip(opt.param_groups, base_lrs):
            g_["lr"] = b * mult
        x, j, z, idx, rows = _batch(train, B, M, gen, cpu_rng)
        logits, means, loglam = student(x, j)
        xf, mf = x.reshape(B, -1), means.reshape(B, student.K, -1)
        raw = dct_standardized_nll(z, xf, mf, loglam, student.log_lamref[j], basis, logits=logits).mean()
        loss, den = raw, torch.zeros((), device=dev)
        hi = [k for k in range(B) if int(j[k]) in HIGH]
        if hi and a.alpha > 0:
            y = torch.stack([train.pairs[idx[k]]["y"][rows[k]] for k in hi])
            den = content_nll(student, xf[hi], j[hi], mf[hi], logits[hi], y, log_nu, basis, inc).mean()
            loss = raw + float(a.alpha) * den * len(hi) / B
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), float(cs["grad_clip"])))
        opt.step()
        _ema_update(ema, student, float(cs["ema"]))
        run.append((raw.item(), den.item()))
        if step % 250 == 0 or step == steps:
            ev = evaluate(ema)
            with torch.no_grad():
                w = torch.softmax(logits.float(), -1)
                ent = float((-(w * w.clamp_min(1e-30).log()).sum(-1)).mean())
            rec = dict(step=step, loss_raw=float(np.mean([r[0] for r in run])), loss_content=float(np.mean([r[1] for r in run])),
                       grad_norm=gn, weight_entropy=ent, val=ev, seconds=time.perf_counter() - t0)
            _append(curves, rec)
            C.log(f"step {step}: raw {rec['loss_raw']:.4f} content {rec['loss_content']:.4f} | val raw {ev['raw_mean']:.4f} "
                  f"content {ev['content_mean']:.4f} | H(pi) {ent:.2f} | {rec['seconds']:.0f}s")
            run = []
    state = dict(arch=student.arch(), meta=meta, step=steps, ema=ema.state_dict())
    torch.save(state, out / "ckpt_final.pt")
    torch.save(state, out / "ckpt_best.pt")        # = final (preregistered: no checkpoint selection)
    C5.dump(dict(tag=a.tag, alpha=float(a.alpha), steps=steps, seconds=time.perf_counter() - t0, meta=meta),
            out / "train_summary.json")
    C.log(f"finetune {a.tag} done")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["targets", "train"])
    ap.add_argument("--config", default="exp6_dct_fisher")
    ap.add_argument("--tag", default="lw_den")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--init-tag", default="dct_endpoints")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {})
    (stage_targets if a.stage == "targets" else stage_train)(cfg, a)


if __name__ == "__main__":
    main()
