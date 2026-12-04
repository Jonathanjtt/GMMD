"""Train the shared K=1 DCT late-jump student from cached 64-branch sufficient statistics."""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from gmmd.exp5.student import count_parameters
from gmmd.exp5.train import _append, _ema_update
from gmmd.exp6 import dct as DC
from gmmd.exp6.student import DCTMixtureStudent
from gmmd.exp10 import common as C
from gmmd.exp10.student import gaussian_stats_kl, standardized_mean_loss


LOG2PI = math.log(2.0 * math.pi)


class StatsData:
    def __init__(self, c, split, ids, js):
        self.rows = []
        for n in ids:
            anchors = C.load_anchor_states(c, split, n)
            for j in js:
                p = C.stats_path(c, split, n, j)
                if not p.exists(): raise FileNotFoundError(p)
                with np.load(p) as z:
                    self.rows.append(dict(split=split, n=int(n), j=int(j), x=anchors[j],
                                          mean=np.asarray(z["mean"][0], np.float32),
                                          lam=np.asarray(z["lam"][0], np.float64)))

    def batch(self, indices, device):
        rows = [self.rows[int(i)] for i in indices]
        return (torch.as_tensor(np.stack([r["x"] for r in rows]), device=device),
                torch.as_tensor([r["j"] for r in rows], device=device, dtype=torch.long),
                torch.as_tensor(np.stack([r["mean"] for r in rows]), device=device),
                torch.as_tensor(np.stack([r["lam"] for r in rows]), device=device))


def _reference_intervals(c, teacher, train, js, tag):
    parts = C.late_intervals(teacher, c)
    path = C.out_dir(c) / f"references_{tag}.json"
    if path.exists(): return json.loads(path.read_text())["intervals"]
    by_j = {}
    for row in train.rows: by_j.setdefault(row["j"], []).append(row["lam"])
    intervals = []
    for iv in parts:
        if iv.j in by_j:
            ref = np.median(np.stack(by_j[iv.j]), axis=0)
            source = f"median of {len(by_j[iv.j])} training-condition MLE band variances"
        else:
            if iv.terminal:
                raise RuntimeError("terminal interval requires empirical training statistics")
            ref = np.full(144, max(iv.v_anc, np.finfo(np.float64).tiny))
            source = "unused pilot interval: analytical ancestral variance"
        intervals.append(dict(j=iv.j, step_start=iv.step_start, step_end=iv.step_end,
                              sigma_start=iv.sigma_start, mean_gap=iv.mean_gap,
                              log_lamref=np.log(ref).tolist(), terminal=iv.terminal,
                              reference_source=source))
    C.dump(dict(tag=tag, train_conditions=len(train.rows), trained_intervals=list(js), intervals=intervals), path)
    return intervals


@torch.no_grad()
def evaluate(net, data, basis, device, batch=4):
    net.eval(); vals, means = [], []
    for s in range(0, len(data.rows), batch):
        ids = range(s, min(s + batch, len(data.rows)))
        x, j, m, lam = data.batch(ids, device)
        _, pm, pl = net(x, j)
        vals.extend(gaussian_stats_kl(m.reshape(len(x), -1), lam, pm[:, 0].reshape(len(x), -1), pl[:, 0], basis).cpu().tolist())
        means.extend(standardized_mean_loss(m.reshape(len(x), -1), lam, pm[:, 0].reshape(len(x), -1), basis).cpu().tolist())
    net.train()
    return dict(kl=float(np.mean(vals)), mean=float(np.mean(means)), n=len(vals))


@torch.no_grad()
def evaluate_by_jump(net, data, basis, device, batch=4):
    """Absolute empirical NLL and its parameter-dependent KL, grouped by jump index."""
    net.eval()
    rows = []
    for s in range(0, len(data.rows), batch):
        ids = range(s, min(s + batch, len(data.rows)))
        x, j, m, lam = data.batch(ids, device)
        _, pm, pl = net(x, j)
        kl = gaussian_stats_kl(m.reshape(len(x), -1), lam,
                               pm[:, 0].reshape(len(x), -1), pl[:, 0], basis)
        mean = standardized_mean_loss(m.reshape(len(x), -1), lam,
                                      pm[:, 0].reshape(len(x), -1), basis)
        optimum = (0.5 * (LOG2PI + 1.0)
                   + 0.5 * (basis.n_b.double()[None] * torch.log(lam.double())).sum(1) / basis.d)
        for k in range(len(x)):
            rows.append(dict(j=int(j[k]), kl=float(kl[k]), mean=float(mean[k]),
                             absolute_nll=float(optimum[k] + kl[k])))
    net.train()
    by_jump = {}
    for j in sorted({r["j"] for r in rows}):
        rr = [r for r in rows if r["j"] == j]
        by_jump[str(j)] = dict(n=len(rr),
                               absolute_nll=float(np.mean([r["absolute_nll"] for r in rr])),
                               kl=float(np.mean([r["kl"] for r in rr])),
                               mean=float(np.mean([r["mean"] for r in rr])))
    return dict(n=len(rows), by_jump=by_jump,
                absolute_nll=float(np.mean([r["absolute_nll"] for r in rows])),
                kl=float(np.mean([r["kl"] for r in rows])),
                mean=float(np.mean([r["mean"] for r in rows])))


def balanced_jump_batch(step, batch_size, seed):
    """Exactly balance ten jumps over every five 8-row optimizer batches.

    The schedule is a pure function of the optimizer step, so checkpoint resume does not need
    hidden sampler state.  For the fixed batch size 8, each five-step block contains four copies
    of every jump in a deterministic random order.
    """
    B = int(batch_size)
    if B != 8:
        raise ValueError("the full no-validation protocol fixes batch_pairs=8")
    block, within = divmod(int(step), 5)
    g = torch.Generator().manual_seed(C.seed_of(int(seed), 910, block))
    base = torch.arange(10).repeat(4)
    order = base[torch.randperm(len(base), generator=g)]
    return order[within * B:(within + 1) * B].tolist()


def _atomic_torch_save(value, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def train_full_noval(c, device="cuda"):
    """Fixed 6,000-update alpha=0 full-ten-jump training with no validation dependency."""
    C.validate(c)
    fr, sc = c["full_run"], c["student_late"]
    if not (bool(fr["skip_pilot"]) and bool(fr["skip_gate"]) and not bool(fr["collect_validation"])):
        raise ValueError("full no-validation protocol flags are inconsistent")
    if float(fr["alpha"]) != 0.0 or int(sc["main_steps"]) != 6000:
        raise ValueError("full no-validation protocol requires alpha=0 and 6,000 updates")
    if int(fr["train_parents"]) != 64 or int(fr["intervals"]) != 10:
        raise ValueError("full no-validation protocol requires 64 parents x ten jumps")

    dev = torch.device(device)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    ids, js = list(range(64)), list(range(10))
    train_data = StatsData(c, "train", ids, js)
    if len(train_data.rows) != 640:
        raise RuntimeError(f"expected 640 training anchors, got {len(train_data.rows)}")
    tag = str(fr["tag"])
    out = C.out_dir(c) / "student" / tag
    out.mkdir(parents=True, exist_ok=True)

    teacher = C.build_teacher(c, dev)
    intervals = _reference_intervals(c, teacher, train_data, js, "full_noval")
    student = DCTMixtureStudent.from_teacher(
        teacher.model, C.c5cfg(c)["teacher"]["config"], intervals, n_components=1, perturb=0.0,
        seed=int(sc["seed"]), head_width=int(sc["head_width"]), embed_dim=int(sc["embed_dim"]),
        n_bands=144)
    meta = dict(tag=tag, pilot=False, validation=False, checkpoint_selection="final_ema",
                alpha=0.0, trained_intervals=js, terminal_target=c["late"]["terminal_target"],
                data="64 train parents x ten jumps x 64 exact teacher endpoints; K=1 sufficient statistics",
                objective="exact empirical DCT Gaussian NLL up to its parameter-independent optimum; alpha=0",
                teacher=teacher.describe(), basis=dict(kind="dct", n_radial=48, bands=144),
                balanced_sampling="exactly four examples per jump in every five 8-row updates",
                inference="teacher [0,1600), then ten conditional K=1 DCT draws; 1600 teacher calls + 10 student forwards")
    del teacher
    torch.cuda.empty_cache()

    student.to(dev).train()
    ema = DCTMixtureStudent.from_arch(student.arch()).to(dev)
    ema.load_state_dict(student.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    basis = DC.DCTBasis(tuple(student.image_shape), 48, device=dev, dtype=torch.float32)
    head_names = {n for n, _ in student.named_parameters()
                  if n.startswith("head.") or n.startswith("embed.")
                  or any(n.startswith(f"net.all_modules.{i}.") for i in student._out_idx)}
    trunk = [p for n, p in student.named_parameters() if p.requires_grad and n not in head_names]
    head = [p for n, p in student.named_parameters() if p.requires_grad and n in head_names]
    opt = torch.optim.AdamW([dict(params=trunk, lr=float(sc["lr"])),
                             dict(params=head, lr=float(sc["lr_head"]))],
                            betas=(0.9, 0.999), weight_decay=float(sc["weight_decay"]))
    base_lrs = [g["lr"] for g in opt.param_groups]
    parent_gen = torch.Generator().manual_seed(int(sc["seed"]))
    ck_last = out / "ckpt_last.pt"
    step = 0
    if ck_last.exists():
        ck = torch.load(ck_last, map_location="cpu", weights_only=False)
        if ck["meta"]["tag"] != tag or int(ck["step"]) > int(sc["main_steps"]):
            raise RuntimeError("full training checkpoint metadata mismatch")
        student.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        parent_gen.set_state(ck["parent_gen_state"])
        step = int(ck["step"])
        print(f"{tag}: resumed checkpoint at step {step}", flush=True)
    else:
        init = dict(arch=student.arch(), meta=meta, step=0, ema=ema.state_dict())
        _atomic_torch_save(init, out / "ckpt_init.pt")
        probe = torch.load(out / "ckpt_init.pt", map_location="cpu", weights_only=False)
        if probe["step"] != 0 or probe["meta"]["tag"] != tag:
            raise RuntimeError("initial checkpoint reload failed")
        del probe

    steps, B, warm = int(sc["main_steps"]), int(sc["batch_pairs"]), int(sc["warmup"])
    curves = out / "curves.jsonl"
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0, recent, verified_resume = time.perf_counter(), [], step > 0
    while step < steps:
        frac = step / max(1, steps)
        mult = min(1.0, (step + 1) / max(1, warm)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for group, lr in zip(opt.param_groups, base_lrs):
            group["lr"] = lr * mult
        jumps = balanced_jump_batch(step, B, int(sc["seed"]))
        parents = torch.randint(64, (B,), generator=parent_gen).tolist()
        indices = [int(n) * 10 + int(j) for n, j in zip(parents, jumps)]
        x, j, mean, lam = train_data.batch(indices, dev)
        _, pm, pl = student(x, j)
        per = gaussian_stats_kl(mean.reshape(B, -1), lam,
                                pm[:, 0].reshape(B, -1), pl[:, 0], basis)
        loss = per.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn_t = torch.nn.utils.clip_grad_norm_(student.parameters(), float(sc["grad_clip"]),
                                              error_if_nonfinite=True)
        gn = float(gn_t)
        opt.step()
        _ema_update(ema, student, float(sc["ema"]))
        step += 1
        recent.append(float(loss.detach()))

        if step % int(sc["eval_every"]) == 0 or step == steps:
            rec = dict(step=step, train_kl=float(np.mean(recent)), grad_norm=gn,
                       lr=opt.param_groups[0]["lr"], seconds=time.perf_counter() - t0,
                       finite=True, validation=None)
            _append(curves, rec)
            recent = []
            state = dict(arch=student.arch(), meta=meta, step=step, ema=ema.state_dict(),
                         model=student.state_dict(), opt=opt.state_dict(),
                         parent_gen_state=parent_gen.get_state())
            _atomic_torch_save(state, ck_last)
            if not verified_resume:
                probe = torch.load(ck_last, map_location="cpu", weights_only=False)
                if int(probe["step"]) != step or probe["meta"]["tag"] != tag:
                    raise RuntimeError("resumable checkpoint reload failed")
                del probe
                verified_resume = True
            print(f"{tag} step {step}: train KL {rec['train_kl']:.6f} grad {gn:.4f}", flush=True)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    training_seconds = time.perf_counter() - t0
    metrics = evaluate_by_jump(ema, train_data, basis, dev, batch=4)
    final = dict(arch=student.arch(), meta=meta, step=step, ema=ema.state_dict(),
                 training_metrics=metrics)
    _atomic_torch_save(final, out / "ckpt_final.pt")
    probe = torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=False)
    if int(probe["step"]) != steps or "ema" not in probe:
        raise RuntimeError("final EMA checkpoint reload failed")
    del probe
    C.dump(dict(tag=tag, alpha=0.0, pilot=False, validation=False, steps=step,
                completed=bool(step == steps), checkpoint_selection="final_ema",
                final_checkpoint=str(out / "ckpt_final.pt"), training_seconds=training_seconds,
                train_conditions=len(train_data.rows), metrics=metrics,
                parameters=count_parameters(student), trainable=count_parameters(student, True)),
           out / "train_summary.json")
    return tag


def alpha_tag(alpha, pilot=True):
    a = str(float(alpha)).replace(".", "p")
    return f"{'pilot' if pilot else 'main'}_a{a}"


def train(c, alpha, pilot=True, device="cuda"):
    C.validate(c)
    dev = torch.device(device)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    sc = c["student_late"]
    js = [int(v) for v in (sc["pilot_intervals"] if pilot else range(10))]
    train_ids = C.split_ids(c, "train", pilot=pilot)
    val_ids = C.split_ids(c, "val", pilot=pilot)
    train_data, val_data = StatsData(c, "train", train_ids, js), StatsData(c, "val", val_ids, js)
    tag = alpha_tag(alpha, pilot)
    out = C.out_dir(c) / "student" / tag
    out.mkdir(parents=True, exist_ok=True)
    teacher = C.build_teacher(c, dev)
    intervals = _reference_intervals(c, teacher, train_data, js, "pilot" if pilot else "main")
    ck_last = out / "ckpt_last.pt"
    ck = torch.load(ck_last, map_location="cpu", weights_only=False) if ck_last.exists() else None
    student = DCTMixtureStudent.from_teacher(
        teacher.model, C.c5cfg(c)["teacher"]["config"], intervals, n_components=1, perturb=0.0,
        seed=int(sc["seed"]), head_width=int(sc["head_width"]), embed_dim=int(sc["embed_dim"]), n_bands=144)
    meta = dict(tag=tag, pilot=pilot, alpha=float(alpha), trained_intervals=js, terminal_target=c["late"]["terminal_target"],
                data="64 actual teacher endpoints per condition; exact K=1 sufficient statistics",
                teacher=teacher.describe(), basis=dict(kind="dct", n_radial=48, bands=144),
                paired_optimization_seed=int(sc["seed"]),
                inference="x1600 then ten conditional K=1 DCT draws; no terminal teacher call")
    del teacher
    torch.cuda.empty_cache()
    student.to(dev).train()
    ema = DCTMixtureStudent.from_arch(student.arch()).to(dev)
    ema.load_state_dict(student.state_dict()); ema.eval()
    for p in ema.parameters(): p.requires_grad_(False)
    basis = DC.DCTBasis(tuple(student.image_shape), 48, device=dev, dtype=torch.float32)
    head_names = {n for n, _ in student.named_parameters()
                  if n.startswith("head.") or n.startswith("embed.")
                  or any(n.startswith(f"net.all_modules.{i}.") for i in student._out_idx)}
    trunk = [p for n, p in student.named_parameters() if p.requires_grad and n not in head_names]
    head = [p for n, p in student.named_parameters() if p.requires_grad and n in head_names]
    opt = torch.optim.AdamW([dict(params=trunk, lr=float(sc["lr"])), dict(params=head, lr=float(sc["lr_head"]))],
                            betas=(0.9, 0.999), weight_decay=float(sc["weight_decay"]))
    base_lrs = [g["lr"] for g in opt.param_groups]
    # Keep model initialization and minibatch order paired across alpha arms.  The auxiliary
    # mean-loss weight is the only intended training difference in this pilot comparison.
    gen = torch.Generator().manual_seed(int(sc["seed"]))
    step, best, stale = 0, float("inf"), 0
    if ck is not None:
        student.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen_state"]); step, best, stale = int(ck["step"]), float(ck["best"]), int(ck["stale"])
    else:
        init = dict(arch=student.arch(), meta=meta, step=0, ema=ema.state_dict(), val=evaluate(ema, val_data, basis, dev))
        torch.save(init, out / "ckpt_init.pt")
    steps = int(sc["pilot_steps"] if pilot else sc["main_steps"])
    B, warm = int(sc["batch_pairs"]), int(sc["warmup"])
    curves = out / "curves.jsonl"
    t0, recent = time.perf_counter(), []
    while step < steps and stale < int(sc["early_stop_evals"]):
        frac = step / max(1, steps)
        mult = min(1.0, (step + 1) / max(1, warm)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g, lr in zip(opt.param_groups, base_lrs): g["lr"] = lr * mult
        idx = torch.randint(len(train_data.rows), (B,), generator=gen).tolist()
        x, j, mean, lam = train_data.batch(idx, dev)
        _, pm, pl = student(x, j)
        pk = gaussian_stats_kl(mean.reshape(B, -1), lam, pm[:, 0].reshape(B, -1), pl[:, 0], basis)
        ma = standardized_mean_loss(mean.reshape(B, -1), lam, pm[:, 0].reshape(B, -1), basis)
        loss = (pk + float(alpha) * ma).mean()
        if not torch.isfinite(loss): raise FloatingPointError(f"nonfinite loss at {step}")
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), float(sc["grad_clip"])))
        opt.step(); _ema_update(ema, student, float(sc["ema"])); step += 1
        recent.append(float(loss.detach()))
        if step % int(sc["eval_every"]) == 0 or step == steps:
            val = evaluate(ema, val_data, basis, dev)
            improved = val["kl"] < best
            if improved: best, stale = val["kl"], 0
            else: stale += 1
            rec = dict(step=step, train=float(np.mean(recent)), val=val, grad_norm=gn,
                       lr=opt.param_groups[0]["lr"], best=best, stale=stale, seconds=time.perf_counter() - t0)
            _append(curves, rec); recent = []
            state = dict(arch=student.arch(), meta=meta, step=step, ema=ema.state_dict(), best=best, val=val)
            if improved: torch.save(state, out / "ckpt_best.pt")
            if step % int(sc["ckpt_every"]) == 0 or step == steps:
                tmp = out / "ckpt_last.tmp.pt"
                torch.save(dict(state, model=student.state_dict(), opt=opt.state_dict(), stale=stale,
                                gen_state=gen.get_state()), tmp); os.replace(tmp, ck_last)
            print(f"{tag} step {step}: train {rec['train']:.6f} val KL {val['kl']:.6f} mean {val['mean']:.6f} stale {stale}", flush=True)
    final = dict(arch=student.arch(), meta=meta, step=step, ema=ema.state_dict(), best=best,
                 stopped_early=stale >= int(sc["early_stop_evals"]))
    torch.save(final, out / "ckpt_final.pt")
    C.dump(dict(tag=tag, alpha=float(alpha), pilot=pilot, steps=step, best_val_kl=best, stale=stale,
                seconds=time.perf_counter() - t0, train_conditions=len(train_data.rows), val_conditions=len(val_data.rows),
                parameters=count_parameters(student), trainable=count_parameters(student, True)), out / "train_summary.json")
    return tag
