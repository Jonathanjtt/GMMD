"""Exp16: crossed root/branch budgets with shared, intersection-only initialization.

No existing scientific source or checkpoint is modified. New-root evaluation is
handled by data_budget_confirmation, after all checkpoints have been selected.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from gmmd.experiments import gmm_first_model_v2 as M
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import single_segment_recovery as R
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT, sha

SOURCE = R.SOURCE


def arm_name(k, roots, branches):
    return f'k{k}_r{roots}_b{branches}'


def arm_specs():
    return [dict(k=k, roots=r, branches=b, name=arm_name(k, r, b))
            for r, b in [(64, 2), (64, 8), (256, 2), (256, 8)] for k in [1, 4]]


def subset_data(data, roots, branches):
    """Nested budgets; slicing never gives the fitter access to unused targets."""
    return dict(x=data['x'][:roots], t=data['t'][:roots],
                y=data['y'][:roots, :branches], seeds=data['seeds'][:roots])


@torch.no_grad()
def budget_metrics(model, data):
    # Exact native likelihood + spatial moments at every log, on the full split.
    return R.metrics(model, data)


def fit(out, spec, protocol, device):
    folder = out/'neural'/spec['name']
    folder.mkdir(parents=True, exist_ok=True)
    ph = sha(out/'protocol.json')
    if (folder/'result.json').exists():
        result = json.loads((folder/'result.json').read_text())
        assert result['completed'] and result['protocol_sha256'] == ph
        assert sha(folder/'best.pt') == result['model_sha256']
        return
    cfg = protocol['neural_training']
    all_train = R.load_data('train', device)
    train = subset_data(all_train, spec['roots'], spec['branches'])
    val = R.load_data('val', device)
    # Every arm initializes from exactly the same intersection of permitted data.
    init_data = subset_data(all_train, 64, 2)
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    model = M.Student(spec['k'], width=32, rank=4).to(device)
    initial_samples = init_data['y'].reshape(-1, 3, 256, 256).cpu().numpy()
    initialization = M.initialize_from_samples(model, initial_samples)
    initial_hash = state_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    history, start, best, best_step = [], 0, float('inf'), 0
    began = time.perf_counter()
    latest = folder/'latest.pt'
    if latest.exists():
        packet = torch.load(latest, map_location=device, weights_only=False)
        assert packet['protocol_sha256'] == ph and packet['initial_state_sha256'] == initial_hash
        model.load_state_dict(packet['model']); optimizer.load_state_dict(packet['optimizer'])
        rng.bit_generator.state = packet['rng']; torch.set_rng_state(packet['torch_rng'].cpu())
        if str(device).startswith('cuda'):
            torch.cuda.set_rng_state(packet['cuda_rng'].cpu())
        history, start, best, best_step = packet['history'], packet['step'], packet['best'], packet['best_step']
    else:
        first = dict(step=0, train=budget_metrics(model, train), val=budget_metrics(model, val))
        history = [first]; best = first['val']['native']
        E.atomic_torch(folder/'best.pt', dict(model=model.state_dict(), step=0, spec=spec,
            protocol_sha256=ph, initial_state_sha256=initial_hash))
        B.atomic_json(folder/'history.json', history)
    # Retain unobserved branches on fitted roots as an evaluation-only diagnostic.
    branch_holdout = None
    if spec['branches'] == 2:
        branch_holdout = dict(x=train['x'], t=train['t'], seeds=train['seeds'],
                              y=all_train['y'][:spec['roots'], 2:])
    stop_reason = 'maximum_updates'
    for step in range(start, cfg['max_steps']):
        model.train()
        ids = rng.integers(len(train['seeds']), size=cfg['batch'])
        branches = rng.integers(spec['branches'], size=cfg['batch'])
        optimizer.zero_grad(set_to_none=True)
        loss = M.nll(train['y'][ids, branches], model(train['x'][ids], train['t'][ids])).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite exact native NLL')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        if not torch.isfinite(norm):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step()
        if (step+1) % cfg['every']:
            continue
        row = dict(step=step+1, train=budget_metrics(model, train), val=budget_metrics(model, val),
                   seconds=time.perf_counter()-began)
        history.append(row)
        improved = row['val']['native'] < best
        if improved:
            best, best_step = row['val']['native'], step+1
        packet = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step+1,
            spec=spec, protocol_sha256=ph, initial_state_sha256=initial_hash, best=best,
            best_step=best_step, history=history, rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state())
        if str(device).startswith('cuda'):
            packet['cuda_rng'] = torch.cuda.get_rng_state()
        E.atomic_torch(latest, packet)
        if improved:
            E.atomic_torch(folder/'best.pt', {key: value for key, value in packet.items()
                if key not in ['optimizer', 'rng', 'torch_rng', 'cuda_rng']})
        B.atomic_json(folder/'history.json', history)
        print('BUDGET TRAIN', spec['name'], step+1, 'train', row['train']['native'],
              'val', row['val']['native'], 'best', best_step, flush=True)
        if step+1 >= cfg['min_steps'] and step+1-best_step >= cfg['patience']:
            stop_reason = 'validation_plateau'
            break
    packet = torch.load(folder/'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(packet['model'])
    result = dict(completed=True, spec=spec, steps=history[-1]['step'], selected_step=packet['step'],
        stop_reason=stop_reason, initial_state_sha256=initial_hash, initialization=initialization,
        protocol_sha256=ph, model_sha256=sha(folder/'best.pt'),
        train=budget_metrics(model, train), val=budget_metrics(model, val),
        initial_train=history[0]['train'], initial_val=history[0]['val'],
        unseen_training_root_branches=(budget_metrics(model, branch_holdout) if branch_holdout else None),
        limits='One fixed training random seed; root bootstrap on future roots is conditional on these fits. '
               'No claim that fourfold scaling proves sufficiency or the asymptotic learning curve.')
    B.atomic_json(folder/'result.json', result)
    print('BUDGET TRAIN COMPLETE', spec['name'], 'selected', packet['step'], flush=True)


def state_digest(model):
    import hashlib
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load(out, spec, device):
    folder = out/'neural'/spec['name']
    result = json.loads((folder/'result.json').read_text())
    assert result['completed'] and result['protocol_sha256'] == sha(out/'protocol.json')
    assert sha(folder/'best.pt') == result['model_sha256']
    packet = torch.load(folder/'best.pt', map_location=device, weights_only=False)
    assert packet['protocol_sha256'] == sha(out/'protocol.json')
    model = M.Student(spec['k'], width=32, rank=4).to(device).eval()
    model.load_state_dict(packet['model']); model.requires_grad_(False)
    return model
