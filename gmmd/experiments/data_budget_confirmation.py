"""Exp16: independent-root confirmation of data, amortization and mixture effects.

One registered batch, no adaptive sweeps. Fresh-root direct fits use disjoint
train/validation branches; test branches are opened only after all selections
are sealed. Neural data-budget fits use only the existing training/validation
bank. Direct fitted models are conditional diagnostics, not inference accelerators.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as TF

from gmmd import pipeline as P, diagnostics as D
from gmmd.experiments import data_budget_training as N
from gmmd.experiments import fixed_state_gmm as G
from gmmd.experiments import gmm_first_model_v2 as M
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import latent_bank as B
from gmmd.experiments.moment_matched_capacity import collapse
from gmmd.experiments.transition_student import load_teacher, setup
from gmmd.experiments.transition_student_evaluation import energy
from gmmd.experiments.multiscale_transition import pool_parameters
from gmmd.experiments.latent_feasibility import ROOT, sha

OUT = ROOT/'outputs/exp16_data_budget_confirmation_2026-12-01'
SEEDS = list(range(16100001, 16100017))
START, END = 800, 1184
MODEL_KEYS = ('weights', 'means', 'noise', 'loadings')


def stream(seed, stage, branch=0):
    return int(np.random.SeedSequence([20261201, 16, int(seed), int(stage), int(branch)])
               .generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))


def branch_split():
    return dict(train=list(range(64)), val=list(range(64, 80)),
                test=list(range(80, 112)), teacher_reference=list(range(112, 128)))


def register(out=OUT):
    parent = json.loads((N.SOURCE/'protocol.json').read_text())
    files = set(parent['sources']) | {
        'gmmd/experiments/data_budget_training.py', 'gmmd/experiments/data_budget_confirmation.py',
        'gmmd/experiments/single_segment_recovery.py', 'gmmd/experiments/fixed_state_gmm.py',
        'gmmd/experiments/moment_matched_capacity.py', 'gmmd/experiments/multiscale_transition.py',
        'gmmd/experiments/transition_student_evaluation.py', 'gmmd/features.py', 'gmmd/diagnostics.py',
        'gmmd/experiments/latent_bank.py', 'gmmd/experiments/latent_feasibility.py',
        'gmmd/experiments/latent_local_covariance.py', 'run/start_exp16.py', 'run/exp16_status.py',
        'run/exp11_gmm_first.sbatch', 'tests/test_data_budget_confirmation.py'}
    sources = {rel: sha(ROOT/rel) for rel in sorted(files)}
    assert all(sources[rel] == digest for rel, digest in parent['sources'].items())
    protocol = dict(experiment='exp16_data_budget_and_independent_mixture_confirmation',
        registered_sources=sources, parent_protocol_sha256=sha(N.SOURCE/'protocol.json'),
        checkpoint=parent['checkpoint'], checkpoint_sha256=parent['checkpoint_sha256'],
        teacher_config=parent['teacher_config'], seeds=SEEDS, shards=4,
        segment=dict(start=START, end=END), branches=branch_split(),
        fresh_roots='16 new native-prior roots, no seed/appearance rejection. Independent of every old '
                    'train/validation/test root. Random streams namespace20261201,16.',
        collection=dict(prefix_steps=800, branches=128, endpoint_steps=384, chunk=8,
            maximum_prefix_score_examples=12800, maximum_transition_score_examples=786432),
        old_data_manifests={f'collect_trainval_shard{i}_complete.json':
            sha(N.SOURCE/f'collect_trainval_shard{i}_complete.json') for i in range(4)},
        neural_arms=N.arm_specs(),
        neural_training=dict(seed=20261201, max_steps=10000, min_steps=4000, patience=3000,
            every=1000, batch=4, lr=.0002, weight_decay=.0001,
            model='Unchanged full-RGB Student v2,width32,rank4,K1/K4,ordinary exact NLL/D.',
            initialization='Per K identical full state from only first64 old TRAIN roots x first2 '
                           'branches, shared by all four budgets; no pretrained weights or other branches.',
            selection='Lowest exact native NLL on all64 old validation roots x8 branches; '
                      'initial eligible. No fresh-root results select checkpoints or training settings.',
            metrics='Full assigned training split and full old validation split at every log; '
                    'selected two-branch arms additionally evaluate unused6 branches on their training roots.',
            limits='One fixed training random seed; fourfold data contrasts do not prove sufficiency '
                   'or extrapolate a power law. Smaller budgets intentionally receive more reuse per example.'),
        direct_fit=dict(sample_sizes=[8, 32, 64], components=[1, 4], rank=4,
            restarts=[20261201, 20261202], max_iterations=40, min_iterations=6,
            tolerance_per_dim=1e-6, coordinate_floor_fraction=.05,
            global_floor_fraction=.001, absolute_floor=1e-6,
            initialization='Training-only16x16 block-average kmeans labels; native-coordinate means/noise; '
                           'nonzero8x8-smoothed training residual factors. Same family/EM as Exp8.',
            selection='For EACH size/K choose restart+iteration by16 independent validation branches '
                      'NLL only; seal all16 roots and all8 neural checkpoints before opening test branches.',
            control='For every selected K4 construct exact-full-moment K1 retaining all20 factor columns. '
                    'No PCA, truncation, variance temperature or teacher calls in model sampling.',
            limits='Per-condition fits cannot generalize to new states and are not usable accelerators. '
                   'A finite set of EM restarts does not prove the optimum or a universal capacity bound.'),
        evaluation=dict(draws=64, test_branches=32, teacher_reference_branches=16,
            primary=[['nn_k4_r256_b8', 'nn_k1_r256_b8'],
                     ['direct_n64_k4', 'direct_n64_k1'],
                     ['direct_n64_k4', 'direct_n64_matched_k1']],
            primary_metric='Unbiased normalized-DINO conditional energy after ONE common endpoint '
                           'Tweedie projection at1184; no repair or sample ranking.',
            uncertainty='Independent root is the unit;10000 root bootstrap resamples. Report95% and '
                        'Bonferroni98.333% intervals for the3 planned primary contrasts. '
                        'Intervals are bootstrap approximations with16 roots,not exact finite-sample guarantees.',
            meaningful_energy_advantage=.01, teacher_energy_gap_tolerance=.02,
            decision='A K4 advantage needs delta<=-0.01 and adjusted interval upper<0. '
                     'Teacher proximity requires the upper95% interval of model minus independent '
                     'teacher-reference energy<=0.02; it is a feature-metric margin,not image-quality equivalence.',
            final_methods=['teacher2000', 'teacher1616', 'nn_k1_r256_b8', 'nn_k4_r256_b8',
                           'nn_matched_k1', 'direct_n64_k1', 'direct_n64_k4', 'direct_n64_matched_k1'],
            final='Fixed first model draw/root; teacher reference branch112; common816-step suffix '
                  '1184:2000. Same-budget teacher uses800 prefix+816 distributed coarse steps800:2000. '
                  'Report all16 images,paired-root MMD excluding within-root cross pairs,cosine and spread.',
            no_acceleration_claim='Direct fitting requires teacher data for the input itself. Neural jumps '
                  'cost800 prefix+816 suffix+1 student=1616 teacher calls,matched-collapse construction adds '
                  'computation. Endpoint projection is evaluation-only and charged separately.',
            no_new_round='No automatic further training,weight sweep,branch collection or four-jump experiment.'),
        limits='Separate local per-condition estimation from neural amortization and unseen-root prediction. '
               'Finite-moment matching to a fitted GMM is not matching teacher covariance. '
               'A nonsignificant shape contrast does not prove Gaussianity or equivalence.')
    out.mkdir(parents=True, exist_ok=True)
    path = out/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Frozen Exp16 protocol/source changed'
    else:
        B.atomic_json(path, protocol)
        for rel in sources:
            target = out/'sources'/rel; target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT/rel).read_bytes())
    return protocol


def save(out, path, **values):
    B.atomic_npz(path, protocol_sha256=sha(out/'protocol.json'), **values)


def read(out, path):
    with np.load(path, allow_pickle=False) as a:
        result = {key: a[key] for key in a.files}
    assert str(result['protocol_sha256']) == sha(out/'protocol.json'), str(path)
    return result


@torch.no_grad()
def collect(out, seed, teacher, batch):
    folder = out/f'cases/{seed}'; folder.mkdir(parents=True, exist_ok=True)
    prefix = folder/'prefix.npz'
    if not prefix.exists():
        state = P.prior_sample(teacher, [seed])
        gens = P.Generators([stream(seed, 1)], 'prefix', teacher.device)
        state, _, calls = P.fine_steps(teacher, state, 0, START, gens, batch)
        assert calls == START
        save(out, prefix, state=state.cpu().numpy(), seed=seed,
             meta=E.noise_metadata(teacher), teacher_examples=calls)
    a = read(out, prefix)
    for lo in range(0, 128, 8):
        path = folder/f'branches_{lo:03d}.npz'
        if path.exists():
            read(out, path)
            continue
        ids = list(range(lo, lo+8)); seeds = [stream(seed, 2, b) for b in ids]
        x = torch.as_tensor(np.repeat(a['state'], 8, axis=0), device=teacher.device)
        gens = P.Generators(seeds, 'segment', teacher.device)
        target, _, calls = P.fine_steps(teacher, x, START, END, gens, batch)
        assert calls == 8*(END-START)
        assert torch.isfinite(target).all(), 'Nonfinite collected teacher targets'
        assert not torch.equal(target[0], target[1]), 'Repeated teacher branches'
        save(out, path, targets=target.cpu().numpy(), branches=ids,
             branch_seeds=seeds, teacher_examples=calls)
        print('EXP16 COLLECT', seed, lo+8, '/128', flush=True)


def targets(out, seed, ids):
    """Only open branch chunks intersecting the requested split."""
    ids = list(ids); pieces = {}
    for lo in sorted(set(i//8*8 for i in ids)):
        a = read(out, out/f'cases/{seed}/branches_{lo:03d}.npz')
        np.testing.assert_array_equal(a['branches'], np.arange(lo, lo+8))
        for b, value in zip(a['branches'], a['targets']):
            if int(b) in ids:
                pieces[int(b)] = value
    return np.stack([pieces[i] for i in ids])


def tensors_for_root(out, seed, device, ids):
    a = read(out, out/f'cases/{seed}/prefix.npz')
    a['targets'] = targets(out, seed, ids)
    return E.tensors(a, device)


def array_model(model):
    return {key: value.detach().cpu().numpy() for key, value in model.items()}


def torch_model(model, device):
    return {key: torch.as_tensor(model[key], dtype=torch.float64, device=device) for key in MODEL_KEYS}


def fit_direct(out, seed, protocol, device):
    cfg = protocol['direct_fit']; folder = out/f'cases/{seed}/models'
    folder.mkdir(exist_ok=True)
    # Deliberately never read branches80:128 here.
    _, _, all_train, _, _ = tensors_for_root(out, seed, device, range(64))
    _, _, val, _, _ = tensors_for_root(out, seed, device, range(64, 80))
    all_train, val = all_train.double(), val.double()
    for count in cfg['sample_sizes']:
        x = all_train[:count]
        features = TF.avg_pool2d(x.reshape(count, 3, 256, 256), 16).flatten(1)
        variance = x.var(0, unbiased=False)
        floor = torch.maximum(cfg['coordinate_floor_fraction']*variance,
            variance.new_full(variance.shape, max(cfg['absolute_floor'], cfg['global_floor_fraction']*float(variance.mean()))))
        for k in cfg['components']:
            path = folder/f'n{count}_k{k}.npz'
            if path.exists():
                existing = read(out, path)
                matched_path = folder/f'n{count}_matched_k1.npz'
                if k == 4 and not matched_path.exists():
                    matched = collapse(torch_model(existing, device))
                    save(out, matched_path, **array_model(matched), basis='pixel',
                         source_sha256=sha(path), seed=seed, count=count)
                continue
            options = []; best = None; best_score = float('inf')
            for restart in cfg['restarts']:
                rng = np.random.default_rng([restart, seed, count])
                ids = rng.choice(count, size=4, replace=False)
                initial_factors = TF.interpolate(TF.avg_pool2d(
                    (x[ids]-x.mean(0)).reshape(4, 3, 256, 256), 8), size=(256, 256),
                    mode='bilinear', align_corners=False).flatten(1).T*.1
                initial = G.initialize(x, k, 4, floor, restart+seed, features, initial_factors)
                model, meta = G.fit_model(x, val, initial, floor, cfg)
                meta['restart'] = restart; options.append(meta)
                if meta['selected_val_nll_per_dim'] < best_score:
                    best_score = meta['selected_val_nll_per_dim']; best = model
                    selected = dict(restart=restart, iteration=meta['selected_iteration'])
            assert best is not None
            save(out, path, **array_model(best), basis='pixel', seed=seed, count=count, k=k,
                 metadata_json=json.dumps(dict(options=options, selected=selected)), floor=floor.cpu().numpy())
            if k == 4:
                matched = collapse(best)
                save(out, folder/f'n{count}_matched_k1.npz', **array_model(matched), basis='pixel',
                     source_sha256=sha(path), seed=seed, count=count)
            print('EXP16 DIRECT FIT', seed, count, k, selected, 'val', best_score, flush=True)


def sample_arrays(model, count, seed):
    """Sample without allocating an N x D x rank indexed factor tensor."""
    w = np.asarray(model['weights'], dtype=np.float64); w = w/w.sum()
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(w), count, p=w)
    mu, v, u = (np.asarray(model[key], dtype=np.float64) for key in ('means', 'noise', 'loadings'))
    value = rng.standard_normal((count, mu.shape[1]))*np.sqrt(v[labels])+mu[labels]
    low = rng.standard_normal((count, u.shape[-1]))
    for k in range(len(w)):
        idx = np.flatnonzero(labels == k)
        if len(idx) and u.shape[-1]:
            value[idx] += low[idx]@u[k].T
    return value, labels


def from_neural(parameters):
    w, mu, v, u = parameters
    return dict(weights=w[0].double().exp(), means=mu[0].double(),
                noise=v[0].double(), loadings=u[0].double())


@torch.no_grad()
def spatial_and_density(model, target):
    params = (model['weights'].log()[None], model['means'][None], model['noise'][None], model['loadings'][None])
    answer = dict(nll_per_dim=-float(G.expectation(target.double(), model)[0].mean()/target.shape[1]))
    for scale in [1, 16, 64, 256]:
        pp = pool_parameters(params, scale) if scale > 1 else params
        mean, variance = M.physical_moments(pp)
        y = TF.avg_pool2d(target.reshape(-1, 3, 256, 256), scale).flatten(1) if scale > 1 else target
        empirical = y.var(0, unbiased=True).mean()
        answer[f'p{scale}_variance_ratio'] = float(variance.mean()/empirical)
        answer[f'p{scale}_excess_mean_mse'] = float((mean[0]-y.mean(0)).square().mean()-empirical/len(y))
    return answer


def assert_selection_closed(out, protocol):
    for shard in range(4):
        packet = json.loads((out/f'worker{shard}_complete.json').read_text())
        assert packet['completed'] and packet['protocol_sha256'] == sha(out/'protocol.json')
        assert len(packet['selected_models']) == 38, 'Incomplete selected-model seal'
        for rel, digest in packet['selected_models'].items():
            assert sha(out/rel) == digest, rel
        assert len(packet['collected_files']) == 68, 'Incomplete collection seal'
        for rel, digest in packet['collected_files'].items():
            assert sha(out/rel) == digest, rel


@torch.no_grad()
def evaluate_root(out, seed, protocol, teacher, neural, batch):
    from gmmd.features import extract
    folder = out/f'cases/{seed}'; path = folder/'evaluation.npz'
    if path.exists():
        cached = read(out, path)
        make_panels(out, seed, cached, protocol)
        return json.loads(str(cached['metrics_json']))
    a = read(out, folder/'prefix.npz')
    raw_targets = targets(out, seed, range(128))
    entry = dict(a, targets=raw_targets)
    x, t, y, base, scale = E.tensors(entry, teacher.device)
    shown = E.score_visible(teacher, torch.as_tensor(raw_targets, device=teacher.device), END, batch)
    target_features = extract('dinov2_vitb14', shown, device=teacher.device, batch_size=batch)
    test_features, ref_features = target_features[80:112], target_features[112:128]
    model_map = {}
    for count in [8, 32, 64]:
        for name in ['k1', 'k4', 'matched_k1']:
            model_map[f'direct_n{count}_{name}'] = torch_model(read(out, folder/f'models/n{count}_{name}.npz'), teacher.device)
    for name, model in neural.items():
        model_map['nn_'+name] = from_neural(model(x, t))
    model_map['nn_matched_k1'] = collapse(model_map['nn_k4_r256_b8'])
    previews = dict(teacher_test=(shown[80:84]*255).astype(np.uint8))
    feature_arrays = dict(teacher_test_features=test_features, teacher_reference_features=ref_features)
    teacher_energy = energy(ref_features, test_features)
    rows = {}; first_states = {}
    for name, model in model_map.items():
        count = int(name.split('_n')[1].split('_')[0]) if name.startswith('direct') else 0
        sample_seed = stream(seed, 10+count)
        samples, labels = sample_arrays(array_model(model), protocol['evaluation']['draws'], sample_seed)
        raw = (base+scale*samples.reshape(-1, 3, 256, 256)).astype(np.float32)
        visible = E.score_visible(teacher, torch.as_tensor(raw, device=teacher.device), END, batch)
        features = extract('dinov2_vitb14', visible, device=teacher.device, batch_size=batch)
        row = spatial_and_density(model, y[80:112])
        row.update(energy=energy(features, test_features), teacher_excess_energy=energy(features, test_features)-teacher_energy,
            effective_components=float((-(model['weights']*model['weights'].log()).sum()).exp()))
        rows[name] = row
        previews[name] = (visible[:4]*255).astype(np.uint8)
        feature_arrays[name+'_features'] = features
        feature_arrays[name+'_labels'] = labels
        first_states[name] = raw[:1]
        print('EXP16 CONDITIONAL', seed, name, row['energy'], flush=True)
    final_images = {}; final_features = {}
    for name in protocol['evaluation']['final_methods']:
        gens = P.Generators([stream(seed, 50)], 'suffix', teacher.device)
        if name == 'teacher1616':
            state = torch.as_tensor(a['state'], device=teacher.device)
            _, mean, calls = P.coarse_steps(teacher, state, START, 2000, 816, gens, batch)
        else:
            raw = raw_targets[112:113] if name == 'teacher2000' else first_states[name]
            state = torch.as_tensor(raw, device=teacher.device)
            _, mean, calls = P.fine_steps(teacher, state, END, 2000, gens, batch)
        assert calls == 816
        images = mean.clamp(0, 1).cpu().numpy()
        final_images[name+'_final_images'] = images
        final_features[name+'_final_features'] = extract('dinov2_vitb14', images, device=teacher.device, batch_size=batch)
    metrics = dict(seed=seed, models=rows, teacher_energy=teacher_energy,
        teacher_examples=dict(prefix=800, collected_transitions=128*384,
            endpoint_projections=128+len(model_map)*protocol['evaluation']['draws'],
            final_suffixes=len(protocol['evaluation']['final_methods'])*816),
        limits=protocol['limits'])
    save(out, path, metrics_json=json.dumps(metrics), **feature_arrays,
         **{key+'_preview': value for key, value in previews.items()}, **final_images, **final_features)
    make_panels(out, seed, read(out, path), protocol)
    print('EXP16 ROOT COMPLETE', seed, flush=True)
    return metrics


def make_panels(out, seed, packet, protocol):
    """Panels are reconstructible if execution stopped after the atomic data save."""
    from gmmd.experiments.latent_local_covariance import mosaic
    folder = out/f'cases/{seed}'
    for kind in ['direct', 'nn']:
        path = folder/f'{kind}_conditional.png'
        if path.exists():
            continue
        names = ['teacher_test']+[key[:-8] for key in packet if key.endswith('_preview') and key.startswith(kind)]
        mosaic([packet[name+'_preview'].astype(float)/255 for name in names], path, names)
    if not (folder/'final.png').exists():
        names = protocol['evaluation']['final_methods']
        mosaic([packet[name+'_final_images'] for name in names], folder/'final.png', names)


def paired_root_mmd(x, y, bandwidth):
    """Exclude all same-root cross terms, since x_i and y_i share a prefix."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert len(x) == len(y) and len(x) > 1
    kernel = lambda a, b: np.exp(-np.square(a[:, None]-b[None]).sum(-1)/(2*bandwidth**2))
    mask = ~np.eye(len(x), dtype=bool)
    return float((kernel(x, x)[mask]+kernel(y, y)[mask]-2*kernel(x, y)[mask]).mean())


def interval(values):
    values = np.asarray(values, float)
    rng = np.random.default_rng(20261201)
    draws = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
    return dict(mean=float(values.mean()), bootstrap95=np.quantile(draws, [.025, .975]).tolist(),
        bootstrap_primary_adjusted=np.quantile(draws, [.05/6, 1-.05/6]).tolist(), roots=len(values))


def worker(args, protocol):
    seeds = SEEDS[args.shard::4]
    teacher = load_teacher(protocol, args.device)
    for seed in seeds:
        collect(args.out, seed, teacher, args.batch)
    del teacher
    if str(args.device).startswith('cuda'):
        torch.cuda.empty_cache()
    for seed in seeds:
        fit_direct(args.out, seed, protocol, args.device)
    for spec in protocol['neural_arms'][args.shard*2:args.shard*2+2]:
        N.fit(args.out, spec, protocol, args.device)
    selected = {}
    collected = {}
    for seed in seeds:
        for path in (args.out/f'cases/{seed}/models').glob('*.npz'):
            selected[str(path.relative_to(args.out))] = sha(path)
        for path in (args.out/f'cases/{seed}').glob('*.npz'):
            if path.name == 'prefix.npz' or path.name.startswith('branches_'):
                collected[str(path.relative_to(args.out))] = sha(path)
    for spec in protocol['neural_arms'][args.shard*2:args.shard*2+2]:
        path = args.out/f'neural/{spec["name"]}/best.pt'
        selected[str(path.relative_to(args.out))] = sha(path)
    B.atomic_json(args.out/f'worker{args.shard}_complete.json', dict(completed=True, seeds=seeds,
        protocol_sha256=sha(args.out/'protocol.json'), selected_models=selected, collected_files=collected))


def gpu_preflight(args, protocol):
    """Production shapes/gradient/teacher/features smoke test, old training data only."""
    from gmmd.features import extract
    data = N.R.load_data('train', args.device, N.E.SPLITS['train'][:2])
    checks = []
    for k in [1, 4]:
        torch.manual_seed(protocol['neural_training']['seed'])
        model = M.Student(k).to(args.device)
        M.initialize_from_samples(model, data['y'][:, :2].reshape(-1, 3, 256, 256).cpu().numpy())
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0002)
        loss = M.nll(data['y'][:, 0], model(data['x'], data['t'])).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        assert torch.isfinite(grad); optimizer.step()
        with torch.no_grad():
            params = model(data['x'][:1], data['t'][:1])
            stats = N.budget_metrics(model, N.subset_data(data, 1, 2))
            assert all(np.isfinite(v) for v in stats.values() if isinstance(v, (int, float)))
            direct = from_neural(params); matched = collapse(direct)
            original_mean, original_var = M.physical_moments(params)
            matched_params = (matched['weights'].log()[None], matched['means'][None],
                              matched['noise'][None], matched['loadings'][None])
            mean, var = M.physical_moments(matched_params)
            torch.testing.assert_close(mean, original_mean.double(), rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(var, original_var.double(), rtol=2e-6, atol=2e-6)
        checks.append(f'K{k}:native256 gradient/update,pooled metrics,exact collapse')
        del model, optimizer
    with torch.no_grad():
        train = data['y'][0, :4].double(); val = data['y'][0, 4:].double()
        variance = train.var(0, unbiased=False); floor = (variance*.05).clamp_min(.001)
        features = TF.avg_pool2d(train.reshape(4, 3, 256, 256), 16).flatten(1)
        initial_factors = .01*(train-train.mean(0)).T
        for k in [1, 4]:
            initial = G.initialize(train, k, 4, floor, 1600, features, initial_factors)
            fitted, meta = G.fit_model(train, val, initial, floor,
                dict(max_iterations=2, min_iterations=1, tolerance_per_dim=1e-6))
            assert meta['monotonic']
            native = -G.expectation(val, fitted)[0]/val.shape[1]
            params = (fitted['weights'].log()[None], fitted['means'][None],
                      fitted['noise'][None], fitted['loadings'][None])
            torch.testing.assert_close(native, M.nll(val, params), atol=1e-8, rtol=1e-8)
    checks.append('Native196608-coordinate K1/K4 EM and independent density agreement')
    teacher = load_teacher(protocol, args.device)
    entry = E.read(N.SOURCE, N.SOURCE/f'data/train/{E.SPLITS["train"][0]}.npz')
    state = torch.as_tensor(entry['targets'][:2], device=args.device)
    gens = P.Generators([stream(1600, 7, i) for i in range(2)], 'suffix', args.device)
    state, _, calls = P.fine_steps(teacher, state, END, END+1, gens, args.batch)
    assert calls == 2 and torch.isfinite(state).all()
    visible = E.score_visible(teacher, state, END+1, args.batch)
    features = extract('dinov2_vitb14', visible, device=args.device, batch_size=args.batch)
    assert features.shape == (2, 768) and np.isfinite(features).all()
    checks.append('Frozen actual teacher256 native step/Tweedie/DINO768')
    B.atomic_json(args.out/'gpu_preflight.json', dict(passed=True, checks=checks,
        protocol_sha256=sha(args.out/'protocol.json'), no_new_root_or_test_reads=True))
    print('EXP16 GPU PREFLIGHT PASSED', checks, flush=True)


def evaluate(args, protocol):
    assert_selection_closed(args.out, protocol)
    teacher = load_teacher(protocol, args.device)
    neural = {spec['name']: N.load(args.out, spec, args.device) for spec in protocol['neural_arms']}
    for seed in SEEDS[args.shard::4]:
        evaluate_root(args.out, seed, protocol, teacher, neural, args.batch)
    B.atomic_json(args.out/f'evaluation{args.shard}_complete.json', dict(completed=True,
        protocol_sha256=sha(args.out/'protocol.json'), seeds=SEEDS[args.shard::4]))


def report(out, protocol):
    errors = {}; rows = []; packets = []
    try:
        assert_selection_closed(out, protocol)
    except Exception as error:
        errors['selection_seal'] = repr(error)
    for seed in SEEDS:
        try:
            a = read(out, out/f'cases/{seed}/evaluation.npz')
            row = json.loads(str(a['metrics_json']))
            assert row['seed'] == seed
            np.testing.assert_allclose(energy(a['teacher_reference_features'], a['teacher_test_features']),
                                       row['teacher_energy'], atol=1e-12)
            for name, values in row['models'].items():
                assert a[name+'_features'].shape == (64, 768)
                assert a[name+'_preview'].shape == (4, 3, 256, 256)
                np.testing.assert_allclose(energy(a[name+'_features'], a['teacher_test_features']),
                                           values['energy'], atol=1e-12)
            for count in [8, 32, 64]:
                original_path = out/f'cases/{seed}/models/n{count}_k4.npz'
                original = read(out, original_path)
                matched = read(out, out/f'cases/{seed}/models/n{count}_matched_k1.npz')
                assert str(matched['source_sha256']) == sha(original_path)
                expected = collapse(torch_model(original, 'cpu'))
                for key in MODEL_KEYS:
                    np.testing.assert_allclose(matched[key], expected[key].numpy(), rtol=1e-12, atol=1e-12)
            for name in ['direct_conditional.png', 'nn_conditional.png', 'final.png']:
                assert (out/f'cases/{seed}'/name).exists(), name
            rows.append(row); packets.append(a)
        except Exception as error:
            errors[str(seed)] = repr(error)
    fits = {}
    for spec in protocol['neural_arms']:
        try:
            folder = out/f'neural/{spec["name"]}'
            r = json.loads((folder/'result.json').read_text())
            assert r['completed'] and r['protocol_sha256'] == sha(out/'protocol.json')
            assert sha(folder/'best.pt') == r['model_sha256']
            history = json.loads((folder/'history.json').read_text())
            assert [row['step'] for row in history] == list(range(0, r['steps']+1, 1000))
            assert min(history, key=lambda row: row['val']['native'])['step'] == r['selected_step']
            assert r['spec'] == spec
            assert [row['seed'] for row in r['train']['roots']] == E.SPLITS['train'][:spec['roots']]
            assert [row['seed'] for row in r['val']['roots']] == E.SPLITS['val']
            fits[spec['name']] = r
        except Exception as error:
            errors[spec['name']] = repr(error)
    for k in [1, 4]:
        hashes = {r['initial_state_sha256'] for name, r in fits.items() if r['spec']['k'] == k}
        if len(hashes) != 1:
            errors[f'initialization_k{k}'] = 'Budget arms do not share identical initialization'
    result = dict(completed=not errors, protocol_sha256=sha(out/'protocol.json'), errors=errors,
        roots=len(rows), trained_accelerator=False)
    if len(rows) == 16 and not errors:
        names = list(rows[0]['models'])
        mean_energy = {name: float(np.mean([row['models'][name]['energy'] for row in rows])) for name in names}
        proximity = {name: interval([row['models'][name]['energy']-row['teacher_energy'] for row in rows]) for name in names}
        contrasts = {}
        for a, b in protocol['evaluation']['primary']:
            estimate = interval([row['models'][a]['energy']-row['models'][b]['energy'] for row in rows])
            estimate['registered_advantage'] = bool(estimate['mean'] <= -.01 and estimate['bootstrap_primary_adjusted'][1] < 0)
            contrasts[a+' minus '+b] = estimate
        budget_contrasts = {}
        for k in [1, 4]:
            for n in [2, 8]:
                a, b = f'nn_k{k}_r256_b{n}', f'nn_k{k}_r64_b{n}'
                budget_contrasts[a+' minus '+b] = interval([r['models'][a]['energy']-r['models'][b]['energy'] for r in rows])
        branch_fit_contrasts = {}
        for k in [1, 4]:
            a, b = f'direct_n64_k{k}', f'direct_n8_k{k}'
            branch_fit_contrasts[a+' minus '+b] = interval([r['models'][a]['energy']-r['models'][b]['energy'] for r in rows])
            for n in [64, 256]:
                a, b = f'nn_k{k}_r{n}_b8', f'nn_k{k}_r{n}_b2'
                budget_contrasts[a+' minus '+b] = interval([r['models'][a]['energy']-r['models'][b]['energy'] for r in rows])
        final = {name: np.concatenate([p[name+'_final_features'] for p in packets]) for name in protocol['evaluation']['final_methods']}
        reference = final['teacher2000']; bandwidth = D.median_bandwidth(reference)
        final_metrics = {name: dict(paired_root_mmd2=paired_root_mmd(value, reference, bandwidth),
            mean_cosine=float(np.mean(np.sum(value*reference, 1)/(np.linalg.norm(value, axis=1)*np.linalg.norm(reference, axis=1)))),
            spread=float(np.sqrt(value.var(0, ddof=1).mean()))) for name, value in final.items()}
        result.update(mean_energy=mean_energy, teacher_energy=float(np.mean([r['teacher_energy'] for r in rows])),
            primary_contrasts=contrasts, teacher_proximity=proximity, budget_contrasts=budget_contrasts,
            direct_branch_contrasts=branch_fit_contrasts,
            final_metrics=final_metrics, neural_fits={name: {key: r[key] for key in ['steps', 'selected_step', 'stop_reason']} for name, r in fits.items()},
            limits=protocol['limits'])
    B.atomic_json(out/'REPORT.json', result)
    lines = ['# Exp16：数据规模、条件拟合与混合结构确认', '',
        f'完成根条件：{len(rows)}/16。审计错误：{json.dumps(errors, ensure_ascii=False)}。', '',
        '这是固定条件密度与跨条件学习的定位实验。逐条件模型不是可部署加速器；单次训练随机种子不证明训练稳定性。', '']
    if result['completed']:
        lines += ['|模型|条件DINO energy↓|', '|---|---:|']
        for name, value in result['mean_energy'].items():
            lines.append(f'|{name}|{value:.6f}|')
        lines += ['', '独立teacher参考 energy：'+str(result['teacher_energy']), '',
            '## 预注册主要对照', '',
            '|对照（前者减后者）|平均energy差|多重比较调整区间|达到K4优势标准|',
            '|---|---:|---|---|']
        for name, r in result['primary_contrasts'].items():
            lines.append(f'|{name}|{r["mean"]:.6f}|{r["bootstrap_primary_adjusted"]}|{r["registered_advantage"]}|')
        lines += ['', '优势标准：差值≤−0.01，且三项主要比较的Bonferroni调整bootstrap区间上限<0。', '',
            '## 失败或成功的定位', '']
        direct_near = result['teacher_proximity']['direct_n64_k4']['bootstrap95'][1] <= .02
        neural_near = result['teacher_proximity']['nn_k4_r256_b8']['bootstrap95'][1] <= .02
        if direct_near and not neural_near:
            lines.append('逐条件K4通过所注册的teacher特征距离标准，而神经K4未通过。当前差距至少涉及从输入预测分布参数的学习过程；不能把它直接归咎于所有K4分布都无法表示该条件。数据、优化和网络容量还需区分。')
        elif not direct_near:
            lines.append('64条训练分支下的逐条件K4仍未通过teacher特征距离标准。当前局部估计/协方差族/有限优化过程本身尚未达到目标，不能把失败全部解释为跨起点泛化，也不能据有限EM搜索宣称GMM不可能。')
        else:
            lines.append('神经K4与逐条件K4均通过所注册的teacher特征距离标准；仍必须核对最终图像、同预算teacher和条件多样性，不能据这一项特征指标宣称加速成功。')
        shape = result['primary_contrasts']['direct_n64_k4 minus direct_n64_matched_k1']
        lines.append('严格等矩对照：'+('K4在该预定特征指标上显示了超出前两阶矩的优势。' if shape['registered_advantage'] else
            '未达到K4独立于前两阶矩的优势标准；不代表两种分布等效或真实teacher条件为高斯。'))
        supported = [name for name, r in result['budget_contrasts'].items()
                     if r['mean'] <= -.01 and r['bootstrap95'][1] < 0]
        lines.append('数据量次要对照中，达到平均改善至少0.01且95%区间不跨0的项：'+
                     (', '.join(supported) if supported else '无。未检出改善不能证明更多数据无用。'))
        supported_direct = [name for name, r in result['direct_branch_contrasts'].items()
                            if r['mean'] <= -.01 and r['bootstrap95'][1] < 0]
        lines.append('逐条件8→64训练分支的次要对照中，达到同一改善条件的项：'+
                     (', '.join(supported_direct) if supported_direct else '无。'))
        lines += ['', '以上数据量结果只有一个网络训练随机种子，且次要对照未做多重比较校正；它们提供定位证据，不构成普遍样本复杂度结论。', '',
            '## 神经网络实际训练与校准', '',
            '|模型|实际/最佳步|训练NLL|验证NLL|验证额外均值MSE|验证方差比16/64/256|',
            '|---|---|---:|---:|---:|---|']
        for name, r in fits.items():
            va = r['val']; ratios = [round(va[f'p{p}_variance_ratio'], 4) for p in [16, 64, 256]]
            lines.append(f'|{name}|{r["steps"]}/{r["selected_step"]}|{r["train"]["native"]:.6f}|{va["native"]:.6f}|{va["excess_mean_mse"]:.6f}|{ratios}|')
        lines += ['',
            '## 同预算与最终图像', '', json.dumps(result['final_metrics'], ensure_ascii=False, indent=2), '',
            '## 数据量对照（次要分析）', '', json.dumps(result['budget_contrasts'], ensure_ascii=False, indent=2), '',
            '完整训练曲线、训练/验证/未见分支数值在 neural/；所有16个条件的全部方法与4张保存样本在 cases/。',
            '自动报告不代替人工逐图审阅。没有优势不代表等效；未贴近teacher不证明所有GMM不可能。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('EXP16 REPORT', result['completed'], errors, flush=True)
    if errors:
        raise RuntimeError('Exp16 incomplete; see REPORT.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['register', 'preflight', 'worker', 'evaluate', 'report'])
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--shard', type=int, choices=range(4), default=0)
    parser.add_argument('--device', default='cuda'); parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args(); protocol = register(args.out)
    if args.mode == 'register':
        print('Registered', args.out); return
    setup(args.device if args.mode != 'report' else 'cpu')
    path = args.out/f'execution_{args.mode}_{args.shard}.json'
    state = dict(status='running', job=os.getenv('SLURM_JOB_ID'), started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path, state)
    try:
        if args.mode == 'preflight': gpu_preflight(args, protocol)
        elif args.mode == 'worker': worker(args, protocol)
        elif args.mode == 'evaluate': evaluate(args, protocol)
        else: report(args.out, protocol)
        state['status'] = 'complete'
    except Exception as error:
        state.update(status='failed', error=repr(error)); raise
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat(); B.atomic_json(path, state)


if __name__ == '__main__':
    main()
