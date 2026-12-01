"""Joint EM for full-dimensional VQ Gaussian mixtures with factor covariance.

Each component has its own mean and factor loadings. Coordinate-specific
diagonal residual noise is shared across components and bounded below. This
is a constrained mixture of factor analyzers, not a fixed-covariance retrofit.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp

from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha, stats
from gmmd.experiments.latent_gmm_factor import Study as PreviousStudy, OUT as PREVIOUS
from gmmd.experiments.latent_local_covariance import mosaic

OUT = ROOT / 'outputs/exp6_vq_joint_mfa_n1024'
KS = (4, 8)
VAL_SEED = 710001
TEST_SEEDS = (720001, 720002, 720003)


def expectation(x, model):
    """Exact component posteriors and latent-factor moments via Woodbury."""
    n, dim = x.shape
    rank = model['loadings'].shape[-1]
    noise = model['noise']
    terms, moments = [], []
    for weight, mean, loading in zip(model['weights'], model['means'], model['loadings']):
        cf = cho_factor(np.eye(rank) + (loading.T / noise) @ loading, lower=True)
        covariance = cho_solve(cf, np.eye(rank))
        y = x - mean
        projected = (y / noise) @ loading
        h = cho_solve(cf, projected.T).T
        q = (y * y / noise).sum(1) - (projected * h).sum(1)
        if q.min() < -1e-7:
            raise FloatingPointError('Negative Woodbury quadratic form')
        ld = np.log(noise).sum() + 2 * np.log(np.diag(cf[0])).sum()
        terms.append(np.log(weight) - .5 * (dim * np.log(2 * np.pi) + ld + q))
        moments.append((h, covariance))
    terms = np.stack(terms, axis=1)
    logpdf = logsumexp(terms, axis=1)
    responsibilities = np.exp(terms - logpdf[:, None])
    assert responsibilities.shape == (n, len(model['weights']))
    return logpdf, responsibilities, moments


def maximization(x, responsibilities, moments, floor):
    """Joint M-step, including intercept/factor coupling and tied noise."""
    n, dim = x.shape
    counts = responsibilities.sum(0)
    if counts.min() < 1e-8:
        raise FloatingPointError('Empty component; refusing an unrecorded restart')
    means, loadings = [], []
    residual = np.zeros(dim)
    for k, (h, covariance) in enumerate(moments):
        gamma = responsibilities[:, k]
        augmented = np.column_stack([np.ones(n), h])
        second = augmented.T @ (gamma[:, None] * augmented)
        second[1:, 1:] += counts[k] * covariance
        cross = x.T @ (gamma[:, None] * augmented)
        coefficients = cho_solve(cho_factor(second, lower=True), cross.T).T
        means.append(coefficients[:, 0])
        loadings.append(coefficients[:, 1:])
        # At the exact normal-equation optimum, two cross terms cancel one
        # fitted second-moment term. This avoids any D-by-D allocation.
        residual += (x * x).T @ gamma - (coefficients * cross).sum(1)
    return dict(weights=counts / n, means=np.asarray(means),
                loadings=np.asarray(loadings), noise=np.maximum(residual / n, floor))


def initialize(x, k, rank, seed, floor):
    from sklearn.cluster import KMeans
    from sklearn.utils.extmath import randomized_svd
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(x)
    residual = x - km.cluster_centers_[km.labels_]
    variance = np.square(residual).mean(0)
    _, singular, vt = randomized_svd(residual, n_components=rank, n_iter=7, random_state=seed)
    loading = vt.T * np.sqrt(np.maximum(singular ** 2 / len(x) - .5 * variance.mean(), 1e-8))
    noise = np.maximum(variance - np.square(loading).sum(1), floor)
    return dict(weights=np.bincount(km.labels_, minlength=k) / len(x),
                means=km.cluster_centers_, loadings=np.repeat(loading[None], k, axis=0), noise=noise)


def fit_em(x, initial, floor, max_iter=150, tol_per_dim=1e-6, progress=None):
    model = {key: np.array(initial[key], copy=True) for key in ['weights', 'means', 'loadings', 'noise']}
    logpdf, responsibilities, moments = expectation(x, model)
    history = [float(logpdf.sum())]
    converged = False
    for iteration in range(1, max_iter + 1):
        updated = maximization(x, responsibilities, moments, floor)
        logpdf, responsibilities, moments = expectation(x, updated)
        ll = float(logpdf.sum())
        gain = ll - history[-1]
        if gain < -max(1e-7, abs(history[-1]) * 1e-12):
            raise FloatingPointError(f'Joint EM likelihood decreased: {gain}')
        history.append(ll)
        model = updated
        if progress is not None:
            progress(iteration, ll / x.size, gain / x.size, model)
        if iteration >= 5 and gain / x.size < tol_per_dim:
            converged = True
            break
    return model, dict(iterations=iteration, converged=converged, loglik_history=history,
                       monotonic_loglik=bool(np.diff(history).min() >= -max(1e-7, abs(history[0])*1e-12)),
                       last_gain_per_dim=(history[-1]-history[-2])/x.size,
                       warning=None if converged else 'Bounded iteration limit reached; not converged')


def sample(model, n, seed):
    rng = np.random.default_rng(seed)
    components = rng.choice(len(model['weights']), n, p=model['weights'])
    noise = rng.standard_normal((n, model['means'].shape[1])) * np.sqrt(model['noise'])
    factors = rng.standard_normal((n, model['loadings'].shape[-1]))
    for k, loading in enumerate(model['loadings']):
        mask = components == k
        noise[mask] += factors[mask] @ loading.T
    return model['means'][components] + noise, components


class Study(PreviousStudy):
    def __init__(self, args):
        self.args, self.out, self.engine = args, args.out, None
        cache = read_npz(args.source/'cache/vq_f4.npz')
        self.shape = cache['latents'].shape[1:]
        assert self.shape == (3, 64, 64)
        codes = cache['latents'].reshape(1024, -1).astype(float)
        source_proto = json.loads((args.source/'protocol.json').read_text())
        self.splits = {key: np.asarray(ids) for key, ids in source_proto['splits'].items()}
        self.train = B.nested_order(self.splits['train'])
        self.mean = codes[self.train].mean(0)
        self.scale = float(np.sqrt(codes[self.train].var(0).mean()))
        self.data = (codes-self.mean)/self.scale
        for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            assert not set(self.splits[a]) & set(self.splits[b])
        config = dict(rank=8, noise_floor_fraction=.05, noise_floor_absolute=1e-6,
                      max_iter=150, tol_per_dim=1e-6, initialization_seed=20261117)
        protocol = dict(source=str(args.source), source_protocol_sha256=sha(args.source/'protocol.json'),
            latent_cache_sha256=sha(args.source/'cache/vq_f4.npz'),
            teacher_bank_sha256=source_proto['bank_sha256'],
            code_sha256=sha(Path(__file__)), representation='Frozen VQ f4 continuous prequant codes; quantize on decode',
            dimension=12288, pca=False, n_train=768, n_val=128, n_test=128, ks=list(KS), config=config,
            covariance='Component-specific rank8 loadings plus tied coordinate-specific positive diagonal residual',
            joint_updates=['responsibilities', 'weights', 'means', 'component_loadings', 'shared_diagonal_noise'],
            regularization='Shared noise across components; fixed training-only lower bound; no projection or temperature',
            initialization='Training-only KMeans, 3 starts, pooled residual rank8 SVD initializer; all coordinates retained',
            validation_tags=[f'{stage}_k{k}' for k in KS for stage in ['initial', 'joint']],
            validation_seed=VAL_SEED, test_seeds=list(TEST_SEEDS), n_generated=128,
            selection='Minimum validation DINO MMD2 among joint_k4 and joint_k8 only. Lock before test; test selected joint and its saved initializer at matched K.',
            controls='Reuse previous local4_t050 metrics/arrays without generating or selecting it again.',
            smoke='First8 of each joint validation batch; reuse these arrays in full validation',
            heldout='Existing128 test images have been inspected previously; not fresh blind test. Three-seed SD is generation MC only.',
            no_teacher_generation=True, no_encoding=True, no_student_training=True,
            no_acceleration=True, no_teacher_refinement=True)
        path = self.out/'protocol.json'
        if path.exists():
            old = json.loads(path.read_text())
            assert {k:v for k,v in old.items() if k != 'source'} == {k:v for k,v in protocol.items() if k != 'source'}, 'Changed protocol/code'
            protocol = old
        else:
            B.atomic_json(path, protocol)
        self.protocol = protocol
        self.floor = np.maximum(config['noise_floor_fraction']*self.data[self.train].var(0), config['noise_floor_absolute'])

    def model(self, tag):
        path = self.out/'models'/tag/'mfa.npz'
        model = read_npz(path)
        assert str(model['protocol_sha256']) == sha(self.out/'protocol.json')
        np.testing.assert_array_equal(model['train_ids'], self.train)
        return model

    def save_model(self, tag, model, metadata):
        logpdf, responsibilities, _ = expectation(self.data[self.train], model)
        count = np.bincount(responsibilities.argmax(1), minlength=len(model['weights']))
        metadata.update(train_loglik_per_dim=float(logpdf.mean()/12288),
            val_loglik_per_dim=float(expectation(self.data[self.splits['val']], model)[0].mean()/12288),
            training_assignments=count.tolist(), soft_counts=responsibilities.sum(0).tolist(),
            singleton_components=int((count == 1).sum()), empty_components=int((count == 0).sum()),
            min_noise=float(model['noise'].min()), noise_floor_saturation=float((model['noise'] <= self.floor*(1+1e-8)).mean()),
            parameter_count=sum(model[key].size for key in ['weights','means','loadings','noise']),
            parameter_bytes=sum(model[key].nbytes for key in ['weights','means','loadings','noise']))
        folder = self.out/'models'/tag
        B.atomic_npz(folder/'mfa.npz', **model, train_ids=self.train, noise_floor=self.floor,
                     metadata_json=json.dumps(metadata), protocol_sha256=sha(self.out/'protocol.json'))
        B.atomic_json(folder/'fit.json', metadata)
        print('SAVED', tag, {k:v for k,v in metadata.items() if k != 'loglik_history'}, flush=True)

    def fit_all(self):
        config = self.protocol['config']
        for k in KS:
            initial_tag, tag = f'initial_k{k}', f'joint_k{k}'
            if not (self.out/'models'/initial_tag/'mfa.npz').exists():
                start = time.perf_counter()
                initial = initialize(self.data[self.train], k, config['rank'], config['initialization_seed']+k, self.floor)
                self.save_model(initial_tag, initial, dict(stage='initialization', K=k, rank=config['rank'],
                                                        fit_cpu_s=time.perf_counter()-start))
            if (self.out/'models'/tag/'mfa.npz').exists():
                self.model(tag)
                continue
            start = time.perf_counter()
            def progress(iteration, ll, gain, model):
                if iteration == 1 or iteration % 5 == 0:
                    row = dict(K=k, iteration=iteration, train_loglik_per_dim=ll, gain_per_dim=gain)
                    B.atomic_json(self.out/'models'/tag/'progress.json', row)
                    print('EM', row, flush=True)
            model, metadata = fit_em(self.data[self.train], self.model(initial_tag), self.floor,
                max_iter=config['max_iter'], tol_per_dim=config['tol_per_dim'], progress=progress)
            initial = self.model(initial_tag)
            metadata.update(stage='joint_em', K=k, rank=config['rank'], fit_cpu_s=time.perf_counter()-start,
                changes={key:float(np.linalg.norm(model[key]-initial[key])) for key in ['weights','means','loadings','noise']})
            self.save_model(tag, model, metadata)
        B.atomic_json(self.out/'fit_complete.json', dict(completed=True, protocol_sha256=sha(self.out/'protocol.json')))

    def evaluate(self, tag, split, seed, smoke=False):
        folder = self.out/'models'/tag
        path = folder/f'{split}_seed{seed}.npz'
        if path.exists():
            a = read_npz(path)
            assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
            return json.loads(str(a['evaluation_json']))
        model = self.model(tag)
        self.ensure_engine()
        z, components = sample(model, 128, seed)
        z = z*self.scale+self.mean
        pieces = []
        for lo, hi in [(0, 8), (8, 128)]:
            if smoke and lo == 8:
                break
            part = folder/f'{split}_seed{seed}_part{lo:03d}_{hi:03d}.npz'
            if part.exists():
                a = read_npz(part)
                assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
                assert str(a['model_sha256']) == sha(folder/'mfa.npz')
            else:
                y, _ = B.decode(self.engine.model, z[lo:hi], self.shape, self.args.device, self.args.batch)
                features = self.engine.features(y)
                B.atomic_npz(part, images=np.clip(y*255,0,255).astype(np.uint8), **features,
                    components=components[lo:hi], protocol_sha256=sha(self.out/'protocol.json'),
                    model_sha256=sha(folder/'mfa.npz'))
                a = read_npz(part)
                print('DECODE', tag, split, seed, lo, hi, flush=True)
            np.testing.assert_array_equal(a['components'], components[lo:hi])
            pieces.append(a)
        if smoke:
            assert np.isfinite(pieces[0]['dino']).all()
            return dict(passed=True, tag=tag, n=8, reused_in_validation=True)
        a = {key:np.concatenate([p[key] for p in pieces]) for key in ['images','dino','pixel','components']}
        result, nearest = self.evaluate_features(a, split)
        result.update(tag=tag, seed=seed, n_generated=128, n_reference=128)
        B.atomic_npz(path, **a, nearest_training_ids=nearest, evaluation_json=json.dumps(result),
                     protocol_sha256=sha(self.out/'protocol.json'), model_sha256=sha(folder/'mfa.npz'))
        B.atomic_json(path.with_suffix('.json'), result)
        mosaic([a['images'][:8]/255, self.engine.images[nearest[:8]]/255], path.with_suffix('.png'),
               [f'{tag}: first8 generated {split}', 'Nearest training images (not generated)'])
        print('EVALUATE', tag, split, seed, result['dino'], flush=True)
        return result

    def smoke(self):
        rows = [self.evaluate(f'joint_k{k}', 'val', VAL_SEED, smoke=True) for k in KS]
        B.atomic_json(self.out/'smoke_complete.json', dict(passed=True, rows=rows))

    def validate(self):
        path = self.out/'validation_complete.json'
        if path.exists():
            return
        rows = {tag:self.evaluate(tag, 'val', VAL_SEED) for tag in self.protocol['validation_tags']}
        selected = min([f'joint_k{k}' for k in KS], key=lambda tag: rows[tag]['dino']['mmd2'])
        B.atomic_json(path, dict(models=rows, selected=selected, matched_initial=selected.replace('joint_', 'initial_'),
                               protocol_sha256=sha(self.out/'protocol.json')))
        print('VALIDATION LOCKED', selected, flush=True)

    def test(self):
        path = self.out/'test_complete.json'
        if path.exists():
            return
        selection = json.loads((self.out/'validation_complete.json').read_text())
        selection_hash = sha(self.out/'validation_complete.json')
        rows = {}
        for tag in [selection['selected'], selection['matched_initial']]:
            runs = [self.evaluate(tag, 'test', seed) for seed in TEST_SEEDS]
            summary = {key:{metric:stats([r[key][metric] for r in runs])
                           for metric in ['mmd2','swd','diversity_ratio']} for key in ['dino','pixel']}
            rows[tag] = dict(runs=runs, summary=summary)
        assert selection_hash == sha(self.out/'validation_complete.json')
        B.atomic_json(path, dict(models=rows, selected=selection['selected'],
            matched_initial=selection['matched_initial'], selection_sha256=selection_hash,
            protocol_sha256=sha(self.out/'protocol.json')))


def report(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    val = json.loads((out/'validation_complete.json').read_text())
    test = json.loads((out/'test_complete.json').read_text())
    folder = out/'report'
    folder.mkdir(exist_ok=True)
    tags = [f'{stage}_k{k}' for k in KS for stage in ['initial','joint']]
    mosaic([read_npz(out/'models'/tag/f'val_seed{VAL_SEED}.npz')['images'][:8]/255 for tag in tags],
           folder/'validation_samples.png', [tag+': generated' for tag in tags])
    baseline = json.loads((PREVIOUS/'test_complete.json').read_text())['models']['local4_t050']
    first_seed = TEST_SEEDS[0]
    compare = [test['matched_initial'], test['selected']]
    rows = [read_npz(PREVIOUS/'models/local4_t050'/f'test_seed{first_seed}.npz')['images'][:8]/255]
    rows += [read_npz(out/'models'/tag/f'test_seed{first_seed}.npz')['images'][:8]/255 for tag in compare]
    mosaic(rows, folder/'test_samples.png', ['Previous local4/0.5: generated']+[tag+': generated' for tag in compare])
    selected_batch = read_npz(out/'models'/test['selected']/f'test_seed{first_seed}.npz')
    images, _ = B.bank()
    mosaic([selected_batch['images'][:8]/255, images[selected_batch['nearest_training_ids'][:8]]/255],
           folder/'nearest_training.png', ['Selected joint MFA: generated', 'Nearest training images (not generated)'])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    fit_rows = {}
    for k in KS:
        metadata = json.loads((out/'models'/f'joint_k{k}'/'fit.json').read_text())
        fit_rows[k] = metadata
        axes[0].plot(np.array(metadata['loglik_history'])/(768*12288), label=f'K={k}')
        axes[1].bar(np.arange(k)+(0 if k == 4 else 10), metadata['training_assignments'], label=f'K={k}')
    axes[0].set(xlabel='EM iteration', ylabel='Training log likelihood / coordinate')
    axes[1].set(xlabel='Component (K8 offset for display)', ylabel='Assigned training images')
    for ax in axes:
        ax.legend(); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(folder/'training.png', dpi=180); plt.close(fig)
    lines = ['# Joint VQ mixture of factor analyzers', '',
        'Purpose: test joint fitting of GMM assignments, weights, means and covariance. '
        'VQ f4 is frozen. All12,288 coordinates remain. No PCA projection, new teacher images, student, acceleration or teacher correction.', '',
        'Each component has its own rank8 factor loading matrix and mean. All components share coordinate-specific diagonal noise. '
        'That noise stays above5% of the training coordinate variance (absolute minimum1e-6 in standardized coordinates). '
        'This constrains overfitting and gives every coordinate positive residual variance. Each component is still Gaussian.', '',
        'Initialization uses training-only KMeans and pooled residual SVD. SVD only initializes covariance factors; '
        'samples are not confined to that subspace. Initial models are saved as controls. Exact EM updates the means together '
        'with factor loadings using augmented posterior moments, then weights and tied noise. Training likelihood is checked for monotonicity.', '',
        '[MFA reference](https://www.cs.toronto.edu/~hinton/absps/tr96-1.html)', '',
        '## Validation', '', '| Model | DINO MMD² ↓ | SWD ↓ | DINO diversity / teacher | Unique nearest training IDs |',
        '|---|---:|---:|---:|---:|']
    for tag in tags:
        r = val['models'][tag]
        lines.append(f"| {tag} | {r['dino']['mmd2']:.5f} | {r['dino']['swd']:.4f} | {r['dino']['diversity_ratio']:.3f} | {r['unique_nearest_training_images']} |")
    lines += ['', '![First8 validation draws, no example selection](report/validation_samples.png)', '',
        f"Selected **{test['selected']}** using validation MMD² among joint fits only, before test generation. "
        'The matched initializer is evaluated at the same K. Previous local4/0.5 results are reused unchanged.', '',
        '## Test', '', '| Model | DINO MMD² mean ± MC SD ↓ | SWD ↓ | DINO diversity / teacher |', '|---|---:|---:|---:|']
    for tag, row in [('Previous local4/0.5', baseline), *test['models'].items()]:
        d = row['summary']['dino']
        lines.append(f"| {tag} | {d['mmd2']['mean']:.5f} ± {d['mmd2']['sd']:.5f} | {d['swd']['mean']:.4f} | {d['diversity_ratio']['mean']:.3f} |")
    lines += ['', '![First8 generated test samples](report/test_samples.png)', '',
        '![Generated samples and their nearest training references](report/nearest_training.png)', '',
        '## Training diagnostics', '', '| K | CPU fit s, excluding init | Iterations | Converged | Train loglik/dim | Validation loglik/dim | Hard counts |',
        '|---|---:|---:|---|---:|---:|---|']
    for k, row in fit_rows.items():
        lines.append(f"| {k} | {row['fit_cpu_s']:.2f} | {row['iterations']} | {row['converged']} | {row['train_loglik_per_dim']:.5f} | {row['val_loglik_per_dim']:.5f} | {row['training_assignments']} |")
    lines += ['', '![EM likelihood and component occupancy](report/training.png)', '',
        '## Limits', '', 'Training768 / validation128 / test128 are unchanged and disjoint. Existing test images were inspected in previous studies; '
        'this is not a new blind test. SD comes from three independently generated128-image batches and does not measure dataset uncertainty. '
        'Diversity is the mean squared DINO feature distance between sample pairs, divided by the teacher value; '
        'it is not the percentage of identities learned. Nearest-training cosine is descriptive, not a copying test. '
        'MMD², SWD, diversity and visible image defects must be considered together. '
        'This bounded trial only tests rank8, K4/8 and tied diagonal noise; it cannot rule out all GMMs.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit','smoke','all','report'])
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path, default=B.OUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    path = args.out/'execution.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    state.update(status=args.stage+'_running')
    state.setdefault('stages', {})[args.stage] = dict(job=os.environ.get('SLURM_JOB_ID','interactive'),
        started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path, state)
    try:
        if args.stage == 'report':
            report(args.out)
        else:
            study = Study(args)
            if args.stage == 'fit':
                study.fit_all()
            elif args.stage == 'smoke':
                study.smoke()
            else:
                study.smoke(); study.validate(); study.test(); report(args.out)
    except Exception as error:
        state.update(status=args.stage+'_failed', error=repr(error))
        B.atomic_json(path, state)
        raise
    state['status'] = args.stage+'_complete'
    state['stages'][args.stage]['completed_utc'] = datetime.now(timezone.utc).isoformat()
    B.atomic_json(path, state)


if __name__ == '__main__':
    main()
