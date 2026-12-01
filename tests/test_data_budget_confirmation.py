import json
from types import SimpleNamespace

import numpy as np
import torch

from gmmd.experiments import data_budget_confirmation as C
from gmmd.experiments import data_budget_training as N
from gmmd.experiments import fixed_state_gmm as G
from gmmd.experiments.moment_matched_capacity import collapse


def test_nested_data_budgets_do_not_include_extra_targets_or_roots():
    data = dict(x=torch.randn(256, 3, 2, 2), t=torch.randn(256, 4),
                y=torch.arange(256*8*12).reshape(256, 8, 12), seeds=list(range(256)))
    for roots in [64, 256]:
        for branches in [2, 8]:
            subset = N.subset_data(data, roots, branches)
            assert subset['y'].shape == (roots, branches, 12)
            torch.testing.assert_close(subset['y'], data['y'][:roots, :branches])
            assert subset['seeds'] == list(range(roots))
    assert len({x['name'] for x in N.arm_specs()}) == 8


def test_training_and_validation_requests_do_not_open_test_chunks(monkeypatch, tmp_path):
    opened = []

    def fake_read(out, path):
        lo = int(path.stem.split('_')[1]); opened.append(lo)
        return dict(branches=np.arange(lo, lo+8), targets=np.arange(lo, lo+8)[:, None])

    monkeypatch.setattr(C, 'read', fake_read)
    np.testing.assert_array_equal(C.targets(tmp_path, 1, range(8)).ravel(), np.arange(8))
    np.testing.assert_array_equal(C.targets(tmp_path, 1, range(64, 80)).ravel(), np.arange(64, 80))
    assert opened == [0, 64, 72]
    split = C.branch_split()
    assert len(set(sum(split.values(), []))) == 128
    assert all(max(split[k]) < min(split['test']) for k in ['train', 'val'])
    streams = [C.stream(seed, 2, branch) for seed in C.SEEDS for branch in range(128)]
    assert len(set(streams)) == 16*128


def test_memory_bounded_global_sampler_has_correct_full_moments_and_repeatability():
    rng = np.random.default_rng(1601); k, d, rank = 4, 7, 3
    model = dict(weights=np.array([.1, .2, .3, .4]), means=rng.normal(size=(k, d)),
                 noise=rng.uniform(.1, .5, (k, d)), loadings=rng.normal(size=(k, d, rank))*.3)
    values, labels = C.sample_arrays(model, 50000, 71)
    w, mu, v, u = (model[key] for key in C.MODEL_KEYS)
    mean = w@mu
    covariance = sum(w[j]*(np.diag(v[j])+u[j]@u[j].T+np.outer(mu[j]-mean, mu[j]-mean)) for j in range(k))
    np.testing.assert_allclose(values.mean(0), mean, atol=.025)
    np.testing.assert_allclose(np.cov(values, rowvar=False), covariance, atol=.04)
    again, ids = C.sample_arrays(model, 50000, 71)
    np.testing.assert_array_equal(values, again); np.testing.assert_array_equal(labels, ids)
    np.testing.assert_allclose(np.bincount(labels, minlength=4)/len(labels), w, atol=.01)


def test_root_paired_mmd_excludes_shared_prefix_cross_terms():
    x = np.array([[0., 1.], [2., 0.], [3., 2.], [1., 4.]])
    y = x+np.array([[.2, .3], [1., -.5], [-1., .1], [.7, .1]])
    kernel = lambda a, b: np.exp(-np.square(a-b).sum()/2)
    expected = np.mean([kernel(x[i], x[j])+kernel(y[i], y[j])-2*kernel(x[i], y[j])
                        for i in range(4) for j in range(4) if i != j])
    np.testing.assert_allclose(C.paired_root_mmd(x, y, 1.), expected, atol=1e-14)
    np.testing.assert_allclose(C.paired_root_mmd(x, x, 1.), 0., atol=1e-14)


def test_em_recovers_known_separated_mixture_and_full_moment_control_is_exact():
    torch.set_num_threads(2); torch.manual_seed(1604)
    dtype = torch.float64; k, d = 4, 8
    centers = torch.eye(k, d, dtype=dtype)*4
    train_labels = torch.arange(640) % 4
    val_labels = torch.arange(320) % 4
    train = centers[train_labels]+torch.randn(640, d, dtype=dtype)*.15
    val = centers[val_labels]+torch.randn(320, d, dtype=dtype)*.15
    floor = torch.full((d,), 1e-5, dtype=dtype)
    cfg = dict(max_iterations=40, min_iterations=6, tolerance_per_dim=1e-8)
    models = {}
    for count in [1, 4]:
        init = G.initialize(train, count, 2, floor, 1604, train, torch.randn(d, 2, dtype=dtype)*.01)
        model, meta = G.fit_model(train, val, init, floor, cfg)
        assert np.diff([r['train_loglik_per_dim'] for r in meta['history']]).min() >= -1e-7
        models[count] = model
    selected = models[4]
    assert float(torch.cdist(centers, selected['means']).min(1).values.max()) < .1
    torch.testing.assert_close(selected['weights'], torch.full((4,), .25, dtype=dtype), atol=1e-7, rtol=1e-7)
    assert float(G.expectation(val, selected)[0].mean()-G.expectation(val, models[1])[0].mean()) > 1.
    gaussian = collapse(selected)
    w, mu, v, u = (selected[key] for key in C.MODEL_KEYS); mean = w@mu
    expected = sum(w[j]*(torch.diag(v[j])+u[j]@u[j].T+torch.outer(mu[j]-mean, mu[j]-mean)) for j in range(4))
    actual = torch.diag(gaussian['noise'][0])+gaussian['loadings'][0]@gaussian['loadings'][0].T
    torch.testing.assert_close(expected, actual)
