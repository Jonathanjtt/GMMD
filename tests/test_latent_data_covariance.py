"""Scientific invariants for the new bank-size/covariance controls."""
import numpy as np
import pytest
from gmmd.experiments.latent_data_covariance import sample_mixture,project,restore,configurations
from gmmd.experiments.latent_bank import nested_order


def test_full_covariance_sampling_preserves_off_diagonal_variance():
    cov=np.array([[[2.,1.1],[1.1,1.]]]);mean=np.array([[3.,-2.]])
    x,_=sample_mixture(np.ones(1),mean,cov,'full',50000,25)
    np.testing.assert_allclose(x.mean(0),mean[0],atol=.025)
    np.testing.assert_allclose(np.cov(x.T),cov[0],atol=.035)


def test_covariance_families_match_for_equal_diagonal_case_and_rng_is_local():
    mean=np.array([[1.,2.],[-1.,-2.]]);weight=np.array([.25,.75])
    a,c=sample_mixture(weight,mean,np.array([2.,3.]),'spherical',100,5)
    b,d=sample_mixture(weight,mean,np.array([[2.,2.],[3.,3.]]),'diag',100,5)
    f,e=sample_mixture(weight,mean,np.array([2*np.eye(2),3*np.eye(2)]),'full',100,5)
    np.testing.assert_array_equal(a,b);np.testing.assert_allclose(a,f,rtol=0,atol=1e-15)
    np.testing.assert_array_equal(c,d);np.testing.assert_array_equal(c,e)
    assert not np.array_equal(a,sample_mixture(weight,mean,np.array([2.,3.]),'spherical',100,6)[0])


def test_whitening_and_inverse_recover_train_without_using_holdout():
    from sklearn.decomposition import PCA
    rng=np.random.default_rng(21);train=rng.normal(size=(40,7))*np.arange(1,8)
    model=PCA(n_components=7).fit(train)
    score=project(train,model.mean_,model.components_,model.explained_variance_,7)
    np.testing.assert_allclose(np.cov(score.T),np.eye(7),atol=1e-12)
    np.testing.assert_allclose(restore(score,model.mean_,model.components_,model.explained_variance_,7),train,atol=1e-12)
    shifted=rng.normal(size=(12,7))+100
    before=model.mean_.copy();project(shifted,model.mean_,model.components_,model.explained_variance_,7)
    np.testing.assert_array_equal(before,model.mean_)


def test_nested_subsets_and_full_covariance_guard():
    order=nested_order(np.arange(768));assert len(set(order))==768
    assert set(order[:64])<set(order[:128])<set(order[:768])
    for rep in ['kl_f8','vq_f4']:
        for configs in configurations(rep,64).values():
            for n,rank,cov,k in configs:
                assert cov!='full' or 0<rank<=64
                assert rank<n and k<=16


def test_size_covariance_curves_hold_dimension_and_component_count_fixed():
    groups=configurations('vq_f4',64)
    for n in [64,128,256,512,768]:
        for cov in ['spherical','diag','full']:
            assert groups[f'vq_f4_size_n{n}_r16_{cov}']==[(n,16,cov,4)]
            assert groups[f'vq_f4_validation_only_n{n}_r16_{cov}']==[(n,16,cov,1)]
