"""Check spatial layout and the distribution actually sampled by the pilot."""
import numpy as np

from gmmd.experiments.latent_data_covariance import sample_mixture
from gmmd.experiments.latent_local_covariance import spatial_blocks, draw, fit_correlations


def test_blocks_cover_every_coordinate_once_with_all_channels():
    blocks=spatial_blocks((3,64,64),8)
    assert blocks.shape==(64,192)
    np.testing.assert_array_equal(np.sort(blocks.ravel()),np.arange(12288))
    assert {0,7,7*64,7*64+7,4096,8192} <= set(blocks[0])


def test_identity_correlations_reproduce_saved_diagonal_sampler_exactly():
    fit=dict(weights=np.array([.3,.7]),means=np.arange(16).reshape(2,8)/10,
             covariances=np.arange(1,17).reshape(2,8)/5)
    blocks=spatial_blocks((2,2,2),1)
    actual,ids=draw(fit,blocks,np.tile(np.eye(2),(4,1,1)),128,39)
    expected,old_ids=sample_mixture(fit['weights'],fit['means'],fit['covariances'],'diag',128,39)
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(ids,old_ids)


def test_sampled_covariance_has_requested_correlations_and_original_variances():
    fit=dict(weights=np.ones(1),means=np.zeros((1,4)),covariances=np.array([[1.,4.,9.,16.]]))
    blocks=np.array([[0,1],[2,3]])
    correlation=np.array([[1.,.7],[.7,1.]])
    factors=np.tile(np.linalg.cholesky(correlation),(2,1,1))
    x,_=draw(fit,blocks,factors,80000,10)
    actual=np.cov(x.T)
    expected=np.diag(fit['covariances'][0]);expected[0,1]=expected[1,0]=1.4
    expected[2,3]=expected[3,2]=8.4
    np.testing.assert_allclose(actual,expected,atol=.14)


def test_train_estimator_recovers_local_correlation_without_changing_marginals():
    rng=np.random.default_rng(18)
    x=rng.multivariate_normal([0.,0.],[[1.,.8],[.8,1.]],size=1000)
    fit=dict(weights=np.ones(1),means=np.zeros((1,2)),covariances=np.ones((1,2)))
    factors,shrinkage,labels=fit_correlations(x,fit,np.array([[0,1]]))
    correlation=factors[0]@factors[0].T
    np.testing.assert_allclose(np.diag(correlation),1.,atol=1e-12)
    assert .7<correlation[0,1]<.9
    assert 0<=shrinkage[0]<=1
    assert not labels.any()
