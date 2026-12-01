import math

import numpy as np
import torch

from gmmd.experiments.fixed_state_gmm import haar,expectation,initialize,fit_model,sample


def test_haar_is_full_orthogonal_invertible_and_differentiable():
    torch.set_num_threads(2);torch.manual_seed(9)
    x=torch.randn(2,3,16,16,dtype=torch.float64,requires_grad=True)
    h=haar(x)
    assert h.shape==x.shape
    torch.testing.assert_close(haar(h,inverse=True),x,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(h.square().sum(),x.square().sum(),rtol=1e-12,atol=1e-12)
    h.square().sum().backward();torch.testing.assert_close(x.grad,2*x.detach())
    identity=torch.eye(64,dtype=torch.float64).reshape(64,1,8,8)
    matrix=haar(identity).reshape(64,64)
    torch.testing.assert_close(matrix@matrix.T,torch.eye(64,dtype=torch.float64),rtol=1e-12,atol=1e-12)


def test_component_specific_mfa_density_matches_dense_gaussians():
    torch.manual_seed(29)
    x=torch.randn(5,8,dtype=torch.float64)
    means=torch.randn(3,8,dtype=torch.float64);u=torch.randn(3,8,2,dtype=torch.float64)*.3
    noise=torch.rand(3,8,dtype=torch.float64)+.1
    weights=torch.tensor([.2,.5,.3],dtype=torch.float64)
    model=dict(weights=weights,means=means,loadings=u,noise=noise)
    ll,resp,moments=expectation(x,model,True)
    covariance=torch.diag_embed(noise)+u@u.transpose(-1,-2)
    dense=torch.distributions.MultivariateNormal(means,covariance_matrix=covariance)
    terms=dense.log_prob(x[:,None])+weights.log()
    torch.testing.assert_close(ll,terms.logsumexp(1),rtol=1e-11,atol=1e-11)
    torch.testing.assert_close(resp,terms.softmax(1),rtol=1e-11,atol=1e-11)


def test_diagonal_k1_matches_analytic_gaussian_mle_and_em_is_monotone():
    torch.manual_seed(30)
    x=torch.randn(80,6,dtype=torch.float64)*torch.arange(1,7,dtype=torch.float64)+.3
    val=torch.randn(40,6,dtype=torch.float64)
    floor=torch.ones(6,dtype=torch.float64)*1e-6
    initial=initialize(x,1,0,floor,11,x)
    cfg=dict(max_iterations=12,min_iterations=6,tolerance_per_dim=1e-9)
    model,meta=fit_model(x,val,initial,floor,cfg)
    torch.testing.assert_close(model['means'][0],x.mean(0))
    torch.testing.assert_close(model['noise'][0],x.var(0,unbiased=False))
    assert np.diff([r['train_loglik_per_dim'] for r in meta['history']]).min()>=-1e-10


def test_factor_em_preserves_mean_and_improves_correlated_fit():
    torch.manual_seed(31)
    n,d,r=250,7,2
    truth=torch.randn(d,r,dtype=torch.float64)*.7
    x=torch.randn(n,r,dtype=torch.float64)@truth.T+torch.randn(n,d,dtype=torch.float64)*.2
    floor=torch.ones(d,dtype=torch.float64)*1e-5
    initial=initialize(x,1,r,floor,12,x,torch.randn(d,r,dtype=torch.float64)*.1)
    cfg=dict(max_iterations=60,min_iterations=6,tolerance_per_dim=1e-8)
    model,meta=fit_model(x,x,initial,floor,cfg)
    torch.testing.assert_close(model['means'][0],x.mean(0),rtol=1e-8,atol=1e-8)
    assert meta['history'][-1]['train_loglik_per_dim']-meta['history'][0]['train_loglik_per_dim']>.1


def test_global_mixture_sample_moments_match_component_specific_covariance():
    rng=np.random.default_rng(7);mu=np.array([[-1.,0.,2.],[1.,2.,0.]])
    u=rng.normal(size=(2,3,2))*.2;v=np.array([[.2,.3,.4],[.3,.4,.5]]);p=np.array([.4,.6])
    model=dict(weights=p,means=mu,noise=v,loadings=u,basis='pixel')
    values,labels=sample(model,50000,11)
    mean=p@mu;cov=sum(p[k]*(np.diag(v[k])+u[k]@u[k].T+np.outer(mu[k]-mean,mu[k]-mean)) for k in range(2))
    np.testing.assert_allclose(values.mean(0),mean,atol=.025)
    np.testing.assert_allclose(np.cov(values,rowvar=False),cov,atol=.04)
    assert abs((labels==1).mean()-.6)<.01
