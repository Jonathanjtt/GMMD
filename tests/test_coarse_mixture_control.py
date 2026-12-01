import torch

from gmmd.experiments.coarse_mixture_control import expand
from gmmd.experiments.fixed_state_gmm import expectation,haar


def test_shared_details_cancel_from_responsibilities_without_dropping_density():
    weights=torch.tensor([.3,.7],dtype=torch.float64)
    mu=torch.tensor([[-1.,.5],[1.,-.5]],dtype=torch.float64)
    noise=torch.tensor([[.4,.8],[.6,.3]],dtype=torch.float64)
    low=dict(weights=weights,means=mu,noise=noise,loadings=torch.empty(2,2,0,dtype=torch.float64))
    indices=torch.tensor([0,3]);mean=torch.tensor([0.,.4,.8,0.,-.2],dtype=torch.float64)
    variance=torch.tensor([1.,.2,.4,1.,.3],dtype=torch.float64)
    full=expand(low,mean,variance,indices)
    x=torch.tensor([[.2,.1,.2,-.3,.4],[.2,1.1,1.2,-.3,1.4]],dtype=torch.float64)
    high=torch.tensor([1,2,4])
    ll,resp,_=expectation(x,full)
    low_ll,low_resp,_=expectation(x[:,indices],low)
    detail=torch.distributions.Independent(torch.distributions.Normal(mean[high],variance[high].sqrt()),1)
    torch.testing.assert_close(resp,low_resp,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(ll,low_ll+detail.log_prob(x[:,high]),rtol=1e-12,atol=1e-12)
    assert (full['noise']>0).all() and full['means'].shape==(2,5)


def test_haar_coarse_variance_is_correlated_full_rank_pixel_gaussian():
    identity=torch.eye(64,dtype=torch.float64).reshape(64,1,8,8)
    matrix=haar(identity).reshape(64,64)
    variance=torch.ones(64,dtype=torch.float64);variance[0]=9.
    covariance=matrix@torch.diag(variance)@matrix.T
    expected=torch.eye(64,dtype=torch.float64)+torch.ones(64,64,dtype=torch.float64)*.125
    torch.testing.assert_close(covariance,expected,rtol=1e-12,atol=1e-12)
    assert torch.linalg.eigvalsh(covariance).min()>.99
