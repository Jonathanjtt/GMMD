"""Distribution correctness, independent of any generated image score."""
import math

import numpy as np
import torch

from gmmd.experiments.transition_student import component_log_prob,draw,mixture_loss,MixtureStudent


def test_woodbury_density_and_gradients_match_dense_gaussian():
    torch.manual_seed(77)
    target=torch.randn(2,7,dtype=torch.float64)
    mean=torch.randn(2,3,7,dtype=torch.float64,requires_grad=True)
    variance=(torch.rand(2,3,7,dtype=torch.float64)+.3).requires_grad_()
    factors=(torch.randn(2,3,7,2,dtype=torch.float64)*.2).requires_grad_()
    actual=component_log_prob(target,mean,variance,factors)
    covariance=torch.diag_embed(variance)+factors@factors.transpose(-1,-2)
    expected=torch.distributions.MultivariateNormal(mean,covariance_matrix=covariance).log_prob(target[:,None])
    torch.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10)
    ga=torch.autograd.grad(actual.sum(),(mean,variance,factors),retain_graph=True)
    ge=torch.autograd.grad(expected.sum(),(mean,variance,factors))
    for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=1e-9,atol=1e-9)


def test_global_mixture_sampling_matches_mean_and_full_covariance():
    weights=torch.tensor([[.3,.7]]).log()
    mean=torch.tensor([[[-1.,-2.,1.],[2.,1.,-1.]]])
    variance=torch.tensor([[[.2,.4,.3],[.3,.5,.2]]])
    factors=torch.tensor([[[[.2],[.5],[-.3]],[[.4],[-.2],[.1]]]])
    parameters=(weights,mean,variance,factors)
    sample,labels,_=draw(parameters,[12],0,m=60000)
    p=np.array([.3,.7]);mu=mean.numpy()[0];expected=p@mu
    covariance=np.zeros((3,3))
    for k in range(2):
        u=factors.numpy()[0,k];delta=mu[k]-expected
        covariance+=p[k]*(np.diag(variance.numpy()[0,k])+u@u.T+np.outer(delta,delta))
    np.testing.assert_allclose(sample[0].mean(0),expected,atol=.025)
    np.testing.assert_allclose(np.cov(sample[0],rowvar=False),covariance,atol=.05)
    assert abs((labels==1).mean()-.7)<.01
    # One latent component is selected for the entire state, preserving cross-coordinate modes.
    sample2,labels2,_=draw(parameters,[12],0,m=60000)
    np.testing.assert_array_equal(sample,sample2);np.testing.assert_array_equal(labels,labels2)


def test_weight_preconditioner_does_not_change_mean_covariance_gradients():
    torch.manual_seed(28)
    target=torch.randn(2,5)
    means=torch.randn(2,2,5,requires_grad=True)
    variance=torch.ones_like(means,requires_grad=True)
    factors=(torch.randn(2,2,5,2)*.1).requires_grad_()
    logits=torch.randn(2,2,requires_grad=True);weights=logits.log_softmax(1)
    params=(weights,means,variance,factors)
    loss,nll,resp=mixture_loss(target,params)
    reference=-torch.logsumexp(component_log_prob(target,means,variance,factors)+weights,1).mean()/5
    a=torch.autograd.grad(loss,(means,variance,factors,logits),retain_graph=True)
    b=torch.autograd.grad(reference,(means,variance,factors,logits))
    for aa,bb in zip(a[:3],b[:3]):torch.testing.assert_close(aa,bb)
    torch.testing.assert_close(a[-1],5*b[-1])


def test_network_retains_every_coordinate_and_positive_covariance():
    torch.set_num_threads(2);torch.manual_seed(29)
    model=MixtureStudent(4,width=8)
    state=torch.randn(2,3,32,32);clean=torch.randn_like(state)
    params=model(state,clean,torch.tensor([[1.,.2,.2],[.2,0.,.04]]),torch.zeros(2,4))
    weights,means,variance,factors=params
    assert means.shape==(2,4,3*32*32) and factors.shape==(2,4,3*32*32,4)
    assert (variance>0).all()
    torch.testing.assert_close(weights.exp().sum(1),torch.ones(2))
    loss,_,_=mixture_loss(torch.randn(2,3*32*32),params)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
