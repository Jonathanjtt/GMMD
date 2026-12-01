import numpy as np
import torch

from gmmd.experiments import gmm_first_model as M


def test_exact_loss_and_all_parameter_gradients_match_dense_mixture():
    torch.manual_seed(11)
    logits=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
    means=torch.randn(2,3,7,dtype=torch.float64,requires_grad=True)
    variance=(torch.rand_like(means)+.2).requires_grad_()
    factors=(torch.randn(2,3,7,2,dtype=torch.float64)*.2).requires_grad_()
    target=torch.randn(2,7,dtype=torch.float64)
    weights=logits.log_softmax(1)
    actual=M.nll(target,(weights,means,variance,factors)).mean()
    covariance=torch.diag_embed(variance)+factors@factors.transpose(-1,-2)
    ref=-torch.logsumexp(torch.distributions.MultivariateNormal(means,covariance_matrix=covariance).log_prob(target[:,None])+weights,1).mean()/7
    torch.testing.assert_close(actual,ref)
    for a,b in zip(torch.autograd.grad(actual,(logits,means,variance,factors),retain_graph=True),
                   torch.autograd.grad(ref,(logits,means,variance,factors))):
        torch.testing.assert_close(a,b)


def test_logit_head_gradient_reaches_backbone_without_teacher_input():
    torch.set_num_threads(2);torch.manual_seed(11)
    model=M.Student(4,width=8)
    # Nonzero head weights model the first update after uniform initialization.
    torch.nn.init.normal_(model.logits.weight,std=.1)
    weights,means,var,factors=model(torch.randn(2,3,16,16),torch.zeros(2,4))
    weights[:,0].sum().backward()
    assert model.b0.net[0].weight.grad.abs().sum()>0
    assert means.shape==(2,4,768) and factors.shape==(2,4,768,4)
    assert (var>0).all()


def test_device_sampler_matches_global_full_covariance():
    weights=torch.tensor([[.3,.7]]).log()
    means=torch.tensor([[[-1.,2.],[2.,-1.]]])
    variance=torch.tensor([[[.2,.4],[.3,.5]]])
    factors=torch.tensor([[[[.2],[.5]],[[.4],[-.2]]]])
    params=(weights,means,variance,factors)
    draws,labels=M.sample(params,torch.Generator().manual_seed(11),50000)
    mu,total=M.physical_moments(params)
    np.testing.assert_allclose(draws[0].mean(0),mu[0],atol=.025)
    np.testing.assert_allclose(draws[0].var(0),total[0],atol=.05)
    expected_cov=sum(float(weights.exp()[0,k])*(torch.diag(variance[0,k])+factors[0,k]@factors[0,k].T+
                     torch.outer(means[0,k]-mu[0],means[0,k]-mu[0])) for k in range(2))
    np.testing.assert_allclose(np.cov(draws[0].numpy(),rowvar=False),expected_cov,atol=.05)
    assert abs(float((labels==1).float().mean())-.7)<.01


def test_empirical_initialization_recovers_training_color_modes():
    rng=np.random.default_rng(11)
    centers=np.array([[-1,-1,0],[-1,1,0],[1,-1,0],[1,1,0]],np.float32)
    x=centers[np.arange(256)%4,:,None,None]+.25*rng.standard_normal((256,3,16,16))
    model=M.Student(4,width=8)
    result=M.initialize_from_samples(model,x)
    got=np.array(result['color_centers'])
    assert max(np.linalg.norm(got-c,axis=1).min() for c in centers)<.01
    np.testing.assert_allclose(result['channel_variances'],.25**2,atol=.003)


def test_teacher_free_preparation_and_physical_target_round_trip():
    from gmmd.experiments.gmm_first_training import tensors
    rng=np.random.default_rng(19)
    st,ss=5.,.7
    ratio2,scale=M.normalization(st,ss)
    state=rng.normal(size=(1,3,16,16)).astype(np.float32)*st
    targets=rng.normal(size=(8,3,16,16)).astype(np.float32)*ss
    entry=dict(state=state,targets=targets,meta=np.array([st,ss,ratio2,scale],np.float32))
    normalized,t,target,base,actual_scale=tensors(entry,'cpu')
    np.testing.assert_allclose(base+actual_scale*target.numpy().reshape(targets.shape),targets,atol=2e-7)
    np.testing.assert_allclose(normalized,(state-.5)/np.sqrt(st**2+.25),rtol=1e-6)
    assert normalized.shape==(1,3,16,16) and t.shape==(1,4)


def test_v2_raw_condition_mean_path_represents_conditional_shift():
    from gmmd.experiments.gmm_first_model_v2 import Student
    model=Student(4,width=8)
    with torch.no_grad():
        model.head.weight.zero_();model.head.bias.zero_()
        for k in range(4):
            model.condition_skip.weight[k*3:k*3+3,0,0,0]=torch.tensor([.4,-.25,.15])
    state=torch.stack([torch.full((3,16,16),-.8),torch.full((3,16,16),.8)])
    means=model(state,torch.zeros(2,4))[1].reshape(2,4,3,16,16).mean((3,4))
    expected=state[:,0,0,0,None,None]*torch.tensor([.4,-.25,.15])[None,None]
    torch.testing.assert_close(means,expected.expand(2,4,3))
