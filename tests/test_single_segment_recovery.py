import torch
from torch.nn import functional as F
from gmmd.experiments.single_segment_recovery import losses,conditional_arrays
from gmmd.experiments.multiscale_transition import pool_parameters


def test_projected_full_covariance_and_composite_gradient_match_dense_reference():
    torch.set_num_threads(2);torch.manual_seed(1201)
    h=4;d=3*h*h;k=2
    logits=torch.randn(1,k,dtype=torch.float64,requires_grad=True)
    mu=torch.randn(1,k,d,dtype=torch.float64,requires_grad=True)
    var=(.2+torch.rand(1,k,d,dtype=torch.float64)).requires_grad_()
    u=(.1*torch.randn(1,k,d,2,dtype=torch.float64)).requires_grad_()
    y=torch.randn(1,d,dtype=torch.float64)
    params=(logits.log_softmax(1),mu,var,u)
    scores=losses(y,params,h,h,scales=(2,4))
    covariance=torch.diag_embed(var)+u@u.transpose(-1,-2)
    def dense(target,means,cov):
        logp=torch.distributions.MultivariateNormal(means,covariance_matrix=cov).log_prob(target[:,None])
        return -torch.logsumexp(logp+params[0],1)/target.shape[-1]
    ref=dense(y,mu,covariance)
    terms=[]
    for p in (2,4):
        # Each column is the response to a native coordinate basis vector.
        projection=F.avg_pool2d(torch.eye(d,dtype=torch.float64).reshape(d,3,h,h),p).flatten(1).T
        pmu=mu@projection.T;pcov=projection@covariance@projection.T
        pooled=pool_parameters(params,p,h,h)
        torch.testing.assert_close(pooled[1],pmu)
        torch.testing.assert_close(torch.diag_embed(pooled[2])+pooled[3]@pooled[3].transpose(-1,-2),pcov)
        terms.append(dense(y@projection.T,pmu,pcov))
    expected=(ref+torch.stack(terms).mean(0)).mean()
    torch.testing.assert_close(scores['composite'].mean(),expected)
    for a,b in zip(torch.autograd.grad(scores['composite'].mean(),(logits,mu,var,u),retain_graph=True),
                   torch.autograd.grad(expected,(logits,mu,var,u))):
        torch.testing.assert_close(a,b)


def test_conditional_features_and_previews_both_survive_npz_roundtrip(tmp_path):
    import numpy as np
    from gmmd.experiments.latent_bank import atomic_npz
    f=np.arange(12,dtype=np.float32).reshape(3,4)
    p=np.arange(18,dtype=np.uint8).reshape(2,3,3)
    path=tmp_path/'conditional.npz'
    atomic_npz(path,protocol_sha256='unit',**conditional_arrays({'k1_repair0':f},{'k1_repair0':p}))
    with np.load(path,allow_pickle=False) as a:
        np.testing.assert_array_equal(a['k1_repair0_features'],f)
        np.testing.assert_array_equal(a['k1_repair0_preview'],p)
