import torch
from torch.nn import functional as F
from gmmd.experiments.multiscale_transition import pool_parameters,pooled_energy


def test_exact_pooled_covariance_matches_dense_linear_map():
    torch.manual_seed(73);dtype=torch.float64;h=4;d=3*h*h;r=2
    mu=torch.randn(1,2,d,dtype=dtype);v=torch.rand(1,2,d,dtype=dtype)+.2;u=torch.randn(1,2,d,r,dtype=dtype)
    weights=torch.zeros(1,2,dtype=dtype).log_softmax(1)
    _,pm,pv,pu=pool_parameters((weights,mu,v,u),2,h,h)
    # Construct the actual averaging matrix independently of parameter pooling.
    eye=torch.eye(d,dtype=dtype).reshape(d,3,h,h)
    linear=F.avg_pool2d(eye,2).flatten(1).T
    for k in range(2):
        cov=torch.diag(v[0,k])+u[0,k]@u[0,k].T
        torch.testing.assert_close(pm[0,k],linear@mu[0,k])
        torch.testing.assert_close(torch.diag(pv[0,k])+pu[0,k]@pu[0,k].T,linear@cov@linear.T)


def test_energy_distinguishes_bimodality_from_equal_mean_and_covariance():
    torch.manual_seed(18);b=64;h=4;d=3*h*h
    signs=torch.where(torch.arange(b)%2==0,1.,-1.)
    target=3*signs[:,None]+.1**.5*torch.randn(b,d)
    means=torch.stack([-3*torch.ones(d),3*torch.ones(d)])[None].expand(b,-1,-1)
    mixture=(torch.full((b,2),-.6931471805599453),means,torch.full((b,2,d),.1),torch.zeros(b,2,d,1))
    gaussian=(torch.zeros(b,1),torch.zeros(b,1,d),torch.full((b,1,d),.1),torch.full((b,1,d,1),3.))
    # Both have mean0 and covariance .1*I+9*11^T in full coordinates.
    gen=torch.Generator().manual_seed(47)
    good=pooled_energy(target,mixture,scales=(2,),draws=64,generator=gen,height=h,width=h).mean()
    gen=torch.Generator().manual_seed(47)
    bad=pooled_energy(target,gaussian,scales=(2,),draws=64,generator=gen,height=h,width=h).mean()
    assert good+.15<bad


def test_energy_has_finite_weight_mean_variance_and_factor_gradients():
    torch.manual_seed(17);b=2;h=4;d=3*h*h
    logits=torch.randn(b,2,requires_grad=True);mu=torch.randn(b,2,d,requires_grad=True)
    logv=torch.randn(b,2,d,requires_grad=True);u=torch.randn(b,2,d,2,requires_grad=True)
    loss=pooled_energy(torch.randn(b,d),(logits.log_softmax(1),mu,logv.exp(),u),scales=(2,4),draws=3,height=h,width=h).mean()
    loss.backward()
    for p in (logits,mu,logv,u):assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
