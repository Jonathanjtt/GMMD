import torch
from gmmd.experiments.moment_matched_capacity import collapse
from gmmd.experiments.fixed_state_gmm import expectation


def test_collapse_preserves_full_dense_covariance_not_just_variances():
    torch.manual_seed(78);dtype=torch.float64;k,d,r=4,9,3
    w=torch.rand(k,dtype=dtype);w/=w.sum()
    mu=torch.randn(k,d,dtype=dtype);v=torch.rand(k,d,dtype=dtype)+.1;u=torch.randn(k,d,r,dtype=dtype)
    model=dict(weights=w,means=mu,noise=v,loadings=u);result=collapse(model)
    mean=w@mu
    dense=sum(w[i]*(torch.diag(v[i])+u[i]@u[i].T+torch.outer(mu[i]-mean,mu[i]-mean)) for i in range(k))
    reconstructed=torch.diag(result['noise'][0])+result['loadings'][0]@result['loadings'][0].T
    torch.testing.assert_close(result['means'][0],mean)
    torch.testing.assert_close(reconstructed,dense)
    target=torch.randn(7,d,dtype=dtype)
    expected=torch.distributions.MultivariateNormal(mean,covariance_matrix=dense).log_prob(target)
    torch.testing.assert_close(expectation(target,result)[0],expected)


def test_single_component_collapse_keeps_original_gaussian():
    torch.manual_seed(55);dtype=torch.float64;d,r=6,2
    model=dict(weights=torch.ones(1,dtype=dtype),means=torch.randn(1,d,dtype=dtype),
        noise=torch.rand(1,d,dtype=dtype)+.1,loadings=torch.randn(1,d,r,dtype=dtype))
    target=torch.randn(9,d,dtype=dtype)
    torch.testing.assert_close(expectation(target,model)[0],expectation(target,collapse(model))[0])
