import torch
from gmmd.experiments.conditional_mean_teacher_probe import bridge_mean


def test_ve_bridge_mean_matches_dense_correlated_gaussian_conditioning():
    covariance=torch.tensor([[.5,.1,.03],[.1,.8,-.05],[.03,-.05,.2]],dtype=torch.float64)
    center=torch.tensor([.3,.6,.4],dtype=torch.float64)
    xt=torch.tensor([2.,-3.,1.],dtype=torch.float64)
    st2,ss2=25.,.5;eye=torch.eye(3,dtype=torch.float64)
    precision=torch.linalg.inv(covariance+st2*eye)
    posterior_clean=center+covariance@precision@(xt-center)
    reference=center+(covariance+ss2*eye)@precision@(xt-center)
    torch.testing.assert_close(bridge_mean(xt,posterior_clean,ss2/st2),reference,rtol=1e-13,atol=1e-13)
