import torch
from torch.nn import functional as F
from gmmd.experiments.conditional_mean_training import projected_mean,MeanCovStudent


def test_projection_preserves_high_frequencies_and_has_exact_mse_decomposition():
    torch.manual_seed(13);shape=(2,1,3*8*8)
    old=torch.randn(shape,dtype=torch.float64);new=torch.randn_like(old);target=torch.randn_like(old)
    f=lambda x:F.avg_pool2d(x.reshape(-1,3,8,8),2)
    combined=projected_mean(old,new,8,8,2)
    torch.testing.assert_close(f(combined),f(new),rtol=1e-12,atol=1e-12)
    lift=lambda x:f(x).repeat_interleave(2,-2).repeat_interleave(2,-1).reshape(shape)
    torch.testing.assert_close(combined-lift(combined),old-lift(old),rtol=1e-12,atol=1e-12)
    expected=(old-target).square().mean()+(f(new)-f(target)).square().mean()-(f(old)-f(target)).square().mean()
    torch.testing.assert_close((combined-target).square().mean(),expected,rtol=1e-12,atol=1e-12)


def test_composed_student_keeps_exact_original_covariance():
    from torch import nn
    class Fixed(nn.Module):
        def __init__(self,mean):super().__init__();self.mean=mean
        def forward(self,x,t):
            return torch.zeros(1,1),self.mean,torch.full_like(self.mean,1.2),torch.ones(1,1,self.mean.shape[-1],4)*.01
    model=MeanCovStudent.__new__(MeanCovStudent);nn.Module.__init__(model)
    torch.manual_seed(14);old=torch.randn(1,1,3*256*256);new=torch.randn_like(old)
    model.mean_model=Fixed(new);model.covariance_model=Fixed(old)
    p=model(torch.empty(1),torch.empty(1));original=model.covariance_model(None,None)
    for i in [0,2,3]:torch.testing.assert_close(p[i],original[i],rtol=0,atol=0)
    torch.testing.assert_close(p[1],projected_mean(old,new),rtol=0,atol=0)
