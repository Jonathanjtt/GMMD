import torch
from torch import nn
from gmmd.experiments.frozen_mean_covariance_training import FrozenMeanCovStudent,eligible
from gmmd.experiments.single_segment_recovery import losses


class Parameters(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.mu=nn.Parameter(torch.randn(1,1,d,dtype=torch.float64))
        self.logvar=nn.Parameter(torch.zeros(1,1,d,dtype=torch.float64))
        self.factors=nn.Parameter(.1*torch.randn(1,1,d,2,dtype=torch.float64))

    def forward(self,x,t):
        return self.mu.new_zeros(1,1),self.mu,self.logvar.exp(),self.factors


def test_covariance_gradients_train_without_changing_frozen_mean():
    torch.set_num_threads(2);torch.manual_seed(1401)
    fixed,cov=Parameters(48),Parameters(48)
    model=FrozenMeanCovStudent('cpu',fixed,cov)
    x,t=torch.empty(1),torch.empty(1)
    old=model(x,t)[1].clone();initial=model(x,t)[2].clone()
    target=torch.randn(1,48,dtype=torch.float64)
    opt=torch.optim.SGD(cov.parameters(),lr=.1)
    score=losses(target,model(x,t),4,4,scales=(2,4))['composite'].mean()
    score.backward()
    assert all(p.grad is None for p in fixed.parameters())
    assert cov.mu.grad is None
    assert cov.logvar.grad.abs().sum()>0 and cov.factors.grad.abs().sum()>0
    opt.step()
    torch.testing.assert_close(model(x,t)[1],old,rtol=0,atol=0)
    assert not torch.equal(model(x,t)[2],initial)
    # The sampled full density is exactly the fixed-mean Gaussian.
    params=model(x,t);covariance=torch.diag_embed(params[2])+params[3]@params[3].transpose(-1,-2)
    expected=-torch.distributions.MultivariateNormal(params[1],covariance_matrix=covariance).log_prob(target[:,None])/48
    torch.testing.assert_close(losses(target,params,4,4,scales=(2,4))['native'],expected[:,0])


def test_covariance_gate_rejects_mean_drift_and_native_regression():
    first=dict(native=1.5,composite=3.,calibration_error=1.,mean_mse=.2,
        excess_mean_mse=.02,p16_mean_mse=.01,p64_mean_mse=.004,p256_mean_mse=.001)
    last={**first,'composite':2.,'calibration_error':.7}
    assert eligible(first,last)
    assert not eligible(first,{**last,'mean_mse':.19})
    assert not eligible(first,{**last,'native':1.53})
    assert not eligible(first,{**last,'calibration_error':.9})
