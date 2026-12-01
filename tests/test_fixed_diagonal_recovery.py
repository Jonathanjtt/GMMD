import json
from types import SimpleNamespace
import torch
from torch import nn

from gmmd.experiments import fixed_diagonal_recovery as F
from gmmd.experiments.covariance_tradeoff_audit import replace_covariance


class Parameters(nn.Module):
    def __init__(self,d,rank=2):
        super().__init__()
        self.mean=nn.Parameter(torch.randn(1,1,d,dtype=torch.float64))
        self.logd=nn.Parameter(torch.zeros(1,1,d,dtype=torch.float64))
        self.u=nn.Parameter(.1*torch.randn(1,1,d,rank,dtype=torch.float64))

    def forward(self,x,t):return self.mean.new_zeros(1,1),self.mean,self.logd.exp(),self.u


def test_only_factors_change_and_exact_density_matches_dense_gaussian():
    torch.set_num_threads(2);torch.manual_seed(1501)
    ref,cov=Parameters(48),Parameters(48)
    model=F.FactorOnlyStudent('cpu',2,ref,cov)
    x,t=torch.empty(1),torch.empty(1);first=model(x,t)
    mean,diagonal=first[1].clone(),first[2].clone();old_u=first[3].detach().clone()
    target=torch.randn(1,48,dtype=torch.float64)
    opt=torch.optim.SGD(cov.parameters(),lr=.1)
    score=F.R.losses(target,first,4,4,scales=(2,4))['composite'].mean();score.backward()
    assert all(p.grad is None for p in ref.parameters())
    assert cov.mean.grad is None and cov.logd.grad is None and cov.u.grad.abs().sum()>0
    opt.step();last=model(x,t)
    torch.testing.assert_close(last[1],mean,rtol=0,atol=0);torch.testing.assert_close(last[2],diagonal,rtol=0,atol=0)
    assert not torch.equal(last[3],old_u)
    sigma=torch.diag_embed(last[2])+last[3]@last[3].transpose(-1,-2)
    dense=-torch.distributions.MultivariateNormal(last[1],covariance_matrix=sigma).log_prob(target[:,None])[:,0]/48
    torch.testing.assert_close(F.M.nll(target,last),dense)


def test_cached_predictions_equal_inference_and_remain_frozen():
    torch.manual_seed(1502);ref,cov=Parameters(48),Parameters(48)
    model=F.FactorOnlyStudent('cpu',2,ref,cov)
    data=dict(seeds=[1],x=torch.empty(1,3,4,4),t=torch.zeros(1,4))
    F.cache_fixed(model,data)
    assert not data['fixed_mean'].requires_grad and not data['fixed_diagonal'].requires_grad
    a=model(data['x'],data['t'])
    b=model.parameters_with_fixed(data['x'],data['t'],data['fixed_mean'],data['fixed_diagonal'])
    for expected,actual in zip(a,b):torch.testing.assert_close(expected,actual,rtol=0,atol=0)


def test_covariance_counterfactuals_preserve_requested_quantities():
    torch.manual_seed(1503)
    initial=Parameters(48)(None,None);proposed=Parameters(48,4)(None,None)
    restored=replace_covariance(initial,proposed,'restore_diagonal')
    for i in [0,1,2]:torch.testing.assert_close(restored[i],initial[i],rtol=0,atol=0)
    torch.testing.assert_close(restored[3],proposed[3],rtol=0,atol=0)
    amplified=(*proposed[:3],proposed[3]*100)
    marginal=replace_covariance(initial,amplified,'preserve_marginals')
    total=lambda p:p[2]+p[3].square().sum(-1)
    torch.testing.assert_close(total(marginal),total(initial),rtol=1e-12,atol=1e-12)
    assert (marginal[2]>0).all()


def test_new_metrics_agree_with_existing_full_resolution_engine():
    torch.set_num_threads(2);torch.manual_seed(1504)
    d=3*256*256
    params=(torch.zeros(1,1),torch.randn(1,1,d),torch.ones(1,1,d),.01*torch.randn(1,1,d,2))
    target=torch.randn(8,d)
    class Constant(nn.Module):
        def forward(self,x,t):return params
    data=dict(x=torch.empty(1),t=torch.empty(1),y=target[None],seeds=[11100001])
    old=F.R.metrics(Constant(),data);new=F.metrics(data,lambda i:params)
    for key,value in old.items():
        if isinstance(value,(int,float)):assert abs(value-new[key])<1e-9,(key,value,new[key])


def test_validation_runs_completed_arm_and_keeps_incomplete_record(tmp_path,monkeypatch):
    monkeypatch.setattr(F,'OUT',tmp_path);(tmp_path/'protocol.json').write_text('{}')
    folder=tmp_path/'rank4/models/native';folder.mkdir(parents=True)
    (folder/'result.json').write_text(json.dumps({'eligible_for_generation':True}))
    original_loader=F.R.load_trained
    monkeypatch.setattr(F.Q,'load_trained',lambda args,label:('reference',{}))
    def engine(args,protocol):
        assert protocol['train']['arms']==['mean_frozen','native']
        model,result=F.R.load_trained(args,'mean_frozen');assert model=='reference' and result['eligible_for_generation']
        dest=args.out/'validation';dest.mkdir()
        (dest/'result.json').write_text(json.dumps({'generated':False,'completed':True}))
        (dest/'eligibility.json').write_text(json.dumps({'eligible':[],'skipped':{}}))
    monkeypatch.setattr(F.R,'evaluate',engine)
    F.evaluate(SimpleNamespace(rank=4,device='cpu'),dict(train={'arms':['native','composite']},sources={},evaluation={'gate':'test','limits':'test'}))
    assert F.R.load_trained is original_loader
    assert json.loads((tmp_path/'rank4/result.json').read_text())['incomplete_arms']==['composite']
