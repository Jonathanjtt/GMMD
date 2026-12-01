import torch
from gmmd.experiments.gmm_first_model_v2 import Student
from gmmd.experiments.batched_covariance_training import expand_covariance


def test_rank_expansion_preserves_original_mean_diagonal_and_factor_columns():
    torch.set_num_threads(2);torch.manual_seed(1416)
    original=Student(1,rank=4).eval()
    expanded=expand_covariance(original,16).eval()
    x=torch.randn(1,3,32,32);t=torch.randn(1,4)
    with torch.no_grad():
        a=original(x,t);b=expanded(x,t)
    for i in [0,1,2]:torch.testing.assert_close(a[i],b[i],rtol=0,atol=0)
    torch.testing.assert_close(a[3],b[3][...,:4],rtol=0,atol=0)
    added=b[3][...,4:].square().sum(-1)
    assert 0<float(added.max())<1e-6
    # Nonzero initialization gives every added factor channel a gradient.
    expanded.zero_grad()
    loss=expanded(x,t)[3][...,4:].square().sum()
    loss.backward()
    assert (expanded.head.weight.grad[18:].flatten(1).abs().sum(1)>0).all()


def test_validation_keeps_completed_arm_when_other_arm_failed(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from gmmd.experiments import batched_covariance_training as batch
    folder=tmp_path/'models/native';folder.mkdir(parents=True)
    (folder/'result.json').write_text(json.dumps({'eligible_for_generation':True}))
    monkeypatch.setattr(batch.F,'OUT',tmp_path)
    original_arms=batch.F.ARMS;original_loader=batch.F.load_trained
    monkeypatch.setattr(batch.Q,'load_trained',lambda args,label:('frozen_model',{'eligible_for_generation':False}))
    def engine(args,protocol):
        assert batch.F.ARMS==['native']
        assert protocol['train']['arms']==['native']
        model,result=batch.F.load_trained(args,'mean_frozen')
        assert model=='frozen_model' and result['eligible_for_generation']
        (tmp_path/'result.json').write_text(json.dumps({'completed':True}))
    monkeypatch.setattr(batch.F,'evaluate',engine)
    batch.evaluate(SimpleNamespace(device='cpu'),{'train':{'arms':['native','composite']}})
    assert batch.F.ARMS is original_arms and batch.F.load_trained is original_loader
    assert json.loads((tmp_path/'result.json').read_text())['incomplete_arms']==['composite']
