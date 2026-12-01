"""CPU-only review of frozen Exp11; no teacher generation and no fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import gmm_first_model_v2 as M
from gmmd.experiments.transition_student import component_log_prob
from gmmd.experiments.latent_bank import atomic_json

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
OUT=ROOT/'outputs/exp11_review_2026-11-30'
POOLS=[1,4,16,64,256]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pooled(x,p):
    return F.avg_pool2d(x,p) if p>1 else x


def summarize(rows):
    keys=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k!='seed']
    return {key:float(np.mean([r[key] for r in rows])) for key in keys}


def statistics(target,params):
    logw,mu,v,u=params
    k=mu.shape[1];w=logw[0].exp()
    mu=mu[0].reshape(k,3,256,256)
    v=v[0].reshape(k,3,256,256)
    rank=u.shape[-1]
    u=u[0].reshape(k,3,256,256,rank)
    y=target.reshape(-1,3,256,256)
    ans={'nll':float(M.nll(target,params).mean()),
         'weight_entropy':float(-(w*logw[0]).sum()),
         'effective_components':float((-(w*logw[0]).sum()).exp()),
         'max_weight':float(w.max())}
    responsibility=(component_log_prob(target,*params[1:])+logw.double()).softmax(1)
    ans['responsibility_entropy']=float(-(responsibility*responsibility.clamp_min(1e-300).log()).sum(1).mean())
    uf=u.permute(0,4,1,2,3).reshape(k*rank,3,256,256)
    for p in POOLS:
        mp=pooled(mu,p);vp=pooled(v,p)/(p*p)
        up=pooled(uf,p).reshape(k,rank,3,256//p,256//p)
        mean=(w[:,None,None,None]*mp).sum(0)
        between=(w[:,None,None,None]*(mp-mean).square()).sum(0)
        diagonal=(w[:,None,None,None]*vp).sum(0)
        lowrank=(w[:,None,None,None]*up.square().sum(1)).sum(0)
        yp=pooled(y,p);empirical=yp.var(0,unbiased=True)
        noise_floor=empirical.mean()/len(y)
        mse=(mean-yp.mean(0)).square().mean()
        reference=yp.mean(0).square().mean()
        ans.update({f'p{p}_target_var':float(empirical.mean()),
                    f'p{p}_mean_mse':float(mse),
                    f'p{p}_mean_noise_floor':float(noise_floor),
                    f'p{p}_excess_mean_mse':float(mse-noise_floor),
                    f'p{p}_reference_excess_mean_mse':float(reference-noise_floor),
                    f'p{p}_diagonal_var':float(diagonal.mean()),
                    f'p{p}_lowrank_var':float(lowrank.mean()),
                    f'p{p}_between_var':float(between.mean()),
                    f'p{p}_variance_ratio':float((diagonal+lowrank+between).mean()/empirical.mean())})
    return ans,w.tolist(),responsibility.mean(0).tolist()


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((SOURCE/'protocol.json').read_text())
    assert all(sha(ROOT/rel)==h for rel,h in protocol['sources'].items())
    models={}
    for k in (1,4):
        for label in ['best','latest']:
            path=SOURCE/f'models/k{k}/{label}.pt'
            packet=torch.load(path,map_location='cpu',weights_only=False)
            assert packet['protocol_sha256']==sha(SOURCE/'protocol.json')
            model=M.Student(k).eval();model.load_state_dict(packet['model'])
            models[f'k{k}_{label}']=model
    registration=dict(purpose='DIAGNOSTIC ONLY: saved-data conditional mean/covariance and mixture use; no training or teacher calls.',
        source_protocol_sha256=sha(SOURCE/'protocol.json'),script_sha256=sha(Path(__file__)),
        model_hashes={f'k{k}_{l}':sha(SOURCE/f'models/k{k}/{l}.pt') for k in (1,4) for l in ['best','latest']},
        pools=POOLS,splits=['train','val'],test_not_used=True,
        interpretation='Excess mean MSE subtracts unbiased empirical branch variance/n, root-averaged. Pooled covariance measures spatial averages analytically; 8 branches give noisy per-root variance. No claim of full density recovery from finite moments.')
    atomic_json(OUT/'diagnostic_protocol.json',registration)
    result={}
    manifests={}
    for shard in range(4):
        manifests.update(json.loads((SOURCE/f'collect_trainval_shard{shard}_complete.json').read_text())['files'])
    for split in ['train','val']:
        rows={label:[] for label in models if split=='val' or label.endswith('best')}
        for i,seed in enumerate(E.SPLITS[split]):
            path=SOURCE/f'data/{split}/{seed}.npz'
            assert sha(path)==manifests[str(path.relative_to(SOURCE))]
            entry=E.read(SOURCE,path)
            x,t,y,_,_=E.tensors(entry,'cpu')
            for label in rows:
                params=models[label](x,t)
                stats,w,r=statistics(y,params)
                row=dict(seed=seed,**stats,weights=w,responsibility_mean=r)
                if split=='val' and label.endswith('best'):
                    other_seed=E.SPLITS[split][(i+1)%len(E.SPLITS[split])]
                    other=E.read(SOURCE,SOURCE/f'data/{split}/{other_seed}.npz')
                    wrong_x,_,_,_,_=E.tensors(other,'cpu')
                    shuffled=models[label](wrong_x,t)
                    row['shuffled_nll']=float(M.nll(y,shuffled).mean())
                    row['shuffled_mean_mse']=float((M.physical_moments(shuffled)[0][0]-y.mean(0)).square().mean())
                rows[label].append(row)
            if (i+1)%16==0:
                atomic_json(OUT/'diagnostic_progress.json',dict(split=split,roots=i+1))
                print(split,i+1,flush=True)
        result[split]={label:dict(summary=summarize(rr),rows=rr) for label,rr in rows.items()}
        atomic_json(OUT/'conditional_diagnostic.json',result)
    print(json.dumps({s:{m:d['summary'] for m,d in v.items()} for s,v in result.items()},indent=2),flush=True)
    atomic_json(OUT/'diagnostic_complete.json',dict(completed=True,protocol_sha256=sha(OUT/'diagnostic_protocol.json'),result_sha256=sha(OUT/'conditional_diagnostic.json')))


if __name__=='__main__':main()
