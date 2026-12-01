"""A bounded check of a teacher-derived long-transition mean approximation.

For an ideal VE forward process, Gaussian bridging gives
E[x_s|x_t]=r*x_t+(1-r)*E[x_0|x_t], r=sigma_s^2/sigma_t^2.
Here the score and reverse sampler are approximate: validate the proxy against
cached independent reverse-teacher endpoints, rather than assuming equality.
Only offline labels are produced; this does not alter inference or train a GMM.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from gmmd.experiments import gmm_first_training_v2 as E,gmm_first_model_v2 as M,latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.transition_student import setup,load_teacher

SOURCE=ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
OUT=ROOT/'outputs/exp13_conditional_mean_2026-11-30'


def bridge_mean(state,clean_mean,ratio2):
    return ratio2*state+(1-ratio2)*clean_mean


def register():
    old=json.loads((SOURCE/'protocol.json').read_text())
    sources={**old['sources'],str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}
    assert all(sha(ROOT/rel)==h for rel,h in sources.items())
    p=dict(stage='DIAGNOSTIC AND OFFLINE MEAN-PROXY LABELS; not transition collection, training or test',
        sources=sources,source_protocol_sha256=sha(SOURCE/'protocol.json'),
        initial_model_sha256=sha(SOURCE/'models/k1/best.pt'),splits={s:E.SPLITS[s] for s in ['train','val']},
        max_teacher_score_examples=320,batch=4,
        formula='Unclipped proxy=r*state+(1-r)*teacher_Tweedie(state,start800);r=(sigma1184/sigma800)^2. Residual uses original baseline/scale.',
        interpretation='Gaussian bridge identity is exact for consistent VE marginals, but not assumed exact for this learned-score finite-step reverse sampler. Actual8 teacher endpoints/root assess proxy bias. Labels use input state only; independent branch noise is never used to construct proxy.',
        gate='On all64 val roots, >=25% reduction in BOTH native and16x16 branch-noise-corrected mean MSE compared with frozen K1. Gate permits a controlled mean-only training experiment,not GMM success.',
        no_test=True,no_inference_changes=True,no_new_trajectories=True)
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==p
    else:
        B.atomic_json(path,p)
        for rel in sources:
            dest=OUT/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return p,old


def mean_metrics(prediction,target):
    result={}
    for p in [1,16,64,256]:
        f=lambda a:F.avg_pool2d(a,p) if p>1 else a
        y=f(target.reshape(-1,3,256,256));mu=f(prediction.reshape(1,3,256,256))[0]
        mse=(mu-y.mean(0)).square().mean();floor=y.var(0,unbiased=True).mean()/len(y)
        result[f'p{p}_mse']=float(mse);result[f'p{p}_noise_floor']=float(floor)
        result[f'p{p}_excess_mse']=float(mse-floor)
    return result


@torch.no_grad()
def probe(args,protocol,old):
    teacher=load_teacher(old,args.device);model=E.load_model(SOURCE,1,args.device)
    hashes={}
    for i in range(4):hashes.update(json.loads((SOURCE/f'collect_trainval_shard{i}_complete.json').read_text())['files'])
    rows={s:[] for s in ['train','val']};new_calls=0
    for split,seeds in protocol['splits'].items():
        for lo in range(0,len(seeds),4):
            group=seeds[lo:lo+4];missing=[]
            for seed in group:
                path=OUT/f'labels/{split}/{seed}.npz'
                if path.exists():
                    with np.load(path) as a:
                        assert str(a['protocol_sha256'])==sha(OUT/'protocol.json')
                        rows[split].append(json.loads(str(a['metrics_json'])))
                else:missing.append(seed)
            if not missing:continue
            entries=[]
            for seed in missing:
                path=SOURCE/f'data/{split}/{seed}.npz'
                assert sha(path)==hashes[str(path.relative_to(SOURCE))]
                entries.append(E.read(SOURCE,path))
            state=torch.as_tensor(np.concatenate([e['state'] for e in entries]),device=args.device)
            clean=teacher.tweedie_denoise(state,float(teacher.timesteps[E.START]));new_calls+=len(state)
            for i,(seed,entry) in enumerate(zip(missing,entries)):
                x,t,y,base,scale=E.tensors(entry,args.device)
                proxy=bridge_mean(state[i:i+1],clean[i:i+1],float(entry['meta'][2]))
                residual=(proxy-torch.as_tensor(base,device=args.device))/scale
                predicted=M.physical_moments(model(x,t))[0]
                row=dict(seed=seed,initial=mean_metrics(predicted,y),proxy=mean_metrics(residual,y))
                B.atomic_npz(OUT/f'labels/{split}/{seed}.npz',protocol_sha256=sha(OUT/'protocol.json'),
                    source_data_sha256=hashes[f'data/{split}/{seed}.npz'],teacher_score_examples=1,
                    proxy_residual=residual[0].cpu().numpy(),metrics_json=json.dumps(row))
                rows[split].append(row)
            B.atomic_json(OUT/'progress.json',dict(stage='offline mean labels',split=split,roots=len(rows[split]),new_teacher_score_examples=new_calls,job=os.getenv('SLURM_JOB_ID')))
            print('MEAN PROXY',split,len(rows[split]),'new score examples',new_calls,flush=True)
    summaries={s:{m:{k:float(np.mean([r[m][k] for r in rr])) for k in rr[0][m]} for m in ['initial','proxy']} for s,rr in rows.items()}
    val=summaries['val'];passed=all(val['initial'][f'p{p}_excess_mse']>0 and val['proxy'][f'p{p}_excess_mse']<=.75*val['initial'][f'p{p}_excess_mse'] for p in [1,16])
    count=sum(int(np.load(OUT/f'labels/{s}/{seed}.npz')['teacher_score_examples']) for s,ss in protocol['splits'].items() for seed in ss)
    assert count==protocol['max_teacher_score_examples']
    result=dict(completed=True,passed=passed,summaries=summaries,rows=rows,total_teacher_score_examples=count,
        reason='Teacher-derived mean proxy passes actual held-out reverse-target checks; a matched mean-only learning control is justified.' if passed else 'Proxy does not meet both prespecified actual reverse-target checks. Do not use it as an assumed true conditional mean.',
        protocol_sha256=sha(OUT/'protocol.json'),limits=protocol['interpretation'])
    B.atomic_json(OUT/'probe_result.json',result);print('PROXY GATE',passed,summaries['val'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','probe']);p.add_argument('--device',default='cuda')
    args=p.parse_args();protocol,old=register()
    if args.mode=='probe':
        setup(args.device);path=OUT/'execution_probe.json';status=dict(status='running',job=os.getenv('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat());B.atomic_json(path,status)
        try:probe(args,protocol,old);status['status']='complete'
        except Exception as e:status.update(status='failed',error=repr(e));raise
        finally:B.atomic_json(path,status)
