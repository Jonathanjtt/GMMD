"""Fixed validation control: distribute the existing 1616-call budget reasonably.

Uses cached validation prefixes/teacher endpoints and frozen K1/K4. No fitting,
test access, inference sweep, or new transition-target collection.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from gmmd import pipeline as P, diagnostics as D
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import gmm_first_model_v2 as M
from gmmd.experiments import latent_bank as B
from gmmd.experiments.transition_student import load_teacher, seed_for, setup
from gmmd.experiments.latent_feasibility import ROOT, sha

SOURCE=ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
OUT=ROOT/'outputs/exp11_review_2026-11-30/budget_validation'
METHODS=['teacher2000_cached','teacher1616_distributed_suffix','k1','k4']


def register():
    old=json.loads((SOURCE/'protocol.json').read_text())
    sources={rel:sha(ROOT/rel) for rel in [*old['sources'],str(Path(__file__).relative_to(ROOT))]}
    assert all(sources[rel]==h for rel,h in old['sources'].items())
    protocol=dict(stage='VALIDATION DIAGNOSTIC ONLY',seeds=E.SPLITS['val'][:16],test_used=False,
        source_protocol_sha256=sha(SOURCE/'protocol.json'),sources=sources,
        models={str(k):sha(SOURCE/f'models/k{k}/best.pt') for k in (1,4)},
        purpose='Disambiguate learned-jump quality from weakness of the original 25-stride teacher baseline. No tuning or sweep.',
        baseline='Same cached native prefix800, then816 coarse updates over800:2000, maximum stride2. Total1616 calls. Final predictor mean returned.',
        reference='Cached branch0 native endpoint1184, then816 native steps to2000. Total2000 offline+online calls. Prefix and384-step transition already cached; no recomputation.',
        gmm='Frozen best K1/K4, shared per-root Gaussian draws;16 fine updates1184:1200 then800 fine updates1200:2000, with one continuous shared suffix noise stream.',
        timing='Only generated tail wall time is timed, in batches of4 on one GPU. Reference has816 cached-tail calls; distributed teacher has816 tail calls; GMM has816 tail calls plus one student. Not an end-to-end speed measurement. Offline reference cache is not free inference.',
        draws_per_root=1,root_batch=4,methods=METHODS,
        limits='16 previously used validation roots; one draw per root; exploratory quality comparison. No population claim or checkpoint selection.')
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:
        B.atomic_json(path,protocol)
        for rel in sources:
            dest=OUT/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return old,protocol


@torch.no_grad()
def run(args):
    from gmmd.features import extract
    from gmmd.experiments.latent_local_covariance import mosaic
    old,protocol=register()
    if args.register_only:return
    setup(args.device);teacher=load_teacher(old,args.device)
    models={k:E.load_model(SOURCE,k,args.device) for k in (1,4)}
    rows=[]
    for lo in range(0,len(protocol['seeds']),4):
        seeds=protocol['seeds'][lo:lo+4]
        path=OUT/f'group_{lo//4}.npz'
        if path.exists():
            with np.load(path) as a:
                assert str(a['protocol_sha256'])==sha(OUT/'protocol.json')
                rows.extend(json.loads(str(a['rows_json'])))
            continue
        entries=[E.read(SOURCE,SOURCE/f'data/val/{s}.npz') for s in seeds]
        batches=[E.tensors(e,args.device) for e in entries]
        x=torch.cat([a[0] for a in batches]);t=torch.cat([a[1] for a in batches])
        prefix=torch.as_tensor(np.concatenate([e['state'] for e in entries]),device=args.device)
        images={};seconds={};counts={}
        for method in METHODS:
            before=teacher.n_score_calls
            with P.Timer(args.device) as timer:
                gen=P.Generators([seed_for(s,151) for s in seeds],'suffix',args.device)
                if method=='teacher1616_distributed_suffix':
                    _,mean,n=P.coarse_steps(teacher,prefix.clone(),800,2000,816,gen,4)
                else:
                    if method=='teacher2000_cached':
                        state=torch.as_tensor(np.stack([e['targets'][0] for e in entries]),device=args.device)
                    else:
                        params=models[int(method[1:])](x,t)
                        values=[]
                        for i,s in enumerate(seeds):
                            one=tuple(a[i:i+1] for a in params)
                            rng=torch.Generator(device=args.device).manual_seed(seed_for(s,150))
                            residual,_=M.sample(one,rng)
                            base,scale=batches[i][3:]
                            values.append(torch.as_tensor(base,device=args.device)+scale*residual[:,0].reshape(1,3,256,256))
                        state=torch.cat(values)
                    # The16-step repair and800-step final suffix are contiguous,
                    # with a single generator so splitting adds no intervention.
                    state,_,n1=P.fine_steps(teacher,state,1184,1200,gen,4)
                    _,mean,n2=P.fine_steps(teacher,state,1200,2000,gen,4)
                    n=n1+n2
                assert n==len(seeds)*816
                images[method]=mean.clamp(0,1).cpu().numpy()
                counts[method]=dict(tail_teacher_examples=n,total_teacher_calls_per_image=2000 if method=='teacher2000_cached' else 1616,
                    student_calls_per_image=int(method.startswith('k')))
            seconds[method]=timer.seconds/len(seeds)
        features={m:extract('dinov2_vitb14',v,device=args.device,batch_size=4) for m,v in images.items()}
        group=[]
        for i,s in enumerate(seeds):
            ref=features['teacher2000_cached'][i]
            row=dict(seed=s,tail_seconds=seconds,costs=counts,cosine={m:float(np.dot(f[i],ref)/(np.linalg.norm(f[i])*np.linalg.norm(ref))) for m,f in features.items()})
            group.append(row)
            mosaic([images[m][i:i+1] for m in METHODS],OUT/f'{s}.png',METHODS)
        B.atomic_npz(path,protocol_sha256=sha(OUT/'protocol.json'),rows_json=json.dumps(group),
            **{m+'_images':v for m,v in images.items()},**{m+'_features':v for m,v in features.items()})
        rows.extend(group)
        B.atomic_json(OUT/'progress.json',dict(roots=len(rows),job=os.getenv('SLURM_JOB_ID')))
        print('BUDGET VALIDATION',seeds,'seconds/image',seconds,flush=True)
    features={m:[] for m in METHODS}
    for i in range(4):
        with np.load(OUT/f'group_{i}.npz') as a:
            for m in METHODS:features[m].append(a[m+'_features'])
    features={m:np.concatenate(v) for m,v in features.items()}
    reference=features['teacher2000_cached'];bandwidth=D.median_bandwidth(reference)
    result=dict(completed=True,protocol_sha256=sha(OUT/'protocol.json'),rows=rows,
        mean_cosine={m:float(np.mean([r['cosine'][m] for r in rows])) for m in METHODS},
        feature_mmd2={m:D.mmd2_unbiased(f,reference,bandwidth) for m,f in features.items() if m!='teacher2000_cached'},
        feature_spread={m:float(np.sqrt(f.var(0,ddof=1).mean())) for m,f in features.items()},
        tail_seconds_per_image={m:float(np.mean([r['tail_seconds'][m] for r in rows])) for m in METHODS},
        bandwidth=float(bandwidth),limits=protocol['limits'],timing=protocol['timing'])
    B.atomic_json(OUT/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cuda');p.add_argument('--register-only',action='store_true')
    run(p.parse_args())
