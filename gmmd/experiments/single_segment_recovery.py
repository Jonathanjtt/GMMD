"""Controlled Exp12 training recovery; reuse Exp11 data and freeze its inference.

The alternative is a composite proper score of exact Gaussian-mixture marginals,
not a different sampler or an assertion that independent pooled views exist.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from gmmd.experiments import gmm_first_training_v2 as E
from gmmd.experiments import gmm_first_model_v2 as M
from gmmd.experiments import latent_bank as B
from gmmd.experiments.multiscale_transition import pool_parameters
from gmmd.experiments.transition_student import setup,seed_for,load_teacher
from gmmd.experiments.latent_feasibility import ROOT,sha

OUT=ROOT/'outputs/exp12_single_segment_recovery_2026-11-30/revision2'
SOURCE=ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
BUDGET=ROOT/'outputs/exp11_review_2026-11-30/budget_validation'
SCALES=(4,16,64,256)


def conditional_arrays(features,preview):
    """Keep floating features and uint8 previews with the same labels distinct."""
    return {**{f'{k}_features':v for k,v in features.items()},
            **{f'{k}_preview':v for k,v in preview.items()}}


def losses(target,parameters,height=256,width=256,scales=SCALES):
    """Exact NLL/D at native and projected resolutions; preserves all coordinates."""
    scores={'native':M.nll(target,parameters)}
    for p in scales:
        y=F.avg_pool2d(target.reshape(-1,3,height,width),p).flatten(1)
        scores[str(p)]=M.nll(y,pool_parameters(parameters,p,height,width))
    scores['composite']=scores['native']+torch.stack([scores[str(p)] for p in scales]).mean(0)
    return scores


def register(out):
    parent=json.loads((SOURCE/'protocol.json').read_text())
    sources={**parent['sources'],
        'gmmd/experiments/multiscale_transition.py':sha(ROOT/'gmmd/experiments/multiscale_transition.py'),
        'gmmd/experiments/single_segment_recovery.py':sha(Path(__file__))}
    assert all(sha(ROOT/p)==digest for p,digest in sources.items())
    protocol=dict(experiment='exp12_single_segment_training_recovery',sources=sources,
        parent_protocol_sha256=sha(SOURCE/'protocol.json'),segment=parent['segment'],
        collection_manifests={f'collect_trainval_shard{i}_complete.json':sha(SOURCE/f'collect_trainval_shard{i}_complete.json') for i in range(4)},
        initial_checkpoints={str(k):sha(SOURCE/f'models/k{k}/best.pt') for k in (1,4)},
        data='Reuse all original256 train and64 validation roots,8 actual reverse-teacher targets each. No test reads, no collection, no augmentation.',
        splits={s:E.SPLITS[s] for s in ['train','val']},branches=8,
        model=parent['model'],scales=list(SCALES),
        objective='Control=native exact NLL/D. Alternative=native NLL/D + arithmetic mean of exact marginal NLL/projected dimension at pooling4,16,64,256. Unit alternative weight fixed before runs. Same coherent RGB GMM and global component sampler; no gradient detach or responsibility-CE correction.',
        diagnostic=dict(roots=E.SPLITS['train'][:4],k=1,steps=2000,every=500,
            purpose='Real native-resolution empirical fit/optimization control only; both arms start from identical best K1 and see identical root/branch draws. No claims about independent branches or unseen-root generalization.',
            gate='Composite arm must reduce BOTH training empirical mean MSE at pooling16 and64 by>=50% on the fixed4 roots. A failed gate blocks full training; inspect conditioning/optimization. Do not fit the noise of the8-branch sample mean as a population target.'),
        train=dict(steps=6000,every=1000,batch=4,lr=.0002,weight_decay=.0001,seed=20261130,
            arms=['native_k1','composite_k1','native_k4','composite_k4'],
            control='Per K identical initial weights, restarted AdamW, root/branch sequence, data, architecture, step budget, gradient norm cap10 and validation rule; objective is the sole intervention.',
            selection='Minimum full64-root validation composite score in BOTH arms, initial checkpoint eligible. Full256-root train and64-root val use all8 branches at every logged evaluation.'),
        evaluation=dict(seeds=E.SPLITS['val'][:16],draws=8,
            selection_gate='At least0.01 full validation composite score gain, native val NLL worsening<=0.02, and either>=5% reduction in branch-noise-corrected mean MSE or>=10% reduction in pooled log-variance error16/64/256. These are exploratory efficiency gates, not success criteria.',
            conditional='DINO conditional energy and spread at1184 and after16 native steps1200. Independent teacher and student branches; common student noise across initial/trained models.',
            final='One final draw/root per eligible arm; same random draws/suffix as completed budget validation. Reuse native teacher and reasonable same-budget1616 baseline from the frozen budget-control outputs.',
            success='Inspect all images, conditional distributions, diversity and latency. No success from composite score alone. No new test or four-jump deployment authorized by this gate.'),
        baseline_protocol_sha256=sha(BUDGET/'protocol.json'),
        baseline_groups={f'group_{i}.npz':sha(BUDGET/f'group_{i}.npz') for i in range(4)},
        limitations='A fixed-condition fit establishes only empirical optimization. Neither8 branches nor256 roots are presumed sufficient; native covariance rank4 unchanged. If training fits but validation fails, distinguish data/generalization in a subsequent single-factor control. No blanket GMM impossibility claim.')
    out.mkdir(parents=True,exist_ok=True);path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Frozen recovery protocol/source changed'
    else:
        B.atomic_json(path,protocol)
        for rel in sources:
            dest=out/'sources'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    return protocol


def initial_model(k,device):
    model=M.Student(k).to(device)
    packet=torch.load(SOURCE/f'models/k{k}/best.pt',map_location=device,weights_only=False)
    model.load_state_dict(packet['model'])
    return model


def load_data(split,device,seeds=None):
    ids=E.SPLITS[split] if seeds is None else seeds
    hashes={}
    for i in range(4):hashes.update(json.loads((SOURCE/f'collect_trainval_shard{i}_complete.json').read_text())['files'])
    entries=[]
    for seed in ids:
        path=SOURCE/f'data/{split}/{seed}.npz'
        assert sha(path)==hashes[str(path.relative_to(SOURCE))]
        entries.append(E.read(SOURCE,path))
    xs=[];ts=[];ys=[]
    for entry in entries:
        x,t,y,_,_=E.tensors(entry,'cpu');xs.append(x);ts.append(t);ys.append(y)
    return dict(x=torch.cat(xs).to(device),t=torch.cat(ts).to(device),y=torch.stack(ys).to(device),seeds=ids)


@torch.no_grad()
def metrics(model,data):
    model.eval();rows=[]
    for i,seed in enumerate(data['seeds']):
        params=model(data['x'][i:i+1],data['t'][i:i+1]);target=data['y'][i]
        score=losses(target,params)
        mean,_=M.physical_moments(params)
        empirical_var=target.var(0,unbiased=True)
        mse=(mean[0]-target.mean(0)).square().mean()
        row=dict(seed=seed,**{key:float(value.mean()) for key,value in score.items()},
            mean_mse=float(mse),mean_noise_floor=float(empirical_var.mean()/len(target)),
            excess_mean_mse=float(mse-empirical_var.mean()/len(target)),weights=params[0].exp()[0].cpu().tolist())
        errors=[]
        for p in (16,64,256):
            pooled=pool_parameters(params,p)
            mu,var=M.physical_moments(pooled)
            y=F.avg_pool2d(target.reshape(-1,3,256,256),p).flatten(1)
            actual=y.var(0,unbiased=True).mean();predicted=var.mean()
            row[f'p{p}_mean_mse']=float((mu[0]-y.mean(0)).square().mean())
            row[f'p{p}_mean_noise_floor']=float(actual/len(y))
            row[f'p{p}_variance_ratio']=float(predicted/actual)
            errors.append(float((predicted/actual).log().abs()))
        row['calibration_error']=float(np.mean(errors));rows.append(row)
    keys=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k!='seed']
    return {**{k:float(np.mean([r[k] for r in rows])) for k in keys},'roots':rows}


def eligible(first,last):
    score=first['composite']-last['composite']>=.01
    native=last['native']<=first['native']+.02
    mean=first['excess_mean_mse']>0 and last['excess_mean_mse']<=.95*first['excess_mean_mse']
    covariance=last['calibration_error']<=.9*first['calibration_error']
    return bool(score and native and (mean or covariance))


def train_arm(args,protocol,small=False):
    cfg=protocol['diagnostic'] if small else protocol['train'];main=protocol['train']
    label=f'{args.objective}_k{args.k}'
    folder=args.out/('diagnostic' if small else 'models')/label;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    if not small:
        gate=json.loads((args.out/'diagnostic/result.json').read_text());assert gate['passed'],gate['reason']
    ids=protocol['diagnostic']['roots'] if small else None
    train=load_data('train',args.device,ids);val=train if small else load_data('val',args.device)
    torch.manual_seed(main['seed']);rng=np.random.default_rng(main['seed'])
    model=initial_model(args.k,args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=main['lr'],weight_decay=main['weight_decay'])
    began=time.perf_counter();history=[];best=float('inf');start=0
    path=folder/'latest.pt';ph=sha(args.out/'protocol.json')
    if path.exists():
        packet=torch.load(path,map_location=args.device,weights_only=False)
        assert packet['protocol_sha256']==ph
        model.load_state_dict(packet['model']);optimizer.load_state_dict(packet['optimizer'])
        rng.bit_generator.state=packet['rng'];torch.set_rng_state(packet['torch_rng'].cpu())
        if str(args.device).startswith('cuda'):torch.cuda.set_rng_state(packet['cuda_rng'].cpu())
        history=packet['history'];best=packet['best'];start=packet['step']
    else:
        tr=metrics(model,train);va=tr if small else metrics(model,val)
        history=[dict(step=0,train=tr,val=va)];best=va['composite']
        E.atomic_torch(folder/'best.pt',dict(model=model.state_dict(),step=0,k=args.k,protocol_sha256=ph))
        B.atomic_json(folder/'history.json',history)
    for step in range(start,cfg['steps']):
        model.train();idx=rng.integers(len(train['seeds']),size=main['batch']);branches=rng.integers(8,size=main['batch'])
        parameters=model(train['x'][idx],train['t'][idx]);y=train['y'][idx,branches]
        score=losses(y,parameters) if args.objective=='composite' else {'native':M.nll(y,parameters)}
        loss=score[args.objective].mean();assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.);assert torch.isfinite(grad);optimizer.step()
        if (step+1)%cfg['every']==0:
            tr=metrics(model,train);va=tr if small else metrics(model,val)
            history.append(dict(step=step+1,train=tr,val=va,seconds=time.perf_counter()-began))
            improved=va['composite']<best
            if improved:best=va['composite']
            packet=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step+1,k=args.k,
                protocol_sha256=ph,best=best,history=history,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
            if str(args.device).startswith('cuda'):packet['cuda_rng']=torch.cuda.get_rng_state()
            E.atomic_torch(path,packet)
            if improved:E.atomic_torch(folder/'best.pt',{k:v for k,v in packet.items() if k not in ['optimizer','rng','torch_rng','cuda_rng']})
            B.atomic_json(folder/'history.json',history)
            print('RECOVERY',label,'small',small,'step',step+1,'train/val native',tr['native'],va['native'],
                'composite',va['composite'],'mean',va['excess_mean_mse'],'calibration',va['calibration_error'],flush=True)
    chosen=torch.load(folder/'best.pt',map_location=args.device,weights_only=False);model.load_state_dict(chosen['model'])
    tr=metrics(model,train);va=tr if small else metrics(model,val)
    result=dict(completed=True,stage='fixed-condition empirical optimization diagnostic' if small else 'train',
        objective=args.objective,k=args.k,selected_step=chosen['step'],steps=cfg['steps'],train=tr,val=va,
        initial_train=history[0]['train'],initial_val=history[0]['val'],eligible_for_generation=eligible(history[0]['val'],va),
        model_sha256=sha(folder/'best.pt'),protocol_sha256=ph)
    B.atomic_json(folder/'result.json',result);return result


def diagnostic(args,protocol):
    args.k=1;results={}
    for objective in ['native','composite']:
        args.objective=objective;results[objective]=train_arm(args,protocol,small=True)
    alt=results['composite'];first=alt['initial_train'];last=alt['train']
    passed=all(last[f'p{p}_mean_mse']<=.5*first[f'p{p}_mean_mse'] for p in [16,64])
    result=dict(completed=True,passed=passed,results=results,
        reason='Native-resolution fixed-condition empirical mean fitting recovered; proceed to controlled unseen-root training.' if passed else 'Alternative cannot halve empirical mean MSE at16 AND64 on four training roots. Full training blocked; inspect real-image optimization/conditioning.',
        limits=protocol['diagnostic']['purpose'],protocol_sha256=sha(args.out/'protocol.json'))
    B.atomic_json(args.out/'diagnostic/result.json',result);print('DIAGNOSTIC GATE',passed,flush=True)
    if not passed:raise RuntimeError(result['reason'])


def load_trained(args,label):
    k=int(label[-1]);folder=args.out/'models'/label
    result=json.loads((folder/'result.json').read_text())
    assert sha(folder/'best.pt')==result['model_sha256']
    packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False)
    assert packet['protocol_sha256']==sha(args.out/'protocol.json')
    model=M.Student(k).to(args.device).eval();model.load_state_dict(packet['model']);model.requires_grad_(False)
    return model,result


@torch.no_grad()
def evaluate(args,protocol):
    from gmmd import pipeline as P,diagnostics as D
    from gmmd.features import extract
    from gmmd.experiments.transition_student_evaluation import energy
    from gmmd.experiments.latent_local_covariance import mosaic
    models={};results={}
    for label in protocol['train']['arms']:
        model,result=load_trained(args,label);results[label]=result
        if result['eligible_for_generation']:models[label]=model
    folder=args.out/'validation';folder.mkdir(exist_ok=True)
    B.atomic_json(folder/'eligibility.json',dict(eligible=list(models),
        skipped={label:'Failed registered score/native-NLL/mean-or-calibration gate' for label in results if label not in models},
        protocol_sha256=sha(args.out/'protocol.json')))
    if not models:
        B.atomic_json(folder/'result.json',dict(completed=True,generated=False,reason='No trained arm passed registered validation efficiency gate; no additional teacher generation.',protocol_sha256=sha(args.out/'protocol.json')))
        return
    parent=json.loads((SOURCE/'protocol.json').read_text());teacher=load_teacher(parent,args.device)
    # Initial models are reused for conditional before/after comparison only.
    conditional_models={**{f'initial_k{k}':initial_model(k,args.device).eval() for k in (1,4)},**models}
    conditional=[];final=[];ph=sha(args.out/'protocol.json')
    for seed in protocol['evaluation']['seeds']:
        path=folder/f'conditional_{seed}.npz'
        if path.exists():
            with np.load(path) as a:
                assert str(a['protocol_sha256'])==ph;conditional.append(json.loads(str(a['metrics_json'])))
            continue
        entry=E.read(SOURCE,SOURCE/f'data/val/{seed}.npz');x,t,_,base,scale=E.tensors(entry,args.device)
        count=protocol['evaluation']['draws'];states={'teacher':torch.as_tensor(entry['targets'],device=args.device)}
        for label,model in conditional_models.items():
            gen=torch.Generator(device=args.device).manual_seed(seed_for(seed,113))
            residual,_=M.sample(model(x,t),gen,count)
            states[label]=torch.as_tensor(base,device=args.device)+scale*residual[0].reshape(count,3,256,256)
        features={};preview={};qualities={}
        for repair in [0,16]:
            for label,state in states.items():
                state=state.clone()
                if repair:
                    # Common repair randomness across models; independent teacher stream.
                    stage=114 if label=='teacher' else 115
                    gen=P.Generators([seed_for(seed,stage,b) for b in range(count)],'suffix',args.device)
                    state,_,_=P.fine_steps(teacher,state,1184,1200,gen,4)
                visible=E.score_visible(teacher,state,1200 if repair else 1184,4)
                key=f'{label}_repair{repair}'
                features[key]=extract('dinov2_vitb14',visible,device=args.device,batch_size=4)
                preview[key]=(visible[:4]*255).astype(np.uint8)
            ref=features[f'teacher_repair{repair}']
            qualities[str(repair)]={label:dict(energy=energy(features[f'{label}_repair{repair}'],ref),
                spread=float(np.sqrt(features[f'{label}_repair{repair}'].var(0,ddof=1).mean()))) for label in conditional_models}
        row=dict(seed=seed,quality=qualities)
        B.atomic_npz(path,protocol_sha256=ph,metrics_json=json.dumps(row),**conditional_arrays(features,preview))
        labels=[f'{label}_repair{repair}' for repair in [0,16] for label in states]
        mosaic([preview[label].astype(float)/255 for label in labels],folder/f'conditional_{seed}.png',labels)
        conditional.append(row);print('CONDITIONAL VALIDATION',seed,flush=True)
    for group in range(4):
        seeds=protocol['evaluation']['seeds'][group*4:group*4+4];path=folder/f'final_group_{group}.npz'
        if path.exists():
            with np.load(path) as a:
                assert str(a['protocol_sha256'])==ph;final.extend(json.loads(str(a['metrics_json'])))
            continue
        cache_path=BUDGET/f'group_{group}.npz'
        assert sha(cache_path)==protocol['baseline_groups'][cache_path.name]
        with np.load(cache_path) as cache:
            assert str(cache['protocol_sha256'])==protocol['baseline_protocol_sha256']
            names=['teacher2000_cached','teacher1616_distributed_suffix','k1','k4']
            images={name:cache[name+'_images'] for name in names};features={name:cache[name+'_features'] for name in names}
        entries=[E.read(SOURCE,SOURCE/f'data/val/{s}.npz') for s in seeds]
        batches=[E.tensors(e,args.device) for e in entries];x=torch.cat([b[0] for b in batches]);t=torch.cat([b[1] for b in batches])
        timing={}
        for label,model in models.items():
            with P.Timer(args.device) as timer:
                params=model(x,t);states=[]
                for i,seed in enumerate(seeds):
                    gen=torch.Generator(device=args.device).manual_seed(seed_for(seed,150))
                    residual,_=M.sample(tuple(p[i:i+1] for p in params),gen)
                    states.append(torch.as_tensor(batches[i][3],device=args.device)+batches[i][4]*residual[:,0].reshape(1,3,256,256))
                gen=P.Generators([seed_for(s,151) for s in seeds],'suffix',args.device)
                state,_,n1=P.fine_steps(teacher,torch.cat(states),1184,1200,gen,4)
                _,mean,n2=P.fine_steps(teacher,state,1200,2000,gen,4)
                assert n1+n2==len(seeds)*816
                images[label]=mean.clamp(0,1).cpu().numpy()
            timing[label]=timer.seconds/len(seeds)
            features[label]=extract('dinov2_vitb14',images[label],device=args.device,batch_size=4)
        rows=[]
        for i,seed in enumerate(seeds):
            ref=features['teacher2000_cached'][i]
            row=dict(seed=seed,tail_seconds_per_image=timing,
                cosine={name:float(np.dot(v[i],ref)/(np.linalg.norm(v[i])*np.linalg.norm(ref))) for name,v in features.items()})
            rows.append(row);mosaic([images[name][i:i+1] for name in images],folder/f'final_{seed}.png',list(images))
        B.atomic_npz(path,protocol_sha256=ph,metrics_json=json.dumps(rows),**{k+'_images':v for k,v in images.items()},**{k+'_features':v for k,v in features.items()})
        final.extend(rows);print('FINAL VALIDATION',seeds,flush=True)
    features={}
    for group in range(4):
        with np.load(folder/f'final_group_{group}.npz') as a:
            for name in a.files:
                if name.endswith('_features'):features.setdefault(name[:-9],[]).append(a[name])
    features={k:np.concatenate(v) for k,v in features.items()};reference=features['teacher2000_cached'];bandwidth=D.median_bandwidth(reference)
    summary=dict(completed=True,generated=True,eligible=list(models),protocol_sha256=ph,
        conditional_energy={str(r):{label:float(np.mean([q['quality'][str(r)][label]['energy'] for q in conditional])) for label in conditional_models} for r in [0,16]},
        final_mmd2={k:D.mmd2_unbiased(v,reference,bandwidth) for k,v in features.items() if k!='teacher2000_cached'},
        final_cosine={k:float(np.mean([r['cosine'][k] for r in final])) for k in features},
        final_spread={k:float(np.sqrt(v.var(0,ddof=1).mean())) for k,v in features.items()},
        limits='16 exposed validation roots,not a fresh test. Cached baseline tail timing is from a different job; compare quality but do not claim cross-job latency advantage. Inspect all images and conditional spread before conclusions.')
    B.atomic_json(folder/'result.json',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['register','diagnostic','train','evaluate'])
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--device',default='cuda')
    p.add_argument('--objective',choices=['native','composite'],default='native');p.add_argument('--k',type=int,choices=[1,4],default=1)
    args=p.parse_args();protocol=register(args.out)
    if args.mode=='register':print('Registered',args.out);return
    setup(args.device);label=f'{args.mode}_{args.objective}_k{args.k}' if args.mode=='train' else args.mode
    path=args.out/f'execution_{label}.json';state=dict(status='running',stage=args.mode,job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path,state)
    try:
        {'diagnostic':diagnostic,'train':train_arm,'evaluate':evaluate}[args.mode](args,protocol)
        state.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:state.update(status='failed',error=repr(error));raise
    finally:B.atomic_json(path,state)


if __name__=='__main__':main()
