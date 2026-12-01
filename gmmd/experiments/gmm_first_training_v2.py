"""Exp11: gated training of one teacher-free RGB GMM jump and actual repair.

This first experiment replaces only800:1184, followed by16 native teacher
updates. It is not the proposed four-jump generator and its800-call diagnostic
prefix is always charged. Teacher data generation is offline training cost.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from gmmd import pipeline as P
from gmmd.experiments import gmm_first_model_v2 as M, latent_bank as B
from gmmd.experiments.gmm_first_sanity_v3 import OUT
from gmmd.experiments.latent_feasibility import ROOT, sha
from gmmd.experiments.transition_student import load_teacher, seed_for, setup

START, END, REPAIR_END = 800, 1184, 1200
SPLITS = dict(train=list(range(11100001,11100257)),val=list(range(11200001,11200065)),
              test=list(range(11300001,11300065)))


def atomic_torch(path, packet):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');torch.save(packet,temp);temp.replace(path)


def register(out):
    parent=json.loads((ROOT/'outputs/exp7_real_transition_student_2026-11-27/protocol.json').read_text())
    dependencies=[Path(__file__),Path(M.__file__),ROOT/'gmmd/experiments/gmm_first_model.py',
                  ROOT/'gmmd/experiments/transition_student.py',
                  ROOT/'gmmd/pipeline.py',ROOT/'gmmd/teachers/score_sde/teacher.py']
    protocol=dict(experiment='exp11_single_gmm_first_training',
        sources={str(p.relative_to(ROOT)):sha(p) for p in dependencies},
        checkpoint=parent['checkpoint'],checkpoint_sha256=parent['checkpoint_sha256'],
        teacher_config=parent['teacher_config'],teacher_frozen=True,vq_used=False,
        space='All196608 native RGB coordinates; global GMM, no PCA, no VQ, no candidate ranking',
        segment=dict(start=START,end=END,repair_end=REPAIR_END),splits=SPLITS,
        branches=8,collect_shards=4,model=dict(width=32,rank=4,components=[1,4]),
        condition='Only noise-normalized current RGB state and four start/end time/log-noise features. Zero teacher calls before GMM.',
        baseline='0.5+(sigma_end/sigma_start)^2*(state-0.5); Gaussian-reference baseline, not an exact teacher transition.',
        target='Actual independently seeded native reverse-teacher continuations from a fixed native-prefix800 state; normalize residual by sigma_end*sqrt(1-(sigma_end/sigma_start)^2).',
        initialization='Training-only empirical RGB-color clustering of residual targets; covariance initialized from within-cluster full-pixel residuals. No validation/test initialization. Add zero-initialized linear raw-state/time path to means after v1 failed to learn conditional shifts.',
        training=dict(steps=10000,batch=4,lr=.0002,weight_decay=.0001,validation_every=1000,
                      seed=20261130,loss='Unmodified exact conditional NLL/native dimension; full logit/backbone gradients; no responsibility-CE preconditioner.',
                      selection='Minimum full64-root validation NLL; evaluate identical full-branch train/validation metrics; no horizontal augmentation in this controlled pilot.'),
        gates=dict(synthetic='Production-matched data-initialized conditional K1 and K4 must recover centers, weights and density; random-init K4 is a separate control. Thresholds unchanged from both archived trials.',
                   train_min_nll_reduction=.005,val_min_gain_over_reference=.005,
                   repair_validation_roots=16,repair_validation_draws=8,
                   val_min_energy_gain_over_reference=.01,
                   min_repair_energy_improvement=.005,
                   rule='No test collection/generation until BOTH trained K controls meet basic learning gates and at least one trained GMM improves repaired conditional DINO energy over the Gaussian reference AND its endpoint-matched energy improves after repair. Negative gates write a concrete reason.'),
        future_four_jump_schedule=[[0,384,400],[400,784,800],[800,1184,1200],[1200,1584,1600]],
        future_final_teacher=[1600,2000],future_teacher_calls=464,
        limits='This is a single middle-interval training pilot. No four-jump/from-prior acceleration claim. Eight targets/condition is a starting budget, not evidence of sufficiency. Test seeds locked and distinct from every earlier experiment.')
    protocol=json.loads(json.dumps(protocol))
    path=out/'protocol.json'
    out.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==protocol,'Frozen protocol/source changed'
    else:
        B.atomic_json(path,protocol)
        for p in dependencies:
            dest=out/'sources'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(p.read_bytes())
    return protocol


def sanity_gate(out):
    sanity=out/'sanity'
    result=json.loads((sanity/'result.json').read_text())
    assert result['completed'] and result['passed'],'Synthetic optimization check failed'
    p=sanity/'protocol.json'
    assert result['protocol_sha256']==sha(p)
    assert json.loads(p.read_text())['model_sha256']==sha(Path(M.__file__))


def save(out,path,**values):
    B.atomic_npz(path,protocol_sha256=sha(out/'protocol.json'),**values)


def read(out,path):
    with np.load(path,allow_pickle=False) as a:result={k:a[k] for k in a.files}
    assert str(result['protocol_sha256'])==sha(out/'protocol.json')
    return result


def noise_metadata(teacher):
    st=float(teacher.sigma(float(teacher.timesteps[START])))
    ss=float(teacher.sigma(float(teacher.timesteps[END])))
    ratio2,scale=M.normalization(st,ss)
    return np.asarray([st,ss,ratio2,scale],np.float32)


def metadata_times(meta):
    return np.asarray([START/2000,END/2000,np.log(meta[0])/6,np.log(meta[1])/6],np.float32)


def tensors(entry,device,branches=None):
    state=entry['state'].astype(np.float32)
    st,ss,ratio2,scale=entry['meta']
    base=.5+ratio2*(state-.5)
    targets=entry['targets'] if branches is None else entry['targets'][branches]
    target=(targets-base)/scale
    x=torch.as_tensor((state-.5)/np.sqrt(st**2+.25),device=device)
    times=torch.as_tensor(metadata_times(entry['meta'])[None],device=device)
    return x,times,torch.as_tensor(target.reshape(len(target),-1),device=device),base,float(scale)


def collect(args,protocol):
    sanity_gate(args.out)
    if args.split=='test':
        gate=json.loads((args.out/'validation/gate.json').read_text());assert gate['passed'],gate
    teacher=load_teacher(protocol,args.device)
    meta=noise_metadata(teacher)
    wanted=[(s,seed) for s in (['test'] if args.split=='test' else ['train','val']) for seed in SPLITS[s]]
    wanted=wanted[args.shard::protocol['collect_shards']]
    count=0;started=time.perf_counter()
    for lo in range(0,len(wanted),4):
        group=[(s,seed) for s,seed in wanted[lo:lo+4] if not (args.out/f'data/{s}/{seed}.npz').exists()]
        if not group:continue
        seeds=[seed for _,seed in group]
        prefixes=[]
        for s,seed in group:
            path=args.out/f'prefixes/{seed}.npz'
            if path.exists():prefixes.append(read(args.out,path)['state'])
            else:prefixes.append(None)
        missing=[i for i,x in enumerate(prefixes) if x is None]
        if missing:
            missing_seeds=[seeds[i] for i in missing]
            x=P.prior_sample(teacher,missing_seeds)
            generators=P.Generators([seed_for(s,110) for s in missing_seeds],'prefix',args.device)
            x,_,n=P.fine_steps(teacher,x,0,START,generators,args.batch);count+=n
            for j,i in enumerate(missing):
                prefixes[i]=x[j:j+1].cpu().numpy()
                save(args.out,args.out/f'prefixes/{seeds[i]}.npz',state=prefixes[i],seed=seeds[i],teacher_examples=START)
        state=torch.as_tensor(np.concatenate(prefixes),device=args.device)
        owners=[i for i in range(len(seeds)) for _ in range(protocol['branches'])]
        branch_seeds=[seed_for(s,111,b) for s in seeds for b in range(protocol['branches'])]
        generators=P.Generators(branch_seeds,'segment',args.device)
        targets,_,n=P.fine_steps(teacher,state[owners].clone(),START,END,generators,args.batch);count+=n
        targets=targets.cpu().numpy()
        for i,(split,seed) in enumerate(group):
            begin=i*protocol['branches'];end=begin+protocol['branches']
            assert not np.array_equal(targets[begin],targets[begin+1])
            save(args.out,args.out/f'data/{split}/{seed}.npz',seed=seed,state=prefixes[i],
                 targets=targets[begin:end],meta=meta,branch_seeds=branch_seeds[begin:end],
                 teacher_examples=protocol['branches']*(END-START))
        B.atomic_json(args.out/f'collect_{args.split}_shard{args.shard}_progress.json',
                      dict(last_seeds=seeds,new_teacher_examples=count,seconds=time.perf_counter()-started))
        print('COLLECT',args.split,args.shard,seeds,'new_teacher_examples',count,flush=True)
    files=[args.out/f'data/{split}/{seed}.npz' for split,seed in wanted]
    assert all(p.exists() for p in files)
    B.atomic_json(args.out/f'collect_{args.split}_shard{args.shard}_complete.json',
        dict(completed=True,files={str(p.relative_to(args.out)):sha(p) for p in files},
             new_teacher_examples=count,seconds=time.perf_counter()-started,protocol_sha256=sha(args.out/'protocol.json')))


def load_entries(out,split):
    return [read(out,out/f'data/{split}/{seed}.npz') for seed in SPLITS[split]]


@torch.no_grad()
def metrics(model,entries,device):
    model.eval();rows=[]
    for entry in entries:
        x,t,target,base,scale=tensors(entry,device)
        parameters=model(x,t)
        values=M.nll(target,parameters)
        mean,var=M.physical_moments(parameters)
        target_mean=target.mean(0)
        baseline_nll=.5*(math.log(2*math.pi)+target.square()).mean(1)
        rows.append(dict(seed=int(entry['seed']),nll=float(values.mean()),
            gaussian_reference_nll=float(baseline_nll.mean()),
            mean_mse=float((mean[0]-target_mean).square().mean()),
            reference_mean_mse=float(target_mean.square().mean()),
            variance_ratio=float(var.mean()/target.var(0).mean().clamp_min(1e-12)),
            weights=parameters[0].exp()[0].cpu().tolist()))
    keys=['nll','gaussian_reference_nll','mean_mse','reference_mean_mse','variance_ratio']
    return {**{key:float(np.mean([r[key] for r in rows])) for key in keys},'roots':rows}


def fit(args,protocol):
    sanity_gate(args.out)
    for shard in range(protocol['collect_shards']):
        assert json.loads((args.out/f'collect_trainval_shard{shard}_complete.json').read_text())['completed']
    train=load_entries(args.out,'train');val=load_entries(args.out,'val')
    config=protocol['training'];rng=np.random.default_rng(config['seed'])
    torch.manual_seed(config['seed'])
    model=M.Student(args.k,**{key:protocol['model'][key] for key in ['width','rank']}).to(args.device)
    folder=args.out/f'models/k{args.k}';folder.mkdir(parents=True,exist_ok=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    history=[];start=0;best=float('inf');began=time.perf_counter()
    latest=folder/'latest.pt'
    if latest.exists():
        packet=torch.load(latest,map_location=args.device,weights_only=False)
        assert packet['protocol_sha256']==sha(args.out/'protocol.json')
        model.load_state_dict(packet['model']);optimizer.load_state_dict(packet['optimizer'])
        rng.bit_generator.state=packet['rng'];torch.set_rng_state(packet['torch_rng'].cpu())
        if 'cuda_rng' in packet and str(args.device).startswith('cuda'):torch.cuda.set_rng_state(packet['cuda_rng'].cpu())
        history=packet['history'];start=packet['step'];best=packet['best']
    else:
        init_samples=[]
        for entry in train[:64]:
            _,_,target,_,_=tensors(entry,'cpu')
            init_samples.append(target.reshape(-1,3,256,256).numpy())
        initialization=M.initialize_from_samples(model,np.concatenate(init_samples))
        initial=dict(step=0,train=metrics(model,train,args.device),val=metrics(model,val,args.device),initialization=initialization)
        history=[initial];best=initial['val']['nll']
        atomic_torch(folder/'best.pt',dict(model=model.state_dict(),step=0,k=args.k,protocol_sha256=sha(args.out/'protocol.json')))
        B.atomic_json(folder/'history.json',history)
    for step in range(start,config['steps']):
        model.train();indices=rng.integers(len(train),size=config['batch'])
        branch=rng.integers(protocol['branches'],size=config['batch'])
        batches=[tensors(train[i],args.device,[b]) for i,b in zip(indices,branch)]
        x=torch.cat([a[0] for a in batches]);t=torch.cat([a[1] for a in batches]);y=torch.cat([a[2] for a in batches])
        optimizer.zero_grad(set_to_none=True)
        loss=M.nll(y,model(x,t)).mean();assert torch.isfinite(loss)
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.);assert torch.isfinite(grad)
        optimizer.step()
        if (step+1)%config['validation_every']==0:
            result=dict(step=step+1,train=metrics(model,train,args.device),val=metrics(model,val,args.device),seconds=time.perf_counter()-began)
            history.append(result);improved=result['val']['nll']<best
            if improved:best=result['val']['nll']
            packet=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step+1,k=args.k,
                        protocol_sha256=sha(args.out/'protocol.json'),best=best,history=history,
                        rng=rng.bit_generator.state,torch_rng=torch.get_rng_state())
            if str(args.device).startswith('cuda'):packet['cuda_rng']=torch.cuda.get_rng_state()
            atomic_torch(latest,packet)
            if improved:atomic_torch(folder/'best.pt',{k:v for k,v in packet.items() if k not in ['optimizer','rng','torch_rng','cuda_rng']})
            B.atomic_json(folder/'history.json',history)
            print('TRAIN',args.k,step+1,'full_train',result['train']['nll'],'full_val',result['val']['nll'],'best',best,flush=True)
    best_packet=torch.load(folder/'best.pt',map_location=args.device,weights_only=False)
    model.load_state_dict(best_packet['model'])
    result=dict(completed=True,k=args.k,selected_step=best_packet['step'],train=metrics(model,train,args.device),
                val=metrics(model,val,args.device),model_sha256=sha(folder/'best.pt'),
                parameters=sum(p.numel() for p in model.parameters()),steps=config['steps'],
                protocol_sha256=sha(args.out/'protocol.json'))
    result['train_nll_reduction']=history[0]['train']['nll']-result['train']['nll']
    result['val_gain_over_gaussian_reference']=result['val']['gaussian_reference_nll']-result['val']['nll']
    result['learning_gate_passed']=(result['train_nll_reduction']>=protocol['gates']['train_min_nll_reduction'] and
        result['val_gain_over_gaussian_reference']>=protocol['gates']['val_min_gain_over_reference'])
    B.atomic_json(folder/'result.json',result)
    print('TRAIN COMPLETE',args.k,'learning_gate',result['learning_gate_passed'],flush=True)


def load_model(out,k,device):
    result=json.loads((out/f'models/k{k}/result.json').read_text())
    path=out/f'models/k{k}/best.pt';assert result['model_sha256']==sha(path)
    packet=torch.load(path,map_location=device,weights_only=False)
    assert packet['protocol_sha256']==sha(out/'protocol.json')
    model=M.Student(k).to(device).eval();model.load_state_dict(packet['model']);model.requires_grad_(False)
    return model


def score_visible(teacher,state,index,batch):
    shown=[]
    for lo in range(0,len(state),batch):
        shown.append(teacher.tweedie_denoise(state[lo:lo+batch],float(teacher.timesteps[index])).clamp(0,1).cpu().numpy())
    return np.concatenate(shown)


@torch.no_grad()
def repair_validation(args,protocol):
    from gmmd.experiments.transition_student_evaluation import energy
    from gmmd.features import extract
    from gmmd.experiments.latent_local_covariance import mosaic
    sanity_gate(args.out)
    trained={k:json.loads((args.out/f'models/k{k}/result.json').read_text()) for k in (1,4)}
    folder=args.out/'validation';folder.mkdir(parents=True,exist_ok=True)
    if not all(r['learning_gate_passed'] for r in trained.values()):
        B.atomic_json(folder/'gate.json',dict(passed=False,reason='At least one model failed the registered full train/validation learning gate.',training=trained))
        print('VALIDATION STOP: training gate failed',flush=True);return
    teacher=load_teacher(protocol,args.device);B.setup_device(args.device)
    models={k:load_model(args.out,k,args.device) for k in (1,4)}
    entries=load_entries(args.out,'val')[:protocol['gates']['repair_validation_roots']]
    rows=[];count=protocol['gates']['repair_validation_draws']
    for entry in entries:
        seed=int(entry['seed']);path=folder/f'{seed}.npz'
        if path.exists():rows.append(json.loads(str(read(args.out,path)['metrics_json'])));continue
        x,t,target,base,scale=tensors(entry,args.device)
        state_ref=torch.as_tensor(entry['targets'][:count],device=args.device)
        samples={'teacher':state_ref}
        generator=torch.Generator(device=args.device).manual_seed(seed_for(seed,112))
        standard=torch.randn((count,3,256,256),device=args.device,generator=generator)
        samples['reference']=torch.as_tensor(base,device=args.device)+scale*standard
        for k,model in models.items():
            generator=torch.Generator(device=args.device).manual_seed(seed_for(seed,113))
            residual,_=M.sample(model(x,t),generator,count)
            samples[f'k{k}']=torch.as_tensor(base,device=args.device)+scale*residual[0].reshape(count,3,256,256)
        qualities={};preview={}
        for repair in (0,16):
            features={}
            for method,state in samples.items():
                state=state.clone()
                if repair:
                    method_code={'teacher':0,'reference':1,'k1':2,'k4':3}[method]
                    generators=P.Generators([seed_for(seed,114+method_code,b) for b in range(count)],'suffix',args.device)
                    state,_,_=P.fine_steps(teacher,state,END,REPAIR_END,generators,args.batch)
                visible=score_visible(teacher,state,REPAIR_END if repair else END,args.batch)
                features[method]=extract('dinov2_vitb14',visible,device=args.device,batch_size=args.batch)
                preview[f'{method}_repair{repair}']=(visible[:4]*255).astype(np.uint8)
            qualities[str(repair)]={method:energy(value,features['teacher']) for method,value in features.items() if method!='teacher'}
        row=dict(seed=seed,energy=qualities)
        save(args.out,path,metrics_json=json.dumps(row),**preview)
        mosaic([preview[f'{method}_repair{repair}'].astype(float)/255 for repair in (0,16) for method in ['teacher','reference','k1','k4']],
               folder/f'{seed}.png',[f'{method}, native repair={repair}' for repair in (0,16) for method in ['teacher','reference','k1','k4']])
        rows.append(row);print('REPAIR VALIDATION',row,flush=True)
    averages={str(repair):{method:float(np.mean([r['energy'][str(repair)][method] for r in rows])) for method in ['reference','k1','k4']} for repair in (0,16)}
    gains={k:averages['16']['reference']-averages['16'][f'k{k}'] for k in (1,4)}
    repair_effect={k:averages['16'][f'k{k}']-averages['0'][f'k{k}'] for k in (1,4)}
    passed=any(gains[k]>=protocol['gates']['val_min_energy_gain_over_reference'] and
               repair_effect[k]<=-protocol['gates']['min_repair_energy_improvement'] for k in (1,4))
    # A positive gate permits only a locked single-interval test, never a four-jump claim.
    B.atomic_json(folder/'gate.json',dict(passed=passed,reason='A learned transition meets both registered repaired-energy checks.' if passed else 'No model met BOTH checks: repaired energy gain over Gaussian reference >=0.01 and endpoint-matched energy improvement after repair >=0.005. See gain_over_reference and repair_effect.',
        rows=rows,energy=averages,gain_over_reference=gains,
        repair_effect=repair_effect,
        model_hashes={str(k):trained[k]['model_sha256'] for k in (1,4)},
        limits='16 validation roots,8 draws; endpoint-specific feature-energy comparison is a diagnostic, not proof of repair contraction or acceleration. Test settings locked.'))
    print('REPAIR GATE',passed,averages,flush=True)


@torch.no_grad()
def test(args,protocol):
    from gmmd import diagnostics as D
    from gmmd.features import extract
    from gmmd.experiments.latent_local_covariance import mosaic
    gate=json.loads((args.out/'validation/gate.json').read_text())
    if not gate['passed']:
        B.atomic_json(args.out/'test_skipped.json',dict(skipped=True,reason=gate['reason']));return
    teacher=load_teacher(protocol,args.device);B.setup_device(args.device)
    models={k:load_model(args.out,k,args.device) for k in (1,4)}
    methods=['teacher2000','teacher1616','k1','k4'];all_metrics=[]
    for seed in SPLITS['test']:
        path=args.out/f'test/{seed}.npz'
        if path.exists():all_metrics.append(json.loads(str(read(args.out,path)['metrics_json'])));continue
        began=time.perf_counter();x=P.prior_sample(teacher,[seed])
        gen=P.Generators([seed_for(seed,120)],'prefix',args.device)
        with P.Timer(args.device) as timer:
            prefix,_,_=P.fine_steps(teacher,x,0,START,gen,args.batch)
        prefix_seconds=timer.seconds;meta=noise_metadata(teacher)
        entry=dict(state=prefix.cpu().numpy(),meta=meta,targets=np.zeros((1,3,256,256),np.float32))
        normalized,t,_,base,scale=tensors(entry,args.device)
        images={};costs={}
        for method in methods:
            state=prefix.clone();calls=START
            with P.Timer(args.device) as timer:
                if method=='teacher2000':
                    gen=P.Generators([seed_for(seed,121)],'segment',args.device)
                    state,_,n=P.fine_steps(teacher,state,START,REPAIR_END,gen,args.batch);calls+=n
                elif method=='teacher1616':
                    gen=P.Generators([seed_for(seed,121)],'coarse',args.device)
                    state,_,n=P.coarse_steps(teacher,state,START,REPAIR_END,16,gen,args.batch);calls+=n
                else:
                    k=int(method[1:]);gen=torch.Generator(device=args.device).manual_seed(seed_for(seed,122))
                    residual,_=M.sample(models[k](normalized,t),gen)
                    state=torch.as_tensor(base,device=args.device)+scale*residual[:,0].reshape(1,3,256,256)
                    gen=P.Generators([seed_for(seed,123)],'suffix',args.device)
                    state,_,n=P.fine_steps(teacher,state,END,REPAIR_END,gen,args.batch);calls+=n
                gen=P.Generators([seed_for(seed,124)],'suffix',args.device)
                _,mean,n=P.fine_steps(teacher,state,REPAIR_END,2000,gen,args.batch);calls+=n
                images[method]=mean.clamp(0,1).cpu().numpy()
            expected=2000 if method=='teacher2000' else 1616
            assert calls==expected,(method,calls,expected)
            costs[method]=dict(teacher_calls=calls,student_calls=int(method.startswith('k')),
                               seconds=prefix_seconds+timer.seconds)
        features={method:extract('dinov2_vitb14',image,device=args.device,batch_size=1) for method,image in images.items()}
        row=dict(seed=seed,costs=costs,cosine_to_teacher={method:float((f*features['teacher2000']).sum()/(np.linalg.norm(f)*np.linalg.norm(features['teacher2000']))) for method,f in features.items()})
        save(args.out,path,metrics_json=json.dumps(row),**{f'{m}_image':v for m,v in images.items()},**{f'{m}_features':v for m,v in features.items()})
        mosaic([images[m] for m in methods],args.out/f'test/{seed}.png',methods)
        all_metrics.append(row);print('TEST',seed,'seconds',round(time.perf_counter()-began,1),flush=True)
    feature_sets={m:np.concatenate([read(args.out,args.out/f'test/{seed}.npz')[f'{m}_features'] for seed in SPLITS['test']]) for m in methods}
    bandwidth=D.median_bandwidth(feature_sets['teacher2000'])
    B.atomic_json(args.out/'test/result.json',dict(completed=True,roots=all_metrics,
        mean_seconds={m:float(np.mean([r['costs'][m]['seconds'] for r in all_metrics])) for m in methods},
        mean_paired_cosine={m:float(np.mean([r['cosine_to_teacher'][m] for r in all_metrics])) for m in methods},
        feature_mmd2={m:float(D.mmd2_unbiased(feature_sets[m],feature_sets['teacher2000'],bandwidth)) for m in methods if m!='teacher2000'},
        feature_spread={m:float(np.sqrt(feature_sets[m].var(0,ddof=1).mean())) for m in methods},
        bandwidth=float(bandwidth),
        limits='Single-interval test with800 native prefix calls charged; paired cosine alone cannot establish distributional quality.64 roots; MMD is descriptive and references share prefixes. Inspect all saved images/features. Not a four-jump acceleration result.'))


def finalize(args,protocol):
    """Hash/data audit and explicit terminal status, including negative gates."""
    for relative,expected in protocol['sources'].items():assert sha(ROOT/relative)==expected
    counts={};seeds_seen=set();branch_seen=set()
    for split in ['train','val']:
        counts[split]=dict(roots=0,targets=0)
        for seed in SPLITS[split]:
            entry=read(args.out,args.out/f'data/{split}/{seed}.npz')
            assert int(entry['seed'])==seed and seed not in seeds_seen;seeds_seen.add(seed)
            assert entry['state'].shape==(1,3,256,256)
            assert entry['targets'].shape==(protocol['branches'],3,256,256)
            assert np.isfinite(entry['state']).all() and np.isfinite(entry['targets']).all()
            fingerprints={sha_bytes(x.tobytes()) for x in entry['targets']}
            assert len(fingerprints)==protocol['branches']
            for branch in entry['branch_seeds']:
                branch=int(branch);assert branch not in branch_seen;branch_seen.add(branch)
            counts[split]['roots']+=1;counts[split]['targets']+=len(entry['targets'])
    assert not set(SPLITS['test'])&seeds_seen
    models={}
    for k in (1,4):
        path=args.out/f'models/k{k}/result.json';result=json.loads(path.read_text())
        assert result['completed'] and result['model_sha256']==sha(args.out/f'models/k{k}/best.pt')
        models[str(k)]=result
    gate=json.loads((args.out/'validation/gate.json').read_text())
    result_path=args.out/'test/result.json'
    state='single_interval_test_complete_needs_review' if result_path.exists() else 'stopped_at_validation_gate'
    packet=dict(status=state,completed=True,training_performed=True,counts=counts,models=models,
                validation_gate=gate,recommended_for_acceleration=False,
                four_jump_training_started=False,protocol_sha256=sha(args.out/'protocol.json'),
                reason=gate['reason'],next_step='Inspect full train/val curves, repair grids and held-out generated outputs before any four-jump extension.',
                limitations='A failed pilot does not prove GMM impossibility; data/capacity adequacy remains an empirical question.')
    B.atomic_json(args.out/'audit.json',dict(passed=True,counts=counts,unique_branch_seeds=len(branch_seen),sources_verified=True,
                 model_hashes_verified=True,training_objective_tests='tests/test_gmm_first.py; recorded in submission manifest'))
    B.atomic_json(args.out/'result.json',packet)
    print('FINAL',state,'reason',gate['reason'],flush=True)


def sha_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['register','collect','fit','validate','test','finalize'])
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=4);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--split',choices=['trainval','test'],default='trainval');p.add_argument('--k',type=int,choices=[1,4],default=1)
    args=p.parse_args();protocol=register(args.out)
    if args.mode=='register':print('Registered',args.out,sha(args.out/'protocol.json'));return
    setup(args.device)
    label=f'{args.mode}_{args.k if args.mode=="fit" else args.shard if args.mode=="collect" else "all"}'
    path=args.out/f'execution_{label}.json'
    status=dict(status='running',job=os.getenv('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path,status)
    try:
        dict(collect=collect,fit=fit,validate=repair_validation,test=test,finalize=finalize)[args.mode](args,protocol)
        status.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        status.update(status='failed',error=repr(error));raise
    finally:B.atomic_json(path,status)


if __name__=='__main__':main()
