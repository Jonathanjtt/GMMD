"""Real reverse-teacher transitions and a state-conditioned Gaussian-mixture student.

This experiment does not encode noisy states with a clean-image VQ model. All
196608 RGB state coordinates remain in the density. The student predicts a
conditional mixture of diagonal-plus-low-rank Gaussians around one teacher
ancestral mean; its exact likelihood uses the determinant lemma and Woodbury.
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
from torch import nn
from torch.nn import functional as F

from gmmd import pipeline as P
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import ROOT, sha

OUT = ROOT/'outputs/exp7_real_transition_student_2026-11-27'
CHECKPOINT = ROOT/'data/checkpoints/ve/celebahq_256_ncsnpp_continuous/checkpoint_48.pth'
ROWS = (dict(j=0,start=1000,end=1320,repair_end=1320),
        dict(j=1,start=1320,end=1640,repair_end=1656),
        dict(j=2,start=1656,end=2000,repair_end=2000))
SPLITS = dict(train=list(range(920001,920065)),val=list(range(930001,930009)),
              test=list(range(940001,940017)))


def seed_for(seed, stage, branch=0):
    return int(np.random.SeedSequence([20261127,7,int(seed),int(stage),int(branch)])
               .generate_state(1,dtype=np.uint64)[0] >> np.uint64(1))


def setup(device):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(20261127)
    return torch.device(device)


def register(out):
    parent=json.loads((B.BANK.parent/'protocol.json').read_text())
    protocol=dict(source_sha256=sha(Path(__file__)),pipeline_sha256=sha(ROOT/'gmmd/pipeline.py'),
        checkpoint=str(CHECKPOINT),checkpoint_sha256=parent['checkpoint_sha256'],
        teacher_config=parent['config'],teacher_frozen=True,vq_frozen_and_unused=True,
        teacher_precision='fp32, TF32 disabled',space='Full native RGB state, no PCA, no flow',
        schedule=list(ROWS),splits=SPLITS,branches=dict(train=2,val=4,test=4),
        data='Actual native reverse-teacher prefix1000. At every interval, independently continue the SAME fixed state for each branch. Branch0 becomes the next anchor, with16 native repair updates after interval1. Final target is native sampler final mean. No endpoint-bank perturbation targets.',
        condition='Raw noisy RGB / sqrt(sigma_t^2+0.25), UNCLIPPED teacher Tweedie estimate, start/end times and log sigmas. One teacher score per interval.',
        baseline='Continuous-sigma VE ancestral mean x+(sigma_t^2-sigma_s^2)*score.',
        residual_scale='max(0.2*sigma_t, sigma_s*sqrt(1-(sigma_s/sigma_t)^2),0.01)',
        density='Global K=1 or K=4; each component has state-dependent spatial mean, positive diagonal and rank4 covariance. One component choice per complete RGB state, not independent pixel choices.',
        model=dict(width=32,rank=4,components=[1,4],same_backbone=True),
        training=dict(steps=4000,batch=4,lr=.0002,weight_decay=.0001,seed=20261127,
                      validation_every=200,horizontal_flip=True,selection='Minimum root-averaged validation negative log likelihood per native coordinate; test roots excluded.',
                      weight_gradient='Logit head sees detached backbone; responsibility cross entropy preconditions only its gradient by native dimension. Mean/covariance use exact mixture NLL / dimension. No entropy or forced component balance.'),
        comparison='Same backbone, data, optimizer and fixed training budget; report exact head/total parameter counts. K=4 must earn an advantage over K=1, not only over an old model.',
        evaluation=dict(n_roots=16,candidates=4,methods=['k1_first','k1_rank','k4_first','k4_rank','teacher39','teacher1000'],
                        primary='k4_rank vs k1_rank and teacher39; unranked controls assess sampling before selection',
                        ranking='Each nonterminal candidate uses one teacher Tweedie estimate at the target time; its clipped clean estimate is tested by fixed-sigma0.5 denoising consistency with common candidate noise. Terminal candidates need only the latter call. This is an unvalidated proxy, not a known quality score.',
                        suffix_teacher_calls=39,total_teacher_calls=1039,reference_teacher_calls=2000,
                        assessment='Held-out exact transition likelihood, conditional feature energy/spread against teacher branches, all16 full chains, paired DINO/SSIM and global feature distance. Paired SSIM alone cannot decide stochastic density quality.',
                        practical_margin_dino=.02,no_seed_rejection=True),
        bounds='One K1/K4 comparison, no hyperparameter sweep. New transition-pair pilot only; old1024 clean bank and old protocols untouched. Prefix1000 remains charged; no acceleration claim from this study alone.')
    path=out/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==protocol,'Source or registered settings changed'
    else:
        B.atomic_json(path,protocol)
        (out/'source.py').write_bytes(Path(__file__).read_bytes())
    return protocol


def save(out,path,**values):
    B.atomic_npz(path,protocol_sha256=sha(out/'protocol.json'),**values)


def read(out,path):
    with np.load(path,allow_pickle=False) as a: result={k:a[k] for k in a.files}
    assert str(result['protocol_sha256'])==sha(out/'protocol.json')
    return result


def load_teacher(protocol,device):
    from gmmd.teachers.score_sde.teacher import ScoreSDETeacher
    teacher=ScoreSDETeacher.from_config(protocol['teacher_config'],CHECKPOINT,
                                      device=device,use_ema=True,allow_tf32=False)
    assert teacher.info['checkpoint_sha256']==protocol['checkpoint_sha256']
    assert not any(p.requires_grad for p in teacher.model.parameters())
    return teacher


def sigmas(teacher,row):
    st=teacher.sigma(float(teacher.timesteps[row['start']]))
    ss=0. if row['end']==2000 else teacher.sigma(float(teacher.timesteps[row['end']]))
    scale=max(.2*st,ss*np.sqrt(1-(ss/st)**2),.01)
    return st,ss,scale


def teacher_condition(teacher,state,row,batch):
    st,ss,scale=sigmas(teacher,row)
    score,n=P._score(teacher,state,teacher.timesteps[row['start']],batch)
    clean=state+st**2*score
    baseline=state+(st**2-ss**2)*score
    return clean,baseline,np.asarray([st,ss,scale],np.float32),n


def collect(args,protocol):
    teacher=load_teacher(protocol,args.device)
    roots=[(split,seed) for split,seeds in SPLITS.items() for seed in seeds]
    roots=roots[args.shard::args.shards]
    count=0;started=time.perf_counter()
    # Cache every four roots, bounding interruption/requeue loss to one prefix group.
    for lo in range(0,len(roots),4):
        group=roots[lo:lo+4]
        pending=[(split,s) for split,s in group if not (args.out/'data'/split/f'{s}_j2.npz').exists()]
        if not pending:continue
        seeds=[s for _,s in pending]
        prefix_path=args.out/'prefixes'/f'{seeds[0]}_{seeds[-1]}.npz'
        if prefix_path.exists():state=torch.as_tensor(read(args.out,prefix_path)['state'],device=args.device)
        else:
            state=P.prior_sample(teacher,seeds)
            gens=P.Generators([seed_for(s,10) for s in seeds],'prefix',args.device)
            state,_,n=P.fine_steps(teacher,state,0,1000,gens,args.batch);count+=n
            save(args.out,prefix_path,state=state.cpu().numpy(),seeds=seeds,teacher_examples=n)
        for row in ROWS:
            paths=[args.out/'data'/split/f'{s}_j{row["j"]}.npz' for split,s in pending]
            if all(p.exists() for p in paths):
                state=torch.as_tensor(np.concatenate([read(args.out,p)['next_anchor'] for p in paths]),device=args.device)
                continue
            assert not any(p.exists() for p in paths),'Partial group: inspect before resuming'
            clean,base,scales,n=teacher_condition(teacher,state,row,args.batch);count+=n
            # Groups may mix split sizes; four branches for val/test, two for train.
            owners=[];branch_seeds=[]
            for i,(split,s) in enumerate(pending):
                for branch in range(protocol['branches'][split]):
                    owners.append(i);branch_seeds.append(seed_for(s,20+row['j'],branch))
            x=state[owners].clone()
            gens=P.Generators(branch_seeds,'segment',args.device)
            x,mean,n=P.fine_steps(teacher,x,row['start'],row['end'],gens,args.batch);count+=n
            target=mean if row['end']==2000 else x
            first=[owners.index(i) for i in range(len(pending))]
            next_state=x[first].clone()
            if row['repair_end']>row['end']:
                gens=P.Generators([seed_for(s,30+row['j']) for s in seeds],'suffix',args.device)
                next_state,_,n=P.fine_steps(teacher,next_state,row['end'],row['repair_end'],gens,args.batch);count+=n
            for i,path in enumerate(paths):
                indices=[b for b,owner in enumerate(owners) if owner==i]
                save(args.out,path,seed=seeds[i],state=state[i:i+1].cpu().numpy(),
                     clean=clean[i:i+1].cpu().numpy(),baseline=base[i:i+1].cpu().numpy(),
                     targets=target[indices].cpu().numpy(),next_anchor=next_state[i:i+1].cpu().numpy(),
                     scales=scales,row_json=json.dumps(row),branch_seeds=np.asarray(branch_seeds)[indices])
            state=next_state
            print('COLLECT',args.shard,seeds,row['j'],'examples',count,'seconds',round(time.perf_counter()-started,1),flush=True)
    files=[args.out/'data'/split/f'{s}_j{j}.npz' for split,s in roots for j in range(3)]
    B.atomic_json(args.out/f'collect_shard{args.shard}_complete.json',dict(completed=True,roots=len(roots),
        protocol_sha256=sha(args.out/'protocol.json'),new_teacher_examples=count,
        seconds=time.perf_counter()-started,files_sha256={str(p.relative_to(args.out)):sha(p) for p in files}))


class Block(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.GroupNorm(8,cout),nn.SiLU(),
                               nn.Conv2d(cout,cout,3,padding=1),nn.GroupNorm(8,cout),nn.SiLU())
    def forward(self,x):return self.net(x)


class MixtureStudent(nn.Module):
    def __init__(self,k,rank=4,width=32):
        super().__init__();self.k,self.rank=k,rank
        self.b0=Block(10,width);self.b1=Block(width,2*width);self.b2=Block(2*width,3*width)
        self.mid=Block(3*width,4*width)
        self.u2=Block(7*width,3*width);self.u1=Block(5*width,2*width);self.u0=Block(3*width,width)
        self.head=nn.Conv2d(width,k*(6+3*rank),1)
        self.logits=nn.Linear(4*width,k)
        nn.init.normal_(self.head.weight,std=.0005);nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.logits.weight);nn.init.zeros_(self.logits.bias)

    def forward(self,state,clean,scales,times):
        st=scales[:,0,None,None,None]
        fixed=torch.cat([state/torch.sqrt(st**2+.25),(clean-.5)/.5,
                         times[:,:,None,None].expand(-1,-1,*state.shape[-2:])],1)
        a=self.b0(fixed);b=self.b1(F.avg_pool2d(a,2));c=self.b2(F.avg_pool2d(b,2))
        h=self.mid(F.avg_pool2d(c,2))
        weights=self.logits(h.mean((2,3)).detach()).log_softmax(1)
        up=lambda x,y:F.interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False)
        z=self.u2(torch.cat([up(h,c),c],1));z=self.u1(torch.cat([up(z,b),b],1))
        z=self.u0(torch.cat([up(z,a),a],1))
        raw=self.head(z).reshape(len(z),self.k,6+3*self.rank,*z.shape[-2:])
        means=raw[:,:,:3].flatten(2)
        # log std is bounded, giving a strictly positive diagonal covariance.
        log_std=3*torch.tanh(raw[:,:,3:6]/3)
        variance=torch.exp(2*log_std).flatten(2)
        factors=(.05*raw[:,:,6:].reshape(len(z),self.k,self.rank,3,*z.shape[-2:]))
        factors=factors.flatten(3).transpose(-1,-2)
        return weights,means,variance,factors


def component_log_prob(target,means,variance,factors):
    """Exact full-coordinate Gaussian log densities, stable small-rank solves."""
    error=(target[:,None]-means).double();v=variance.double();u=factors.double()
    inv=1/v;weighted=u*inv[:,:,:,None]
    matrix=torch.einsum('bkdr,bkds->bkrs',u,weighted)
    matrix=matrix+torch.eye(u.shape[-1],device=u.device,dtype=u.dtype)
    chol=torch.linalg.cholesky(matrix)
    z=torch.einsum('bkdr,bkd->bkr',weighted,error)
    solved=torch.cholesky_solve(z[:,:,:,None],chol).squeeze(-1)
    quad=(error.square()*inv).sum(-1)-(z*solved).sum(-1)
    logdet=v.log().sum(-1)+2*chol.diagonal(dim1=-2,dim2=-1).log().sum(-1)
    return -.5*(target.shape[-1]*math.log(2*math.pi)+logdet+quad)


def mixture_loss(target,parameters):
    weights,means,variance,factors=parameters
    log_joint=component_log_prob(target,means,variance,factors)+weights.double()
    logp=torch.logsumexp(log_joint,dim=1)
    responsibilities=log_joint.softmax(1).detach().to(weights.dtype)
    d=target.shape[-1]
    # Only the detached-feature logit head receives this gradient adjustment.
    weight_loss=-(responsibilities*weights).sum(1).mean()
    loss=-logp.mean()/d+(1-1/d)*weight_loss
    return loss,(-logp/d).detach(),responsibilities


def draw(parameters,seeds,stage,m=4):
    weights,means,variance,factors=[p.detach().cpu().numpy() for p in parameters]
    samples=[];components=[]
    for b,seed in enumerate(seeds):
        rng=np.random.default_rng(seed_for(seed,100+stage))
        probabilities=np.exp(weights[b].astype(float));probabilities/=probabilities.sum()
        labels=rng.choice(means.shape[1],size=m,p=probabilities)
        eps=rng.standard_normal((m,means.shape[-1]))
        latent=rng.standard_normal((m,factors.shape[-1]))
        y=means[b,labels]+np.sqrt(variance[b,labels])*eps+np.einsum('mdr,mr->md',factors[b,labels],latent)
        samples.append(y);components.append(labels)
    return np.asarray(samples,dtype=np.float32),np.asarray(components),np.exp(weights)


def load_data(out,split):
    entries=[]
    for seed in SPLITS[split]:
        for row in ROWS:
            a=read(out,out/'data'/split/f'{seed}_j{row["j"]}.npz')
            entries.append(a)
    return entries


def prepare_batch(entries,indices,branches,device,flip=None):
    chosen=[entries[i] for i in indices]
    state=np.concatenate([a['state'] for a in chosen]);clean=np.concatenate([a['clean'] for a in chosen])
    base=np.concatenate([a['baseline'] for a in chosen]);scales=np.stack([a['scales'] for a in chosen])
    target=np.stack([a['targets'][int(b)] for a,b in zip(chosen,branches)])
    rows=[json.loads(str(a['row_json'])) for a in chosen]
    times=np.asarray([[r['start']/2000,r['end']/2000,np.log(max(sc[0],1e-6))/6,
                        np.log(max(sc[1],.01))/6] for r,sc in zip(rows,scales)],np.float32)
    if flip is not None:
        for a in (state,clean,base,target):a[flip]=a[flip,:,:,::-1]
    target=(target-base)/scales[:,2,None,None,None]
    return tuple(torch.as_tensor(a,device=device) for a in (state,clean,scales,times,target.reshape(len(target),-1)))


@torch.no_grad()
def validation(model,entries,device):
    model.eval();losses=[];occupancies=[];posteriors=[]
    for i,a in enumerate(entries):
        n=len(a['targets'])
        state,clean,scales,times,target=prepare_batch(entries,[i]*n,list(range(n)),device)
        parameters=model(state,clean,scales,times)
        _,nll,resp=mixture_loss(target,parameters)
        losses.append(float(nll.mean()));occupancies.append(parameters[0].exp().mean(0).cpu().numpy())
        posteriors.append(resp.mean(0).cpu().numpy())
    return dict(nll_per_dim=float(np.mean(losses)),by_interval=[float(np.mean(losses[j::3])) for j in range(3)],
                root_interval_nll=losses,prior_occupancy=np.mean(occupancies,0).tolist(),
                posterior_occupancy=np.mean(posteriors,0).tolist())


def fit(args,protocol):
    train=load_data(args.out,'train');val=load_data(args.out,'val')
    cfg=protocol['training'];setup(args.device)
    rng=np.random.default_rng(cfg['seed']);model=MixtureStudent(args.k).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    folder=args.out/'models'/f'k{args.k}';folder.mkdir(parents=True,exist_ok=True)
    best=float('inf');history=[];start=0;started=time.perf_counter()
    latest=folder/'latest.pt'
    if latest.exists():
        p=torch.load(latest,map_location=args.device,weights_only=False)
        assert p['protocol_sha256']==sha(args.out/'protocol.json')
        model.load_state_dict(p['model']);optimizer.load_state_dict(p['optimizer'])
        rng.bit_generator.state=p['rng'];torch.set_rng_state(p['torch_rng'].cpu())
        start=p['step'];best=p['best'];history=p['history']
    for step in range(start,cfg['steps']):
        model.train();indices=rng.integers(len(train),size=cfg['batch'])
        branches=rng.integers(2,size=cfg['batch']);flip=rng.random(cfg['batch'])<.5
        state,clean,scales,times,target=prepare_batch(train,indices,branches,args.device,flip)
        optimizer.zero_grad(set_to_none=True);params=model(state,clean,scales,times)
        loss,nll,resp=mixture_loss(target,params)
        assert torch.isfinite(loss),'Nonfinite training likelihood'
        loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        assert torch.isfinite(grad);optimizer.step()
        if (step+1)%cfg['validation_every']==0:
            result=validation(model,val,args.device)
            improved=result['nll_per_dim']<best
            if improved:best=result['nll_per_dim']
            history.append(dict(step=step+1,train_nll=float(nll.mean()),validation=result,
                                seconds=time.perf_counter()-started))
            packet=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),k=args.k,step=step+1,
                        best=best,history=history,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                        protocol_sha256=sha(args.out/'protocol.json'))
            tmp=folder/'latest.tmp';torch.save(packet,tmp);tmp.replace(latest)
            if improved:
                tmp=folder/'best.tmp';torch.save({k:v for k,v in packet.items() if k not in ('optimizer','rng','torch_rng')},tmp);tmp.replace(folder/'best.pt')
            B.atomic_json(folder/'history.json',history)
            print('FIT',args.k,step+1,'val',result['nll_per_dim'],'best',best,'seconds',round(time.perf_counter()-started,1),flush=True)
    B.atomic_json(folder/'fit_complete.json',dict(completed=True,steps=cfg['steps'],best_nll_per_dim=best,
        n_parameters=sum(p.numel() for p in model.parameters()),head_parameters=sum(p.numel() for p in model.head.parameters())+sum(p.numel() for p in model.logits.parameters()),
        model_sha256=sha(folder/'best.pt'),protocol_sha256=sha(args.out/'protocol.json'),seconds=time.perf_counter()-started))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['register','collect','fit'])
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=8);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=4);p.add_argument('--k',type=int,choices=[1,4],default=1)
    args=p.parse_args();protocol=register(args.out)
    if args.mode=='register':print(json.dumps(protocol,indent=2));return
    setup(args.device)
    execution=args.out/f'execution_{args.mode}_{args.shard if args.mode=="collect" else args.k}.json'
    status=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(execution,status)
    try:
        if args.mode=='collect':collect(args,protocol)
        elif args.mode=='fit':fit(args,protocol)
        status['status']='complete'
    except Exception as error:
        status.update(status='failed',error=repr(error));B.atomic_json(execution,status);raise
    status['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(execution,status)


if __name__=='__main__':main()
