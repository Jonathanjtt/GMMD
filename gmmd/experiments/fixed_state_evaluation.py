"""Validation-locked evaluation of fixed-condition direct GMM fits."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gmmd.experiments import latent_bank as B
from gmmd.experiments.fixed_state_gmm import (
    OUT,SEEDS,ROWS,METHODS,PARENT,register,read,save,data,parent_case,transform,
    expectation,sample,fresh_seed,load_teacher,setup)
from gmmd.experiments.latent_feasibility import ROOT,sha
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.transition_student import MixtureStudent,prepare_batch,component_log_prob,draw
from gmmd.experiments.transition_student_evaluation import energy
from gmmd.experiments.conditional_chain_confirmation import paired_interval
from gmmd.experiments.transition_budget_extension import OUT as EXTENDED
from gmmd.experiments.coarse_mixture_control import NAME as COARSE
from gmmd.features import extract

ALL=METHODS+(COARSE,'nn_k1','nn_k4','nn20k_k1','nn20k_k4','teacher_train')


def spatial_metrics(samples,mean,target):
    """Compare conditional moments at multiple scales, without paired-sample MSE."""
    result={}
    for scale in (1,4,16):
        x=torch.as_tensor(samples);y=torch.as_tensor(target);mu=torch.as_tensor(mean[None])
        if scale>1:x,y,mu=(F.avg_pool2d(z,scale) for z in (x,y,mu))
        vx=float(x.var(0,unbiased=True).mean());vy=float(y.var(0,unbiased=True).mean())
        mean_error=float((mu[0]-y.mean(0)).square().mean())
        result[str(scale)]=dict(sample_variance=vx,target_variance=vy,variance_ratio=vx/max(vy,1e-15),
                                mean_mse_to_target_mc_mean=mean_error)
    return result


class Evaluation:
    def __init__(self,args):
        self.args,self.out=args,args.out;self.protocol=register(self.out)
        for c in range(4):assert json.loads((self.out/f'case{c}_complete.json').read_text())['completed']
        assert json.loads((self.out/'coarse_control_complete.json').read_text())['completed']
        files={f'nn_k{k}':sha(PARENT/f'models/k{k}/best.pt') for k in (1,4)}
        for k in (1,4):
            meta=json.loads((EXTENDED/f'models/k{k}/fit_complete.json').read_text())
            assert meta['completed'] and meta['steps']==20000
            files[f'nn20k_k{k}']=sha(EXTENDED/f'models/k{k}/best.pt')
        p=dict(source_sha256=sha(Path(__file__)),protocol_sha256=sha(self.out/'protocol.json'),
               old_nn_sha256=files,methods=list(ALL),draws=32,
               budget_extension_protocol_sha256=sha(EXTENDED/'protocol.json'),
               adaptive_coarse_control_protocol_sha256=sha(self.out/'coarse_control_protocol.json'),
               selection='Mean validation conditional feature energy among6 direct models, locked before fresh test endpoints are evaluated.',
               primary='Equal-K covariance controls, K1/K4 matched covariance, frozen NN and independent teacher32-vs-held16 baseline.',
               limits='Four previously inspected root conditions; independent new continuation test samples. No unseen-condition generalization or acceleration claim.')
        path=self.out/'evaluation_protocol.json'
        if path.exists():assert json.loads(path.read_text())==p
        else:
            B.atomic_json(path,p);(self.out/'evaluation_source.py').write_bytes(Path(__file__).read_bytes())
        self.teacher=load_teacher(self.protocol,args.device);self.examples=0
        original=self.teacher._score_fn
        def counted(x,t):self.examples+=len(x);return original(x,t)
        self.teacher._score_fn=counted
        self.networks={}
        for label,source in [('nn',PARENT),('nn20k',EXTENDED)]:
            for k in (1,4):
                packet=torch.load(source/f'models/k{k}/best.pt',map_location=args.device,weights_only=False)
                m=MixtureStudent(k).to(args.device).eval();m.load_state_dict(packet['model']);m.requires_grad_(False)
                self.networks[f'{label}_k{k}']=m
        B.setup_device(args.device)

    def save(self,path,**values):save(self.out,path,evaluation_protocol_sha256=sha(self.out/'evaluation_protocol.json'),**values)

    def cached(self,path):
        a=read(self.out,path);assert str(a['evaluation_protocol_sha256'])==sha(self.out/'evaluation_protocol.json')
        return a

    def visible(self,values,end):
        if end==2000:return np.clip(values,0,1)
        result=[]
        for lo in range(0,len(values),self.args.batch):
            x=torch.as_tensor(values[lo:lo+self.args.batch],device=self.args.device,dtype=torch.float32)
            result.append(self.teacher.tweedie_denoise(x,float(self.teacher.timesteps[end])).cpu().numpy())
        return np.clip(np.concatenate(result),0,1)

    def target_features(self,seed,row,split):
        path=self.out/f'evaluation/{seed}/j{row["j"]}/target_{split}.npz'
        if path.exists():return self.cached(path)
        targets=data(self.out,seed,row['j'])
        bounds={'train':(0,32),'val':(32,48),'test':(48,64)}
        lo,hi=bounds[split];target=targets[lo:hi];before=self.examples
        shown=self.visible(target,row['end'])
        features=extract('dinov2_vitb14',shown,device=self.args.device,batch_size=self.args.batch)
        self.save(path,features=features,visible_first4=(shown[:4]*255).astype(np.uint8),
                  branch_ids=np.arange(lo,hi),teacher_examples=self.examples-before)
        return self.cached(path)

    @torch.no_grad()
    def parameters_and_samples(self,method,seed,row,targets):
        j=row['j'];a=parent_case(seed,j);scale=float(a['scales'][2]);base=a['baseline']
        if method=='teacher_train':
            return targets[:32],targets[:32].mean(0),None,None
        if method.startswith('nn'):
            k=int(method[-1]);state,clean,scales,times,_=prepare_batch([a],[0],[0],self.args.device)
            params=self.networks[method](state,clean,scales,times)
            z,labels,weights=draw(params,[fresh_seed(seed,j,400)],j,m=32)
            w,mu,_,_=[p.cpu().numpy()[0] for p in params]
            mean=base[0]+scale*(np.exp(w)@mu).reshape(3,256,256)
            raw=base[:,None]+scale*z.reshape(1,32,3,256,256)
            return raw[0].astype(np.float32),mean.astype(np.float32),params,labels[0]
        model=read(self.out,self.out/f'models/{seed}/j{j}/{method}.npz')
        z,labels=sample(model,32,fresh_seed(seed,j,500+int(method[-1])))
        mean_normalized=np.asarray(model['weights'])@model['means']
        mean_normalized=transform(torch.as_tensor(mean_normalized,dtype=torch.float64),str(model['basis']),True).numpy()
        mean=base[0]+scale*mean_normalized.reshape(3,256,256)
        raw=base+scale*z.reshape(32,3,256,256)
        return raw.astype(np.float32),mean.astype(np.float32),model,labels

    def nll(self,params,method,target,a):
        if params is None:return None
        y=torch.as_tensor(((target-a['baseline'])/a['scales'][2]).reshape(len(target),-1),device=self.args.device,dtype=torch.float64)
        if method.startswith('nn'):
            weights,means,variance,factors=params
            terms=component_log_prob(y,means.expand(len(y),-1,-1),variance.expand(len(y),-1,-1),factors.expand(len(y),-1,-1,-1))+weights.double()
            return -float(torch.logsumexp(terms,1).mean()/y.shape[1])
        model={key:torch.as_tensor(params[key],device=self.args.device,dtype=torch.float64) for key in ('weights','means','noise','loadings')}
        return -float(expectation(transform(y,str(params['basis'])),model)[0].mean()/y.shape[1])

    def parameter_diagnostics(self,params,method):
        if params is None:return None
        if method.startswith('nn'):
            w,mu,v,u=[p.detach().cpu().numpy()[0] for p in params]
            p=np.exp(w.astype(float));basis='pixel'
        else:
            p=np.asarray(params['weights'],float);mu=params['means'];v=params['noise'];u=params['loadings'];basis=str(params['basis'])
        p/=p.sum();mean=p@mu
        diagonal=sum(p[k]*v[k].mean() for k in range(len(p)))
        factor=sum(p[k]*np.square(u[k]).sum(-1).mean() for k in range(len(p)))
        between=sum(p[k]*np.square(mu[k]-mean).mean() for k in range(len(p)))
        total=diagonal+factor+between
        return dict(weights=p.tolist(),basis=basis,effective_components=float(np.exp(-(p*np.log(np.maximum(p,1e-300))).sum())),
                    variance_fractions=dict(diagonal_in_model_basis=float(diagonal/total),factor=float(factor/total),between_component_means=float(between/total)))

    @torch.no_grad()
    def evaluate_split(self,split):
        records=[]
        for seed in SEEDS:
            for row in ROWS:
                j=row['j'];a=parent_case(seed,j);targets=data(self.out,seed,j)
                lo,hi=(32,48) if split=='val' else (48,64)
                held=targets[lo:hi];target_cache=self.target_features(seed,row,split)
                self.target_features(seed,row,'train')
                for method in ALL:
                    path=self.out/f'evaluation/{seed}/j{j}/{method}_{split}.npz'
                    if path.exists():records.append(json.loads(str(self.cached(path)['metrics_json'])));continue
                    shared=self.out/f'evaluation/{seed}/j{j}/{method}_draws.npz'
                    raw,mean,params,labels=self.parameters_and_samples(method,seed,row,targets)
                    if shared.exists():draw_cache=self.cached(shared)
                    else:
                        before=self.examples
                        if method=='teacher_train':
                            features=self.target_features(seed,row,'train')['features']
                            shown=self.target_features(seed,row,'train')['visible_first4']
                        else:
                            visible=self.visible(raw,row['end'])
                            features=extract('dinov2_vitb14',visible,device=self.args.device,batch_size=self.args.batch)
                            shown=(visible[:4]*255).astype(np.uint8)
                        self.save(shared,features=features,visible_first4=shown,raw_first4=raw[:4],mean=mean,
                                  parameter_diagnostics_json=json.dumps(self.parameter_diagnostics(params,method)),
                                  component_ids=np.asarray([] if labels is None else labels),teacher_examples=self.examples-before)
                        draw_cache=self.cached(shared)
                    record=dict(seed=seed,j=j,method=method,split=split,
                        conditional_energy=energy(draw_cache['features'],target_cache['features']),
                        nll_per_normalized_coordinate=self.nll(params,method,held,a),
                        spatial=spatial_metrics(raw,mean,held))
                    self.save(path,metrics_json=json.dumps(record));records.append(record)
                print('DIRECT EVALUATED',split,seed,j,flush=True)
        B.atomic_json(self.out/f'{split}_metrics.json',dict(records=records))
        return records

    def selection(self,records):
        scores={m:float(np.mean([r['conditional_energy'] for r in records if r['method']==m])) for m in METHODS}
        selected=min(scores,key=scores.get)
        supplemental_scores=dict(scores)
        supplemental_scores[COARSE]=float(np.mean([r['conditional_energy'] for r in records if r['method']==COARSE]))
        result=dict(selected=selected,validation_energy=scores,selection_uses_only_validation=True,
                    selected_with_adaptive_control=min(supplemental_scores,key=supplemental_scores.get),
                    adaptive_validation_energy=supplemental_scores,
                    source_metrics_sha256=sha(self.out/'val_metrics.json'),rule=self.protocol['evaluation']['family_selection'])
        path=self.out/'selection.json'
        if path.exists():assert json.loads(path.read_text())==result
        else:B.atomic_json(path,result)
        return result

    def summarize(self,records,selection):
        summary={}
        for method in ALL:
            rows=[r for r in records if r['method']==method]
            nll=[r['nll_per_normalized_coordinate'] for r in rows if r['nll_per_normalized_coordinate'] is not None]
            summary[method]=dict(energy=float(np.mean([r['conditional_energy'] for r in rows])),
                nll_per_dim=float(np.mean(nll)) if nll else None,
                variance_ratio={s:float(np.mean([r['spatial'][s]['variance_ratio'] for r in rows])) for s in ('1','4','16')},
                mean_mse={s:float(np.mean([r['spatial'][s]['mean_mse_to_target_mc_mean'] for r in rows])) for s in ('1','4','16')})
        differences={}
        pairs=[('pixel_factor_k4','pixel_factor_k1'),('pixel_diag_k4','pixel_diag_k1'),('haar_diag_k4','haar_diag_k1'),
               ('haar_diag_k1','pixel_diag_k1'),('haar_diag_k4','pixel_diag_k4'),(selection['selected'],'nn_k4'),
               ('nn20k_k1','nn_k1'),('nn20k_k4','nn_k4'),(selection['selected'],'nn20k_k4')]
        pairs.extend([(COARSE,'haar_diag_k1'),(COARSE,'haar_diag_k4')])
        for left,right in pairs:
            diffs=[]
            for seed in SEEDS:
                get=lambda method:np.mean([r['conditional_energy'] for r in records if r['seed']==seed and r['method']==method])
                diffs.append(get(left)-get(right))
            differences[f'{left}_minus_{right}']=paired_interval(diffs)
        teacher=summary['teacher_train']['energy'];nn=summary['nn_k4']['energy'];selected=selection['selected']
        reduction=(nn-summary[selected]['energy'])/(nn-teacher) if nn>teacher else None
        quality=dict(methods=summary,selected_on_validation=selected,paired_energy_differences=differences,
                     selected_with_adaptive_control=selection['selected_with_adaptive_control'],
                     selected_reduction_of_nn_teacher_gap=reduction,n_conditions=12,n_roots=4,
                     no_unseen_condition_generalization_claim=True,no_acceleration_claim=True,
                     local_fit_improvement_gate=bool(reduction is not None and reduction>=.25))
        B.atomic_json(self.out/'quality.json',quality)
        for seed in SEEDS:
            for row in ROWS:
                folder=self.out/f'evaluation/{seed}/j{row["j"]}'
                panels=[self.cached(folder/f'{m}_draws.npz')['visible_first4']/255 for m in ALL]
                panels.append(self.cached(folder/'target_test.npz')['visible_first4']/255)
                mosaic(panels,self.out/f'report/{seed}_j{row["j"]}.png',list(ALL)+['teacher_test'])
        lines=['# Fixed-condition direct GMM diagnosis','',
            'Four fixed Exp7 root states,three times each.32 fitting,16 validation and16 new independent test continuations. Existing4 endpoints reused in training. Every native coordinate retained. Per-condition fitting does not establish generalization or acceleration.','',
            '| Method | Test conditional energy ↓ | Test NLL / coordinate ↓ | Variance ratio at16x pooling |',
            '|---|---:|---:|---:|']
        for method,r in summary.items():
            nll='—' if r['nll_per_dim'] is None else f'{r["nll_per_dim"]:.5f}'
            lines.append(f'| {method} | {r["energy"]:.5f} | {nll} | {r["variance_ratio"]["16"]:.3f} |')
        lines.extend(['',f'Validation-selected direct variant: **{selected}**. Relative reduction of the positive old-NN/teacher-baseline energy gap: {reduction}.',
            '','Four-root bootstrap intervals are descriptive. Teacher32-vs-test16 energy need not be exactly zero in a finite sample. Held-out likelihood and feature distance answer different questions.',
            '','See paired_energy_differences in quality.json and all12 report images.'])
        (self.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
        B.atomic_json(self.out/'evaluation_complete.json',dict(completed=True,quality_sha256=sha(self.out/'quality.json'),
            evaluation_protocol_sha256=sha(self.out/'evaluation_protocol.json'),teacher_examples_this_invocation=self.examples))
        print('DIRECT QUALITY',json.dumps(quality),flush=True)

    def run(self):
        val=self.evaluate_split('val');selected=self.selection(val)
        # selection.json is committed before any fresh test feature/metric evaluation.
        test=self.evaluate_split('test');self.summarize(test,selected)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=8);args=p.parse_args()
    setup(args.device);state=dict(status='running',job=os.environ.get('SLURM_JOB_ID'),started_utc=datetime.now(timezone.utc).isoformat())
    path=args.out/'execution_evaluate.json';B.atomic_json(path,state)
    try:Evaluation(args).run();state['status']='complete'
    except Exception as e:state.update(status='failed',error=repr(e));B.atomic_json(path,state);raise
    state['completed_utc']=datetime.now(timezone.utc).isoformat();B.atomic_json(path,state)


if __name__=='__main__':main()
