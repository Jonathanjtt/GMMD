"""Supplement: global GMM components differ only in coarse Haar coefficients.

Fine-scale Gaussian means/variances are shared across components. Every
coordinate is retained and sampled; this is a constrained full-dimensional GMM.
The control was added after inspecting initial validation-only overfitting,
before any new test evaluation, and is reported as an adaptive supplement.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gmmd.experiments import latent_bank as B
from gmmd.experiments.fixed_state_gmm import (
    OUT,SEEDS,ROWS,register as original_register,data,parent_case,transform,initialize,fit_model,save)
from gmmd.experiments.latent_feasibility import sha

NAME='haar_shared_detail_k4'


def expand(coarse,mean,noise,indices):
    k=len(coarse['weights']);means=mean.repeat(k,1);variances=noise.repeat(k,1)
    means[:,indices]=coarse['means'];variances[:,indices]=coarse['noise']
    return dict(weights=coarse['weights'],means=means,noise=variances,
                loadings=mean.new_empty((k,len(mean),0)))


def register(out):
    original_register(out)
    settings=dict(source_sha256=sha(Path(__file__)),parent_protocol_sha256=sha(out/'protocol.json'),
        method=NAME,K=4,coarse_shape=[3,32,32],coordinates_retained=196608,
        definition='All components share the Gaussian of193536 Haar detail coefficients. Component differences occur only in3072 coarse coefficients. All coordinates are retained. Fine terms cancel from component responsibilities.',
        fitting='Same32 train/16 validation endpoints. Exact coarse Gaussian-mixture EM; shared detail MLE. Validation coarse NLL selects iteration, equivalent to full NLL up to fixed shared detail terms.',
        adaptation='Added after first fixed-state validation NLLs selected initialization for unrestricted K4; no fresh test feature or score had been evaluated.',
        family_selection='Original6-way selection remains primary. Also report a separately labeled validation selection including this adaptive control.',
        bounds='No extra teacher samples. No claim of generalization/acceleration, and no claim the data truly have4 semantic modes.')
    p=out/'coarse_control_protocol.json'
    if p.exists():assert json.loads(p.read_text())==settings
    else:B.atomic_json(p,settings);(out/'coarse_control_source.py').write_bytes(Path(__file__).read_bytes())
    return settings


@torch.no_grad()
def run(out=OUT):
    settings=register(out);original=json.loads((out/'protocol.json').read_text());cfg=original['fit']
    mask=torch.zeros((3,256,256),dtype=torch.bool);mask[:,:32,:32]=True;indices=mask.flatten().nonzero().flatten()
    files={}
    for seed in SEEDS:
        for row in ROWS:
            j=row['j'];path=out/f'models/{seed}/j{j}/{NAME}.npz'
            if path.exists():files[str(path.relative_to(out))]=sha(path);continue
            a=parent_case(seed,j);targets=data(out,seed,j)
            residual=torch.as_tensor((targets-a['baseline'])/a['scales'][2],dtype=torch.float64).flatten(1)
            values=transform(residual,'haar');tr,va=values[:32],values[32:48]
            variance=tr.var(0,unbiased=False)
            floor=torch.maximum(cfg['coordinate_floor_fraction']*variance,variance.new_full(variance.shape,max(cfg['absolute_floor'],cfg['global_floor_fraction']*float(variance.mean()))))
            features=F.avg_pool2d(residual[:32].reshape(32,3,256,256),16).flatten(1)
            initial=initialize(tr[:,indices],4,0,floor[indices],cfg['seed']+seed+j,features)
            model,meta=fit_model(tr[:,indices],va[:,indices],initial,floor[indices],cfg)
            expanded=expand(model,tr.mean(0),torch.maximum(variance,floor),indices)
            save(out,path,**{key:v.numpy() for key,v in expanded.items()},basis='haar',method=NAME,seed=seed,j=j,
                 floor=floor.numpy(),metadata_json=json.dumps(meta),coarse_indices=indices.numpy(),
                 coarse_control_protocol_sha256=sha(out/'coarse_control_protocol.json'))
            files[str(path.relative_to(out))]=sha(path)
            print('COARSE CONTROL',seed,j,'iteration',meta['selected_iteration'],'coarse val',meta['selected_val_nll_per_dim'],flush=True)
    B.atomic_json(out/'coarse_control_complete.json',dict(completed=True,files_sha256=files,
        protocol_sha256=sha(out/'coarse_control_protocol.json')))


if __name__=='__main__':
    from gmmd.experiments.transition_student import setup
    setup('cpu');run()
