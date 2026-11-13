"""Matched data-size/covariance controls from the completed frozen latent bank."""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments.latent_feasibility import sha, stats, mosaic
from gmmd.experiments import latent_bank as B


def sample_mixture(weights,means,covariances,kind,n,seed):
    """Explicit independent RNG, with the same base draws for matched covariance controls."""
    rng=np.random.default_rng(seed)
    comp=rng.choice(len(weights),n,p=weights)
    noise=rng.standard_normal((n,means.shape[1]))
    if kind=='spherical':noise*=np.sqrt(covariances[comp,None])
    elif kind=='diag':noise*=np.sqrt(covariances[comp])
    elif kind=='full':
        for k,cov in enumerate(covariances):
            mask=comp==k;noise[mask]=noise[mask]@np.linalg.cholesky(cov).T
    else:raise ValueError(kind)
    return means[comp]+noise,comp


def project(flat,mean,components,variance,rank):
    return ((flat-mean)@components[:rank].T)/np.sqrt(variance[:rank])


def restore(scores,mean,components,variance,rank):
    return (scores*np.sqrt(variance[:rank]))@components[:rank]+mean


def read_npz(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}


def basis(out,rep,n,codes,train):
    from sklearn.decomposition import PCA
    folder=out/'representations'/rep/f'n{n}'
    p=folder/'pca.npz'
    if p.exists():
        data=read_npz(p);np.testing.assert_array_equal(data['train_ids'],train)
        assert str(data['protocol_sha256'])==sha(out/'protocol.json');return data
    start=time.perf_counter()
    m=PCA(n_components=min(64,n-1),svd_solver='randomized',iterated_power=7,random_state=20261113)
    m.fit(codes[train]);seconds=time.perf_counter()-start
    data=dict(mean=m.mean_,components=m.components_,variance=m.explained_variance_,
              variance_ratio=m.explained_variance_ratio_,fit_s=seconds,train_ids=train,
              protocol_sha256=sha(out/'protocol.json'))
    B.atomic_npz(p,**data);return data


class Engine:
    def __init__(self,args):
        self.args=args;self.out=args.out;self.protocol=B.initialize(args.out)
        self.images,self.splits=B.bank();self.order=B.nested_order(self.splits['train'])
        self.original=read_npz(args.out/'cache/original_features.npz')['dino']
        from gmmd.features import extract
        self.extract=extract
        self.pixel=extract('pixel',self.images.astype(np.float32)/255,downsample=8)
        self.bandwidth={k:D.median_bandwidth(v[self.splits['train']],max_points=768,seed=0)
                        for k,v in [('dino',self.original),('pixel',self.pixel)]}
        B.setup_device(args.device)

    def load(self,rep):
        self.rep=rep;self.cache=B.collect(self.out,rep)
        assert str(self.cache['protocol_sha256'])==sha(self.out/'protocol.json')
        np.testing.assert_array_equal(self.cache['ids'],np.arange(1024))
        self.shape=self.cache['latents'].shape[1:]
        self.codes=self.cache['latents'].reshape(1024,-1).astype(np.float64)
        self.model=B.load_model(rep,self.args.device)

    def unload(self):
        import torch
        del self.model,self.cache,self.codes;torch.cuda.empty_cache()

    def features(self,y):
        return dict(dino=self.extract('dinov2_vitb14',y.copy(),device=self.args.device,batch_size=self.args.batch),
                    pixel=self.extract('pixel',y,downsample=8))

    def prepare(self,n):
        train=self.order[:n];pca=basis(self.out,self.rep,n,self.codes,train)
        folder=self.out/'representations'/self.rep/f'n{n}'
        ids=self.splits['val'];ranks=[r for r in self.protocol['pca_ranks'] if r<n]
        for rank in ranks:
            path=folder/f'reconstruction_rank{rank}.json'
            if path.exists():continue
            score=project(self.codes[ids],pca['mean'],pca['components'],pca['variance'],rank)
            z=restore(score,pca['mean'],pca['components'],pca['variance'],rank)
            y,dec_ms=B.decode(self.model,z,self.shape,self.args.device,self.args.batch)
            fy=self.features(y)['dino']
            metrics=B.image_metrics(self.images[ids].astype(np.float32)/255,y,self.original[ids],fy)
            row=dict(n=n,rank=rank,representation=self.rep,split='val',
                     metrics={k:stats(v) for k,v in metrics.items()},decoder_ms=dec_ms,
                     pca_fit_s=float(pca['fit_s']),train_variance_fraction=float(pca['variance_ratio'][:rank].sum()))
            B.atomic_npz(folder/f'reconstruction_rank{rank}.npz',ids=ids,preview_ids=ids[:8],preview_images=y[:8],dino=fy,**metrics)
            mosaic([self.images[ids[:6]].astype(np.float32)/255,y[:6]],folder/f'reconstruction_rank{rank}.png',
                   ['Teacher validation',f'{self.rep} n{n} PCA{rank}'])
            B.atomic_json(path,row)
            print(f'PCA {self.rep} n={n} r={rank} valSSIM={row["metrics"]["ssim"]["mean"]:.4f}',flush=True)
        rows={r:json.loads((folder/f'reconstruction_rank{r}.json').read_text()) for r in ranks}
        rank=max(ranks,key=lambda r:(rows[r]['metrics']['ssim']['mean'],-r))
        B.atomic_json(folder/'rank_selection.json',dict(rank=rank,selection='Validation reconstruction SSIM only',ranks=ranks))
        return rank

    def coordinates(self,n,rank):
        train=self.order[:n]
        if rank==0:
            mean=self.codes[train].mean(0);scale=float(np.sqrt(self.codes[train].var(0).mean()))
            return (self.codes-mean)/scale,dict(kind='native',mean=mean,scale=scale)
        p=basis(self.out,self.rep,n,self.codes,train)
        return project(self.codes,p['mean'],p['components'],p['variance'],rank),dict(kind='pca',**p)

    def fit(self,n,rank,cov,k):
        from sklearn.mixture import GaussianMixture
        tag=f'{self.rep}_n{n}_r{rank}_{cov}_k{k}'
        folder=self.out/'models'/tag;p=folder/'gmm.npz'
        data,transform=self.coordinates(n,rank);train=self.order[:n]
        if p.exists():
            fit=read_npz(p);row=json.loads(str(fit['metadata_json']))
            np.testing.assert_array_equal(fit['train_ids'],train)
            assert row['protocol_sha256']==sha(self.out/'protocol.json')
        else:
            assert cov!='full' or data.shape[1]<=64,'Full covariance restricted to low-dimensional PCA'
            config=self.protocol['gmm']
            m=GaussianMixture(n_components=k,covariance_type=cov,reg_covar=config['reg_covar'],
                 n_init=config['n_init'],max_iter=config['max_iter'],random_state=config['fit_seed']+k)
            start=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');m.fit(data[train])
            elapsed=time.perf_counter()-start
            count=np.bincount(m.predict(data[train]),minlength=k)
            minimum=float(np.linalg.eigvalsh(m.covariances_).min() if cov=='full' else m.covariances_.min())
            assert minimum>=.05-1e-8 and np.isfinite(m.means_).all()
            row=dict(tag=tag,rep=self.rep,n=n,rank=rank,dim=data.shape[1],cov=cov,K=k,
                fit_s=elapsed,converged=bool(m.converged_),iterations=int(m.n_iter_),
                training_assignments=count.tolist(),singleton_components=int((count==1).sum()),
                singleton_weight=float(m.weights_[count==1].sum()),empty_components=int((count==0).sum()),
                effective_components=float(np.exp(-(m.weights_*np.log(np.maximum(m.weights_,1e-300))).sum())),
                min_covariance_eigenvalue=minimum,validation_loglik_per_dim=float(m.score(data[self.splits['val']])/data.shape[1]),
                warnings=[str(w.message) for w in caught],protocol_sha256=sha(self.out/'protocol.json'))
            B.atomic_npz(p,weights=m.weights_,means=m.means_,covariances=m.covariances_,train_ids=train,
                         metadata_json=json.dumps(row))
            fit=read_npz(p)
        row['validation']=self.evaluate(folder,fit,row,transform,'val',710001)
        B.atomic_json(folder/'results.json',row)
        print(f'GMM {tag} valMMD={row["validation"]["dino"]["mmd2"]:.5f} singleton={row["singleton_components"]}',flush=True)
        return row

    def evaluate(self,folder,fit,row,transform,split,seed):
        path=folder/f'{split}_seed{seed}.npz'
        if path.exists():return json.loads(str(read_npz(path)['evaluation_json']))
        start=time.perf_counter()
        samples,components=sample_mixture(fit['weights'],fit['means'],fit['covariances'],row['cov'],128,seed)
        draw_ms=1000*(time.perf_counter()-start)/128
        start=time.perf_counter()
        if row['rank']==0:z=samples*transform['scale']+transform['mean']
        else:z=restore(samples,transform['mean'],transform['components'],transform['variance'],row['rank'])
        inverse_ms=1000*(time.perf_counter()-start)/128
        y,decode_ms=B.decode(self.model,z,self.shape,self.args.device,self.args.batch)
        features=self.features(y);ids=self.splits[split];train=self.order[:row['n']]
        result={key:dict(mmd2=D.mmd2_unbiased(features[key],ref[ids],self.bandwidth[key]),
                    swd=D.sliced_wasserstein(features[key],ref[ids],128,seed=725)['mean'])
                for key,ref in [('dino',self.original),('pixel',self.pixel)]}
        unit=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
        f=unit(features['dino']);train_cos=f@unit(self.original[train]).T
        nearest=train[np.argmax(train_cos,axis=1)];m=min(128,len(train))
        matched_train=(f@unit(self.original[train[:m]]).T).max(1)
        matched_heldout=(f@unit(self.original[ids[:m]]).T).max(1)
        result.update(seed=seed,n_generated=128,n_reference=128,
            nearest_train_cosine=stats(train_cos.max(1)),matched_nn_gap=stats(matched_train-matched_heldout),
            matched_nn_candidates=m,unique_nearest_training_images=int(len(set(nearest.tolist()))),
            fraction_train_cosine_above_099=float((train_cos.max(1)>.99).mean()),
            costs_ms=dict(draw_cpu=draw_ms,inverse_cpu=inverse_ms,decode_gpu=decode_ms))
        B.atomic_npz(path,images=np.clip(y*255,0,255).astype(np.uint8),dino=features['dino'],pixel=features['pixel'],
                     components=components,nearest_training_ids=nearest,evaluation_json=json.dumps(result))
        mosaic([y[:8],self.images[nearest[:8]].astype(np.float32)/255],path.with_suffix('.png'),
               [f'{row["tag"]} {split}', 'Nearest train (DINO)'])
        return result


def configurations(rep,selected_rank):
    """Predefined groups distinguish fixed-rank size effects from best-rank comparisons."""
    groups={}
    covs=['spherical','diag','full']
    if rep=='vq_f4':
        for n in [64,128,256,512,768]:
            for cov in covs:
                groups[f'{rep}_size_n{n}_r16_{cov}']=[(n,16,cov,4)]
                groups[f'{rep}_validation_only_n{n}_r16_{cov}']=[(n,16,cov,1)]
    else:
        for cov in covs:groups[f'{rep}_control_n768_r16_{cov}']=[(768,16,cov,k) for k in [1,4,16]]
    for cov in covs:groups[f'{rep}_selectedrank_n768_{cov}']=[(768,selected_rank,cov,k) for k in [1,4,16]]
    for cov in ['spherical','diag']:groups[f'{rep}_native_n768_{cov}']=[(768,0,cov,16)]
    return groups


def validate(args):
    engine=Engine(args);all_rows={};all_groups={}
    for rep in (['vq_f4'] if args.smoke else ['vq_f4','kl_f8']):
        engine.load(rep)
        sizes=[64] if args.smoke else [64,128,256,512,768] if rep=='vq_f4' else [768]
        ranks={n:engine.prepare(n) for n in sizes}
        groups=configurations(rep,ranks.get(768,16))
        if args.smoke:groups={k:v for k,v in groups.items() if '_size_n64_' in k or '_validation_only_n64_' in k}
        specs=sorted({s for values in groups.values() for s in values})
        tags={}
        for spec in specs:
            row=engine.fit(*spec);all_rows[row['tag']]=row;tags[spec]=row['tag']
        all_groups.update({group:[tags[s] for s in specs] for group,specs in groups.items()})
        engine.unload()
    if args.smoke:
        B.atomic_json(args.out/'validation_smoke.json',dict(passed=True,completed_candidates=list(all_rows),
              reused_in_full_run=True,no_test_evaluation=True));return
    selected={name:min(tags,key=lambda t:(all_rows[t]['validation']['dino']['mmd2'],all_rows[t]['K']))
              for name,tags in all_groups.items() if '_validation_only_' not in name}
    controls={}
    for split in ['val','test']:
        # Actual test distances are computed only in the separate test stage.
        if split=='test':continue
        ref=engine.splits[split];ids=engine.order[:128]
        controls[split]={key:dict(mmd2=D.mmd2_unbiased(data[ids],data[ref],engine.bandwidth[key]),
                         swd=D.sliced_wasserstein(data[ids],data[ref],128,seed=725)['mean'])
                        for key,data in [('dino',engine.original),('pixel',engine.pixel)]}
    B.atomic_json(args.out/'validation_complete.json',dict(models=all_rows,groups=all_groups,
        selected=selected,bandwidth=engine.bandwidth,controls=controls,protocol_sha256=sha(args.out/'protocol.json'),
        note='All model choices locked before test evaluation. Same validation generation seed across matched candidates.'))
    print(f'VALIDATION COMPLETE: {len(all_rows)} candidates; {len(set(selected.values()))} distinct selected models',flush=True)


def test(args):
    selection=args.out/'validation_complete.json'
    selected=json.loads(selection.read_text());selection_sha=sha(selection)
    engine=Engine(args);rows={}
    tags=sorted(set(selected['selected'].values()))
    for rep in ['vq_f4','kl_f8']:
        engine.load(rep)
        for tag in tags:
            row=selected['models'][tag]
            if row['rep']!=rep:continue
            folder=args.out/'models'/tag;fit=read_npz(folder/'gmm.npz')
            _,transform=engine.coordinates(row['n'],row['rank'])
            runs=[engine.evaluate(folder,fit,row,transform,'test',seed) for seed in engine.protocol['evaluation']['test_draw_seeds']]
            rows[tag]=dict(runs=runs,summary={key:{metric:stats([r[key][metric] for r in runs]) for metric in ['mmd2','swd']} for key in ['dino','pixel']})
            B.atomic_json(folder/'test_summary.json',rows[tag]);print('TEST',tag,rows[tag]['summary']['dino'],flush=True)
        engine.unload()
    controls=[]
    for seed in engine.protocol['evaluation']['test_draw_seeds']:
        ids=np.random.default_rng(seed).choice(engine.splits['train'],128,replace=False);ref=engine.splits['test']
        controls.append({key:dict(mmd2=D.mmd2_unbiased(data[ids],data[ref],engine.bandwidth[key]),
                swd=D.sliced_wasserstein(data[ids],data[ref],128,seed=725)['mean'])
                for key,data in [('dino',engine.original),('pixel',engine.pixel)]})
    assert sha(selection)==selection_sha
    B.atomic_json(args.out/'test_complete.json',dict(models=rows,groups=selected['selected'],controls=controls,
        selection_sha256=selection_sha,protocol_sha256=sha(args.out/'protocol.json'),
        uncertainty='SD over three independent generated batches; fixed128 test references, not a confidence interval.'))
    print('TEST COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['validate','test','all'])
    p.add_argument('--out',type=Path,default=B.OUT);p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=4);p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.stage=='all':
        B.encode(args)
        args.smoke=True;validate(args)
        args.smoke=False;validate(args);test(args)
        from gmmd.experiments.latent_data_report import report
        report(args.out)
    else:{'validate':validate,'test':test}[args.stage](args)


if __name__=='__main__':main()
