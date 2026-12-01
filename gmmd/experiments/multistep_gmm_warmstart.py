"""Teacher warm start, eight conditional GMM jumps and teacher repair.

Fit GMMs to (encoded teacher clean estimate, latent residual to clean endpoint)
using forward-noised existing images. These are NOT measured teacher transition
kernels. Gaussian VE bridges turn clean proposals into consistently timed states.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import ROOT, sha, stats
from gmmd.experiments.latent_gmm_factor import diversity
from gmmd.experiments.latent_joint_mfa import expectation, initialize, fit_em
from gmmd.experiments.latent_local_covariance import mosaic
from gmmd.experiments.gmm_teacher_quality import CHECKPOINT

OUT = ROOT/'outputs/exp6_multistep_gmm_warm32_n8_m4'
PARENT = ROOT/'outputs/exp6_multistep_gmm_n10_m4'
WARM_END = 400
WARM_STEPS = 32
NFE = 120
DIM = 12288
METHODS = ('rank4', 'first4', 'teacher120')
SEEDS = tuple(range(850001,850017))


def schedule():
    rows = []
    start = WARM_END
    for j in range(2,10):
        end = 200*(j+1)
        repair_end = end+16 if j in (2,5,8) else end
        rows.append(dict(j=j,start=start,end=end,repair_end=repair_end))
        start = repair_end
    assert start == 2000
    assert WARM_END + sum(r['repair_end']-r['start'] for r in rows) == 2000
    return rows


def rng_seed(image, interval, stream):
    return int(np.random.SeedSequence([20261117,int(image),int(interval),int(stream)]).generate_state(1,dtype=np.uint64)[0] >> np.uint64(1))


def bridge_parameters(sigma_t, sigma_s):
    if not 0 <= sigma_s < sigma_t:
        raise ValueError('Bridge requires 0 <= sigma_s < sigma_t')
    ratio = (sigma_s/sigma_t)**2
    return ratio, sigma_s**2*(1-ratio)


def ve_bridge(current, clean, sigma_t, sigma_s, noise):
    ratio, variance = bridge_parameters(sigma_t,sigma_s)
    return ratio*current+(1-ratio)*clean+np.sqrt(variance)*noise


def condition(model, observation):
    """Exact conditioning of the joint MFA; output is a residual GMM."""
    d = observation.shape[1]
    marginal = dict(weights=model['weights'],means=model['means'][:,:d],
        loadings=model['loadings'][:,:d],noise=model['noise'][:d])
    logpdf, weights, moments = expectation(observation,marginal)
    means, factors = [], []
    for k,(h,cov) in enumerate(moments):
        w = model['loadings'][k,d:]
        means.append(model['means'][k,d:]+h@w.T)
        factors.append(w@np.linalg.cholesky(cov))
    return weights,np.stack(means,axis=1),np.asarray(factors),model['noise'][d:],logpdf


def draw_conditional(model, observation, seeds, interval, m=4):
    weights,means,factors,noise,_ = condition(model,observation)
    samples,components = [],[]
    for b,seed in enumerate(seeds):
        rng = np.random.default_rng(rng_seed(seed,interval,10))
        comp = rng.choice(len(weights[b]),m,p=weights[b])
        eps = rng.standard_normal((m,observation.shape[1]))*np.sqrt(noise)
        h = rng.standard_normal((m,factors.shape[-1]))
        for i,k in enumerate(comp):
            eps[i] += h[i]@factors[k].T
        samples.append(observation[b]+means[b,comp]+eps)
        components.append(comp)
    return np.asarray(samples),np.asarray(components),weights


def choose(scores,method):
    if method == 'rank4':
        return np.argmin(scores,axis=1)
    if method == 'first4':
        return np.zeros(len(scores),dtype=int)
    raise ValueError(method)


def chunks(n,block=32):
    return [(0,min(8,n))]+[(lo,min(lo+block,n)) for lo in range(8,n,block)]


class Study:
    def __init__(self,args):
        self.args,self.out = args,args.out
        self.images,self.splits = B.bank()
        self.train = B.nested_order(self.splits['train'])
        self.ids = dict(train=self.train,val=self.splits['val'])
        cache = read_npz(B.OUT/'cache/vq_f4.npz')
        self.codes = cache['latents'].reshape(1024,-1).astype(float)
        self.mean = self.codes[self.train].mean(0)
        self.scale = float(np.sqrt(self.codes[self.train].var(0).mean()))
        self.clean = (self.codes-self.mean)/self.scale
        teacher_proto = json.loads((B.BANK.parent/'protocol.json').read_text())
        protocol = dict(code_sha256=sha(Path(__file__)),bank_sha256=sha(B.BANK),
            latent_cache_sha256=sha(B.OUT/'cache/vq_f4.npz'),checkpoint_sha256=teacher_proto['checkpoint_sha256'],
            teacher_config=teacher_proto['config'],schedule=schedule(),dimension=DIM,pca=False,
            train_ids=self.train.tolist(),val_ids=self.splits['val'].tolist(),test_unused=True,
            n_intervals=8,candidates=4,retain=1,K=4,rank=8,
            training='Existing train768 endpoints, fresh forward VE perturbations at each start time; teacher Tweedie estimate, clip to[0,1], frozen VQ encode. Fit joint MFA of (conditioning code, clean-code residual). No teacher reverse-rollout target pairs.',
            covariance='Joint component-specific rank8 loadings plus shared positive diagonal noise; exact EM. Residual skip connection keeps observed clean-estimate coordinates.',
            floor='Conditioning: max(5% coordinate variance,0.05). Residual: max(5% coordinate variance,1e-6), in clean-code standardized units.',
            fit=dict(max_iter=80,tol_per_dim=1e-5,seed=20261117),
            inference='Condition GMM on current teacher-clean-estimate VQ code; draw4 clean latents, decode; select one, then VE Gaussian bridge to next time. Teacher fine repair16 steps after intervals3/6/9.',
            ranking='Minimum raw teacher denoising-consistency RGB MSE at fixed sigma0.5, with common per-image noise across4 candidates. Proxy, not an established image-quality score; no reference/test image access.',
            methods=list(METHODS),seeds=list(SEEDS),n_images=16,batch_paths=2,
            teacher_evaluations=dict(warm_start=32,conditioning=8,ranking=32,repair=48,total=NFE),
            warm_start=dict(start=0,end=WARM_END,steps=WARM_STEPS,representation="Raw noisy RGB; no VQ. Keep stochastic state, not final mean."),
            cache_reuse=dict(parent=str(PARENT),parent_protocol_sha256=sha(PARENT/"protocol.json"),
                rule="Exact matching interval start, IDs, input hashes, frozen VQ and normalization; record parent file hash on each imported chunk."),
            baseline='first4 computes all4 scores but keeps candidate0; shared identical cached32-call prefix. Teacher120 uses120 coarse reverse-diffusion calls across the full grid. Logical per-image costs include shared prefix for both hybrid methods.',
            conditioning_representation='Encode clipped Tweedie clean estimate, never raw noisy RGB. Keep raw noisy RGB for Gaussian bridge and teacher repair.',
            limits='Quality pilot,16 images/method, validation128 references. Forward-data conditional approximation is not the exact discretized teacher transition. No student or acceleration claim.',
            no_bank_expansion=True,no_student_training=True,no_acceleration=True,
            references=['https://arxiv.org/abs/2011.13456','https://arxiv.org/abs/2010.02502'])
        path = self.out/'protocol.json'
        if path.exists():
            assert json.loads(path.read_text()) == protocol,'Changed protocol, code or input'
        else:
            B.atomic_json(path,protocol)
        self.protocol = protocol

    def load_gpu(self):
        import torch
        from gmmd.teachers.score_sde.teacher import ScoreSDETeacher
        assert sha(CHECKPOINT) == self.protocol['checkpoint_sha256']
        self.teacher = ScoreSDETeacher.from_config(self.protocol['teacher_config'],CHECKPOINT,
            device=self.args.device,allow_tf32=False)
        assert not self.teacher.config.data.centered
        self.teacher_examples = 0
        original_score = self.teacher._score_fn
        def counted_score(x,t):
            self.teacher_examples += len(x)
            return original_score(x,t)
        self.teacher._score_fn = counted_score
        self.vq = B.load_model('vq_f4',self.args.device)
        self.rank_index,self.rank_time = self.teacher.grid_index(
            np.log(.5/self.teacher.sde.sigma_min)/np.log(self.teacher.sde.sigma_max/self.teacher.sde.sigma_min))
        B.atomic_json(self.out/f'runtime_{os.environ.get("SLURM_JOB_ID","interactive")}.json',dict(
            job=os.environ.get('SLURM_JOB_ID'),gpu=torch.cuda.get_device_name(),teacher=self.teacher.describe(),
            rank_time=self.rank_time,rank_sigma=self.teacher.sigma(self.rank_time),batch=self.args.batch))

    def encode(self,images):
        import torch
        x = torch.as_tensor(images,dtype=torch.float32,device=self.args.device)
        rows = []
        with torch.inference_mode():
            for lo in range(0,len(x),self.args.batch):
                rows.append(self.vq.encode(x[lo:lo+self.args.batch]*2-1).latents.cpu().numpy().reshape(-1,DIM))
        z = np.concatenate(rows).astype(float)
        assert np.isfinite(z).all()
        return (z-self.mean)/self.scale

    def decode(self,codes):
        return B.decode(self.vq,codes*self.scale+self.mean,(3,64,64),self.args.device,self.args.batch)[0]

    def estimate(self,state,index):
        import torch
        x = torch.as_tensor(state,dtype=torch.float32,device=self.args.device)
        out = []
        for lo in range(0,len(x),self.args.batch):
            out.append(self.teacher.tweedie_denoise(x[lo:lo+self.args.batch],float(self.teacher.timesteps[index])).cpu().numpy())
        y = np.concatenate(out)
        assert np.isfinite(y).all()
        return y

    def prep_path(self,j,split,lo,hi):
        return self.out/'conditioning'/f'j{j:02d}'/f'{split}_{lo:04d}_{hi:04d}.npz'

    def prep_part(self,row,split,lo,hi):
        path = self.prep_path(row['j'],split,lo,hi)
        ids = self.ids[split][lo:hi]
        if path.exists():
            a = read_npz(path)
            assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
            np.testing.assert_array_equal(a['ids'],ids)
            return a
        parent_path = PARENT/'conditioning'/f"j{row['j']:02d}"/path.name
        if parent_path.exists():
            parent_protocol = json.loads((PARENT/'protocol.json').read_text())
            for key in ['bank_sha256','latent_cache_sha256','checkpoint_sha256','teacher_config','train_ids','val_ids','dimension']:
                assert parent_protocol[key] == self.protocol[key],f'Parent mismatch: {key}'
            assert parent_protocol['schedule'][row['j']] == row
            assert sha(PARENT/'source.py') == parent_protocol['code_sha256']
            a = read_npz(parent_path)
            assert str(a['protocol_sha256']) == sha(PARENT/'protocol.json')
            np.testing.assert_array_equal(a['ids'],ids)
            values = {k:v for k,v in a.items() if k != 'protocol_sha256'}
            B.atomic_npz(path,**values,protocol_sha256=sha(self.out/'protocol.json'),
                parent_path=str(parent_path),parent_sha256=sha(parent_path),
                parent_protocol_sha256=sha(PARENT/'protocol.json'))
            print('REUSE',row['j'],split,lo,hi,flush=True)
            return read_npz(path)
        t = float(self.teacher.timesteps[row['start']]);sigma = self.teacher.sigma(t)
        x = self.images[ids].astype(np.float32)/255
        noise = np.stack([np.random.default_rng(rng_seed(i,row['j'],1)).standard_normal((3,256,256)) for i in ids]).astype(np.float32)
        raw = self.estimate(x+sigma*noise,row['start'])
        clipped = np.clip(raw,0,1);cond = self.encode(clipped)
        extra = {}
        if split == 'train' and lo == 0:
            rec = self.decode(cond[:4])
            extra = dict(preview_condition=np.clip(clipped[:4]*255,0,255).astype(np.uint8),
                preview_reconstruction=np.clip(rec*255,0,255).astype(np.uint8),
                reconstruction_psnr=-10*np.log10(np.maximum(np.square(rec-clipped[:4]).mean((1,2,3)),1e-15)))
        B.atomic_npz(path,ids=ids,codes=cond.astype(np.float32),
            clipping_fraction=((raw<0)|(raw>1)).mean((1,2,3)),**extra,
            protocol_sha256=sha(self.out/'protocol.json'))
        print('PREP',row['j'],split,lo,hi,'clip',float(((raw<0)|(raw>1)).mean()),flush=True)
        return read_npz(path)

    def prepare(self,smoke=False):
        if not smoke:
            assert json.loads((self.out/'prep_smoke_complete.json').read_text())['passed']
        self.load_gpu()
        for row in schedule():
            for split in (['train'] if smoke else ['train','val']):
                for lo,hi in ([(0,8)] if smoke else chunks(len(self.ids[split]))):
                    self.prep_part(row,split,lo,hi)
        if smoke:
            parts = [self.prep_path(r['j'],'train',0,8) for r in schedule()]
            psnr = [float(read_npz(p)['reconstruction_psnr'].mean()) for p in parts]
            assert min(psnr)>20.,'Conditioning representation smoke failed PSNR20dB guard'
            # Check the actual teacher-prefix state before expensive feature prep.
            # Cache its stochastic state for the two-path chain smoke.
            prefix = self.warm_start(list(SEEDS[:2]))
            before = self.teacher_examples
            raw = self.estimate(prefix,WARM_END)
            rec = self.decode(self.encode(np.clip(raw,0,1)))
            warm_psnr = -10*np.log10(np.maximum(np.square(rec-np.clip(raw,0,1)).mean((1,2,3)),1e-15))
            diagnostic_examples = self.teacher_examples-before
            B.atomic_json(self.out/'warm_representation_check.json',dict(
                reconstruction_psnr=warm_psnr.tolist(),teacher_examples=diagnostic_examples,
                grid_index=WARM_END,threshold_db=20.,passed=bool(warm_psnr.mean()>20.)))
            mosaic([np.clip(raw,0,1),rec],self.out/'report/warm_conditioning.png',
                ['After32-call prefix: teacher clean estimate at400','VQ reconstruction of that estimate'])
            assert warm_psnr.mean()>20.,'Actual warm-start representation failed PSNR20dB guard'
            mosaic([read_npz(p)['preview_condition'][:4]/255 for p in parts],
                self.out/'report/conditioning_estimates.png',[f'Original interval{r["j"]+1}: teacher clean estimate' for r in schedule()])
            B.atomic_json(self.out/'prep_smoke_complete.json',dict(passed=True,n=8,intervals=8,
                reconstruction_psnr=psnr,warm_reconstruction_psnr=warm_psnr.tolist(),
                diagnostic_teacher_examples=diagnostic_examples,reused_in_full=True))
        else:
            B.atomic_json(self.out/'prep_complete.json',dict(completed=True,train=768,val=128,
                intervals=8,protocol_sha256=sha(self.out/'protocol.json')))

    def conditioning(self,j,split):
        a = [read_npz(self.prep_path(j,split,lo,hi)) for lo,hi in chunks(len(self.ids[split]))]
        np.testing.assert_array_equal(np.concatenate([p['ids'] for p in a]),self.ids[split])
        return np.concatenate([p['codes'] for p in a]).astype(float)

    def model_path(self,j):
        return self.out/'models'/f'j{j:02d}'/'mfa.npz'

    def model(self,j):
        a = read_npz(self.model_path(j))
        assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
        np.testing.assert_array_equal(a['train_ids'],self.train)
        return a

    def fit(self):
        assert json.loads((self.out/'prep_complete.json').read_text())['completed']
        for row in schedule():
            j = row['j'];path = self.model_path(j)
            if path.exists():
                self.model(j);continue
            start = time.perf_counter()
            c = self.conditioning(j,'train')
            residual = self.clean[self.train]-c
            x = np.concatenate([c,residual],axis=1)
            var = x.var(0)
            floor = np.maximum(.05*var,np.concatenate([np.full(DIM,.05),np.full(DIM,1e-6)]))
            initial = initialize(x,4,8,20261117+j,floor)
            def progress(it,ll,gain,model):
                if it == 1 or it%5 == 0:
                    p = dict(interval=j,iteration=it,train_loglik_per_dim=ll,gain_per_dim=gain)
                    B.atomic_json(path.with_name('progress.json'),p);print('FIT',p,flush=True)
            model,meta = fit_em(x,initial,floor,max_iter=80,tol_per_dim=1e-5,progress=progress)
            vc = self.conditioning(j,'val');vy = self.clean[self.ids['val']]-vc
            for split,obs,target in [('train',c,residual),('val',vc,vy)]:
                joint_ll = expectation(np.concatenate([obs,target],axis=1),model)[0]
                obs_ll = condition(model,obs)[-1]
                meta[split+'_conditional_loglik_per_dim'] = float((joint_ll-obs_ll).mean()/DIM)
            _,resp,_ = expectation(x,model)
            meta.update(interval=j,fit_cpu_s=time.perf_counter()-start,K=4,rank=8,
                assignments=np.bincount(resp.argmax(1),minlength=4).tolist(),
                residual_rms=float(np.sqrt(np.square(residual).mean())),
                parameter_bytes=sum(v.nbytes for v in model.values()))
            B.atomic_npz(path,**model,train_ids=self.train,noise_floor=floor,metadata_json=json.dumps(meta),
                protocol_sha256=sha(self.out/'protocol.json'))
            B.atomic_json(path.with_name('fit.json'),meta)
            print('MODEL COMPLETE',j,meta['assignments'],meta['val_conditional_loglik_per_dim'],flush=True)
        B.atomic_json(self.out/'fit_complete.json',dict(completed=True,models=8,
            protocol_sha256=sha(self.out/'protocol.json')))

    def candidate_scores(self,images,seeds,j):
        # Common forward noise across the4 candidates of each current path.
        b,m = images.shape[:2]
        noise = np.stack([np.random.default_rng(rng_seed(s,j,30)).standard_normal((3,256,256)) for s in seeds]).astype(np.float32)
        y = images+self.teacher.sigma(self.rank_time)*noise[:,None]
        denoised = self.estimate(y.reshape(-1,3,256,256),self.rank_index).reshape(images.shape)
        return np.square(denoised-images).mean((2,3,4))

    def warm_start(self,seeds):
        import torch
        from gmmd import pipeline as P
        path = self.out/'prefix'/f'{seeds[0]}_{seeds[-1]}.npz'
        if path.exists():
            a = read_npz(path)
            assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
            np.testing.assert_array_equal(a['seeds'],seeds)
            return a['state']
        x = P.prior_sample(self.teacher,seeds)
        gens = P.Generators([rng_seed(s,100,50) for s in seeds],'coarse',self.args.device)
        before = self.teacher_examples
        state,_,nfe = P.coarse_steps(self.teacher,x,0,WARM_END,WARM_STEPS,gens,self.args.batch)
        assert nfe == self.teacher_examples-before == WARM_STEPS*len(seeds)
        state = state.cpu().numpy()
        assert np.isfinite(state).all()
        B.atomic_npz(path,state=state,seeds=seeds,start=0,end=WARM_END,
            actual_teacher_examples=nfe,steps=WARM_STEPS,protocol_sha256=sha(self.out/'protocol.json'))
        print('WARM START',seeds[0],WARM_STEPS,WARM_END,flush=True)
        return state

    def chain_batch(self,method,seeds):
        import torch
        from gmmd import pipeline as P
        from types import SimpleNamespace
        from gmmd.teachers.score_sde.teacher import file_sha256
        folder = self.out/'chains'/method/f'{seeds[0]}_{seeds[-1]}'
        final = folder/'final.npz'
        if final.exists():
            a = read_npz(final)
            assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
            return a
        before_batch = self.teacher_examples
        x = P.prior_sample(self.teacher,seeds).cpu().numpy()
        if method == 'teacher120':
            gens = P.Generators(seeds,'coarse',self.args.device)
            _,mean,nfe = P.coarse_steps(self.teacher,torch.as_tensor(x,device=self.args.device),0,2000,NFE,gens,self.args.batch)
            y = mean.cpu().numpy();assert nfe == NFE*len(seeds)
        else:
            x = self.warm_start(seeds)
            for row in schedule():
                j = row['j'];path = folder/f'j{j:02d}.npz'
                if path.exists():
                    a = read_npz(path)
                    assert str(a['protocol_sha256']) == sha(self.out/'protocol.json')
                    assert str(a['model_sha256']) == sha(self.model_path(j))
                    x = a['state'];continue
                before_conditioning = self.teacher_examples
                raw = self.estimate(x,row['start'])
                conditioning_nfe = self.teacher_examples-before_conditioning
                obs = self.encode(np.clip(raw,0,1))
                conditioning_psnr = -10*np.log10(np.maximum(
                    np.square(self.decode(obs)-np.clip(raw,0,1)).mean((1,2,3)),1e-15))
                if j == 2:
                    assert float(conditioning_psnr.mean()) > 20.,'Warm-start conditioning failed PSNR20dB guard' 
                z,comp,weights = draw_conditional(self.model(j),obs,seeds,j)
                images = self.decode(z.reshape(-1,DIM)).reshape(len(seeds),4,3,256,256)
                before_ranking = self.teacher_examples
                scores = self.candidate_scores(images,seeds,j)
                ranking_nfe = self.teacher_examples-before_ranking
                selected = choose(scores,method)
                clean = images[np.arange(len(seeds)),selected]
                sigma_t = self.teacher.sigma(float(self.teacher.timesteps[row['start']]))
                sigma_s = 0. if row['end'] == 2000 else self.teacher.sigma(float(self.teacher.timesteps[row['end']]))
                noise = np.stack([np.random.default_rng(rng_seed(s,j,20)).standard_normal((3,256,256)) for s in seeds]).astype(np.float32)
                x = ve_bridge(x,clean,sigma_t,sigma_s,noise).astype(np.float32)
                repair = row['repair_end']-row['end']
                before_repair = self.teacher_examples
                if repair:
                    generators = P.Generators([rng_seed(s,j,40) for s in seeds],'suffix',self.args.device)
                    state,_,nfe = P.fine_steps(self.teacher,torch.as_tensor(x,device=self.args.device),
                        row['end'],row['repair_end'],generators,self.args.batch)
                    assert nfe == repair*len(seeds)
                    x = state.cpu().numpy()
                repair_nfe = self.teacher_examples-before_repair
                assert [conditioning_nfe,ranking_nfe,repair_nfe] == [len(seeds),4*len(seeds),repair*len(seeds)]
                assert np.isfinite(x).all() and np.isfinite(scores).all()
                B.atomic_npz(path,state=x,conditioning=obs,candidate_codes=z.astype(np.float32),
                    selected=selected,scores=scores,components=comp,weights=weights,
                    teacher_examples_by_role=np.array([conditioning_nfe,ranking_nfe,repair_nfe]),
                    chosen_clean=np.clip(clean*255,0,255).astype(np.uint8),
                    start=row['start'],end=row['end'],repair_end=row['repair_end'],
                    conditioning_clip_fraction=((raw<0)|(raw>1)).mean((1,2,3)),
                    conditioning_reconstruction_psnr=conditioning_psnr,
                    protocol_sha256=sha(self.out/'protocol.json'),model_sha256=sha(self.model_path(j)))
                print('CHAIN',method,seeds[0],j,'selected',selected.tolist(),'scores',scores.tolist(),flush=True)
            y = x
        assert np.isfinite(y).all()
        B.atomic_npz(final,images=np.clip(y*255,0,255).astype(np.uint8),seeds=seeds,
            teacher_evals_per_image=NFE,gmm_draws_per_image=0 if method == 'teacher120' else 32,
            gmm_intervals=0 if method == 'teacher120' else 8,
            actual_new_teacher_examples=self.teacher_examples-before_batch,
            protocol_sha256=sha(self.out/'protocol.json'))
        return read_npz(final)

    def generate(self,smoke=False):
        import torch
        assert json.loads((self.out/'fit_complete.json').read_text())['completed']
        self.load_gpu()
        if smoke:
            a = self.chain_batch('rank4',list(SEEDS[:2]))
            stages = [read_npz(self.out/'chains/rank4'/f'{SEEDS[0]}_{SEEDS[1]}'/f'j{j:02d}.npz') for j in range(2,10)]
            mosaic([p['chosen_clean']/255 for p in stages],self.out/'report/smoke_trajectory.png',
                [f'Original interval{r["j"]+1}: selected clean proposal' for r in schedule()])
            panels,labels = [],[]
            for row,p in zip(schedule(),stages):
                decoded = self.decode(p['candidate_codes'].reshape(-1,DIM)).reshape(2,4,3,256,256)
                for b in range(2):
                    panels.append(decoded[b]);labels.append(f"Interval{row['j']+1}, path{b+1}, selected candidate{int(p['selected'][b])+1}")
            mosaic(panels,self.out/'report/smoke_candidates.png',labels)
            B.atomic_json(self.out/'chain_smoke_complete.json' ,dict(passed=True,paths=2,intervals=8,
                candidates=4,teacher_evals_per_image=NFE,reused_in_full=True))
        else:
            assert json.loads((self.out/'chain_smoke_complete.json').read_text())['passed']
            for method in METHODS:
                for lo in range(0,len(SEEDS),2):
                    self.chain_batch(method,list(SEEDS[lo:lo+2]))
            del self.teacher,self.vq
            torch.cuda.empty_cache()
            self.evaluate()

    def evaluate(self):
        B.setup_device(self.args.device)
        from gmmd.features import extract
        original = read_npz(B.OUT/'cache/original_features.npz')['dino']
        pixel = extract('pixel',self.images[self.splits['val']].astype(np.float32)/255,downsample=8)
        band = json.loads((B.OUT/'validation_complete.json').read_text())['bandwidth']
        rows = {}
        for method in METHODS:
            path = self.out/'evaluation'/f'{method}.npz'
            if path.exists():
                a = read_npz(path)
            else:
                batches = [read_npz(self.out/'chains'/method/f'{SEEDS[lo]}_{SEEDS[lo+1]}'/'final.npz') for lo in range(0,len(SEEDS),2)]
                images = np.concatenate([p['images'] for p in batches])
                y = images.astype(np.float32)/255
                f = dict(dino=extract('dinov2_vitb14',y.copy(),device=self.args.device,batch_size=self.args.batch),
                    pixel=extract('pixel',y,downsample=8))
                B.atomic_npz(path,images=images,**f,seeds=SEEDS,protocol_sha256=sha(self.out/'protocol.json'))
                a = read_npz(path)
            row = {key:dict(mmd2=D.mmd2_unbiased(a[key],ref,band[key]),
                swd=D.sliced_wasserstein(a[key],ref,128,seed=725)['mean'],diversity_ratio=diversity(a[key])/diversity(ref))
                for key,ref in [('dino',original[self.splits['val']]),('pixel',pixel)]}
            unit = lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
            cos = unit(a['dino'])@unit(original[self.train]).T
            row.update(nn_train_cosine=stats(cos.max(1)),unique_nearest_training_ids=len(set(self.train[cos.argmax(1)].tolist())),
                teacher_evals_per_image=NFE,gmm_draws_per_image=0 if method == 'teacher120' else 32)
            rows[method] = row
            print('EVALUATE',method,row['dino'],flush=True)
        B.atomic_json(self.out/'quality.json',dict(methods=rows,n_generated=16,n_reference=128,validation_only=True,
            protocol_sha256=sha(self.out/'protocol.json')))
        report(self.out)


def report(out):
    result = json.loads((out/'quality.json').read_text())
    rows = [read_npz(out/'evaluation'/f'{m}.npz')['images'][:8]/255 for m in METHODS]
    mosaic(rows,out/'report/samples.png',['Rank4:32 teacher warm +8 GMM jumps + repair','First candidate: matched teacher budget','Teacher-only coarse120'])
    lines = ['# Teacher warm start + eight conditional GMM intervals','',
        'Quality-only pilot:16 independent initial seeds per method,128 existing validation references. '
        'Eight new conditional residual GMMs are fitted using training768 endpoints and noisy observations, not a repeated draw from one clean-image GMM. '
        'No new teacher endpoints or student training.','',
        'A32-call teacher prefix covers grid0..400 without VQ. The stochastic state at400 is retained. '
        'At each remaining interval the teacher estimates a clean image from the current noisy state. Frozen VQ f4 encodes that estimate. '
        'A joint MFA of (conditioning code, residual to true clean code) is analytically conditioned, yielding a GMM over clean latents. '
        'Four codes are sampled and decoded. The selected clean proposal advances the noisy state by a Gaussian VE bridge. '
        'Teacher repair occupies16 original fine steps after intervals3/6/9; the next GMM starts at the updated time.','',
        'Selection minimizes a teacher denoising-consistency MSE with fixed sigma0.5, using common noise across four candidates. '
        'This is an unvalidated proxy, not a ground-truth quality oracle. First4 computes identical scores but always retains candidate0. '
        'All three methods have120 logical teacher evaluations per image:32 warm start,8 conditioning,32 scoring,48 repair for hybrids. The32-call prefix is shared and cached across both hybrid methods; it is charged to each logical per-image cost. '
        'Discarded candidates count toward cost. No speedup claim.','',
        '| Method | MMD² ↓ | SWD ↓ | DINO diversity / teacher | Unique nearest training IDs |',
        '|---|---:|---:|---:|---:|']
    for method,row in result['methods'].items():
        d = row['dino']
        lines.append(f"| {method} | {d['mmd2']:.5f} | {d['swd']:.4f} | {d['diversity_ratio']:.3f} | {row['unique_nearest_training_ids']} |")
    lines += ['','![First8 images, no cherry-picking](report/samples.png)','','## Limits','',
        'Training pairs use known forward perturbations of saved endpoints and teacher clean estimates. '
        'They are not measured200-step reverse-teacher rollouts. The clean-latent GMM plus decoder/bridge is an approximation, '
        'not an exact Gaussian mixture in RGB or the original discrete teacher kernel. '
        'Raw noisy images are never VQ encoded; clipping affects only the clean estimate used for conditioning, and its fraction is recorded. '
        'Only16 outputs/method, no repeated batches or fresh blind test. Selection can reduce diversity. '
        'Teacher120 is a same-network-budget quality baseline; wall-clock acceleration is not tested.','',
        '[Score SDE reference](https://arxiv.org/abs/2011.13456), [DDIM reference](https://arxiv.org/abs/2010.02502).']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prep-smoke','prep','fit','chain-smoke','all','report'])
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch',type=int,default=4)
    args = parser.parse_args()
    path = args.out/'execution.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    state['status'] = args.stage+'_running'
    state.setdefault('stages',{})[args.stage] = dict(job=os.environ.get('SLURM_JOB_ID','interactive'),
        started_utc=datetime.now(timezone.utc).isoformat())
    B.atomic_json(path,state)
    try:
        if args.stage == 'report':report(args.out)
        else:
            study = Study(args)
            if args.stage in ['prep-smoke','prep']:study.prepare(args.stage=='prep-smoke')
            elif args.stage == 'fit':study.fit()
            else:study.generate(args.stage=='chain-smoke')
    except Exception as error:
        state.update(status=args.stage+'_failed',error=repr(error));B.atomic_json(path,state);raise
    state['status'] = args.stage+'_complete'
    state['stages'][args.stage]['completed_utc'] = datetime.now(timezone.utc).isoformat()
    B.atomic_json(path,state)


if __name__ == '__main__':main()
