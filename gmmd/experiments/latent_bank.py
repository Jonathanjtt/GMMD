"""Encode the completed Exp6 bank once, retaining all 64 exact pilot codes."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gmmd.experiments.latent_feasibility import ROOT, OUT as PILOT, sha, stats, sync, vae

BANK = ROOT/'outputs/exp6_teacher_expansion_n1024/teacher_images_1024.npz'
OUT = ROOT/'outputs/exp6_data_covariance_n1024'
REPS = ('kl_f8', 'vq_f4')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    t=path.with_suffix('.json.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(path)


def atomic_npz(path, **values):
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t=path.with_suffix('.npz.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**values)
    t.replace(path)


def initialize(out=OUT):
    manifest=json.loads(BANK.with_name('manifest.json').read_text())
    protocol=dict(bank_sha256=manifest['bank_sha256'],bank=str(BANK),n=1024,
      splits=manifest['splits'],representations=list(REPS),old64_reused=True,
      normalization='RGB256 [-1,1]; KL posterior mean; VQ continuous prequant codes, quantize on decode',
      kl_revision='31f26fdeee1355a5c34592e401dd41e45d25a493',
      vq_revision='03978f22272a3c2502da709c3940e227c9714bdd',
      precision='fp32; TF32 off',nested_order_seed=20261113,
      sizes=[64,128,256,512,768],pca_ranks=[16,32,64],
      primary='VQ size curve at fixed PCA16, K1/4, spherical/diag/full; full-N selected-rank K1/4/16; native K16 spherical/diag',
      control='KL full-N PCA16/selected-rank K1/4/16, spherical/diag/full; native K16 spherical/diag',
      rank_rule='Max validation reconstruction mean SSIM; PCA fitted on each training subset only',
      model_rule='Min validation DINO MMD2, per predefined size/rank/covariance group; test locked until all choices saved',
      gmm=dict(reg_covar=.05,n_init=3,max_iter=200,fit_seed=337),
      evaluation=dict(n_generated=128,n_reference=128,test_draw_seeds=[720001,720002,720003],
                      swd_projections=128,swd_seed=725,bandwidth='All768 training teacher features, fixed across size comparisons'),
      no_teacher_sampling=True,no_student_training=True)
    out.mkdir(parents=True,exist_ok=True)
    p=out/'protocol.json'
    if p.exists():
        recorded=json.loads(p.read_text())
        # A teammate's checkout may live elsewhere; retain historical bytes/hashes.
        assert {k:v for k,v in recorded.items() if k!='bank'}=={k:v for k,v in protocol.items() if k!='bank'},'Protocol changed'
        return recorded
    else:atomic_json(p,protocol)
    return protocol


def bank():
    with np.load(BANK,allow_pickle=False) as a:
        return a['images'],{k:a[k] for k in ['train','val','test']}


def nested_order(train):
    return np.random.default_rng(20261113).permutation(train)


def setup_device(device):
    import torch
    from gmmd import features
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    key=('dinov2_vitb14',str(torch.device(device)))
    if key not in features._DINO_MODELS:
        # Reuse the exact local hub checkout and weights; never refresh GitHub main.
        repo=ROOT/'.torch-cache/hub/facebookresearch_dinov2_main'
        model=torch.hub.load(str(repo),'dinov2_vitb14',source='local').to(device).eval()
        model.requires_grad_(False)
        features._DINO_MODELS[key]=model


def load_model(rep,device):
    if rep=='kl_f8':return vae(device)
    import torch
    from diffusers import VQModel
    m=VQModel.from_pretrained(ROOT/'data/vae/ldm-celebahq-256-vq-f4',local_files_only=True,
         use_safetensors=False,low_cpu_mem_usage=False,torch_dtype=torch.float32).eval().to(device)
    m.requires_grad_(False);return m


def decode(model,codes,shape,device,batch):
    import torch
    rows=[];seconds=0.
    with torch.inference_mode():
        for i in range(0,len(codes),batch):
            z=torch.as_tensor(codes[i:i+batch].reshape(-1,*shape),dtype=torch.float32,device=device)
            sync(device);t=time.perf_counter();y=(model.decode(z).sample/2+.5).clamp(0,1)
            sync(device);seconds+=time.perf_counter()-t;rows.append(y.cpu().numpy())
    y=np.concatenate(rows);assert np.isfinite(y).all()
    return y,1000*seconds/len(y)


def image_metrics(x,y,fx,fy):
    from skimage.metrics import structural_similarity
    return dict(psnr=-10*np.log10(np.maximum(((x-y)**2).mean((1,2,3)),1e-15)),
      ssim=np.asarray([structural_similarity(a.transpose(1,2,0),b.transpose(1,2,0),channel_axis=2,data_range=1.) for a,b in zip(x,y)]),
      cosine=(fx*fy).sum(1)/(np.linalg.norm(fx,axis=1)*np.linalg.norm(fy,axis=1)))


def block_rows(folder,protocol):
    seen={}
    for path in sorted(folder.glob('block*.npz')):
        with np.load(path,allow_pickle=False) as a:
            assert str(a['protocol_sha256'])==sha(protocol)
            for i,j in enumerate(a['ids']):
                j=int(j);assert 64<=j<1024 and j not in seen;seen[j]=(path,i)
    return seen


def block_name(ids):
    import hashlib
    return 'block'+hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()[:16]+'.npz'


def collect(out,rep):
    path=out/'cache'/f'{rep}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as a:return {k:a[k] for k in a.files}
    with np.load(PILOT/'resume_cache'/f'{rep}.npz',allow_pickle=False) as a:
        key='latents' if rep=='kl_f8' else 'latents_prequant'
        vals=dict(latents=a[key],dino_reconstructed=a['dino_reconstructed'],psnr=a['psnr'],ssim=a['ssim'],cosine=a['cosine'])
    found=block_rows(out/'encoded'/rep,out/'protocol.json')
    assert len(found)==960,f'{rep}: only {len(found)}/960 new codes'
    chunks=[]
    for p in sorted({p for p,_ in found.values()}):
        with np.load(p,allow_pickle=False) as a:chunks.append({k:a[k] for k in ['ids',*vals]})
    ids=np.concatenate([np.arange(64),*[x['ids'] for x in chunks]])
    order=np.argsort(ids);np.testing.assert_array_equal(ids[order],np.arange(1024))
    result={k:np.concatenate([v,*[x[k] for x in chunks]])[order] for k,v in vals.items()}
    for k,v in vals.items():np.testing.assert_array_equal(result[k][:64],v)
    atomic_npz(path,ids=np.arange(1024),protocol_sha256=sha(out/'protocol.json'),**result)
    return dict(ids=np.arange(1024),protocol_sha256=sha(out/'protocol.json'),**result)


def encode(args):
    import torch
    from gmmd.features import extract
    initialize(args.out);assert sha(BANK)==json.loads((args.out/'protocol.json').read_text())['bank_sha256']
    images,splits=bank();setup_device(args.device)
    wanted=sorted(int(i) for i in (splits['train'][splits['train']>=64][:8] if args.smoke else np.arange(64,1024)))
    protocol=args.out/'protocol.json';proto_sha=sha(protocol)
    # Original teacher DINO features are independent of the autoencoder and computed only once.
    folder=args.out/'encoded/features';folder.mkdir(parents=True,exist_ok=True)
    found=block_rows(folder,protocol);missing=[i for i in wanted if i not in found]
    for offset in range(0,len(missing),64):
        ids=np.asarray(missing[offset:offset+64]);x=images[ids].astype(np.float32)/255
        f=extract('dinov2_vitb14',x.copy(),device=args.device,batch_size=args.batch)
        atomic_npz(folder/block_name(ids),ids=ids,dino=f,protocol_sha256=proto_sha)
        print(f'Original DINO: saved {len(ids)}, new cached={len(found)+offset+len(ids)}',flush=True)
    all_dino=np.empty((1024,768),dtype=np.float32)
    with np.load(PILOT/'resume_cache/kl_f8.npz',allow_pickle=False) as a:all_dino[:64]=a['dino_original']
    found=block_rows(folder,protocol)
    for p in sorted({p for p,_ in found.values()}):
        with np.load(p,allow_pickle=False) as a:all_dino[a['ids']]=a['dino']
    if not args.smoke and not (args.out/'cache/original_features.npz').exists():
        assert len(found)==960
        atomic_npz(args.out/'cache/original_features.npz',ids=np.arange(1024),dino=all_dino,protocol_sha256=proto_sha)
    for rep in REPS:
        folder=args.out/'encoded'/rep;folder.mkdir(parents=True,exist_ok=True)
        found=block_rows(folder,protocol);missing=[i for i in wanted if i not in found]
        if missing:
            model=load_model(rep,args.device)
            with torch.inference_mode():
                for offset in range(0,len(missing),64):
                    ids=np.asarray(missing[offset:offset+64]);x=images[ids].astype(np.float32)/255
                    zs=[];encode_s=0.
                    for start in range(0,len(ids),args.batch):
                        b=torch.as_tensor(x[start:start+args.batch]*2-1,device=args.device)
                        sync(args.device);t=time.perf_counter();enc=model.encode(b)
                        z=enc.latent_dist.mode() if rep=='kl_f8' else enc.latents
                        sync(args.device);encode_s+=time.perf_counter()-t;zs.append(z.cpu().numpy())
                    codes=np.concatenate(zs);shape=codes.shape[1:]
                    y,decode_ms=decode(model,codes,shape,args.device,args.batch)
                    fy=extract('dinov2_vitb14',y.copy(),device=args.device,batch_size=args.batch)
                    metrics=image_metrics(x,y,all_dino[ids],fy)
                    atomic_npz(folder/block_name(ids),ids=ids,latents=codes,dino_reconstructed=fy,
                        reconstructed_uint8=np.clip(y*255,0,255).astype(np.uint8),
                        protocol_sha256=proto_sha,encode_ms=1000*encode_s/len(ids),decode_ms=decode_ms,**metrics)
                    print(f'{rep}: saved new codes n={len(ids)}, dim={np.prod(shape)}, SSIM={metrics["ssim"].mean():.4f}',flush=True)
            del model;torch.cuda.empty_cache()
        if not args.smoke:
            data=collect(args.out,rep)
            rows={s:{k:stats(data[k][ids]) for k in ['psnr','ssim','cosine']} for s,ids in splits.items()}
            atomic_json(args.out/'cache'/f'{rep}_summary.json',dict(n=1024,reused=64,new=960,shape=list(data['latents'].shape[1:]),metrics=rows))
    atomic_json(args.out/('encoding_smoke.json' if args.smoke else 'encoding_complete.json'),dict(
        completed=True,smoke=args.smoke,new_images_requested=len(wanted),protocol_sha256=proto_sha,
        gpu=torch.cuda.get_device_name(),precision='fp32; TF32 off',batch=args.batch))
    print('ENCODING COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--smoke',action='store_true');p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=4)
    encode(p.parse_args())


if __name__=='__main__':main()
