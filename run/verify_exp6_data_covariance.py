"""Audit saved caches, choices and metrics without rerunning any experiment."""
from pathlib import Path
import json
import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import read_npz,project,restore,sample_mixture
from gmmd.experiments.latent_feasibility import OUT as PILOT,sha


def verify(out=B.OUT):
    out=Path(out);protocol=json.loads((out/'protocol.json').read_text())
    val=json.loads((out/'validation_complete.json').read_text());test=json.loads((out/'test_complete.json').read_text())
    assert test['selection_sha256']==sha(out/'validation_complete.json')
    assert val['protocol_sha256']==test['protocol_sha256']==sha(out/'protocol.json')
    images,splits=B.bank();order=B.nested_order(splits['train'])
    assert all(not (set(splits[a])&set(splits[b])) for a,b in [('train','val'),('train','test'),('val','test')])
    features=read_npz(out/'cache/original_features.npz')['dino']
    from gmmd.features import extract
    pixel=np.concatenate([extract('pixel',images[i:i+64].astype(np.float32)/255,downsample=8)
                          for i in range(0,len(images),64)])
    checked_basis=[]
    for rep in B.REPS:
        data=read_npz(out/'cache'/f'{rep}.npz');old=read_npz(PILOT/'resume_cache'/f'{rep}.npz')
        key='latents' if rep=='kl_f8' else 'latents_prequant'
        np.testing.assert_array_equal(data['latents'][:64],old[key])
        np.testing.assert_array_equal(features[:64],old['dino_original'])
        for metric in ['psnr','ssim','cosine','dino_reconstructed']:
            np.testing.assert_array_equal(data[metric][:64],old[metric])
        codes=data['latents'].reshape(1024,-1).astype(float)
        for p in sorted((out/'representations'/rep).glob('n*/pca.npz')):
            n=int(p.parent.name[1:]);a=read_npz(p)
            np.testing.assert_array_equal(a['train_ids'],order[:n])
            np.testing.assert_allclose(a['mean'],codes[order[:n]].mean(0),rtol=0,atol=1e-12)
            np.testing.assert_allclose(a['components']@a['components'].T,np.eye(len(a['components'])),atol=1e-10)
            r=min(16,len(a['components']))
            score=project(codes[order[:n]],a['mean'],a['components'],a['variance'],r)
            restored=restore(score,a['mean'],a['components'],a['variance'],r)
            np.testing.assert_allclose(project(restored,a['mean'],a['components'],a['variance'],r),score,atol=1e-10)
            checked_basis.append({'rep':rep,'n':n,'train_only':True,
                'whitening_covariance_max_error':float(abs(np.cov(score.T)-np.eye(r)).max())})
    checked_batches=0
    for tag,row in val['models'].items():
        f=read_npz(out/'models'/tag/'gmm.npz')
        np.testing.assert_array_equal(f['train_ids'],order[:row['n']])
        assert np.isfinite(f['means']).all() and np.isfinite(f['covariances']).all()
        np.testing.assert_allclose(f['weights'].sum(),1,atol=1e-12)
        assert sum(row['training_assignments'])==row['n']
        assert row['singleton_components']==sum(x==1 for x in row['training_assignments'])
        minimum=np.linalg.eigvalsh(f['covariances']).min() if row['cov']=='full' else f['covariances'].min()
        assert minimum>=.05-1e-8
        for p in sorted((out/'models'/tag).glob('*_seed*.npz')):
            a=read_npz(p);ev=json.loads(str(a['evaluation_json']));split=p.name.split('_seed')[0]
            assert a['images'].shape==(128,3,256,256) and a['images'].dtype==np.uint8
            assert ev['seed'] not in [710001] or split=='val'
            _,component=sample_mixture(f['weights'],f['means'],f['covariances'],row['cov'],128,ev['seed'])
            np.testing.assert_array_equal(component,a['components'])
            for key,original in [('dino',features),('pixel',pixel)]:
                mmd=D.mmd2_unbiased(a[key],original[splits[split]],val['bandwidth'][key])
                swd=D.sliced_wasserstein(a[key],original[splits[split]],128,seed=725)['mean']
                np.testing.assert_allclose([mmd,swd],[ev[key]['mmd2'],ev[key]['swd']],rtol=0,atol=1e-11)
            checked_batches+=1
    for group,tag in test['groups'].items():
        assert tag in val['groups'][group]
        expected=min(val['groups'][group],key=lambda t:(val['models'][t]['validation']['dino']['mmd2'],val['models'][t]['K']))
        assert tag==expected
        if '_size_' in group:
            assert val['models'][tag]['rank']==16 and val['models'][tag]['K']==4
    result=dict(passed=True,models=len(val['models']),selected_test_models=len(test['models']),
        evaluated_batches=checked_batches,old64_reused_exactly=True,train_only_pca=checked_basis,
        independent_val_test_seeds=True,metrics_recomputed_from_saved_features=True,
        locked_selection_sha256=test['selection_sha256'],protocol_sha256=test['protocol_sha256'])
    B.atomic_json(out/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':verify()
