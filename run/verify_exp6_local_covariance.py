"""Audit the no-PCA pilot's saved parameters and metrics without GPU reruns."""
import json
from pathlib import Path

import numpy as np

from gmmd import diagnostics as D
from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_data_covariance import read_npz
from gmmd.experiments.latent_feasibility import sha
from gmmd.experiments.latent_local_covariance import BASE, OUT, draw, spatial_blocks


def verify(out=OUT):
    protocol=json.loads((out/'protocol.json').read_text());source=Path(protocol['source'])
    val=json.loads((out/'validation_complete.json').read_text())
    test=json.loads((out/'test_complete.json').read_text())
    assert test['selection_sha256']==sha(out/'validation_complete.json')
    assert val['protocol_sha256']==test['protocol_sha256']==sha(out/'protocol.json')
    assert not protocol['pca'] and protocol['dimension']==12288
    assert sha(source/'cache/vq_f4.npz')==protocol['latent_cache_sha256']
    base_path=source/'models'/BASE/'gmm.npz'
    assert sha(base_path)==protocol['base_model_sha256']
    fit=read_npz(base_path)
    images,splits=B.bank();train=B.nested_order(splits['train'])
    np.testing.assert_array_equal(fit['train_ids'],train)
    assert all(not set(splits[a]) & set(splits[b])
               for a,b in [('train','val'),('train','test'),('val','test')])
    from gmmd.features import extract
    pixel=np.concatenate([extract('pixel',images[i:i+64].astype(np.float32)/255,downsample=8)
                          for i in range(0,1024,64)])
    dino=read_npz(source/'cache/original_features.npz')['dino']
    bandwidth=json.loads((source/'validation_complete.json').read_text())['bandwidth']
    checked=0;covariances=[]
    for side in [4,8]:
        folder=out/'models'/f'block{side}'
        model=read_npz(folder/'correlations.npz')
        np.testing.assert_array_equal(model['blocks'],spatial_blocks((3,64,64),side))
        np.testing.assert_array_equal(model['train_ids'],train)
        assert str(model['protocol_sha256'])==sha(out/'protocol.json')
        factors=model['factors']
        assert np.isfinite(factors).all() and (np.diagonal(factors,axis1=1,axis2=2)>0).all()
        np.testing.assert_allclose(factors,np.tril(factors),rtol=0,atol=0)
        # diag(L L^T)=1 guarantees each component's original marginal variance.
        np.testing.assert_allclose(np.square(factors).sum(2),1.,atol=1e-12)
        assert ((model['shrinkages']>=0)&(model['shrinkages']<=1)).all()
        covariances.append(dict(side=side,blocks=len(factors),block_dimension=factors.shape[1],
                                all_coordinates_retained=True,marginal_variances_preserved=True))
        paths=[folder/'val_seed710001.npz']
        if side==test['selected_side']:
            paths += [folder/f'test_seed{s}.npz' for s in protocol['test_seeds']]
        for p in paths:
            a=read_npz(p);ev=json.loads(str(a['evaluation_json']))
            split=p.name.split('_seed')[0];seed=ev['seed']
            assert a['images'].shape==(128,3,256,256) and a['images'].dtype==np.uint8
            z,component=draw(fit,model['blocks'],factors,128,seed)
            assert np.isfinite(z).all()
            np.testing.assert_array_equal(component,a['components'])
            old=read_npz(source/'models'/BASE/p.name)
            np.testing.assert_array_equal(component,old['components'])
            for key,ref in [('dino',dino),('pixel',pixel)]:
                assert np.isfinite(a[key]).all()
                mmd=D.mmd2_unbiased(a[key],ref[splits[split]],bandwidth[key])
                swd=D.sliced_wasserstein(a[key],ref[splits[split]],128,seed=725)['mean']
                np.testing.assert_allclose([mmd,swd],[ev[key]['mmd2'],ev[key]['swd']],atol=1e-11,rtol=0)
            parts=[read_npz(folder/f'{split}_seed{seed}_part{lo:03d}_{hi:03d}.npz')
                   for lo,hi in [(0,8),(8,128)]]
            for key in ['images','dino','pixel','components']:
                np.testing.assert_array_equal(a[key],np.concatenate([q[key] for q in parts]))
            checked+=1
    selected=int(min(val['models'],key=lambda s:val['models'][s]['dino']['mmd2']))
    assert test['selected_side']==val['selected_side']==selected
    smoke=json.loads((out/'smoke_complete.json').read_text())
    assert smoke['passed'] and smoke['n']==8 and smoke['reused_in_validation']
    centres=read_npz(out/'component_means.npz')
    assert centres['images'].shape==(16,3,256,256) and centres['images'].dtype==np.uint8
    np.testing.assert_array_equal(centres['weights'],fit['weights'])
    assert str(centres['protocol_sha256'])==sha(out/'protocol.json')
    result=dict(passed=True,batches=checked,covariances=covariances,
                source_arrays_unchanged=True,smoke_outputs_reused=True,
                metrics_recomputed_from_saved_features=True,selected_side=selected,
                protocol_sha256=sha(out/'protocol.json'))
    B.atomic_json(out/'audit.json',result)
    path=out/'execution.json'
    execution=json.loads(path.read_text()) if path.exists() else {}
    execution.update(status='complete',audit_passed=True,
                     selected_side=selected,evaluated_batches=checked)
    B.atomic_json(path,execution)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    verify()
