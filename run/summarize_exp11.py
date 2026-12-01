"""Summarize saved Exp11 curves and paired-root uncertainty, without generation."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from gmmd.experiments.latent_bank import atomic_json

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'
OUT=ROOT/'outputs/exp11_review_2026-11-30'


def main():
    rng=np.random.default_rng(20261130)
    def interval(a):
        a=np.asarray(a);draw=rng.integers(len(a),size=(4000,len(a)))
        return dict(mean=float(a.mean()),root_bootstrap_95=np.quantile(a[draw].mean(1),[.025,.975]).tolist())
    histories={k:json.loads((P/f'models/k{k}/history.json').read_text()) for k in (1,4)}
    selected={k:json.loads((P/f'models/k{k}/result.json').read_text()) for k in (1,4)}
    test=json.loads((P/'test/result.json').read_text())
    gate=json.loads((P/'validation/gate.json').read_text())
    methods=['teacher2000','teacher1616','k1','k4']
    features={m:[] for m in methods}
    for row in test['roots']:
        with np.load(P/f'test/{row["seed"]}.npz') as d:
            for m in methods:features[m].append(d[m+'_features'][0])
    features={m:np.stack(v).astype(float) for m,v in features.items()}
    bandwidth=test['bandwidth'];n=len(test['roots'])
    kernel=lambda x,y:np.exp(-cdist(x,y,'sqeuclidean')/(2*bandwidth**2))
    yy=kernel(features['teacher2000'],features['teacher2000'])
    matrices={m:kernel(features[m],features[m])+yy-kernel(features[m],features['teacher2000'])-kernel(features['teacher2000'],features[m]) for m in methods[1:]}
    statistic=lambda a:float((a.sum()-np.trace(a))/(n*(n-1)))
    draws=rng.integers(n,size=(4000,n))
    boot={m:np.array([statistic(a[np.ix_(d,d)]) for d in draws]) for m,a in matrices.items()}
    report=dict(
        limits='Post-hoc descriptive review of already generated test outputs. Paired-root bootstrap preserves shared-prefix dependence. No settings selected using these test metrics. No full-distribution certification from 64 roots.',
        curves={str(k):[dict(step=r['step'],train={key:v for key,v in r['train'].items() if key!='roots'},val={key:v for key,v in r['val'].items() if key!='roots'}) for r in h] for k,h in histories.items()},
        val_k4_minus_k1_nll=interval([b['nll']-a['nll'] for a,b in zip(selected[1]['val']['roots'],selected[4]['val']['roots'])]),
        repair_effect={m:interval([r['energy']['16'][m]-r['energy']['0'][m] for r in gate['rows']]) for m in ['reference','k1','k4']},
        repaired_energy_k4_minus_k1=interval([r['energy']['16']['k4']-r['energy']['16']['k1'] for r in gate['rows']]),
        test_summary={key:v for key,v in test.items() if key!='roots'},
        paired_u_mmd2={m:dict(value=statistic(a),root_bootstrap_95=np.quantile(boot[m],[.025,.975]).tolist()) for m,a in matrices.items()},
        test_k4_minus_k1_paired_u_mmd2=dict(value=statistic(matrices['k4']-matrices['k1']),root_bootstrap_95=np.quantile(boot['k4']-boot['k1'],[.025,.975]).tolist()),
        test_k4_minus_k1_cosine=interval([r['cosine_to_teacher']['k4']-r['cosine_to_teacher']['k1'] for r in test['roots']]),
        speedup={m:interval([r['costs']['teacher2000']['seconds']/r['costs'][m]['seconds'] for r in test['roots']]) for m in methods[1:]})
    atomic_json(OUT/'saved_metrics_review.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['curves','test_summary']},indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for k,h in histories.items():
        for split,ls in [('train','-'),('val','--')]:
            for ax,key in zip(axes,['nll','mean_mse','variance_ratio']):
                ax.plot([r['step'] for r in h],[r[split][key] for r in h],ls,label=f'K{k} {split}')
                ax.set_title(key);ax.set_xlabel('training steps')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'training_curves.png',dpi=150)


if __name__=='__main__':main()
