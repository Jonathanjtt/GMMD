"""Descriptive interval decomposition; no additional model selection."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp8_fixed_state_diagnostic_2026-11-29'
BUDGET=ROOT/'outputs/exp8_transition_budget_2026-11-29/chain_evaluation'
records=json.loads((OUT/'test_metrics.json').read_text())['records']
assert json.loads((OUT/'audit.json').read_text())['passed']
assert json.loads((BUDGET/'audit.json').read_text())['passed']
methods=list(dict.fromkeys(r['method'] for r in records));result={}
for j in range(3):
    result[str(j)]={}
    for m in methods:
        rows=[r for r in records if r['j']==j and r['method']==m]
        assert len(rows)==4
        get=lambda key:float(np.mean([r[key] for r in rows]))
        result[str(j)][m]=dict(energy=get('conditional_energy'),
            nll=None if m=='teacher_train' else get('nll_per_normalized_coordinate'),
            variance_ratio={s:float(np.mean([r['spatial'][s]['variance_ratio'] for r in rows])) for s in ('1','4','16')},
            mean_mse={s:float(np.mean([r['spatial'][s]['mean_mse_to_target_mc_mean'] for r in rows])) for s in ('1','4','16')})
(OUT/'interval_analysis.json').write_text(json.dumps(dict(intervals=result,limits='Descriptive post-hoc decomposition of the prespecified test metrics; four roots, no extra selection.'),indent=2)+'\n')
shown=['pixel_factor_k4','pixel_diag_k1','pixel_factor_k1','haar_diag_k1','haar_shared_detail_k4','nn_k4','nn20k_k4','teacher_train']
fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for m in shown:
    axes[0].plot(range(3),[result[str(j)][m]['energy'] for j in range(3)],marker='o',label=m)
    axes[1].plot(range(3),[result[str(j)][m]['variance_ratio']['16'] for j in range(3)],marker='o',label=m)
axes[0].set_ylabel('Conditional DINO energy (lower is better)')
axes[1].set_ylabel('Variance / teacher after 16x average pooling');axes[1].set_yscale('log');axes[1].axhline(1,color='gray',ls='--',lw=.8)
for ax in axes:ax.set_xticks(range(3),['1000-1320','1320-1640','1656-2000']);ax.set_xlabel('Teacher interval');ax.grid(alpha=.2)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,fontsize=8)
fig.suptitle('Fixed-state diagnosis: four roots, independent continuation tests')
fig.savefig(OUT/'report/interval_diagnosis.png',dpi=180);plt.close(fig)
print('Saved interval_analysis.json and report/interval_diagnosis.png')
