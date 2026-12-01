"""Review cached Exp13 artifacts without Torch, teacher calls, or test data."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/scratch/jt4994/GMMD/.runtime/matplotlib-exp11')
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/exp13_conditional_mean_2026-11-30/mean_training'
REVIEW = OUT / 'review'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def bootstrap(values):
    values = np.asarray(values)
    rng = np.random.default_rng(20261130)
    draws = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
    return dict(mean=float(values.mean()), low=float(np.quantile(draws, .025)),
                high=float(np.quantile(draws, .975)), roots=len(values),
                interpretation='Descriptive paired root bootstrap; exposed validation and selected checkpoints, not a confirmatory test.')


def contact(rows, labels, columns, path, side=128):
    left, top, cell = 170, 28, side + 22
    canvas = Image.new('RGB', (left + side * len(columns), top + cell * len(rows)), 'white')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(columns):
        draw.text((left + side * col + 2, 5), label, fill='black')
    for row, (images, label) in enumerate(zip(rows, labels)):
        draw.text((4, top + row * cell + 8), label, fill='black')
        for col, array in enumerate(images):
            if array.dtype != np.uint8:
                array = (np.clip(array, 0, 1) * 255).astype(np.uint8)
            im = Image.fromarray(array.transpose(1, 2, 0)).resize((side, side), Image.Resampling.LANCZOS)
            canvas.paste(im, (left + side * col, top + row * cell))
    canvas.save(path)


def main():
    REVIEW.mkdir(exist_ok=True)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    ph = sha(OUT / 'protocol.json')
    for rel, digest in protocol['sources'].items():
        assert sha(ROOT / rel) == digest and sha(OUT / 'sources' / rel) == digest, rel
    assert sha(ROOT / 'outputs/exp11_gmm_first_2026-11-30/revision2/models/k1/best.pt') == protocol['initial_model_sha256']
    results, histories, stats = {}, {}, {}
    for arm in protocol['train']['arms']:
        folder = OUT / 'models' / arm
        result = json.loads((folder / 'result.json').read_text())
        history = json.loads((folder / 'history.json').read_text())
        assert result['completed'] and result['protocol_sha256'] == ph
        assert sha(folder / 'best.pt') == result['model_sha256']
        assert [r['step'] for r in history] == list(range(0, 6001, 1000))
        selected = min(history, key=lambda r: r['val']['mean_mse'])
        assert selected['step'] == result['selected_step']
        for split in ['train', 'val']:
            for row in history:
                assert [r['seed'] for r in row[split]['roots']] == protocol['splits'][split]
            for key, value in selected[split].items():
                if isinstance(value, (int, float)):
                    assert math.isclose(result[split][key], value, rel_tol=1e-6, abs_tol=1e-8), (arm, split, key)
            for pool in [16, 64, 256]:
                key = f'p{pool}_variance_ratio'
                assert all(math.isclose(r[split][key], history[0][split][key], abs_tol=1e-7) for r in history)
        first, last = result['initial_val'], result['val']
        stats[arm] = dict(selected_step=result['selected_step'],
            val={k:v for k,v in last.items() if k!='roots'},
            native_mean_reduction=1-last['excess_mean_mse']/first['excess_mean_mse'],
            pooled_mean_reduction=1-last['pooled_excess_mean_mse16']/first['pooled_excess_mean_mse16'])
        results[arm], histories[arm] = result, history
    # Verify the frozen labels; no raw pixels or original test data are opened.
    probe = OUT.parent
    for rel, digest in protocol['label_hashes'].items():
        assert sha(probe / 'labels' / rel) == digest
    conditional = []
    names = ['teacher', 'initial_k1', 'initial_k4', 'branches', 'proxy']
    for group in range(4):
        seeds = protocol['evaluation']['seeds'][group*4:group*4+4]
        packs = []
        for seed in seeds:
            with np.load(OUT / f'validation/conditional_{seed}.npz') as a:
                assert str(a['protocol_sha256']) == ph
                conditional.append(json.loads(str(a['metrics_json'])))
                pack = {k:a[k] for k in a.files if k.endswith('_preview')}
                for repair in [0,16]:
                    for name in names:
                        assert a[f'{name}_repair{repair}_features'].shape == (8,768)
                        assert pack[f'{name}_repair{repair}_preview'].shape == (4,3,256,256)
                packs.append(pack)
        for pair in [0,2]:
            labels = [f'{name}, repair {repair}' for repair in [0,16] for name in names]
            rows = [[pack[f'{name}_repair{repair}_preview'][draw]
                     for pack in packs for draw in [pair,pair+1]]
                    for repair in [0,16] for name in names]
            columns = [f'{seed}:{draw+1}' for seed in seeds for draw in [pair,pair+1]]
            contact(rows,labels,columns,REVIEW/f'conditional_{group+1}_draws{pair+1}.png',96)
    final=[]
    names=['teacher2000_cached','teacher1616_distributed_suffix','k1','k4','branches','proxy']
    for group in range(4):
        seeds=protocol['evaluation']['seeds'][group*4:group*4+4]
        with np.load(OUT/f'validation/final_group_{group}.npz') as a:
            assert str(a['protocol_sha256'])==ph
            final.extend(json.loads(str(a['metrics_json'])))
            rows=[a[name+'_images'] for name in names]
            contact(rows,['teacher2000','teacher1616',*names[2:]],list(map(str,seeds)),REVIEW/f'final_{group+1}.png')
    for arm in ['branches','proxy']:
        stats[arm]['conditional_energy_delta_repair16']=bootstrap([
            r['quality']['16'][arm]['energy']-r['quality']['16']['initial_k1']['energy'] for r in conditional])
        stats[arm]['cosine_delta_vs_k1']=bootstrap([r['cosine'][arm]-r['cosine']['k1'] for r in final])
        stats[arm]['cosine_delta_vs_teacher1616']=bootstrap([
            r['cosine'][arm]-r['cosine']['teacher1616_distributed_suffix'] for r in final])
        stats[arm]['conditional_spread_repair16']={name:float(np.mean([
            r['quality']['16'][name]['spread'] for r in conditional])) for name in ['initial_k1',arm]}
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for arm,history in histories.items():
        for split,style in [('train','--'),('val','-')]:
            axes[0].plot([r['step'] for r in history],[r[split]['excess_mean_mse'] for r in history],style,label=f'{arm} {split}')
        axes[1].plot([r['step'] for r in history],[r['val']['pooled_excess_mean_mse16'] for r in history],label=arm)
        axes[2].plot([r['step'] for r in history],[r['val']['native'] for r in history],label=arm)
    for ax,title in zip(axes,['Native excess mean MSE','Validation pool16 excess MSE','Validation native NLL/D']):
        ax.set_title(title);ax.set_xlabel('Additional updates');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(REVIEW/'curves.png',dpi=150);plt.close(fig)
    write(REVIEW/'statistics.json',stats)
    write(REVIEW/'audit.json',dict(passed=True,protocol_sha256=ph,
        source_and_label_hashes_verified=True,best_hashes_and_full_selection_curves_verified=True,
        covariance_moment_invariance_verified=True,conditional_roots=len(conditional),final_roots=len(final),
        all_four_saved_draws_at_both_endpoints_in_contact_sheets=True,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        limitation='Byte/protocol/JSON/artifact audit, not an independent checkpoint tensor execution or a quality-success gate.'))
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    main()
