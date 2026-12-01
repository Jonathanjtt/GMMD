"""Automatic Exp15 provenance, mean/diagonal invariance and outcome report."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from review_exp13 import contact,bootstrap

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp15_fixed_diagonal_2026-11-30'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def describe_rank(rank,protocol):
    folder=OUT/f'rank{rank}';review=folder/'review';review.mkdir(parents=True,exist_ok=True)
    ph=sha(OUT/'protocol.json');models={};missing=[]
    direct=folder/'direct/result.json';direct=json.loads(direct.read_text()) if direct.exists() else None
    if direct:
        assert direct['completed'] and direct['protocol_sha256']==ph
        assert sha(folder/'direct/best.pt')==direct['model_sha256']
        direct={k:direct[k] for k in ['completed','steps','selected_step','empirical_gate_passed','limits']}
        result=json.loads((folder/'direct/result.json').read_text())
        for split in ['initial_train','train','latest_train']:
            direct[split]={k:result[split][k] for k in ['native','composite','calibration_error','excess_mean_mse']}
    for arm in ['native','composite']:
        mf=folder/f'models/{arm}';rp=mf/'result.json'
        if not rp.exists():missing.append(arm);continue
        result=json.loads(rp.read_text());history=json.loads((mf/'history.json').read_text())
        assert result['completed'] and result['protocol_sha256']==ph and sha(mf/'best.pt')==result['model_sha256']
        assert [r['step'] for r in history]==list(range(0,result['steps']+1,1000))
        selected=min([r for r in history if r['val']['native']<=history[0]['val']['native']+.02],key=lambda r:r['val']['composite'])
        assert selected['step']==result['selected_step']
        for split in ['train','val']:
            for row in history:
                assert [r['seed'] for r in row[split]['roots']]==protocol['splits'][split]
                for first,last in zip(history[0][split]['roots'],row[split]['roots']):
                    for key in ['mean_mse','excess_mean_mse','p16_mean_mse','p64_mean_mse','p256_mean_mse','mean_diagonal_variance']:
                        assert np.isclose(first[key],last[key],rtol=1e-6,atol=1e-8),(rank,arm,split,key)
            for key,value in selected[split].items():
                if isinstance(value,(int,float)):assert np.isclose(value,result[split][key],rtol=1e-6,atol=1e-8)
        models[arm]={k:result[k] for k in ['steps','max_steps','selected_step','stop_reason','eligible_for_generation']}
        for split in ['train','val']:
            first,last=result['initial_'+split],result[split]
            models[arm][split]={k:last[k] for k in ['native','composite','excess_mean_mse','calibration_error','p16_variance_ratio','p64_variance_ratio','p256_variance_ratio']}
            models[arm][split]['calibration_reduction']=1-last['calibration_error']/first['calibration_error']
    vp=folder/'validation/result.json';validation=json.loads(vp.read_text()) if vp.exists() else None
    if validation and validation.get('generated'):
        assert validation['completed'] and validation['protocol_sha256']==ph
        conditional=[];final=[];names=['teacher','initial_k1','initial_k4',*validation['eligible']]
        for group in range(4):
            seeds=protocol['evaluation']['seeds'][group*4:group*4+4];packs=[]
            for seed in seeds:
                with np.load(folder/f'validation/conditional_{seed}.npz') as a:
                    assert str(a['protocol_sha256'])==ph
                    conditional.append(json.loads(str(a['metrics_json'])));packs.append({k:a[k] for k in a.files if k.endswith('_preview')})
                    for repair in [0,16]:
                        for name in names:assert a[f'{name}_repair{repair}_features'].shape==(8,768)
            for pair in [0,2]:
                rows=[[pack[f'{name}_repair{repair}_preview'][b] for pack in packs for b in [pair,pair+1]] for repair in [0,16] for name in names]
                labels=[f'{name},repair{repair}' for repair in [0,16] for name in names]
                columns=[f'{seed}:{b+1}' for seed in seeds for b in [pair,pair+1]]
                contact(rows,labels,columns,review/f'conditional_{group+1}_draws{pair+1}.png',96)
            with np.load(folder/f'validation/final_group_{group}.npz') as a:
                assert str(a['protocol_sha256'])==ph;final.extend(json.loads(str(a['metrics_json'])))
                labels=['teacher2000_cached','teacher1616_distributed_suffix','k1','k4',*validation['eligible']]
                contact([a[name+'_images'] for name in labels],['teacher2000','teacher1616',*labels[2:]],list(map(str,seeds)),review/f'final_{group+1}.png')
        for arm in models:
            if arm in validation['eligible']:
                models[arm]['energy_delta_vs_fixed_mean']=bootstrap([r['quality']['16'][arm]['energy']-r['quality']['16']['mean_frozen']['energy'] for r in conditional])
                models[arm]['cosine_delta_vs_fixed_mean']=bootstrap([r['cosine'][arm]-r['cosine']['mean_frozen'] for r in final])
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for arm in models:
            history=json.loads((folder/f'models/{arm}/history.json').read_text())
            for split,style in [('train','--'),('val','-')]:
                for ax,key in zip(axes,['native','calibration_error']):
                    ax.plot([r['step'] for r in history],[r[split][key] for r in history],style,label=f'{arm} {split}')
        for ax,title in zip(axes,['Native NLL/D','Pooled covariance log-ratio error']):
            ax.set_title(title);ax.set_xlabel('Updates');ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(review/'curves.png',dpi=150);plt.close(fig)
    if not models:status='完整训练没有完成结果；检查执行记录。'
    elif any(m['eligible_for_generation'] for m in models.values()):status='完整验证校准门槛通过；需要联合图像、分布、多样性和同预算teacher判断质量。'
    elif any(m['train']['calibration_reduction']>=.15 for m in models.values()):status='训练条件校准改善，但验证门槛未通过；泛化或验证选择冲突仍待分离。'
    else:status='固定对角噪声后，完整训练集的校准仍未达门槛。'
    if direct and direct['empirical_gate_passed']:status+=' 逐条件自由因子可拟合，不能将网络失败直接归因于该协方差族不可能。'
    packet=dict(rank=rank,status=status,direct=direct,models=models,missing_arms=missing,validation=validation,artifact_audit_passed=True,visual_review_completed=False)
    write(review/'summary.json',packet);return packet


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');args=parser.parse_args()
    protocol=json.loads((OUT/'protocol.json').read_text());ph=sha(OUT/'protocol.json')
    for rel,digest in protocol['sources'].items():assert sha(ROOT/rel)==digest and sha(OUT/'sources'/rel)==digest
    assert sha(ROOT/'outputs/exp13_conditional_mean_2026-11-30/mean_training/models/proxy/best.pt')==protocol['mean_checkpoint_sha256']
    for rel,digest in protocol['collection_manifests'].items():
        assert sha(ROOT/'outputs/exp11_gmm_first_2026-11-30/revision2'/rel)==digest
    manifest=OUT/'automation_manifest.json'
    if manifest.exists():
        automation=json.loads(manifest.read_text());assert automation['protocol_sha256']==ph
        for rel,digest in automation['sources'].items():assert sha(ROOT/rel)==digest and sha(OUT/'automation_sources'/rel)==digest
    ranks={};errors={}
    for rank in [4,16]:
        try:ranks[str(rank)]=describe_rank(rank,protocol)
        except Exception as error:errors[str(rank)]=repr(error)
    audit=OUT/'counterfactual/result.json';audit=json.loads(audit.read_text()) if audit.exists() else None
    scheduler='Not submitted yet';sp=OUT/'submission.json'
    if sp.exists():
        jobs=json.loads(sp.read_text())['jobs']
        scheduler=subprocess.run(['sacct','-X','-j',','.join(map(str,jobs.values())),'--format=JobID,JobName%32,State,Elapsed,ExitCode','-P'],capture_output=True,text=True,check=False).stdout
    prefix='PREVIEW' if args.preview else 'REPORT'
    packet=dict(automated_report_complete=not args.preview,ranks=ranks,audit_errors=errors,protocol_sha256=ph,
        counterfactual_complete=bool(audit and audit['completed']),scheduler=scheduler,trained_accelerator=False,
        finished_utc=datetime.now(timezone.utc).isoformat())
    write(OUT/(prefix+'.json'),packet)
    lines=['# 固定对角噪声实验'+('：运行前预检' if args.preview else '自动报告'),'','本轮固定已学均值和原始对角噪声，仅训练低秩空间相关因子。','',
        '## 上轮失败的替换归因','','在4个已见训练条件上，把 composite 模型的对角噪声恢复原值，同时保留学到的因子：','',
        '|rank|完整更新NLL|恢复对角NLL|初始校准误差|恢复对角校准误差|','|---|---:|---:|---:|---:|']
    if audit:
        for rank in [4,16]:
            rr={r['intervention']:r for r in audit['records'] if r['rank']==rank and r['arm']=='composite'}
            lines.append(f"|{rank}|{rr['adapted']['metrics']['native']:.6f}|{rr['restore_diagonal']['metrics']['native']:.6f}|{rr['initial']['metrics']['calibration_error']:.6f}|{rr['restore_diagonal']['metrics']['calibration_error']:.6f}|")
    lines+=['','原生似然退化主要来自对角噪声改动，这是已见条件的反事实归因，不保证完整训练或泛化成功。','']
    for rank,report in ranks.items():
        lines+=['## rank '+rank,'',report['status'],'']
        if report['direct']:
            d=report['direct'];lines+=[f"逐条件直接优化：{d['steps']}次更新，经验门槛通过={d['empirical_gate_passed']}；仅拟合已见端点，不能视为可部署模型。",'']
        lines+=['|目标|实际更新/上限|最佳更新|训练校准改善|验证校准改善|生成资格|','|---|---:|---:|---:|---:|---|']
        for arm,m in report['models'].items():lines.append(f"|{arm}|{m['steps']}/{m['max_steps']}|{m['selected_step']}|{m['train']['calibration_reduction']:.1%}|{m['val']['calibration_reduction']:.1%}|{m['eligible_for_generation']}|")
        if report['validation'] and report['validation'].get('generated'):
            lines+=['','最终DINO MMD²：'+json.dumps(report['validation']['final_mmd2'],ensure_ascii=False),f"全部保存图像及曲线：rank{rank}/review/。自动文件审计不等于视觉质量审阅。"]
        lines+=['']
    if errors:lines+=['## 审计错误','',json.dumps(errors,ensure_ascii=False),'']
    lines+=['## 边界','',
        '4组完整训练独立进行，逐条件诊断失败不会自动取消它们；生成仍严格按原生似然及校准门槛筛选。均值与对角噪声不变不等于总边际方差不变，因子仍可贡献边际方差。', '',
        '使用全部256训练/64验证条件，每条件8个原始端点；无新训练轨迹、测试集读取或四跳训练。验证集反复暴露。缓存只节省训练重复前向，推理仍需3个小网络和1616次teacher调用。无质量保真加速成功主张。', '',
        '```',scheduler.strip(),'```','']
    (OUT/(prefix+'.md')).write_text('\n'.join(lines))
    print(prefix,'written; errors',errors,flush=True)
    if errors:raise RuntimeError(str(errors))


if __name__=='__main__':main()
