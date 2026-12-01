"""Automatic cached-artifact audit and diagnosis; no Torch or teacher calls."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from review_exp13 import contact,bootstrap

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/exp14_frozen_mean_covariance_2026-11-30/batch2'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(path)


def rank_report(rank,preview=False):
    folder=OUT/f'rank{rank}';protocol=json.loads((folder/'protocol.json').read_text());ph=sha(folder/'protocol.json')
    assert sha(ROOT/'outputs/exp13_conditional_mean_2026-11-30/mean_training/models/proxy/best.pt')==protocol['frozen_mean_checkpoint_sha256']
    review=folder/'review';review.mkdir(exist_ok=True)
    for rel,digest in protocol['sources'].items():assert sha(ROOT/rel)==digest and sha(folder/'sources'/rel)==digest,rel
    diagnostic_path=folder/'diagnostic/result.json'
    diagnostic=json.loads(diagnostic_path.read_text()) if diagnostic_path.exists() else None
    diagnostic_summary=None if diagnostic is None else dict(passed=diagnostic['passed'],reason=diagnostic['reason'],
        arms={a:{'initial_calibration':d['initial_train']['calibration_error'],'selected_calibration':d['train']['calibration_error'],
            'native_nll_delta':d['train']['native']-d['initial_train']['native']} for a,d in diagnostic['results'].items()})
    models={};missing=[]
    for arm in ['native','composite']:
        model_folder=folder/'models'/arm
        if not (model_folder/'result.json').exists():missing.append(arm);continue
        result=json.loads((model_folder/'result.json').read_text());history=json.loads((model_folder/'history.json').read_text())
        assert result['protocol_sha256']==ph and result['completed']
        assert sha(model_folder/'best.pt')==result['model_sha256']
        assert [r['step'] for r in history]==list(range(0,result['steps']+1,1000))
        valid=[r for r in history if r['val']['native']<=history[0]['val']['native']+.02]
        selected=min(valid,key=lambda r:r['val']['composite']);assert selected['step']==result['selected_step']
        for split in ['train','val']:
            for row in history:
                assert [r['seed'] for r in row[split]['roots']]==protocol['splits'][split]
                for first,last in zip(history[0][split]['roots'],row[split]['roots']):
                    for key in ['mean_mse','excess_mean_mse','p16_mean_mse','p64_mean_mse','p256_mean_mse']:
                        assert np.isclose(first[key],last[key],rtol=1e-6,atol=1e-8),(rank,arm,split,key)
            for key,value in selected[split].items():
                if isinstance(value,(int,float)):assert np.isclose(value,result[split][key],rtol=1e-6,atol=1e-8)
        models[arm]={k:result[k] for k in ['steps','max_steps','selected_step','stop_reason','eligible_for_generation']}
        for split in ['train','val']:
            first,last=result['initial_'+split],result[split]
            models[arm][split]={k:last[k] for k in ['native','composite','excess_mean_mse','calibration_error','p16_variance_ratio','p64_variance_ratio','p256_variance_ratio']}
            models[arm][split]['calibration_reduction']=1-last['calibration_error']/first['calibration_error']
    validation_path=folder/'validation/result.json';validation=json.loads(validation_path.read_text()) if validation_path.exists() else None
    if validation and validation.get('generated'):
        assert validation['protocol_sha256']==ph and validation['completed']
        conditional=[];final=[]
        names=['teacher','initial_k1','initial_k4',*validation['eligible']]
        for group in range(4):
            seeds=protocol['evaluation']['seeds'][4*group:4*group+4];packs=[]
            for seed in seeds:
                with np.load(folder/f'validation/conditional_{seed}.npz') as a:
                    assert str(a['protocol_sha256'])==ph
                    conditional.append(json.loads(str(a['metrics_json'])))
                    packs.append({k:a[k] for k in a.files if k.endswith('_preview')})
                    for repair in [0,16]:
                        for name in names:assert a[f'{name}_repair{repair}_features'].shape==(8,768)
            for pair in [0,2]:
                rows=[[pack[f'{name}_repair{repair}_preview'][b] for pack in packs for b in [pair,pair+1]] for repair in [0,16] for name in names]
                labels=[f'{name}, repair{repair}' for repair in [0,16] for name in names]
                columns=[f'{seed}:{b+1}' for seed in seeds for b in [pair,pair+1]]
                contact(rows,labels,columns,review/f'conditional_{group+1}_draws{pair+1}.png',96)
            with np.load(folder/f'validation/final_group_{group}.npz') as a:
                assert str(a['protocol_sha256'])==ph
                final.extend(json.loads(str(a['metrics_json'])))
                labels=['teacher2000_cached','teacher1616_distributed_suffix','k1','k4',*validation['eligible']]
                contact([a[name+'_images'] for name in labels],['teacher2000','teacher1616',*labels[2:]],list(map(str,seeds)),review/f'final_{group+1}.png')
        for arm in models:
            if arm not in validation['eligible']:continue
            models[arm]['cosine_delta_vs_frozen_mean']=bootstrap([r['cosine'][arm]-r['cosine']['mean_frozen'] for r in final])
            models[arm]['energy_delta_vs_frozen_mean']=bootstrap([r['quality']['16'][arm]['energy']-r['quality']['16']['mean_frozen']['energy'] for r in conditional])
    if diagnostic is None:status='诊断未完成：先看作业错误，不能下学习结论。'
    elif not diagnostic['passed']:status='固定4个输入的协方差拟合未过门槛；完整训练自动跳过。优化与该协方差族的限制仍需区分。'
    elif not models:status='小样本拟合通过，但完整训练没有可用结果；检查作业执行。'
    elif any(m['eligible_for_generation'] for m in models.values()):status='固定输入拟合与未见输入校准门槛已通过；生成质量是否通过须结合条件分布、最终图像和同预算teacher。'
    elif any(m['train']['calibration_reduction']>=.15 for m in models.values()):status='训练输入校准改善，但验证校准门槛未通过；泛化或验证选择冲突仍是问题。'
    else:status='小样本能拟合，但完整训练集协方差校准仍未通过；不能仅归因于未见输入泛化。'
    report=dict(rank=rank,status=status,diagnostic=diagnostic_summary,models=models,missing_arms=missing,validation=validation,
        artifact_audit_passed=True,visual_review_completed=False,
        limits='自动报告审核数值和文件，整理全部已保存图像；未声称人工视觉审阅、独立测试或加速成功。',preview=preview)
    write(review/'summary.json',report);return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preview',action='store_true');args=parser.parse_args()
    protocol=json.loads((OUT/'protocol.json').read_text())
    manifest=OUT/'automation_manifest.json'
    if manifest.exists():
        automation=json.loads(manifest.read_text());assert automation['protocol_sha256']==sha(OUT/'protocol.json')
        for rel,digest in automation['sources'].items():
            assert sha(ROOT/rel)==digest and sha(OUT/'automation_sources'/rel)==digest,rel
    reports={};errors={}
    for rank in [4,16]:
        try:reports[str(rank)]=rank_report(rank,args.preview)
        except Exception as error:errors[str(rank)]=repr(error)
    submission=OUT/'submission.json';scheduler='Not submitted yet'
    if submission.exists():
        jobs=json.loads(submission.read_text())['jobs']
        scheduler=subprocess.run(['sacct','-X','-j',','.join(map(str,jobs.values())),'--format=JobID,JobName%32,State,Elapsed,ExitCode','-P'],capture_output=True,text=True,check=False).stdout
    packet=dict(automated_report_complete=not args.preview,preview=args.preview,reports=reports,audit_errors=errors,
        protocol_sha256=sha(OUT/'protocol.json'),scheduler=scheduler,finished_utc=datetime.now(timezone.utc).isoformat(),trained_accelerator=False)
    prefix='PREVIEW' if args.preview else 'REPORT'
    write(OUT/(prefix+'.json'),packet)
    lines=['# 批量定位实验'+('（运行前预览）' if args.preview else '自动报告'),'',
        '目标：区分固定输入拟合、完整训练集学习、未见输入泛化与协方差秩的影响。均值始终固定为 Exp13 最佳 proxy。', '',
        '原有明确结论：800→1184 跳跃处已出现模糊/混脸，16步修复未恢复；均值验证误差改善42.9%，协方差区域方差仍偏低。更长的原样均值训练没有继续改善验证。','']
    for rank,report in reports.items():
        lines+=['## 协方差秩 '+rank,'',report['status'],'',
            '|目标|实际更新/上限|最佳更新|训练校准改善|验证校准改善|允许生成|',
            '|---|---:|---:|---:|---:|---|']
        for arm,m in report['models'].items():
            lines.append(f"|{arm}|{m['steps']}/{m['max_steps']}|{m['selected_step']}|{m['train']['calibration_reduction']:.1%}|{m['val']['calibration_reduction']:.1%}|{m['eligible_for_generation']}|")
        if report['validation'] and report['validation'].get('generated'):
            lines+=['','最终 DINO MMD²（越低越好；负值为近零无偏估计）：',json.dumps(report['validation']['final_mmd2'],ensure_ascii=False),'',
                f"全部条件/最终图像索引：`rank{rank}/review/`。数值变好不能自动解释为视觉质量合格。"]
        lines+=['']
    if errors:lines+=['## 审计问题','',json.dumps(errors,ensure_ascii=False),'']
    lines+=['## 解释边界','',
        '秩16若优于秩4，支持增加协方差容量有帮助；若都失败，不能证明所有GMM不可行，也未区分优化与更一般的协方差结构。若校准通过但图像仍差，均值剩余误差、相关性结构及非高斯性仍需分离。', '',
        '无新训练轨迹采集、无测试集读取、无四跳扩展。验证集已多次使用。训练模型推理为3个小网络前向加1616次teacher调用；本批是定位与训练控制，尚非压缩加速器。', '',
        '自动流程会完成两组诊断→至多四组训练→通过门槛的生成验证→文件审计与本报告。中间不需用户手动放行。完整训练至少4000次，验证连续3000次无改善则停止，最多12000次。', '',
        '作业状态：','```',scheduler.strip(),'```','']
    (OUT/(prefix+'.md')).write_text('\n'.join(lines))
    print(prefix,'written; ranks',list(reports),'audit errors',errors,flush=True)
    if errors:raise RuntimeError(str(errors))


if __name__=='__main__':main()
