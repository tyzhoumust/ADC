"""Development-only shared-panel selection; target ADC excluded at all doses."""
import csv, itertools, json, hashlib, html
from pathlib import Path
from statistics import mean
import numpy as np

H = Path(__file__).resolve().parent
paths = [H.parent/'ADC固定剂量_最少比例验证_20261031/audited_input.csv', H.parent/'ADC固定剂量_独立验证_20261031/Khera_DeltaK.csv']
curves = {}
for path in paths:
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            group = 'Li' if r['study'].startswith('Li') else 'Khera_'+r['design']
            curves.setdefault((group,r['adc'],r['dose_nM']),{})[float(r['p_positive_pct'])] = float(r['deltaK_neg_pp'])

def write(name, rows):
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def label(s): return ';'.join(str(x) for x in s)
def predict(c,s,t): return float(np.interp(t,[0]+list(s),[0]+[c[p] for p in s]))
def loss(c,s): return mean(abs(predict(c,s,t)-c[t]) for t in c if t not in s)
def geometry(grid,k):
    selected=[max(grid)]
    while len(selected)<k:
        xs=sorted([0]+selected); scores=[]
        for t in grid:
            if t in selected: continue
            a=max(x for x in xs if x<t); b=min(x for x in xs if x>t)
            scores.append((b-a,-abs(t-(a+b)/2),-t,t))
        selected.append(max(scores)[-1])
    return tuple(sorted(selected))

plans=[]; results=[]; predictions=[]; common=[]; rankings=[]
for group in sorted({key[0] for key in curves}):
    keys=[key for key in curves if key[0]==group]
    grid=sorted(curves[keys[0]])
    assert all(sorted(curves[key])==grid for key in keys)
    for adc in sorted({key[1] for key in keys}):
        source=[key for key in keys if key[1]!=adc]
        targets=[key for key in keys if key[1]==adc]
        assert source and not set(source)&set(targets)
        for k in (2,3):
            candidates=[s for s in itertools.combinations(grid,k) if max(grid) in s]
            scores={s:mean(mean(loss(curves[key],s) for key in source if key[1]==a) for a in {key[1] for key in source}) for s in candidates}
            chosen=min(candidates,key=lambda s:(scores[s],s))
            # Selection only reads source responses. One panel for every target dose.
            fixed=geometry(grid,k)
            for s in candidates:
                rankings.append(dict(group=group,target_adc=adc,budget=k,panel=label(s),source_MAE=scores[s],selected=s==chosen))
            plans.append(dict(group=group,target_adc=adc,budget=k,source_adcs=len({x[1] for x in source}),source_curves=len(source),shared_panel=label(chosen),geometry_panel=label(fixed),source_MAE=scores[chosen]))
            for key in targets:
                c=curves[key]
                for strategy,s in [('shared',chosen),('geometry',fixed)]:
                    for t in grid:
                        if t not in s:
                            y=predict(c,s,t)
                            predictions.append(dict(group=group,adc=adc,dose=key[2],budget=k,strategy=strategy,panel=label(s),test_p=t,actual=c[t],predicted=y,abs_error=abs(y-c[t])))
                results.append(dict(group=group,adc=adc,dose=key[2],budget=k,shared_MAE=loss(c,chosen),geometry_MAE=loss(c,fixed),random_expected_MAE=mean(loss(c,s) for s in candidates),oracle_MAE=min(loss(c,s) for s in candidates),shared_panel=label(chosen),geometry_panel=label(fixed)))
                test=sorted(set(grid)-set(chosen)-set(fixed))
                common.append(dict(group=group,adc=adc,dose=key[2],budget=k,common_n=len(test),common_p=label(test),shared_MAE=mean(abs(predict(c,chosen,t)-c[t]) for t in test) if test else '',geometry_MAE=mean(abs(predict(c,fixed,t)-c[t]) for t in test) if test else ''))

summary=[]
for group in sorted({r['group'] for r in results}):
    for k in (2,3):
        rows=[r for r in results if r['group']==group and r['budget']==k]
        paired=[r for r in common if r['group']==group and r['budget']==k and r['common_n']]
        row=dict(group=group,budget=k,curves=len(rows),**{m:mean(r[m] for r in rows) for m in ['shared_MAE','geometry_MAE','random_expected_MAE','oracle_MAE']})
        row.update(common_curves=len(paired),common_shared_MAE=mean(r['shared_MAE'] for r in paired) if paired else '',common_geometry_MAE=mean(r['geometry_MAE'] for r in paired) if paired else '')
        summary.append(row)
for name,rs in [('plans.csv',plans),('source_rankings.csv',rankings),('curve_results.csv',results),('predictions.csv',predictions),('common_targets.csv',common),('summary.csv',summary)]: write(name,rs)

# Check interpolation with an independent two-neighbor arithmetic implementation.
diff=0
for r in predictions:
    c=curves[r['group'],r['adc'],r['dose']]; s=[0]+list(map(float,r['panel'].split(';'))); t=r['test_p']
    assert t not in s
    a=max(x for x in s if x<t); b=min(x for x in s if x>t)
    ya=0 if a==0 else c[a]; y=ya+(c[b]-ya)*(t-a)/(b-a)
    diff=max(diff,abs(y-r['predicted']))
assert len(curves)==17 and len(results)==34 and diff<1e-9
audit=dict(status='passed',curves=17,studies=2,curve_budget_evaluations=len(results),prediction_rows=len(predictions),max_arithmetic_difference=diff,new_independent_validation=False,source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
(H/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
def table(rs):
    return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rs[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{v:.2f}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rs)+'</table>'
body='''<h1>ADC 共享比例面板：开发验证</h1><p>2026-11-16。目标：在剂量已知时，从其他 ADC 的曲线选择一套固定比例，应用于目标 ADC 的全部剂量。</p><h2>协议与解释</h2><p>留出目标 ADC 的所有剂量；同研究、同播种设计的其他 ADC 作为来源。枚举两档或三档比例，必须包含最高比例，p=0 基线不计预算。来源 ADC 等权、ADC 内剂量等权，以未测比例平均绝对误差选面板。并列按比例字典序选择。预测器固定为分段线性插值，不使用目标未测响应选点。</p><p>几何基线从最高比例开始，每次选最宽区间内最接近中点的候选，平局取较低比例，与序贯试验的几何规则一致。随机是全部合法面板的精确平均，不是生物重复。事后最优看过目标响应，仅作下界。</p><p>主要误差是在各面板各自未测点上的任务风险，测试点不同，不能单凭它断言预测器更准确。因同组等预算的点数相同，它也对应完整网格重建误差的固定倍数（已测点重建误差为零）；这一指标没有计算测量噪声。另列共享面板与几何面板共同未测点的配对检查；无共同点时不强行比较。两种指标均可能受网格影响。</p><h2>结果（误差单位 pp）</h2>'''
body+=table(summary)+'<h2>每个目标 ADC 的冻结面板</h2>'+table(plans)
body+='''<h2>证据边界</h2><p>这是共享选点思路的预测损失版本，不是文献 D-optimal 方法的复现。Li 仅有两个 ADC；Khera 各设计载荷数有限。所有曲线此前已用于开发，本轮不构成新的独立研究验证。图估误差、共享对照相关性、固定总量与固定阴性数量的差异仍保留；不合并两个 Khera 设计。不宣称通用最优、方法创新成功或达到任何期刊门槛。ΔK 是来源归一化响应之差，不等同于绝对死亡率。</p><p>下一步以本轮是否稳定优于几何基线作为判断，不因单一组改善继续堆叠模型。数据不足时保留选点审计工具定位，并要求新矩阵验证；不能用已有全矩阵反复选优包装外部验证。</p><h2>可复核文件</h2>'''
for name in ['summary.csv','plans.csv','source_rankings.csv','curve_results.csv','common_targets.csv','predictions.csv','verification.json','run.py']:
    body+=f'<p><a href="{name}">{name}</a></p>'
(H/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ADC共享比例面板</title><style>body{font:16px/1.7 Microsoft YaHei,sans-serif;max-width:1400px;margin:32px auto;padding:20px;color:#18344b}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ccd9e1}th{background:#eaf1f5}</style>'+body,encoding='utf8')
print(json.dumps(summary)); print(json.dumps(audit))
