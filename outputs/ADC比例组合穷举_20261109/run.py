"""Enumerate finite ratio panels. Main comparisons hold the test ratio fixed."""
import csv,itertools,json,html,hashlib
from pathlib import Path
from collections import defaultdict,Counter
H=Path(__file__).resolve().parent
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rows):
 with (H/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
curves={}
paths=[H.parent/'ADC固定剂量_最少比例验证_20261031/audited_input.csv',H.parent/'ADC固定剂量_独立验证_20261031/Khera_DeltaK.csv']
for path in paths:
 for r in read(path):
  group='Li' if r['study'].startswith('Li') else 'Khera_'+r['design']
  key=(group,r['adc'],r['dose_nM'])
  curves.setdefault(key,{})[float(r['p_positive_pct'])]=float(r['deltaK_neg_pp'])
def pred(c,s,t):
 x=[0]+list(s);a=max(v for v in x if v<t);b=min(v for v in x if v>t)
 ya=0 if a==0 else c[a]
 return ya+(c[b]-ya)*(t-a)/(b-a)
def combos(c,k):
 x=sorted(c);return [s for s in itertools.combinations(x,k) if x[-1] in s]
def name(s):return ';'.join(str(float(p)) for p in s)
def mean(x):return sum(x)/len(x)
panel=[];fair=[];transfer=[];pairwise=[]
for key,c in curves.items():
 group,adc,dose=key
 for k in (2,3):
  sets=combos(c,k)
  for s in sets:
   errs=[abs(pred(c,s,t)-c[t]) for t in c if t not in s]
   panel.append(dict(group=group,adc=adc,dose=dose,budget=k,selected=name(s),MAE_pp=mean(errs),max_error_pp=max(errs),test_ratios=name(sorted(set(c)-set(s))),interpretation='descriptive_only_different_test_ratios'))
  for a,b in itertools.combinations(sets,2):
   common=sorted(set(c)-set(a)-set(b))
   if not common:continue
   ea=mean([abs(pred(c,a,t)-c[t]) for t in common]);eb=mean([abs(pred(c,b,t)-c[t]) for t in common])
   pairwise.append(dict(group=group,adc=adc,dose=dose,budget=k,panel_a=name(a),panel_b=name(b),common_targets=name(common),MAE_a=ea,MAE_b=eb,difference_a_minus_b=ea-eb))
  for t in sorted(c)[:-1]:
   candidates=[s for s in sets if t not in s]
   # All doses of target ADC are excluded together, not just the target curve.
   source=[v for other,v in curves.items() if other[0]==group and other[1]!=adc]
   assert source
   source_score={s:mean([abs(pred(v,s,t)-v[t]) for v in source]) for s in candidates}
   chosen=min(candidates,key=lambda s:(source_score[s],s))
   errors={s:abs(pred(c,s,t)-c[t]) for s in candidates}
   oracle=min(errors.values())
   for s in candidates:
    fair.append(dict(group=group,adc=adc,dose=dose,budget=k,sentinel=t,selected=name(s),abs_error_pp=errors[s],source_MAE_pp=source_score[s],source_selected=s==chosen,oracle_tied=abs(errors[s]-oracle)<1e-9,oracle_regret_pp=errors[s]-oracle))
   # A geometry-only fixed baseline: evenly spaced points from lowest allowed to highest.
   available=sorted(set(c)-{t});ideal=[available[0]+(available[-1]-available[0])*i/(k-1) for i in range(k)]
   fixed=min(candidates,key=lambda s:(sum((a-b)**2 for a,b in zip(s,ideal)),s))
   transfer.append(dict(group=group,adc=adc,dose=dose,budget=k,sentinel=t,source_curves=len(source),source_adcs=len({o[1] for o in curves if o[0]==group and o[1]!=adc}),candidate_count=len(candidates),selected=name(chosen),source_selected_error=errors[chosen],fixed_panel=name(fixed),fixed_error=errors[fixed],random_expected_error=mean(list(errors.values())),oracle_error=oracle,regret=errors[chosen]-oracle))
write('panel_descriptive.csv',panel);write('fixed_target_candidates.csv',fair);write('held_adc_transfer.csv',transfer);write('pairwise_common_targets.csv',pairwise)
summary=[];frequency=[]
for group in sorted({k[0] for k in curves}):
 for k in (2,3):
  rows=[r for r in transfer if r['group']==group and r['budget']==k]
  summary.append(dict(group=group,budget=k,tasks=len(rows),mean_candidate_count=mean([r['candidate_count'] for r in rows]),source_selected_MAE=mean([r['source_selected_error'] for r in rows]),fixed_MAE=mean([r['fixed_error'] for r in rows]),random_expected_MAE=mean([r['random_expected_error'] for r in rows]),oracle_MAE=mean([r['oracle_error'] for r in rows]),mean_regret=mean([r['regret'] for r in rows])))
  allrows=[r for r in fair if r['group']==group and r['budget']==k]
  for s in sorted({r['selected'] for r in allrows}):
   eligible=[r for r in allrows if r['selected']==s]
   frequency.append(dict(group=group,budget=k,selected=s,eligible_tasks=len(eligible),source_selected_tasks=sum(r['source_selected'] for r in eligible),oracle_tied_tasks=sum(r['oracle_tied'] for r in eligible),oracle_tie_fraction=sum(r['oracle_tied'] for r in eligible)/len(eligible),caution='conditional_on_held_target_and_eligibility; not_universal_panel_rank'))
write('summary.csv',summary);write('selection_frequency.csv',frequency)
# Independent interpolation implementation and exact expected enumeration counts.
import numpy as np
maxdiff=0
for r in fair:
 c=curves[r['group'],r['adc'],r['dose']];s=list(map(float,r['selected'].split(';')))
 p=float(np.interp(r['sentinel'],[0]+s,[0]+[c[x] for x in s]))
 maxdiff=max(maxdiff,abs(abs(p-c[r['sentinel']])-r['abs_error_pp']))
assert maxdiff<1e-9 and len(panel)==134 and len(fair)==273 and len(transfer)==118
audit=dict(status='passed',curves=len(curves),source_studies=2,curve_panel_combinations=len(panel),fixed_target_candidate_evaluations=len(fair),transfer_tasks=len(transfer),max_independent_difference=maxdiff,highest_ratio_required=True,new_independent_validation=False,input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
(H/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
def table(rows,keys):
 return '<table><tr>'+''.join('<th>'+title+'</th>' for key,title in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{r[key]:.2f}' if isinstance(r[key],float) else str(r[key]))+'</td>' for key,title in keys)+'</tr>' for r in rows)+'</table>'
body='''<h1>固定剂量比例组合穷举</h1><p>2026-11-09</p><p>枚举Li与Khera已有17条曲线的两档、三档组合。主预测器固定为分段线性插值，p0为预算外基线，必须保留最高比例以避免外推。这里的最优仅针对该网格、预算、预测器与误差指标，不是所有ADC的全局最优。</p><h2>公平比较：固定同一个待预测比例</h2><p>先留出一个非最高比例，再穷举剩余比例组合。每个任务的候选面对相同测试点。来源选择排除目标ADC的全部剂量曲线；Li是跨ADC、Khera是同研究跨载荷比较，均不是新的独立研究验证。随机列为全部候选均匀选择的精确期望，事后最优看过目标真实响应，仅作为可达到的误差下限。</p>'''
body+=table(summary,[('group','数据组'),('budget','档数'),('tasks','任务'),('mean_candidate_count','候选数'),('source_selected_MAE','来源选定MAE'),('fixed_MAE','几何固定MAE'),('random_expected_MAE','随机期望MAE'),('oracle_MAE','事后最优MAE')])
body+='''<p>误差单位pp。上述选定组合可以随待预测比例变化，因此这张表不等于一套固定实验面板的验证。预算之间共用相同测试任务；Khera三档时每个任务只剩一个可选组合，不能用于判定选点策略优劣。</p><h2>组合稳定性</h2><p>下表同时列出可参与任务数，避免因某个组合更常被允许参与而误判其稳定性。事后最优允许并列，多个组合的次数可以重叠。各组合面对的任务集合不同，不能仅按胜率宣称通用最优。</p>'''
body+=table(frequency,[('group','数据组'),('budget','档数'),('selected','比例/%'),('eligible_tasks','可参与任务'),('source_selected_tasks','来源选中次数'),('oracle_tied_tasks','事后最优含并列次数')])
body+='''<h2>单套面板如何检查</h2><p>panel_descriptive.csv保留每条曲线每个组合在其未测比例上的误差，评价点不同，仅作描述。pairwise_common_targets.csv进一步把任意两套同预算面板限制到共同未测比例再比较；没有共同测试点的面板对不强行排序。因此本轮不会用“各自留下的最容易预测点”来证明某套方案普适最佳。</p><h2>文件</h2><ul>'''
for n in ['summary.csv','selection_frequency.csv','fixed_target_candidates.csv','held_adc_transfer.csv','panel_descriptive.csv','pairwise_common_targets.csv','verification.json','run.py']:
 body+=f'<li><a href="{n}">{n}</a></li>'
body+='</ul><p>Singh暂估点尚未加入；图估误差、共享对照、研究数不足等限制仍保留。所有结果是开发分析，无显著性或普适最优声明。</p>'
(H/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ADC比例组合穷举</title><style>body{font:16px/1.7 Microsoft YaHei,sans-serif;max-width:1250px;margin:35px auto;padding:20px;color:#19364b}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:7px;border-bottom:1px solid #dbe5ec;text-align:left}th{background:#eef3f7}a{color:#17689c}</style>'+body,encoding='utf8')
print(json.dumps(summary));print(json.dumps(audit))
