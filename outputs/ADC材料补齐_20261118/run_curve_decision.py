"""Frozen geometry panels: retrospective per-curve uncertainty gate, not prospective certification."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC逐条件少测验证_20261123';O.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
src=R/'outputs/图中数值提取_Li_ABL206_20261029/Li_Fig4A-C_means_and_SEM.csv'
plans=read(R/'outputs/ADC固定面板协议验证_20261117/plans.csv')
old=read(R/'outputs/ADC固定面板协议验证_20261117/curve_risk.csv')
raw=read(src);rng=np.random.default_rng(20261123);B=10000
# Frozen before running. Thresholds are exploratory and are not biologically validated.
protocol=dict(seed=20261123,draws=B,rhos=[-.15,0,.5],digitization=[0,2],thresholds_pp=[5,10,15],required_fraction=.9,strategies=['geometry'],budgets=[2,3],use='retrospective development only; held-out observations used for scoring',shared_baseline=True,panel_reselected=False)
(O/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
rows=[]
for adc in ['OBI-992','Dato-DXd']:
 for dose in [.5,1,2,5]:
  rs=sorted([r for r in raw if r['adc']==adc and float(r['dose_nM'])==dose],key=lambda r:float(r['target_positive_pct']))
  x=np.array([float(r['target_positive_pct']) for r in rs]);mu=np.array([float(r['mean_pct']) for r in rs]);sem=np.array([float(r['error_pct']) for r in rs]);truth=mu[0]-mu
  for k in [2,3]:
   p=next(r for r in plans if r['group']=='Li' and r['target_adc']==adc and int(r['budget'])==k)
   panel=[0]+list(map(float,p['geometry_panel'].split(';')));idx=[int(np.where(np.isclose(x,t))[0][0]) for t in panel];test=[i for i in range(1,len(x)) if i not in idx]
   def errors(d):
    e=[]
    for j in test:
     lo=max(i for i in idx if x[i]<x[j]);hi=min(i for i in idx if x[i]>x[j]);w=(x[j]-x[lo])/(x[hi]-x[lo]);e.append(abs(d[:,lo]*(1-w)+d[:,hi]*w-d[:,j]))
    return np.array(e).T
   nominal=errors(truth[None,:])[0]; prior=next(r for r in old if r['group']=='Li' and r['adc']==adc and float(r['dose'])==dose and int(r['budget'])==k and r['strategy']=='geometry')
   assert np.isclose(nominal.mean(),float(prior['unmeasured_MAE']))
   assert np.isclose(nominal.max(),float(prior['worst_error']))
   for rho in protocol['rhos']:
    for digit in protocol['digitization']:
     corr=np.full((6,6),rho);np.fill_diagonal(corr,1);cov=corr*np.outer(sem,sem)
     z=rng.multivariate_normal(mu,cov,size=B)+rng.uniform(-digit,digit,(B,6));d=z[:,[0]]-z
     assert np.all(d[:,0]==0)
     var=sem[0]**2+sem[1:]**2-2*rho*sem[0]*sem[1:]+2*digit**2/3
     assert np.allclose(d[:,1:].var(axis=0),var,rtol=.12,atol=.2)
     worst=errors(d).max(axis=1)
     for threshold in protocol['thresholds_pp']:
      rows.append(dict(adc=adc,dose_nM=dose,budget=k,panel_pct=p['geometry_panel'],rho=rho,digit_pp=digit,threshold_pp=threshold,nominal_worst_pp=float(nominal.max()),fraction_all_heldout_pass=float(np.mean(worst<=threshold))))
summary=[]
for adc in ['OBI-992','Dato-DXd']:
 for dose in [.5,1,2,5]:
  for t in protocol['thresholds_pp']:
   rr=[r for r in rows if r['adc']==adc and r['dose_nM']==dose and r['threshold_pp']==t];fractions={k:min(r['fraction_all_heldout_pass'] for r in rr if r['budget']==k) for k in [2,3]};ok=[k for k in [2,3] if fractions[k]>=.9]
   summary.append(dict(adc=adc,dose_nM=dose,threshold_pp=t,minimum_tested_budget=min(ok) if ok else None,worst_scenario_pass_fraction_2=fractions[2],worst_scenario_pass_fraction_3=fractions[3],status='回顾性情景支持' if ok else '现有证据暂不支持2或3档',scope='开发数据；不是前瞻停测规则'))
for name,data in [('scenario_details',rows),('curve_decisions',summary)]:
 (O/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
table=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in [s['adc'],s['dose_nM'],s['threshold_pp'],f"{s['worst_scenario_pass_fraction_2']:.1%}",f"{s['worst_scenario_pass_fraction_3']:.1%}",s['minimum_tested_budget'] or '暂不支持'])+'</tr>' for s in summary)
report=f'''<html lang="zh"><meta charset="utf-8"><title>逐条件少测验证</title><style>body{{font:18px Microsoft YaHei;max-width:1100px;margin:40px auto;color:#18334d}}td,th{{padding:12px;border-bottom:1px solid #ddd}}table{{border-collapse:collapse;width:100%}}p{{line-height:1.7}}</style><h1>Li逐条件少测验证</h1><p>2026-11-23 新计算。固定几何面板，不重新选点。8条曲线×2种预算×6种扰动情景；每情景10000次。要求所有未测点同时达标，并且六种情景中最低达标频率至少90%。这是探索性回顾审计，不是临床阈值或成功概率。</p><p>p=0对照另计；表中预算仅指非零比例。最少预算只在已测的2/3档方案中比较，不声称全局最优。两种预算的未测集合不同，因此通过率不能直接解释为模型性能提升。</p><table><tr><th>ADC</th><th>剂量nM</th><th>阈值pp</th><th>2档最低频率</th><th>3档最低频率</th><th>支持预算</th></tr>{table}</table><h2>解释边界</h2><p>已知完整曲线用于评分，不能据此在未知曲线上直接停测。正态SEM与均匀读图扰动是假设；共享p=0误差同时传播到各比例。没有新独立数据，也未检验面板选择本身的不确定性。零扰动下16个条件与既有误差结果回归一致，且共享基线和理论方差检查通过。</p></html>'''
(O/'逐条件结果.html').write_text(report,encoding='utf-8')
(O/'checks.json').write_text(json.dumps(dict(nominal_regression=16,shared_baseline='passed',variance='passed',rows=len(rows),input_sha256=hashlib.sha256(src.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
print(json.dumps([s for s in summary if s['threshold_pp']==10],ensure_ascii=False,indent=2))
