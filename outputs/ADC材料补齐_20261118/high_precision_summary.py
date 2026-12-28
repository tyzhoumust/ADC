import csv,json,html
from pathlib import Path
from collections import defaultdict
from statistics import median
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC高精度配对复核_20261206'
rows=list(csv.DictReader((O/'预算风险.csv').open(encoding='utf-8-sig')));groups=defaultdict(list)
for r in rows:groups[(r['adc'],r['order'],r['model'])].append(r)
def reach(g,margin=0,first=False):
 g=sorted(g,key=lambda r:int(r['budget']));ok=[float(r['paired_MSE_vs_full'])+margin*float(r['paired_MC_SE'])<=1e-10 for r in g]
 return next((8+i for i in range(11) if ok[i] and (first or all(ok[i:]))),'')
old=list(csv.DictReader((R/'outputs/ADC配对测量效率_20261204/逐顺序配对.csv').open(encoding='utf-8-sig')))
old={(r['adc'],r['order'],r['model'],r['rule']):r for r in old if r['metric']=='future_mean_RMSE' and r['target']=='full_interpolation' and r['scenario']=='rho0.0_digit2.0'}
pairs=[]
for (adc,order,model),g in groups.items():
 if model=='triangular':continue
 bg=groups[(adc,order,'triangular')]
 for rule in ['sustained_budget','first_budget']:
  first=rule=='first_budget';b=reach(bg,first=first);c=reach(g,first=first)
  bo,bp=reach(bg,-2,first),reach(bg,2,first);co,cp=reach(g,-2,first),reach(g,2,first)
  lower='' if bo=='' or cp=='' else bo-cp;upper='' if bp=='' or co=='' else bp-co
  v='' if b=='' or c=='' else b-c;pr=old[(adc,order,model,rule)]
  pairs.append(dict(adc=adc,order=order,model=model,rule=rule,baseline_budget=b,candidate_budget=c,net_saved=v,old_net_saved=pr['net_saved'],candidate_budget_changed=str(c)!=pr['candidate_budget'],baseline_budget_changed=str(b)!=pr['baseline_budget'],MC_sensitivity_lower=lower,MC_sensitivity_upper=upper,positive_with_MC_margin=lower!='' and lower>0))
def dump(n,data):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
dump('高精度配对.csv',pairs)
summary=[]
for adc in ['OBI-992','Dato-DXd']:
 for model in ['ridge','weighted_ridge','GP_homoscedastic','GP_known_SEM']:
  for rule in ['sustained_budget','first_budget']:
   g=[r for r in pairs if r['adc']==adc and r['model']==model and r['rule']==rule and r['order'].startswith('random')];v=[r['net_saved'] for r in g if r['net_saved']!='']
   summary.append(dict(adc=adc,model=model,rule=rule,both_reached=len(v),fewer=sum(x>0 for x in v),same=sum(x==0 for x in v),more=sum(x<0 for x in v),median_net_saved=median(v) if v else '',MC_margin_positive=sum(r['positive_with_MC_margin'] for r in g),candidate_budget_changes=sum(r['candidate_budget_changed'] for r in g),baseline_budget_changes=sum(r['baseline_budget_changed'] for r in g)))
dump('高精度配对汇总.csv',summary)
def table(data):
 ks=list(data[0]);return '<table><tr>'+''.join('<th>'+k+'</th>' for k in ks)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ks)+'</tr>' for r in data)+'</table>'
doc='''<!doctype html><meta charset="utf-8"><title>测量节约的高精度数值复核</title><style>body{max-width:1300px;margin:35px auto;font:16px/1.8 Microsoft YaHei;color:#18344a}td,th{padding:7px;border-bottom:1px solid #ddd}table{font-size:13px;border-collapse:collapse}</style><h1>测量节约是否受模拟波动影响</h1><p>2026-12-06。新计算仅提高主情景rho=0、读图半宽2pp的模拟精度：2000→20000次，使用新种子，五方法、22顺序、预算与测试点不变，每次扰动重做训练内选参。其他九情景未提高精度，仍保留旧结果。未来独立n=3均值方差解析积分。</p><h2>持续达标的配对净节约</h2><p>fewer/same/more是20随机顺序内双方达标后的少测/相同/多测计数。未达标不填预算。median_net_saved为逐对差值的中位数。candidate/baseline_budget_changes是与2000次模拟相比的达标预算变动数。</p>'''+table([r for r in summary if r['rule']=='sustained_budget'])+'''<h2>首次达标敏感性</h2>'''+table([r for r in summary if r['rule']=='first_budget'])+'''<h2>模拟误差与证据边界</h2><p>本轮保留逐次损失，以候选或插值当前预算相对插值预算18的配对MSE差计算MC标准误，共同噪声降低差值估计的数值波动。用差值±2MC标准误分别构造乐观/保守达标预算；净节约下界=插值乐观预算−候选保守预算。MC_margin_positive仅表示此敏感性余量下仍为正，不是生物置信区间，也不是多重比较校正后的显著性。不可把顺序当独立实验。</p><p>仍是同一Li开发数据、图估均值与假定SEM/协方差。高精度只核查数值稳定性，不验证误差模型、外部泛化或潜在真值。持续达标要求后续所有预算直到18均达标，首次达标可能随后反弹。使用测试响应定义阈值与达标，因此不能部署为停止规则。</p><p>下一步以此结果为依据，验证仅使用已测训练数据的测量规划；需要记录实际下一点及停止依据，并在同一外层测试点评价额外响应误差与测量数。不能把这里回顾性的最早达标预算直接拿去停止测量。</p>'''+''.join('<p><a href="'+n+'">'+n+'</a></p>' for n in ['高精度配对汇总.csv','高精度配对.csv','预算风险.csv','protocol.json','checks.json'])
(O/'高精度配对复核报告.html').write_text(doc,encoding='utf-8');print(json.dumps(summary,ensure_ascii=False))
