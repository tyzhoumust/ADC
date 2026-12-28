import csv,json,html,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC同精度测量数量_20261204';O.mkdir(exist_ok=True)
source=R/'outputs/ADC多顺序误差传播_20261202/预算风险.csv'
protocol=dict(date='2026-12-04',thresholds_pp=[5,10,15,20],metrics=['MAE','mean_proxy_RMSE','future_mean_RMSE'],budgets=list(range(8,19)),sustained='earliest budget meeting target at every remaining budget through 18; retrospective, NOT deployable stopping',reference='same ADC/scenario triangular at budget18',MC_guard='future MSE difference plus 2*(SE_candidate+SE_reference)<=0; conservative numerical sensitivity, not confidence interval',limitations='thresholds selected after previous aggregate results; descriptive development analysis, not independent preregistration; no test-driven tuning or order selection',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
(O/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
rows=list(csv.DictReader(source.open(encoding='utf-8-sig')));groups=defaultdict(list)
for r in rows:
 r['budget']=int(r['budget'])
 for k in protocol['metrics']+['future_MSE_MC_SE']:r[k]=float(r[k])
 groups[(r['adc'],r['order'],r['scenario'],r['model'])].append(r)
for g in groups.values():g.sort(key=lambda r:r['budget']);assert [r['budget'] for r in g]==protocol['budgets']
def reach(ok):
 first=next((8+i for i,v in enumerate(ok) if v),'')
 stable=next((8+i for i in range(11) if all(ok[i:])),'')
 return first,stable
out=[]
for (adc,order,sc,model),g in groups.items():
 ref=groups[(adc,order,sc,'triangular')][-1]
 for metric in protocol['metrics']:
  for name,threshold in [(f'absolute_{v}',v) for v in protocol['thresholds_pp']]+[('full_interpolation',ref[metric])]:
   first,stable=reach([r[metric]<=threshold+1e-10 for r in g])
   guard=''
   if metric=='future_mean_RMSE' and name=='full_interpolation':
    guard=reach([r[metric]**2-ref[metric]**2+2*(r['future_MSE_MC_SE']+ref['future_MSE_MC_SE'])<=0 for r in g])[1]
   out.append(dict(adc=adc,order=order,scenario=sc,model=model,metric=metric,target=name,threshold=threshold,first_budget=first,sustained_budget=stable,saved_vs18='' if stable=='' else 18-stable,MC_guard_budget=guard))
def dump(name,data):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
dump('逐顺序达标条件数.csv',out)
agg=defaultdict(list)
for r in out:
 if r['order'].startswith('random'):agg[tuple(r[k] for k in ['adc','scenario','model','metric','target'])].append(r)
summary=[]
for key,g in agg.items():
 reached=[r['sustained_budget'] for r in g if r['sustained_budget']!=''];saved=[r for r in g if r['sustained_budget']!='' and r['sustained_budget']<18]
 guarded=[r for r in g if r['MC_guard_budget']!='' and r['MC_guard_budget']<18]
 summary.append(dict(zip(['adc','scenario','model','metric','target'],key))|dict(orders=len(g),sustained_reached=len(reached),unreached=len(g)-len(reached),fewer_than18=len(saved),MC_guard_fewer=len(guarded),median_budget_among_reached='' if not reached else float(np.median(reached)),min_budget_among_reached='' if not reached else min(reached),max_budget_among_reached='' if not reached else max(reached)))
dump('达标汇总.csv',summary)
main=[r for r in summary if r['scenario']=='rho0.0_digit2.0' and r['target']=='full_interpolation' and r['metric']=='future_mean_RMSE']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
labels={'triangular':'线性插值','ridge':'普通 Ridge','weighted_ridge':'加权 Ridge','GP_homoscedastic':'统一噪声 GP','GP_known_SEM':'SEM 噪声 GP'}
figs=[]
for adc in ['OBI-992','Dato-DXd']:
 for metric,title in [('MAE','图估均值 MAE'),('future_mean_RMSE','独立未来均值风险 RMSE')]:
  fig,ax=plt.subplots(figsize=(8,5.2));fig.subplots_adjust(bottom=.25,top=.87,left=.12,right=.96)
  for model,label in labels.items():
   g=[groups[(adc,f'random_{i:02d}','rho0.0_digit2.0',model)] for i in range(20)];v=np.array([[r[metric] for r in x] for x in g]);line=ax.plot(range(8,19),v.mean(0),marker='.',label=label)[0]
   ax.fill_between(range(8,19),np.quantile(v,.1,axis=0),np.quantile(v,.9,axis=0),alpha=.07,color=line.get_color())
  ref=groups[(adc,'previous','rho0.0_digit2.0','triangular')][-1][metric];ax.axhline(ref,color='#555',ls='--',lw=1)
  ax.set(title=adc+'：'+title,xlabel='已测条件数（含 4 个单培养条件）',ylabel='误差 / 风险（百分点）',xticks=list(range(8,19)))
  ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,fontsize=9,frameon=False)
  fig.text(.12,.02,'线：20 顺序平均；阴影：顺序 10–90% 分位（非置信区间）；虚线：插值预算 18。',fontsize=8)
  name=adc+'_'+metric;fig.savefig(O/(name+'.png'),dpi=180);fig.savefig(O/(name+'.svg'));plt.close(fig);figs.append(name+'.png')
def table(data):
 ks=list(data[0]);return '<table><tr>'+''.join('<th>'+k+'</th>' for k in ks)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ks)+'</tr>' for r in data)+'</table>'
report='''<!doctype html><meta charset="utf-8"><title>同精度需要多少测量</title><style>body{max-width:1180px;margin:35px auto;font:17px/1.8 Microsoft YaHei;color:#18344a}table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border-bottom:1px solid #ddd}img{max-width:100%}</style><h1>预测额外响应：同精度需要多少测量条件</h1><p>2026-12-04。新增计算为已有风险曲线的达标预算分析；没有新增实验数据或重新训练。保留五方法、22顺序、10误差情景和相同测试条件。主汇总只对20随机顺序等权；原顺序和反向顺序完整保留。</p><h2>与插值测满18个条件比较：未来观测风险</h2><p>持续达标：从该预算直到18，每一档都达到目标；不是只挑第一次误差下降。未达标保留为空。下面中位数仅统计达标顺序，必须同时看未达标数量，不能把它解释为所有顺序的保证。MC_guard_fewer表示加入保守模拟误差余量后仍少于18的顺序数；不是统计显著性或生物置信度。</p>'''+table(main)+'''<h2>完整预算曲线</h2>'''+''.join('<img src="'+f+'">' for f in figs)+'''<h2>阈值、边界与实际使用</h2><p>绝对阈值统一为5、10、15、20个百分点，三个指标全部报告。这些是描述性阈值，不是已验证的生物学容许误差；既有汇总已被看过，本轮不能称盲态预注册。相对18条件插值的目标也来自测试集，因此这里只能回顾性评价测量效率，不能用它在实际未知响应上决定停止测量。所有数据已经参与开发，顺序不是独立研究。</p><p>达到相同预测水平不等于达到足够好的预测水平。预算只计归一化处理条件均值，含p0，不是孔数，不含未处理对照成本。未来观测风险使用假定SEM和协方差；小差异可能来自模拟误差。数值保护采用MSE差加2倍两者MC标准误之和，忽略配对协方差而偏保守；未通过只表示当前模拟精度下不能确认该微小差异。</p><p>下一步只有在节约对顺序与误差假设较稳健时，才开发训练数据驱动的选点与停止规则；本轮没有生成可部署停止规则。普通Ridge与加权Ridge均保留，不能把加权运算当创新。</p>'''+''.join('<p><a href="'+n+'">'+n+'</a></p>' for n in ['逐顺序达标条件数.csv','达标汇总.csv','protocol.json'])
(O/'同精度测量数量报告.html').write_text(report,encoding='utf-8')
assert len(out)==33000
assert all(r['sustained_budget']=='' or r['first_budget']<=r['sustained_budget'] for r in out)
(O/'checks.json').write_text(json.dumps(dict(source_rows=len(rows),threshold_rows=len(out),summary_rows=len(summary),all_budgets_present=True,missing_not_imputed=True,source_hash=protocol['source_sha256'])),encoding='utf-8')
print(json.dumps(main,ensure_ascii=False))
