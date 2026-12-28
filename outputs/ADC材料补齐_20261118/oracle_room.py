import csv,json,itertools
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC选点改善空间_20261128';O.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader((R/p).open(encoding='utf-8-sig')))
raw=read('outputs/图中数值提取_Li_ABL206_20261029/Li_Fig4A-C_means_and_SEM.csv')
curves=[]
for adc in ['OBI-992','Dato-DXd']:
 for dose in [.5,1,2,5]:
  rs=sorted([r for r in raw if r['adc']==adc and float(r['dose_nM'])==dose],key=lambda r:float(r['target_positive_pct']))
  x=np.array([float(r['target_positive_pct']) for r in rs]);m=np.array([float(r['mean_pct']) for r in rs]);sem=np.array([float(r['error_pct']) for r in rs]);curves.append(('Li',adc,dose,x,m[0]-m,sem))
kr=read('outputs/ADC固定剂量_独立验证_20261031/Khera_DeltaK.csv')
for key in sorted({(r['design'],r['adc'],float(r['dose_nM'])) for r in kr}):
 rs=sorted([r for r in kr if (r['design'],r['adc'],float(r['dose_nM']))==key],key=lambda r:float(r['p_positive_pct']))
 curves.append(('Khera_'+key[0],key[1],key[2],np.array([0]+[float(r['p_positive_pct']) for r in rs]),np.array([0]+[float(r['deltaK_neg_pp']) for r in rs]),None))
protocol=dict(test='one fixed interior ratio at a time; same test point for all panels',budget=[2,3],baseline='start at max; fill widest interval midpoint nearest available ratio, lower tie',oracle='uses test value to select minimum expected MSE; optimistic diagnostic only',interpolation='linear with p0=0',scope='per-dose and per-sentinel oracle, NOT shared all-dose panel',noise='Li only; Khera nominal only',date='2026-11-28')
(O/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
rows=[]
for group,adc,dose,x,y,sem in curves:
 n=len(x);D=np.zeros((n,n))
 for i in range(1,n):D[i,0]=1;D[i,i]=-1
 for target in range(1,n-1):
  available=[i for i in range(1,n) if i!=target]
  for k in [2,3]:
   if k>len(available):continue
   panels=[p for p in itertools.combinations(available,k) if n-1 in p]
   chosen=[n-1]
   while len(chosen)<k:
    intervals=sorted(zip([0]+sorted(chosen),sorted(chosen)),key=lambda ab:(-(x[ab[1]]-x[ab[0]]),x[ab[0]]))
    for a,b in intervals:
     c=[i for i in available if i not in chosen and a<i<b]
     if c:chosen.append(min(c,key=lambda i:(abs(x[i]-(x[a]+x[b])/2),x[i])));break
   chosen=tuple(sorted(chosen));assert chosen in panels
   scenarios=[('nominal',None,0,0)]
   if sem is not None:
    for rho in [-.15,0,.5]:
     for digit in [0,2]:
      corr=np.full((n,n),rho);np.fill_diagonal(corr,1);cov=corr*np.outer(sem,sem)+np.eye(n)*digit**2/3
      scenarios.extend([(e,cov,rho,digit) for e in ['mean_proxy','noisy_observation']])
   for endpoint,cov,rho,digit in scenarios:
    scores=[]
    for panel in panels:
     knots=[0]+list(panel);lo=max(i for i in knots if i<target);hi=min(i for i in knots if i>target);w=(x[target]-x[lo])/(x[hi]-x[lo]);bias=(1-w)*y[lo]+w*y[hi]-y[target];a=(1-w)*D[lo]+w*D[hi]
     if endpoint=='noisy_observation':a=a-D[target]
     v=0 if cov is None else float(a@cov@a);scores.append((bias*bias+v,panel,bias))
    best=min(scores,key=lambda q:q[0]);base=next(s for s in scores if s[1]==chosen);assert best[0]<=base[0]+1e-8
    rows.append(dict(group=group,adc=adc,dose=dose,target_pct=float(x[target]),budget=k,endpoint=endpoint,rho=rho,digit=digit,candidates=len(panels),baseline_panel=[float(x[i]) for i in chosen],oracle_panel=[float(x[i]) for i in best[1]],baseline_mse=base[0],oracle_mse=best[0]))
summary=[]
for key in sorted({(r['group'],r['budget'],r['endpoint'],r['rho'],r['digit']) for r in rows}):
 rr=[r for r in rows if (r['group'],r['budget'],r['endpoint'],r['rho'],r['digit'])==key];b=np.sqrt(np.mean([r['baseline_mse'] for r in rr]));o=np.sqrt(np.mean([r['oracle_mse'] for r in rr]));summary.append(dict(group=key[0],budget=key[1],endpoint=key[2],rho=key[3],digit=key[4],tasks=len(rr),baseline_rmse=b,oracle_rmse=o,relative_reduction=1-o/b if b else 0,nontrivial_tasks=sum(r['candidates']>1 for r in rr)))
for name,data in [('details',rows),('summary',summary)]: (O/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
table=''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in [r['group'],r['budget'],r['endpoint'],r['rho'],r['digit'],r['tasks'],round(r['baseline_rmse'],2),round(r['oracle_rmse'],2),f"{r['relative_reduction']:.1%}",r['nontrivial_tasks']])+'</tr>' for r in summary)
(O/'改善空间结果.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>选点改善空间</title><style>body{font:17px/1.7 Microsoft YaHei;max-width:1200px;margin:35px auto;color:#18334d}td,th{padding:9px;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style><h1>相同留出点的选点改善空间</h1><p>2026-11-28。每次固定一个内部比例作为留出点，所有面板预测同一点。各曲线/留出点可选择不同面板，必须保留最高比例，p=0基线另计，不外推。事后最优直接使用测试响应，不是可部署方法，也不是共享面板的最优解。结果按曲线内留出点等权；同组网格大小相同。</p><p>Li含6种误差情景；Khera缺可靠误差信息，只算名义图估值。均值代理不是真实潜在均值；观测评价保留共享基线误差。每个任务的可选面板数也报告，只有一个候选时不能据此判断不存在算法空间。</p><table><tr><th>组别</th><th>预算</th><th>对象</th><th>ρ</th><th>读图±</th><th>任务数</th><th>几何RMSE</th><th>事后RMSE</th><th>相对下降</th><th>多候选任务</th></tr>'+table+'</table><p>RMSE单位pp。不同预算留出点可相同，但候选集合不同；本结果无跨研究泛化结论。oracle不等式逐任务检查通过。</p><p><a href="details.json">逐任务明细</a> · <a href="protocol.json">协议</a></p></html>',encoding='utf-8')
print(json.dumps([s for s in summary if s['endpoint']=='nominal' or (s['rho']==0 and s['digit']==2)],indent=2))
