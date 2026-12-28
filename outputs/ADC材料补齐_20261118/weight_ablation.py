import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast,csv,json,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from matplotlib.tri import Triangulation
R=Path(__file__).resolve().parents[2]; O=R/'outputs/ADC加权独立贡献_20261206';O.mkdir(exist_ok=True)
read=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
prior=R/'outputs/ADC外部方法对照_20261130';protocol=json.loads((prior/'冻结协议.json').read_text(encoding='utf-8'))
assert hashlib.sha256((prior/'冻结协议.json').read_bytes()).hexdigest()==(prior/'协议sha256.txt').read_text().strip()
coords=np.array([(d,p) for d in [.5,1,2,5] for p in [0,20,33.3,50,66.7,80]])
xy=np.column_stack([np.log10(coords[:,0]/.5),(coords[:,1]-20)/60]);test=protocol['test'];initial=protocol['initial']
for file,names in [('budget_allocation.py',['feature','weights']),('coculture_models.py',['ridge']),('external_baselines.py',['gp'])]:
 tree=ast.parse((R/'outputs/ADC材料补齐_20261118'/file).read_text(encoding='utf-8'))
 exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),file,'exec'))
scenarios=json.loads((R/'outputs/ADC混培养预测比较_20261130/protocol.json').read_text())['scenarios']
scenarios=[sc for sc in scenarios if sc['name']=='rho0.0_digit2.0']
protocol['models']=['triangular','ridge','weighted_ridge']
B=20000
(O/'protocol.json').write_text(json.dumps(dict(date='2026-12-06',parent=protocol,scenarios=scenarios,draws=B,seed=20261206,retune_each_draw=True,future='independent n=3 mean; measurement noise integrated analytically; no future digitization',limitations='figure centers proxy only; SEM fixed; same development data; intervals omit model discrepancy'),ensure_ascii=False,indent=2),encoding='utf-8')
def dump(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
source=read(R/'outputs/ADC测量预算分配_20261129/输入条件与用途.csv')
old={(r['adc'],r['order'],int(r['budget']),r['model']):float(r['MAE']) for r in read(prior/'同条件方法比较.csv')}
rows=[];points=[];cache={};losses={};rowkeys={};maxdiff=0
C=np.zeros((6,24));T=np.zeros_like(C)
for j,i in enumerate(test):C[j,i//6*6]=1;T[j]=C[j];T[j,i]=-1
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 src=[r for r in source if r['adc']==adc];mu=np.array([float(r['mean']) for r in src]);sem=np.array([float(r['SEM']) for r in src]);truth=T@mu
 draws=[]
 for si,sc in enumerate(scenarios):
  rng=np.random.default_rng(20261206+ai*100+si);corr=np.full((6,6),sc['rho']);np.fill_diagonal(corr,1);dc=np.full((4,4),sc['eta']);np.fill_diagonal(dc,1)
  cs=np.kron(dc,corr)*np.outer(sem,sem)*sc['scale']**2
  noisy=mu+rng.multivariate_normal(np.zeros(24),cs,B)+rng.uniform(-sc['digit'],sc['digit'],(B,24))
  draws.append((noisy,np.diag(T@cs@T.T)))
 for oi,(ordername,order) in enumerate(protocol['orders'].items()):
  for budget in protocol['budgets']:
   selected=sorted(initial+order[:budget-8]);mix=[i for i in selected if coords[i,1]>0];a=xy[mix];s=sem[mix];n=len(mix)
   for model in protocol['models']:
    key=(adc,tuple(mix),model)
    if key not in cache:
     if model=='triangular':W=weights(tuple(selected),'triangular')[0];Q=None
     else:
      params=protocol['GP_grid'] if model.startswith('GP') else protocol['ridge_alphas']
      def matrix(a,b,s,param):
       if not model.startswith('GP'):return ridge(a,b,s,param,model=='weighted_ridge')
       return np.column_stack([gp(a,np.eye(len(a))[:,k],b,s,param,model=='GP_known_SEM') for k in range(len(a))])
      Ws=[];Qs=[]
      for param in params:
       Ws.append(matrix(a,xy[test],s,param));h=-np.eye(n)
       for j in range(n):
        tr=np.arange(n)!=j;h[j,tr]=matrix(a[tr],a[[j]],s[tr],param)[0]
       Qs.append(h.T@h/n)
      W=np.array(Ws);Q=np.array(Qs)
     def predict(y):
      if Q is None:return y@W.T
      train=y[:,mix];idx=np.einsum('bi,kij,bj->bk',train,Q,train,optimize=True).argmin(1)
      return y@C.T-np.einsum('bti,bi->bt',W[idx],train,optimize=True)
     nominal=predict(mu[None])[0];result=[]
     for si,sc in enumerate(scenarios):
      noisy,fvar=draws[si];pred=predict(noisy);err=pred-truth;mse=np.mean(err**2,axis=1)
      future=mse+fvar.mean();losses[key]=future;se=float(future.std(ddof=1)/np.sqrt(B));lo,hi=np.quantile(pred,[.025,.975],axis=0)
      result.append((dict(MAE=float(abs(nominal-truth).mean()),mean_proxy_RMSE=float(np.sqrt(mse.mean())),future_mean_RMSE=float(np.sqrt(future.mean())),future_MSE_MC_SE=se,same_figure_RMSE=float(np.sqrt(np.mean((pred-noisy@T.T)**2)))),nominal,lo,hi))
     cache[key]=result
    for si,sc in enumerate(scenarios):
     metrics,nominal,lo,hi=cache[key][si];base=dict(adc=adc,order=ordername,budget=budget,model=model,scenario=sc['name']);rows.append(base|metrics);rowkeys[(adc,ordername,budget,model)]=key
     maxdiff=max(maxdiff,abs(metrics['MAE']-old[(adc,ordername,budget,model)]))
     for j,i in enumerate(test):points.append(base|dict(dose=coords[i,0],p=coords[i,1],observed_delta=truth[j],predicted_delta=nominal[j],input_lo=lo[j],input_hi=hi[j]))
  print(adc,ordername,flush=True)
for r in rows:
 key=rowkeys[(r['adc'],r['order'],r['budget'],r['model'])]
 ref=rowkeys[(r['adc'],r['order'],18,'triangular')]
 delta=losses[key]-losses[ref]
 r['paired_MSE_vs_full']=float(delta.mean())
 r['paired_MC_SE']=float(delta.std(ddof=1)/np.sqrt(B))
ablation=[]
for adc in ['OBI-992','Dato-DXd']:
 paired=[]
 for r in rows:
  if r['adc']!=adc or r['model']!='weighted_ridge':continue
  kw=rowkeys[(adc,r['order'],r['budget'],'weighted_ridge')];kr=rowkeys[(adc,r['order'],r['budget'],'ridge')]
  d=losses[kw]-losses[kr]
  ablation.append(dict(adc=adc,order=r['order'],budget=r['budget'],MSE_change=float(d.mean()),paired_MC_SE=float(d.std(ddof=1)/np.sqrt(B))))
  if r['order'].startswith('random') and r['budget']<18:paired.append(d)
 d=np.mean(paired,axis=0)
 ablation.append(dict(adc=adc,order='PRIMARY_AGGREGATE',budget='8-17',MSE_change=float(d.mean()),paired_MC_SE=float(d.std(ddof=1)/np.sqrt(B))))
dump('加权对普通_直接配对.csv',ablation)
dump('预算风险.csv',rows);dump('逐条件预测与输入传播区间.csv',points)
summary=[]
for adc in ['OBI-992','Dato-DXd']:
 for sc in scenarios:
  for model in protocol['models']:
   rr=[r for r in rows if r['adc']==adc and r['scenario']==sc['name'] and r['model']==model and r['order'].startswith('random') and r['budget']<18]
   summary.append(dict(adc=adc,scenario=sc['name'],model=model,mean_proxy_RMSE=float(np.mean([r['mean_proxy_RMSE'] for r in rr])),future_mean_RMSE=float(np.mean([r['future_mean_RMSE'] for r in rr]))))
dump('随机顺序汇总.csv',summary)
assert maxdiff<1e-7 and len(rows)==1452 and len(points)==8712
(O/'checks.json').write_text(json.dumps(dict(nominal_max_difference=maxdiff,rows=len(rows),points=len(points),unique_fits=len(cache),retune_each_draw=True,common_noise_across_models=True,analytic_future_noise=True)),encoding='utf-8')
print(json.dumps([r for r in summary if r['scenario']=='rho0.0_digit2.0'],ensure_ascii=False),flush=True)
