import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast,csv,json,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC停止规则扩展复核_20261214';O.mkdir(exist_ok=True)
read=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
p=json.loads((R/'outputs/ADC逐步测量试点_20261214/protocol.json').read_text(encoding='utf-8'));alphas=p['alphas'];test=p['test'];initial=p['initial']
coords=np.array([(d,q) for d in [.5,1,2,5] for q in [0,20,33.3,50,66.7,80]]);xy=np.column_stack([np.log10(coords[:,0]/.5),(coords[:,1]-20)/60]);controls=np.array(test)//6*6
for fn,names in [('budget_allocation.py',['feature']),('coculture_models.py',['ridge'])]:
 t=ast.parse((Path(__file__).parent/fn).read_text(encoding='utf-8'));exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),fn,'exec'))
B=200;seed=2026121409;scenarios=[('independent',0.,0.),('within_dose',.5,0.),('within_and_between',.5,.3)]
protocol=dict(draws=B,seed=seed,scenarios=scenarios,parent=p,rules=['original','margin2'],margin='sqrt(mean nested loss + 2*SD(loss)/sqrt(n)); heuristic NOT CI',threshold=10,minimum_mixed=6,consecutive=2,cap=18,scope='same development data; new noise seed, not new biological validation; SEM fixed; digit uniform +/-2; mean-proxy stopping target; future mean risk separately',pairing='common Gaussian and digitization draws across rules and strategies; same standardized draws across scenarios')
(O/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8');(O/'protocol.sha256').write_text(hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest())
source=read(R/'outputs/ADC测量预算分配_20261129/输入条件与用途.csv');allrows=[];curves=[];pathrows=[]
def dump(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 src=[r for r in source if r['adc']==adc];mu=np.array([float(r['mean']) for r in src]);sem=np.array([float(r['SEM']) for r in src]);truth=mu[controls]-mu[test]
 @lru_cache(None)
 def matrices(ids,w):
  ids=list(ids);a=xy[ids];s=sem[ids];n=len(ids);W=[];Q=[]
  for alpha in alphas:
   W.append(ridge(a,xy,s,alpha,w));h=-np.eye(n)
   for j in range(n):
    keep=np.arange(n)!=j;h[j,keep]=ridge(a[keep],a[[j]],s[keep],alpha,w)[0]
   Q.append(h.T@h/n)
  return np.array(W),np.array(Q)
 def fitted(ids,y,w):
  W,Q=matrices(tuple(ids),w);k=np.argmin(np.einsum('i,kij,j->k',y,Q,y));return W[k]@y
 def scores(ids,y,w):
  losses=[]
  for j,i in enumerate(ids):
   keep=np.arange(len(ids))!=j;sub=[v for k,v in enumerate(ids) if k!=j];pred=fitted(sub,y[keep],w)[i];losses.append((pred-y[j])**2)
  losses=np.array(losses);return [np.sqrt(losses.mean()),np.sqrt(losses.mean()+2*losses.std(ddof=1)/np.sqrt(len(ids)))]
 rng=np.random.default_rng(seed+ai);z=rng.normal(size=(B,24));digit=rng.uniform(-2,2,(B,24))
 for name,rho,eta in scenarios:
  corr=np.kron((1-eta)*np.eye(4)+eta*np.ones((4,4)),(1-rho)*np.eye(6)+rho*np.ones((6,6)));cov=corr*np.outer(sem,sem)
  noise=z@np.linalg.cholesky(cov).T+digit;ys=mu+noise
  fv=np.mean(np.diag(cov)[controls]+np.diag(cov)[test]-2*cov[controls,test]);assert fv>=0
  for draw,yall in enumerate(ys):
   for strategy in ['previous','disagreement']:
    selected=initial.copy();streak={(w,r):0 for w in [False,True] for r in [0,1]};done=set()
    for budget in range(8,19):
     ids=sorted(i for i in selected if coords[i,1]>0);assert not set(ids)&set(test);y=yall[ids];pool=sorted(set(range(24))-set(selected)-set(test));preds={}
     for w in [False,True]:
      pred=fitted(ids,y,w);preds[w]=pred;delta=yall[controls]-pred[test];mse=float(np.mean((delta-truth)**2));ss=scores(ids,y,w) if len(ids)>=6 else [float('inf')]*2
      curves.append(dict(adc=adc,scenario=name,draw=draw,strategy=strategy,model='weighted' if w else 'ordinary',budget=budget,MSE=mse,future_MSE=mse+fv))
      for rule in [0,1]:
       key=(w,rule);streak[key]=streak[key]+1 if ss[rule]<=10 else 0
       if key not in done and (streak[key]>=2 or budget==18):
        row=dict(adc=adc,scenario=name,draw=draw,strategy=strategy,model='weighted' if w else 'ordinary',rule=['original','margin2'][rule],budget=budget,triggered=streak[key]>=2,misstop=bool(streak[key]>=2 and mse>100),MSE=mse,future_MSE=mse+fv,score=ss[rule]);allrows.append(row)
        pathrows.append(dict(**{k:row[k] for k in ['adc','scenario','draw','strategy','model','rule']},path=json.dumps(selected)));done.add(key)
     # Continue shadow trajectory to cap, for comparable full-budget curves.
     if pool:selected.append(pool[int(np.argmax(abs(preds[False][pool]-preds[True][pool])))] if strategy=='disagreement' else p['orders']['previous'][budget-8])
   if (draw+1)%50==0:print(adc,name,draw+1,flush=True)
  dump('stops.csv',allrows);dump('paths.csv',pathrows)
 matrices.cache_clear()
dump('budget_curves_raw.csv',curves)
summary=[];pairs=[]
for adc in ['OBI-992','Dato-DXd']:
 for name,_,_ in scenarios:
  for strategy in ['previous','disagreement']:
   for model in ['ordinary','weighted']:
    q=[r for r in allrows if (r['adc'],r['scenario'],r['strategy'],r['model'])==(adc,name,strategy,model)]
    for rule in ['original','margin2']:
     a=[r for r in q if r['rule']==rule];n=len(a);tr=sum(r['triggered'] for r in a);ms=sum(r['misstop'] for r in a);ph=ms/n;den=1+1.96**2/n;center=(ph+1.96**2/(2*n))/den;half=1.96*np.sqrt(ph*(1-ph)/n+1.96**2/(4*n*n))/den
     summary.append(dict(adc=adc,scenario=name,strategy=strategy,model=model,rule=rule,n=n,triggered=tr,misstop=ms,misstop_per_draw=ph,MC_wilson_low=center-half,MC_wilson_high=center+half,misstop_given_trigger=ms/tr if tr else '',budget=np.mean([r['budget'] for r in a]),RMSE=np.sqrt(np.mean([r['MSE'] for r in a])),future_RMSE=np.sqrt(np.mean([r['future_MSE'] for r in a]))))
    a=sorted([r for r in q if r['rule']=='original'],key=lambda r:r['draw']);b=sorted([r for r in q if r['rule']=='margin2'],key=lambda r:r['draw']);db=np.array([v['budget']-u['budget'] for u,v in zip(a,b)]);dm=np.array([v['MSE']-u['MSE'] for u,v in zip(a,b)]);assert (db>=0).all()
    pairs.append(dict(adc=adc,scenario=name,strategy=strategy,model=model,added_budget=db.mean(),MSE_change=dm.mean(),paired_MSE_MCSE=dm.std(ddof=1)/np.sqrt(B)))
assert len(allrows)==9600 and len(curves)==52800
dump('summary.csv',summary);dump('paired.csv',pairs)
fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True)
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 for si,(name,_,_) in enumerate(scenarios):
  ax=axes[ai,si]
  for strategy in ['previous','disagreement']:
   q=[r for r in curves if r['adc']==adc and r['scenario']==name and r['strategy']==strategy and r['model']=='weighted'];ax.plot(range(8,19),[np.sqrt(np.mean([r['MSE'] for r in q if r['budget']==b])) for b in range(8,19)],label=strategy)
  ax.axhline(10,color='gray',ls=':');ax.set_title(adc+' / '+name);ax.set_xlabel('Measured conditions');ax.set_ylabel('Mean-proxy RMSE (pp)');ax.legend()
fig.tight_layout();fig.savefig(O/'budget_error_curves.png',dpi=160);plt.close(fig)
(O/'checks.json').write_text(json.dumps(dict(stops=len(allrows),curves=len(curves),test_disjoint=True,conservative_budget_not_less=True,seed=seed)),encoding='utf-8')
print('COMPLETE',flush=True)
