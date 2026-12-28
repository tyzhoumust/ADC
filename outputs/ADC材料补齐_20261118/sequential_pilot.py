import ast,csv,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]; O=R/'outputs/ADC逐步测量试点_20261214';O.mkdir(exist_ok=True)
for fn,names in [('budget_allocation.py',['feature']),('coculture_models.py',['ridge'])]:
 t=ast.parse((Path(__file__).parent/fn).read_text(encoding='utf-8'))
 exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),fn,'exec'))
old=json.loads((R/'outputs/ADC外部方法对照_20261130/冻结协议.json').read_text(encoding='utf-8'))
coords=np.array([(d,p) for d in [.5,1,2,5] for p in [0,20,33.3,50,66.7,80]])
xy=np.column_stack([np.log10(coords[:,0]/.5),(coords[:,1]-20)/60]); test=old['test']; initial=old['initial']; alphas=old['ridge_alphas']
protocol=dict(date='2026-12-14',initial=initial,test=test,alphas=alphas,orders=old['orders'],adaptive='max absolute ordinary/weighted Ridge disagreement on eligible unmeasured pool; tie lowest index; no candidate response or SEM accessed',stop='nested training LOO RMSE <=10pp at two consecutive budgets, at least 6 mixed conditions; otherwise cap18',scope='nominal figure-mean pilot only; threshold engineering choice, not biological precision; no noise propagation; previously used development data')
(O/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'protocol.sha256').write_text(hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest())
def fit(a,y,s,b,w):
 losses=[]
 for alpha in alphas:
  e=[]
  for j in range(len(y)):
   keep=np.arange(len(y))!=j;e.append((float((ridge(a[keep],a[[j]],s[keep],alpha,w)@y[keep])[0])-y[j])**2)
  losses.append(np.mean(e))
 alpha=alphas[int(np.argmin(losses))]
 return ridge(a,b,s,alpha,w)@y,alpha
def nested(a,y,s,w):
 e=[]
 for j in range(len(y)):
  keep=np.arange(len(y))!=j;p,_=fit(a[keep],y[keep],s[keep],a[[j]],w);e.append((p[0]-y[j])**2)
 return float(np.sqrt(np.mean(e)))
source=list(csv.DictReader((R/'outputs/ADC测量预算分配_20261129/输入条件与用途.csv').open(encoding='utf-8-sig')))
steps=[];points=[];summary=[]
for adc in ['OBI-992','Dato-DXd']:
 rr=[r for r in source if r['adc']==adc];mu=np.array([float(r['mean']) for r in rr]);sem=np.array([float(r['SEM']) for r in rr])
 schedules={**old['orders'],'disagreement':None}
 for name,order in schedules.items():
  selected=initial.copy();stop={};streak={False:0,True:0};run=[]
  for budget in range(8,19):
   mix=[i for i in selected if coords[i,1]>0];assert not set(mix)&set(test)
   a,y,s=xy[mix],mu[mix],sem[mix];pool=sorted(set(range(24))-set(selected)-set(test))
   candidates={}
   for w in [False,True]:
    pred,alpha=fit(a,y,s,xy[test],w);cv=nested(a,y,s,w) if len(mix)>=6 else float('nan')
    streak[w]=streak[w]+1 if cv<=10 else 0
    if streak[w]>=2 and w not in stop:stop[w]=budget
    err=mu[test]-pred
    row=dict(adc=adc,strategy=name,model='weighted_ridge' if w else 'ridge',budget=budget,added_index=selected[-1] if budget>8 else '',training_nested_RMSE=cv,test_RMSE=float(np.sqrt(np.mean(err**2))),test_MAE=float(abs(err).mean()),alpha=alpha,stop_now=stop.get(w)==budget)
    steps.append(row);run.append((w,row))
    for k,i in enumerate(test):points.append(dict(adc=adc,strategy=name,model=row['model'],budget=budget,dose=coords[i,0],p=coords[i,1],observed_delta=mu[i//6*6]-mu[i],predicted_delta=mu[i//6*6]-pred[k]))
    if pool:candidates[w]=fit(a,y,s,xy[pool],w)[0]
   if pool:
    nxt=pool[int(np.argmax(abs(candidates[False]-candidates[True])))] if order is None else order[budget-8]
    assert nxt in pool;selected.append(nxt)
  for w in [False,True]:
   b=stop.get(w,18);row=next(r for ww,r in run if ww==w and r['budget']==b)
   summary.append(dict(**row,stopped_by_rule=w in stop,threshold_failed_at_stop=bool(w in stop and row['test_RMSE']>10),measurement_path=json.dumps(selected[:b])))
 print(adc,'done',flush=True)
def dump(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
dump('steps.csv',steps);dump('predictions.csv',points);dump('stops.csv',summary)
assert len(steps)==2*23*11*2 and len(points)==len(steps)*6
(O/'checks.json').write_text(json.dumps(dict(steps=len(steps),predictions=len(points),test_disjoint=True,selection_uses_training_only=True,nested_tuning=True)),encoding='utf-8')
print(json.dumps([s for s in summary if s['strategy'] in ['previous','disagreement']],ensure_ascii=False,indent=2))
