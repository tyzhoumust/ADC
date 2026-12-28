import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast,csv,json
from pathlib import Path
from functools import lru_cache
import numpy as np
from matplotlib.tri import Triangulation,LinearTriInterpolator
R=Path(__file__).resolve().parents[2];P=R/'outputs/ADC逐步测量试点_20261214';O=R/'outputs/ADC逐步测量误停核验_20261214';O.mkdir(exist_ok=True)
read=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
protocol=json.loads((P/'protocol.json').read_text(encoding='utf-8'));initial=protocol['initial'];test=protocol['test'];alphas=protocol['alphas']
coords=np.array([(d,p) for d in [.5,1,2,5] for p in [0,20,33.3,50,66.7,80]]);xy=np.column_stack([np.log10(coords[:,0]/.5),(coords[:,1]-20)/60])
for fn,names in [('budget_allocation.py',['feature']),('coculture_models.py',['ridge']),('sequential_pilot.py',['fit','nested'])]:
 t=ast.parse((Path(__file__).parent/fn).read_text(encoding='utf-8'));exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),fn,'exec'))
rawridge=ridge
@lru_cache(30000)
def cached(a,b,s,alpha,w):return rawridge(np.array(a).reshape(-1,2),np.array(b).reshape(-1,2),np.array(s),alpha,w)
def ridge(a,b,s,alpha,w):return cached(tuple(a.flat),tuple(b.flat),tuple(s),alpha,w)
def interp(mix,y):return np.asarray(LinearTriInterpolator(Triangulation(*xy[mix].T),y)(*xy[test].T))
def dump(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
source=read(R/'outputs/ADC测量预算分配_20261129/输入条件与用途.csv');stops=read(P/'stops.csv');steps=read(P/'steps.csv');points=read(P/'predictions.csv')
baseline=[];failpoints=[];sim=[];paths=[]
(O/'protocol.json').write_text(json.dumps(dict(draws=20,seed=20261214,scenario='independent SEM Gaussian + Uniform[-2,2] digitization; same noisy observations for both strategies; shared measured p0 within dose',strategies=['previous','disagreement'],stop=protocol['stop'],scope='small computational diagnostic, not stable Monte Carlo estimate; all prior nominal schedules retained in baseline; no threshold changes'),indent=2),encoding='utf-8')
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 rr=[r for r in source if r['adc']==adc];mu=np.array([float(r['mean']) for r in rr]);sem=np.array([float(r['SEM']) for r in rr]);truth=mu[np.array(test)//6*6]-mu[test]
 for row in stops:
  if row['adc']!=adc:continue
  sel=json.loads(row['measurement_path']);mix=[i for i in sel if coords[i,1]>0];pred=mu[np.array(test)//6*6]-interp(mix,mu[mix]);rmse=float(np.sqrt(np.mean((pred-truth)**2)))
  baseline.append(dict(adc=adc,strategy=row['strategy'],model=row['model'],budget=row['budget'],ridge_RMSE=row['test_RMSE'],interpolation_same_path_RMSE=rmse))
  if row['threshold_failed_at_stop']=='True':
   for p in points:
    if all(p[k]==row[k] for k in ['adc','strategy','model','budget']):
     e=float(p['predicted_delta'])-float(p['observed_delta']);d=float(p['dose']);q=float(p['p']);dist=float(np.min(np.linalg.norm(xy[mix]-[np.log10(d/.5),(q-20)/60],axis=1)))
     failpoints.append(dict(**p,error=e,squared_error=e*e,nearest_training_distance=dist))
 noisy=mu+np.random.default_rng(20261214+ai).normal(size=(20,24))*sem+np.random.default_rng(202612140+ai).uniform(-2,2,(20,24))
 for draw,yall in enumerate(noisy):
  for strategy in ['previous','disagreement']:
   sel=initial.copy();streak={False:0,True:0};done=set()
   for budget in range(8,19):
    mix=[i for i in sel if coords[i,1]>0];assert not set(mix)&set(test)
    a,y,s=xy[mix],yall[mix],sem[mix];pool=sorted(set(range(24))-set(sel)-set(test));cp={}
    for w in [False,True]:
     cv=nested(a,y,s,w) if len(mix)>=6 else float('inf');streak[w]=streak[w]+1 if cv<=10 else 0
     if w not in done and (streak[w]>=2 or budget==18):
      pred,_=fit(a,y,s,xy[test],w);delta=yall[np.array(test)//6*6]-pred;err=delta-truth;ip=yall[np.array(test)//6*6]-interp(mix,y)
      mse=float(np.mean(err**2));fv=float(np.mean(sem[np.array(test)//6*6]**2+sem[test]**2))
      sim.append(dict(adc=adc,draw=draw,strategy=strategy,model='weighted_ridge' if w else 'ridge',budget=budget,triggered=streak[w]>=2,mean_proxy_MSE=mse,future_observation_MSE=mse+fv,interpolation_same_path_MSE=float(np.mean((ip-truth)**2)),misstop=bool(streak[w]>=2 and mse>100),cv=cv))
      paths.append(dict(adc=adc,draw=draw,strategy=strategy,model=sim[-1]['model'],path=json.dumps([dict(dose_nM=coords[i,0],positive_pct=coords[i,1]) for i in sel])));done.add(w)
     if pool:cp[w]=fit(a,y,s,xy[pool],w)[0]
    if len(done)==2:break
    nxt=pool[int(np.argmax(abs(cp[False]-cp[True])))] if strategy=='disagreement' else protocol['orders']['previous'][budget-8];sel.append(nxt)
  print(adc,draw+1,flush=True)
dump('nominal_paired_interpolation.csv',baseline);dump('misstop_points.csv',failpoints);dump('noise_stop_results.csv',sim);dump('noise_measurement_paths.csv',paths)
assert len(baseline)==92 and len(sim)==160
summary=[]
for adc in ['OBI-992','Dato-DXd']:
 for strategy in ['previous','disagreement']:
  for model in ['ridge','weighted_ridge']:
   q=[r for r in sim if (r['adc'],r['strategy'],r['model'])==(adc,strategy,model)]
   summary.append(dict(adc=adc,strategy=strategy,model=model,n=len(q),triggered=sum(r['triggered'] for r in q),misstop=sum(r['misstop'] for r in q),mean_budget=np.mean([r['budget'] for r in q]),mean_proxy_RMSE=np.sqrt(np.mean([r['mean_proxy_MSE'] for r in q])),future_RMSE=np.sqrt(np.mean([r['future_observation_MSE'] for r in q]))))
dump('summary.csv',summary);print(json.dumps(summary,indent=2))
