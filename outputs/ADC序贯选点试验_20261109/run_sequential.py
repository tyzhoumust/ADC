import csv,json,hashlib,html
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rs):
 with (H/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
curves={};meta={}
sources=[H.parent/'ADC固定剂量_最少比例验证_20261031/audited_input.csv',H.parent/'ADC固定剂量_独立验证_20261031/Khera_DeltaK.csv']
for file in sources:
 for r in read(file):
  group='Li_development' if r['study'].startswith('Li') else 'Khera_'+r['design']
  key=(group,r['adc'],r['dose_nM'])
  curves.setdefault(key,{})[float(r['p_positive_pct'])]=float(r['deltaK_neg_pp'])
  meta[key]=group
def predict(obs,p):
 x=sorted(obs);return float(np.interp(p,x,[obs[t] for t in x]))
def choose(obs,pool,strategy,rng):
 if strategy=='random':return float(rng.choice(pool))
 xs=sorted(obs);slopes=np.diff([obs[x] for x in xs])/np.diff(xs)
 gaps=[]
 for p in pool:
  j=next(j for j in range(len(xs)-1) if xs[j]<p<xs[j+1])
  width=xs[j+1]-xs[j];mid=(xs[j]+xs[j+1])/2
  bend=max([abs(slopes[j]-slopes[k]) for k in (j-1,j+1) if 0<=k<len(slopes)] or [0])
  priority=width*(1+bend/(1+float(np.mean(abs(slopes))))) if strategy=='curvature' else width
  gaps.append((p,priority,-abs(p-mid)))
 if strategy=='disagreement' and len(obs)>=3:
  x=np.array(xs)/100;y=np.array([obs[p] for p in xs]);coef=np.linalg.lstsq(np.c_[x,x*x],y,rcond=None)[0]
  return max(pool,key=lambda p:(round(abs(float(np.array([p/100,(p/100)**2])@coef)-predict(obs,p)),9),next(g[1] for g in gaps if g[0]==p),next(g[2] for g in gaps if g[0]==p),-p))
 return max(gaps,key=lambda g:(round(g[1],9),g[2],-g[0]))[0]
def stopping(obs):
 internal=sorted(obs)[1:-1]
 if len(obs)-1<3 or not internal:return False,None
 err=max(abs(predict({x:y for x,y in obs.items() if x!=p},p)-obs[p]) for p in internal)
 return err<=10,err
pred=[];stops=[];traces=[];audit_checks=0
for key,curve in curves.items():
 group,adc,dose=key;levels=sorted(curve)
 for sentinel in levels[:-1]:
  query=[p for p in levels if p!=sentinel];target=curve[sentinel]
  for strategy in ['fixed','random','curvature','disagreement']:
   for seed in (range(100) if strategy=='random' else [0]):
    rng=np.random.default_rng(seed);obs={0:0,levels[-1]:curve[levels[-1]]};first_stop=None
    for budget in range(1,len(query)+1):
     estimate=predict(obs,sentinel);stop,internal_error=stopping(obs)
     row=dict(group=group,adc=adc,dose_nM=dose,sentinel_p=sentinel,strategy=strategy,seed=seed,budget=budget,selected=';'.join(map(str,sorted(p for p in obs if p))),observed=target,predicted=estimate,abs_error=abs(estimate-target),internal_error='' if internal_error is None else internal_error,stop=stop)
     pred.append(row)
     if stop and first_stop is None:first_stop=row.copy()
     pool=[p for p in query if p not in obs]
     if not pool:break
     p=choose(obs,pool,strategy,rng)
     assert p!=sentinel and p not in obs
     # Selector receives only observed values, never full curve or held-out y.
     if strategy!='random':
      assert p==choose(dict(obs),list(pool),strategy,np.random.default_rng(999))
      audit_checks+=1
     traces.append(dict(group=group,adc=adc,dose_nM=dose,sentinel_p=sentinel,strategy=strategy,seed=seed,budget_before=budget,next_p=p,available=';'.join(map(str,pool))))
     obs[p]=curve[p]
    r=first_stop or row
    stops.append({**{k:r[k] for k in ('group','adc','dose_nM','sentinel_p','strategy','seed','budget','abs_error')},'announced_stop':first_stop is not None,'false_stop':first_stop is not None and r['abs_error']>10})
write('predictions.csv',pred);write('selection_trace.csv',traces);write('stopping.csv',stops)
summary=[]
for group in sorted({r['group'] for r in pred}):
 for strategy in ['fixed','random','curvature','disagreement']:
  for budget in sorted({r['budget'] for r in pred if r['group']==group}):
   rs=[r for r in pred if (r['group'],r['strategy'],r['budget'])==(group,strategy,budget)]
   summary.append(dict(group=group,strategy=strategy,budget=budget,MAE_pp=float(np.mean([r['abs_error'] for r in rs])),max_error_pp=max(r['abs_error'] for r in rs),within10=float(np.mean([r['abs_error']<=10 for r in rs])),evaluation_tasks=len({(r['adc'],r['dose_nM'],r['sentinel_p']) for r in rs}),simulation_rows=len(rs)))
write('budget_summary.csv',summary)
stop_summary=[]
for group in sorted({r['group'] for r in stops}):
 for strategy in ['fixed','random','curvature','disagreement']:
  rs=[r for r in stops if r['group']==group and r['strategy']==strategy];ann=[r for r in rs if r['announced_stop']]
  cap=4 if group=='Li_development' else 3
  early=[r for r in ann if r['budget']<cap]
  stop_summary.append(dict(group=group,strategy=strategy,stop_fraction=len(ann)/len(rs),false_stop_among_stopped=sum(r['false_stop'] for r in ann)/len(ann) if ann else '',false_stop_among_all=sum(r['false_stop'] for r in rs)/len(rs),early_stop_fraction=len(early)/len(rs),false_stop_among_early=sum(r['false_stop'] for r in early)/len(early) if early else '',mean_budget=float(np.mean([r['budget'] for r in rs]))))
write('stop_summary.csv',stop_summary)
assert len(curves)==17
audit=dict(status='passed',curves=17,independent_source_studies=2,sentinel_tasks=59,selector_checks=audit_checks,prediction_rows=len(pred),new_independent_validation=False,random_repeats_not_biological_samples=True,protocol_sha256=hashlib.sha256((H/'规则记录.md').read_bytes()).hexdigest(),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
(H/'verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(summary,ensure_ascii=True));print(json.dumps(stop_summary,ensure_ascii=True))
