"""Development audit: paired sentinel targets; no response-based exclusions."""
import csv, itertools, json, hashlib
from pathlib import Path
from statistics import mean
import numpy as np

H=Path(__file__).resolve().parent
paths=[H.parent/'ADC固定剂量_最少比例验证_20261031/audited_input.csv',H.parent/'ADC固定剂量_独立验证_20261031/Khera_DeltaK.csv']
C={}
for p in paths:
    for r in csv.DictReader(p.open(encoding='utf-8-sig')):
        g='Li' if r['study'].startswith('Li') else 'Khera_'+r['design']
        C.setdefault((g,r['adc'],r['dose_nM']),{})[float(r['p_positive_pct'])]=float(r['deltaK_neg_pp'])
def pred(c,s,t): return float(np.interp(t,[0]+list(s),[0]+[c[x] for x in s]))
def geom(grid,k):
    s=[max(grid)]
    while len(s)<k:
        bounds=sorted([0]+s)
        def score(t):
            a=max(x for x in bounds if x<t); b=min(x for x in bounds if x>t)
            return b-a,-abs(t-(a+b)/2),-t
        s.append(max((x for x in grid if x not in s),key=score))
    return tuple(sorted(s))
rows=[]
for key,c in C.items():
    group,adc,dose=key; grid=sorted(c)
    sources=[x for x in C if x[0]==group and x[1]!=adc]
    assert sources
    for t in grid[:-1]:
        available=[x for x in grid if x!=t]
        for k in (2,3):
            if k>=len(available): continue # no source holdout left to rank panels
            panels=[s for s in itertools.combinations(available,k) if max(grid) in s]
            def score(s):
                return mean(mean(mean(abs(pred(C[x],s,z)-C[x][z]) for z in available if z not in s) for x in sources if x[1]==a) for a in sorted({x[1] for x in sources}))
            chosen=min(panels,key=lambda s:(score(s),s)); fixed=geom(available,k)
            assert t not in chosen and t not in fixed
            for strategy,s in [('source',chosen),('geometry',fixed)]:
                y=pred(c,s,t)
                a=max(x for x in [0]+list(s) if x<t); b=min(x for x in s if x>t)
                ya=0 if a==0 else c[a]
                assert abs(y-(ya+(c[b]-ya)*(t-a)/(b-a)))<1e-9
                rows.append(dict(group=group,adc=adc,dose=dose,budget=k,test_p=t,strategy=strategy,panel=';'.join(map(str,s)),actual=c[t],prediction=y,error=abs(y-c[t])))
summary=[]
for g,k in sorted({(r['group'],r['budget']) for r in rows}):
    a=[r for r in rows if r['group']==g and r['budget']==k and r['strategy']=='source']
    b=[r for r in rows if r['group']==g and r['budget']==k and r['strategy']=='geometry']
    assert [(r['adc'],r['dose'],r['test_p']) for r in a]==[(r['adc'],r['dose'],r['test_p']) for r in b]
    summary.append(dict(group=g,budget=k,tasks=len(a),source_MAE=mean(r['error'] for r in a),geometry_MAE=mean(r['error'] for r in b),source_wins=sum(x['error']<y['error']-1e-9 for x,y in zip(a,b)),ties=sum(abs(x['error']-y['error'])<1e-9 for x,y in zip(a,b)),source_pass10=sum(r['error']<=10 for r in a),geometry_pass10=sum(r['error']<=10 for r in b)))
for name,data in [('stratified_predictions.csv',rows),('stratified_summary.csv',summary)]:
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(H/'stratified_audit.json').write_text(json.dumps(dict(curves=len(C),studies=2,excluded_curves=0,predictions=len(rows),checks='paired targets; excluded target ADC; sentinel absent from source ranking; independent interpolation arithmetic passed',independent_validation=False,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2),encoding='utf8')
print(json.dumps(summary,indent=2))
