"""Conditional SEM/covariance/digitization sensitivity, NOT confidence intervals."""
import csv,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
src=H.parent/'图中数值提取_Li_ABL206_20261029/Li_Fig4A-C_means_and_SEM.csv'
raw=list(csv.DictReader(src.open(encoding='utf-8-sig')))
plans=[r for r in csv.DictReader((H/'plans.csv').open(encoding='utf-8-sig')) if r['group']=='Li']
curves={}
for r in raw:
    if r['adc'] in ('OBI-992','Dato-DXd') and float(r['dose_nM'])>0:
        curves.setdefault((r['adc'],float(r['dose_nM'])),[]).append(r)
assert len(curves)==8
rng=np.random.default_rng(20261117); B=5000; result=[]
for rho in (-0.15,0,0.5):
  for digit in (0,2):
    samples={}
    for key,rs in curves.items():
        rs=sorted(rs,key=lambda r:float(r['target_positive_pct']))
        grid=np.array([float(r['target_positive_pct']) for r in rs]); mu=np.array([float(r['mean_pct']) for r in rs]); sem=np.array([float(r['error_pct']) for r in rs])
        assert len(mu)==6 and grid[0]==0
        corr=np.full((6,6),rho);np.fill_diagonal(corr,1)
        cov=corr*np.outer(sem,sem)
        assert np.linalg.eigvalsh(cov).min()>-1e-8
        z=rng.multivariate_normal(mu,cov,size=B)+rng.uniform(-digit,digit,(B,6))
        d=z[:,[0]]-z[:,1:] # same baseline draw used at every ratio
        samples[key]=(grid[1:],d)
        # Analytic difference variance under assumed normalized-mean covariance.
        expected=sem[0]**2+sem[1:]**2-2*rho*sem[0]*sem[1:]+2*digit**2/3
        assert np.allclose(d.var(axis=0),expected,rtol=.12,atol=.2)
    for k in (2,3):
        losses={s:[] for s in ('shared','geometry')}; worst={s:[] for s in losses}
        for key,(grid,d) in samples.items():
            plan=next(r for r in plans if r['target_adc']==key[0] and int(r['budget'])==k)
            for s in losses:
                panel=list(map(float,plan[s+'_panel'].split(';')))
                selected=[int(np.where(np.isclose(grid,p))[0][0]) for p in panel]
                errs=[]
                for j,t in enumerate(grid):
                    if j in selected:continue
                    knots=[0]+panel; a=max(x for x in knots if x<t); b=min(x for x in knots if x>t)
                    ya=0 if a==0 else d[:,int(np.where(np.isclose(grid,a))[0][0])]
                    yb=d[:,int(np.where(np.isclose(grid,b))[0][0])]
                    errs.append(abs(ya+(yb-ya)*(t-a)/(b-a)-d[:,j]))
                losses[s].append(np.mean(errs,axis=0));worst[s].append(np.max(errs,axis=0))
        a=np.mean(losses['shared'],axis=0);b=np.mean(losses['geometry'],axis=0)
        for s,v in [('shared',a),('geometry',b)]:
            result.append(dict(rho=rho,digitization_halfwidth_pp=digit,budget=k,strategy=s,MAE_median=float(np.median(v)),sensitivity_q025=float(np.quantile(v,.025)),sensitivity_q975=float(np.quantile(v,.975)),mean_fraction_curves_all_points_le10=float(np.mean(np.array(worst[s])<=10)),source_better_fraction=float(np.mean(a<b-1e-9))))
with (H/'measurement_sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
(H/'measurement_audit.json').write_text(json.dumps(dict(draws_per_scenario=B,seed=20261117,scenarios=6,curves=8,shared_baseline=True,variance_check='passed',type='conditional sensitivity only; not CI',panel_reselected=False,Khera='not run: SEM and covariance unconfirmed'),indent=2),encoding='utf8')
print(json.dumps(result,indent=2))
