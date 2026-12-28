import csv,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC逐条件少测验证_20261123'
def read(p):return list(csv.DictReader((R/p).open(encoding='utf-8-sig')))
raw=read('outputs/图中数值提取_Li_ABL206_20261029/Li_Fig4A-C_means_and_SEM.csv');plans=read('outputs/ADC固定面板协议验证_20261117/plans.csv')
rng=np.random.default_rng(20261124);B=20000;rows=[]
for adc in ['OBI-992','Dato-DXd']:
 for dose in [.5,1,2,5]:
  rs=sorted([r for r in raw if r['adc']==adc and float(r['dose_nM'])==dose],key=lambda r:float(r['target_positive_pct']))
  x=np.array([float(r['target_positive_pct']) for r in rs]);mu=np.array([float(r['mean_pct']) for r in rs]);sem=np.array([float(r['error_pct']) for r in rs])
  D=np.zeros((6,6))
  for j in range(1,6):D[j,0]=1;D[j,j]=-1
  for k in [2,3]:
   plan=next(r for r in plans if r['group']=='Li' and r['target_adc']==adc and int(r['budget'])==k)
   selected=[0]+[int(np.where(np.isclose(x,float(p)))[0][0]) for p in plan['geometry_panel'].split(';')];test=[j for j in range(1,6) if j not in selected]
   P=np.zeros((len(test),6));T=D[test]
   for n,j in enumerate(test):
    lo=max(i for i in selected if i<j);hi=min(i for i in selected if i>j);w=(x[j]-x[lo])/(x[hi]-x[lo]);P[n]=(1-w)*D[lo]+w*D[hi]
   A=P-T;bias=A@mu
   for rho in [-.15,0,.5]:
    for digit in [0,2]:
     corr=np.full((6,6),rho);np.fill_diagonal(corr,1);cov=corr*np.outer(sem,sem)+np.eye(6)*digit**2/3
     e=rng.multivariate_normal(np.zeros(6),corr*np.outer(sem,sem),B)+rng.uniform(-digit,digit,(B,6))
     ep=e@P.T;et=e@T.T;both=ep-et
     vp=np.diag(P@cov@P.T);vt=np.diag(T@cov@T.T);cross=np.diag(P@cov@T.T);v=np.diag(A@cov@A.T)
     assert np.allclose(v,vp+vt-2*cross)
     expected=np.mean(bias**2+v);empirical=np.mean((bias+both)**2)
     assert np.isclose(expected,empirical,rtol=.08,atol=.3)
     def passed(z):return float(np.mean(np.max(abs(z),axis=1)<=10))
     rows.append(dict(adc=adc,dose=dose,budget=k,rho=rho,digit=digit,nominal_worst=float(max(abs(bias))),bias_mse=float(np.mean(bias**2)),prediction_variance=float(vp.mean()),heldout_variance=float(vt.mean()),covariance_correction=float((-2*cross).mean()),noise_mse=float(v.mean()),expected_mse=float(expected),noise_share=float(v.mean()/expected),input_only_pass=passed(bias+ep),heldout_only_pass=passed(bias-et),joint_pass=passed(bias+both),zero_bias_joint_pass=passed(both)))
summary=[]
for adc in ['OBI-992','Dato-DXd']:
 for dose in [.5,1,2,5]:
  for k in [2,3]:
   rr=[r for r in rows if r['adc']==adc and r['dose']==dose and r['budget']==k];base=next(r for r in rr if r['rho']==0 and r['digit']==2)
   summary.append(dict(adc=adc,dose=dose,budget=k,nominal_worst=base['nominal_worst'],noise_share=base['noise_share'],input_only_pass=base['input_only_pass'],heldout_only_pass=base['heldout_only_pass'],joint_pass=base['joint_pass'],zero_bias_min=min(r['zero_bias_joint_pass'] for r in rr),joint_min=min(r['joint_pass'] for r in rr)))
(O/'误差分解明细.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'误差分解汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
