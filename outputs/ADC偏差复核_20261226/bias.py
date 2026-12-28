import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,csv,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
O=R/'ADC偏差复核_20261226';O.mkdir(exist_ok=True)
p=json.loads((R/'ADC逐步测量试点_20261214/protocol.json').read_text(encoding='utf8'))
rows=list(csv.DictReader((R/'ADC测量预算分配_20261129/输入条件与用途.csv').open(encoding='utf-8-sig')))
T=np.array(p['test']);c=T//6*6;B=2000
assert list(T)==[8,9,10,14,15,16]
def write(name,a):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
out=[];summary=[];pts=[];contrast=[]
def W(ids,target,alpha,se):
 a=X[ids];sd=a.std(0);sd[sd<1e-12]=1
 f=lambda u:np.column_stack([np.ones(len(u)),(u-a.mean(0))/sd])
 U=f(a);w=np.maximum(se,1.)**-2;w/=w.mean()
 return f(X[target])@np.linalg.solve((U.T*w)@U+np.diag([0]+[alpha]*5),U.T*w)
def fit(ids):
 A=Y[:,ids];n=len(ids);loss=[];pred=[];noise=[]
 for alpha in p['alphas']:
  h=-np.eye(n)
  for j in range(n):
   t=np.delete(ids,j);h[j,np.arange(n)!=j]=W(t,[ids[j]],alpha,s[t])[0]
  noise.append(((h**2)@(s[ids]**2+4/3)).mean());loss.append(((A@h.T)**2).mean(1));pred.append(A@W(ids,T,alpha,s[ids]).T)
 best=np.argmin(loss,axis=0)
 return np.array(pred)[best,np.arange(B)],best,np.maximum(0,np.min(loss,axis=0)-np.array(noise)[best])
def planning_var(ids,se):
 return np.array([((W(ids,T,a,se)**2)@(se**2+4/3)).mean() for a in p['alphas']])
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 rr=[r for r in rows if r['adc']==adc];assert [int(r['bar_index']) for r in rr]==list(range(24))
 mu,s,d,q=np.array([[float(r[k]) for r in rr] for k in ['mean','SEM','dose_nM','positive_pct']])
 x=np.log10(d/.5);z=(q-20)/60;X=np.column_stack([x,z,x*x,x*z,z*z])
 rng=np.random.default_rng(231226+ai);Y=mu+rng.normal(size=(B,24))*s+rng.uniform(-2,2,(B,24))
 j=c[np.argmax(s[c])];v=s[c]**2+4/3
 for b in [8,12,17]:
  for key,order in p['orders'].items():
   if not key.startswith('random'):continue
   ids=np.array(p['initial'][4:]+order[:b-8]);k=order[b-8];aug=np.r_[ids,k]
   assert len(set(aug))==b-3 and not set(aug)&set(T) and all(q[aug]>0)
   pre,best,excess=fit(ids)
   score=(planning_var(ids,s[ids])-planning_var(aug,np.r_[s[ids],np.median(s[ids])]))[best]
   post,_,_=fit(aug)
   def contrast_mse(pred):
    e=(pred-mu[T]).reshape(B,2,3)
    return np.mean((e[:,:,[0,0,1]]-e[:,:,[1,2,2]])**2)
   contrast.append(dict(adc=adc,b=b,order=key,before=contrast_mse(pre),mix=contrast_mse(post)))
   for rho in [0,.5,1]:
    gain=(c==j)*s[j]**2*(1-rho)/2
    pick=(gain.mean()>score)[:,None]
    adj=(gain.mean()>score+excess/(len(ids)+1))[:,None]
    base=(pre-mu[T])**2+v;ctrl=base-gain;mix=(post-mu[T])**2+v
    risks=dict(base=base,ctrl=ctrl,mix=mix,adjusted=np.where(adj,ctrl,mix),rule=np.where(pick,ctrl,mix))
    record=dict(adc=adc,b=b,rho=rho,order=key,ctrl_d=d[j],new_d=d[k],new_p=q[k],adj_ctrl_rate=adj.mean(),ctrl_rate=pick.mean())
    out.append(dict(**record,**{n:a.mean() for n,a in risks.items()}))
    if rho==0:
     for l,i in enumerate(T):
      pts.append(dict(**record,dose=d[i],p=q[i],proxy=mu[c[l]]-mu[i],pre_pred=mu[c[l]]-pre[:,l].mean(),mix_pred=mu[c[l]]-post[:,l].mean(),**{n:np.sqrt(a[:,l].mean()) for n,a in risks.items()}))
  for rho in [0,.5,1]:
   group=[r for r in out if (r['adc'],r['b'],r['rho'])==(adc,b,rho)];assert len(group)==20
   rm={n:np.sqrt(np.mean([r[n] for r in group])) for n in risks}
   assert np.isclose(rm['base']**2-rm['ctrl']**2,s[j]**2*(1-rho)/4)
   summary.append(dict(adc=adc,b=b,rho=rho,**rm,adj_rate=np.mean([r["adj_ctrl_rate"] for r in group]),future_adj=np.sqrt(rm["adjusted"]**2+np.mean(s[c]**2+s[T]**2)),ctrl_wins=sum(r['ctrl']<r['mix'] for r in group),ctrl_rate=np.mean([r['ctrl_rate'] for r in group]),future_ctrl=np.sqrt(rm['ctrl']**2+np.mean(s[c]**2+s[T]**2)),future_mix=np.sqrt(rm['mix']**2+np.mean(s[c]**2+s[T]**2))))
   print(adc,b,rho,*[round(t,3) for t in rm.values()],summary[-1]['ctrl_wins'],round(summary[-1]['ctrl_rate'],2),d[j])
write('summary_RMSE.csv',summary);write('orders_MSE.csv',out);write('points_RMSE.csv',pts)

write("contrast_MSE.csv",contrast)
for adc in ["OBI-992","Dato-DXd"]:
 for b in [8,12,17]:
  print(adc,b,*[np.sqrt(np.mean([r[k] for r in contrast if r["adc"]==adc and r["b"]==b])) for k in ["before","mix"]])


