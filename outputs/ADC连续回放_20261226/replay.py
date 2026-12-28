from pathlib import Path
import ast
src=(Path(__file__).resolve().parents[1]/'ADC偏差复核_20261226/bias.py').read_text(encoding='utf-8-sig').replace('ADC偏差复核_20261226','ADC连续回放_20261226')
exec(src.split('for ai,adc')[0])
B=500
paths=[ast.literal_eval(r['seq']) for r in csv.DictReader((R/'ADC轴向诊断_20261226/new_orders.csv').open(encoding='utf-8-sig'))]
assert len(set(paths))==200
init=tuple(p['initial'][4:]);pool=sorted(paths[0]);assert all(sorted(u)==pool for u in paths)
assert len(set(pool+list(init)+list(T)+[0,6,12,18]))==24
res=[];trace=[];points=[]
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 exec('if True:\n'+src.split("enumerate(['OBI-992','Dato-DXd']):\n")[1].split(' for b in')[0].replace('231226+ai','261226+ai'))
 ct=sorted([6,12],key=lambda h:-s[h])
 Z=np.c_[x,z];dist=((Z[:,None]-Z[None,:])**2).sum(2)
 K=25**2*np.exp(-dist/(2*.5**2))
 def planned(alc,rho):
  ids=list(init);seq=[];cs=ct.copy() if alc else []
  for step in range(10):
   cand=[h for h in pool if h not in ids]
   if alc:
    V=K-K[:,ids]@np.linalg.solve(K[np.ix_(ids,ids)]+np.diag(s[ids]**2+4/3),K[ids,:])
    gain=lambda h:np.mean(V[T,h]**2)/(V[h,h]+np.median(s[ids])**2+4/3) if h in cand else s[h]**2*(1-rho)/4
    k=max(cand+cs,key=gain)
   else:k=max(cand,key=lambda h:dist[h,ids].min())
   seq.append(k)
   if k in cs:cs.remove(k)
   else:ids.append(k)
  return tuple(seq)
 geom=planned(False,0)
 cache={}
 def state(idx):
  if idx not in cache:
   ids=np.array(idx);pred,best,_=fit(ids)
   cache[idx]=((pred-mu[T])**2,best,planning_var(ids,s[ids]),{})
  return cache[idx]
 def replay(seq,method,rho,order):
  # vectorised over draws, group by number of controls already repeated
  auto=method=='variance'
  nc=np.zeros(B,int);seq=tuple(seq)
  for step in range(11):
   loss=np.zeros((B,6));new=np.full(B,-1);before=nc.copy()
   for n in np.unique(before):
    mask=before==n
    if auto: used=seq[:step-n];extra=ct[:n]
    else:used=[i for i in seq[:step] if i in pool];extra=[i for i in seq[:step] if i in ct]
    idx=tuple(sorted(init+tuple(used)))
    assert len(set(idx))+len(extra)==4+step and not set(idx)&set(T)
    err,best,var,scores=state(idx)
    loss[mask]=err[mask]+v-np.isin(c,extra)*s[c]**2*(1-rho)/2
    if step==10:continue
    if auto:
     k=seq[step-n];new[mask]=k
     if n<2:
      if k not in scores:scores[k]=var-planning_var(np.array(idx+(k,)),np.r_[s[list(idx)],np.median(s[list(idx)])])
      take=mask & (scores[k][best]<s[ct[n]]**2*(1-rho)/4)
      new[take]=ct[n];nc[take]+=1
    else:
     new[mask]=seq[step]
     if seq[step] in ct:nc[mask]+=1
   rec=dict(adc=adc,rho=rho,method=method,order=order,budget=step+8,repeats=before.mean(),mse=loss.mean())
   res.append(rec)
   if rho==0:
    points.append(dict(**rec,**{'mse_'+str(i):z0 for i,z0 in zip(T,loss.mean(0))}))
    if step<10:
     for k,num in zip(*np.unique(new,return_counts=True)):
      trace.append(dict(**rec,action='control' if k in ct else 'mixture',index=k,dose=d[k],pct=q[k],draws=num,first_draw=int(k==new[0])))
 for rho in (0,.5,1):
  for m,seq in [('geometry',geom),('control_geometry',tuple(ct)+geom),('ALC',planned(True,rho))]:
   replay(seq,m,rho,-1)
  for h,path in enumerate(paths):
   for m,seq in [('random',path),('control_first',tuple(ct)+path),('variance',path)]:
    replay(seq,m,rho,h)
 print(adc,len(cache),geom,planned(True,0),ct,flush=True)
write('raw.csv',res);write('actions.csv',trace);write('points.csv',points)
import pandas as pd
df=pd.DataFrame(res)
assert df.groupby(['adc','rho','method','order']).size().eq(11).all()
assert df[df.budget==8].groupby('adc').mse.std().max()<1e-9
g=df.groupby(['adc','rho','method','budget'])[['mse','repeats']].mean().reset_index()
g['rmse']=np.sqrt(g.mse);g['distinct']=g.budget-g.repeats
g.to_csv(O/'curve.csv',index=False)
h=[]
for (a,r,m),u in g.groupby(['adc','rho','method']):
 for t in [8,10,12]:
  hit=u.rmse<=t
  h.append(dict(adc=a,rho=r,method=m,target=t,first=u.budget[hit].min(),sustained=u.budget[hit.iloc[::-1].cummin().iloc[::-1]].min(),end=u.rmse.iloc[-1]))
pd.DataFrame(h).to_csv(O/'targets.csv',index=False)
for a in df.adc.unique():
 print(a,g[(g.adc==a)&(g.rho==0)].pivot(index='method',columns='budget',values='rmse').round(2).to_string())
print(g[g.budget==18].pivot(index=['adc','rho'],columns='method',values='rmse').round(3).to_string())
