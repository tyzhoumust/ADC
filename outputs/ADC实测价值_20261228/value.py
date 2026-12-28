from pathlib import Path
O0=Path(__file__).parent
src2=(O0.parent/'ADC连续回放_20261226/replay.py').read_text(encoding='utf-8-sig').replace("replace('ADC偏差复核_20261226','ADC连续回放_20261226')","replace('ADC偏差复核_20261226','ADC实测价值_20261228')")
exec(src2.split('for ai,adc in enumerate')[0])
import pandas as pd
B=2000
M=np.where(np.arange(24)%6!=0)[0];C=M//6*6;J=np.where(np.isin(M,T))[0]
fixed=[];A=[];D=[];P=[];G=[]
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 exec('if True:\n'+src2.split("enumerate(['OBI-992','Dato-DXd']):\n")[1].split(' cache={}')[0].replace('261226+ai','281226+ai'))
 rng=np.random.default_rng(39812+ai)
 signal=mu[C]-mu[M];eps=Y-mu
 # independent validation readings are fresh group means, not digitised
 fresh=rng.normal(size=(B,24))*s
 future=signal+fresh[:,C]-fresh[:,M]
 for rho in [0,.5]:

  # paired first measurement, digitisation shared by first and repeated read
  Y=mu+eps
  # regenerate controls only; use common draws for both rho
  crng=np.random.default_rng(48211+ai);e=crng.normal(size=(B,24));digit=crng.uniform(-2,2,(B,24));e2=crng.normal(size=(B,24))
  Y[:,::6]=(mu+e*s+digit)[:,::6]
  repeat=mu+digit+s*((1+rho)*e+np.sqrt(1-rho*rho)*e2)/2
  direct=Y[:,C]-Y[:,M]
  if rho==0:
   for threshold in [20,30,40]:
    for minimum in [20,33.3,50,66.7]:
     take=q[M]>=minimum;pos=signal>=threshold
     fixed.append([adc,threshold,minimum,4+take.sum(),pos.sum(),(~take&pos).sum(),np.mean((~take&pos&(direct>=threshold)).any(1))])
  cache={}
  def state(idx):
   if idx not in cache:
    ids=np.array(idx);_,best,_=fit(ids)
    pred=np.empty((B,len(M)))
    for h,alpha in enumerate(p['alphas']):
     m=best==h
     if m.any():pred[m]=Y[m][:,ids]@W(ids,M,alpha,s[ids]).T
    cache[idx]=(pred,best,planning_var(ids,s[ids]),{})
   return cache[idx]
  def assess(name,b,states):
   pred=np.empty_like(direct);actual=np.empty_like(direct);measured=np.zeros_like(direct,dtype=bool)
   assert np.array_equal(np.sort(np.concatenate(list(states.values()))),np.arange(B))
   for u,dr in states.items():
    idx=tuple(sorted(init+tuple(i for i in u if i in pool)))
    assert not set(idx)&set(T) and len(set(u))==len(u)==b-8
    base=np.where(np.isin(C,u),repeat[dr][:,C],Y[dr][:,C])
    actual[dr]=base-Y[dr][:,M];measured[dr]=np.isin(M,idx)
    pred[dr]=base-state(idx)[0][dr]
   assert not measured[:,J].any()
   p6=pred[:,J];truth=signal[J]
   rms=lambda a:np.sqrt(np.mean(a*a))
   for tag,arr in [(name,p6)]+([('direct',direct[:,J]),('direct_repeat',(repeat[:,C]-Y[:,M])[:,J])] if name=='full' else []):
    A.append([adc,rho,b,tag,rms(arr-truth),rms(arr-future[:,J]),np.mean(abs(arr-truth)>10),np.mean(np.max(abs(arr-truth),axis=1)>10)])
   for j,i in enumerate(T):
    P.append([adc,rho,b,name,d[i],q[i],truth[j],p6[:,j].mean(),rms(p6[:,j]-truth[j]),np.hypot(s[i],s[i//6*6]),np.mean(p6[:,j]>=30)])
   for cut in [20,30,40]:
    pos=signal>=cut;det=direct>=cut;truth6=pos[J];est=p6>=cut
    # detect transition between adjacent held ratios at a common dose
    boundary=lambda a:np.diff(a.reshape(-1,2,3).astype(int),axis=2)!=0
    edge=boundary(truth6);hit=boundary(est)
    G.append([adc,rho,b,name,cut,truth6.sum(),np.mean(~est[:,truth6]),np.mean(est[:,~truth6]),np.mean((~est&truth6).any(1)),edge.sum(),np.mean((edge!=hit).any((1,2))),np.mean((edge!=boundary(det[:,J])).any((1,2)))])
    for margin in [0,10,20,30,1000]:
     verify=(~measured)&(pred>=cut-margin)
     final=(measured|verify)&(actual>=cut)
     cost=b+verify.sum(1)
     additional=(det&pos&~final).any(1)
     D.append([adc,rho,b,name,cut,margin,cost.mean(),np.mean(cost<24),np.mean((~final&pos).any(1)),np.mean((~det&pos).any(1)),np.mean(additional),np.mean((~final&pos).sum(1)),np.mean((final&~pos).sum(1)),np.mean((~(measured|verify)&pos).any(1)),np.mean((~(measured|verify)&pos&(actual>=cut)).any(1)),np.mean(verify.sum(1)),np.mean(b-4-measured.sum(1))])
  for method,seq in [('geometry',geom),('control_geometry',tuple(ct)+geom),('ALC',planned(True,rho)),('random',None),('full',None)]:
   states={():np.arange(B)}
   for step in range(11):
    if step in [4,7,10]:assess(method,step+8,states)
    if step==10:break
    if method=='random':
     r=np.random.default_rng(409);states={}
     for h,path in enumerate(paths):
      u=list(path)
      for k in ct:u.insert(int(r.integers(len(u)+1)),k)
      key=tuple(sorted(u[:step+1]));states.setdefault(key,[]).extend(range(h,B,200))
     states={k:np.array(vv) for k,vv in states.items()}
    elif method!='full':states={tuple(seq[:step+1]):np.arange(B)}
    else:
     nxt={}
     for u,dr in states.items():
      idx=tuple(sorted(init+tuple(i for i in u if i in pool)))
      _,best,var,scores=state(idx);cand=sorted(set(pool+ct)-set(u))
      for k in cand:
       if k in pool and k not in scores:scores[k]=var-planning_var(np.array(idx+(k,)),np.r_[s[list(idx)],np.median(s[list(idx)])])
      values=np.array([scores[k] if k in pool else np.full(len(var),s[k]**2*(1-rho)/4) for k in cand])
      chosen=np.array(cand)[np.argmax(values,axis=0)[best[dr]]]
      for k in np.unique(chosen):nxt.setdefault(tuple(sorted(u+(int(k),))),[]).append(dr[chosen==k])
     states={k:np.concatenate(vv) for k,vv in nxt.items()}
  print(adc,rho,flush=True)
pd.DataFrame(fixed,columns='adc threshold minimum cost hits skipped missed_vs_all'.split()).to_csv(O/'simple.csv',index=False)
for n,x,cols in [('precision',A,'RMSE future_RMSE gt10 any_gt10'),('points',P,'dose pct proxy predicted RMSE SEM_delta P_ge30'),('region',G,'cut n_pos FNR FPR any_miss n_edges edge_error direct_edge_error'),('value',D,'cut margin cost less24 miss direct_miss extra_miss mean_FN mean_FP skipped_hit same_ctrl_loss confirm repeats')]:
 df=pd.DataFrame(x,columns=('adc rho b method '+cols).split());df.to_csv(O/(n+'.csv'),index=False)
 if n=='value':
  assert np.allclose(df.query('margin==1000').cost,24+df.query('margin==1000').repeats)
  df['pass5']=(df.extra_miss<=.05)&(df.cost<24)
  print(df.query("rho==0 and cut==30 and b==12 and margin in [0,10,20]").loc[:,['adc','method','margin','cost','miss','direct_miss','extra_miss','skipped_hit']].round(3).to_string(index=False))
