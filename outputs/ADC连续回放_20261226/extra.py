from pathlib import Path
src2=Path(__file__).with_name("replay.py").read_text(encoding="utf-8-sig")
exec(src2.split(' for rho in (0,.5,1):')[0].split('for ai,adc in enumerate')[0])
import pandas as pd
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 exec('if True:\n'+src2.split("enumerate(['OBI-992','Dato-DXd']):\n")[1].split(' for rho in (0,.5,1):')[0])
 for rho in [0,.5,1]:
  for h,path in enumerate(paths):
   rng2=np.random.default_rng(2626000+h)
   seq=list(path)
   for k in ct:seq.insert(int(rng2.integers(len(seq)+1)),k)
   replay(tuple(seq),'uniform',rho,h)
  states={():np.arange(B)}
  for step in range(11):
   losses=np.zeros((B,6));ns=np.zeros(B);nxt={}
   for u,draw in states.items():
    idx=tuple(sorted(init+tuple(k for k in u if k in pool)))
    extra=[k for k in u if k in ct];ns[draw]=len(extra)
    err,best,var,scores=state(idx)
    losses[draw]=err[draw]+v-np.isin(c,extra)*s[c]**2*(1-rho)/2
    if step==10:continue
    cand=sorted(set(pool+ct)-set(u))
    for k in cand:
     if k in pool and k not in scores:
      scores[k]=var-planning_var(np.array(idx+(k,)),np.r_[s[list(idx)],np.median(s[list(idx)])])
    values=np.array([scores[k] if k in pool else np.full(len(var),s[k]**2*(1-rho)/4) for k in cand])
    choose=np.array(cand)[np.argmax(values,axis=0)[best[draw]]]
    for k in np.unique(choose):
     group=draw[choose==k];key=tuple(sorted(u+(int(k),)))
     nxt.setdefault(key,[]).append(group)
     if rho==0:trace.append(dict(adc=adc,rho=rho,method='full',order=-1,budget=8+step,repeats=len(extra),mse=losses[group].mean(),action='control' if k in ct else 'mixture',index=k,dose=d[k],pct=q[k],draws=len(group),first_draw=int(0 in group)))
   assert sum(map(len,states.values()))==B
   res.append(dict(adc=adc,rho=rho,method='full',order=-1,budget=step+8,repeats=ns.mean(),mse=losses.mean()))
   states={k:np.concatenate(vs) for k,vs in nxt.items()}
write('extra_actions.csv',trace);write('extra.csv',res)
df=pd.concat([pd.read_csv(O/'raw.csv'),pd.DataFrame(res)],ignore_index=True)
u=df.query("rho==0").pivot(index=['adc','order','budget'],columns='method',values='mse').dropna(subset=['variance','control_first'])
assert len(u)==4400 and np.allclose(u.variance,u.control_first)
exec("g=df.groupby"+src2.split("g=df.groupby")[1].replace("curve.csv","all_curve.csv").replace("targets.csv","all_targets.csv"))
