from pathlib import Path
exec(Path(__file__).with_name('run.py').read_text(encoding='utf-8-sig').split('axis=[]')[0])
import openpyxl
w=openpyxl.load_workbook(next(O.glob('*58266*.xlsx')),data_only=True)
raw=[]
for sheet,head,ii in [('Fig. 1',27,[28,29]),('Fig. 1',38,[39]),('Suppl Fig. 2',3,[4,5]),('Suppl Fig. 2',9,[10,11])]:
 a=w[sheet]
 for i in ii:
  for j in [2,5,8]:
   cells=[a.cell(i,k) for k in range(j,j+3) if a.cell(i,k).value is not None]
   for u in cells:raw.append(dict(sheet=sheet,cell=u.coordinate,group=a.cell(head,1).value,day=a.cell(i,1).value,treatment=a.cell(head,j).value,readout=u.value,flag='duplicate_check' if i in (5,11) else 'auxiliary'))
assert all(w['Suppl Fig. 2'].cell(5,k).value==w['Suppl Fig. 2'].cell(11,k).value for k in (2,3,5,6,8,9))
write('source51.csv',raw)
print(len(raw),[u for u in raw if u['cell'] in ['E29','F29','G29']])
B=500
orders=[];used=set(tuple(v) for v in p['orders'].values())
for rnd in range(10):
 rg=np.random.default_rng(26122600+rnd)
 for h in range(20):
  while True:
   path=tuple(map(int,rg.permutation(p['orders']['previous'])))
   if path not in used:break
  used.add(path);orders.append(path)
write('new_orders.csv',[dict(run=i//20,order=i,seq=str(path)) for i,path in enumerate(orders)])
results=[]
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 exec('if True:\n'+src.split("enumerate(['OBI-992','Dato-DXd']):\n")[1].split(' for b in')[0].replace('231226+ai','261226+ai'))
 cache={}
 def step(idx):
  if idx not in cache:
   ids=np.array(idx);pre,best,ex=fit(ids)
   cache[idx]=(((pre-mu[T])**2).mean(1)+v.mean(),best,ex,planning_var(ids,s[ids]))
  return cache[idx]
 for h,path in enumerate(orders):
  for b,k in enumerate(path,8):
   idx=tuple(sorted(p['initial'][4:]+list(path[:b-8])))
   assert k not in idx and not set(idx+(k,))&set(T)
   base,best,ex,var=step(idx)
   score=(var-planning_var(np.array(idx+(k,)),np.r_[s[list(idx)],np.median(s[list(idx)])]))[best]
   adj=score+ex/(len(idx)+1)
   post=step(tuple(sorted(idx+(k,))))[0]
   for rho in [0,.5,1]:
    gain=s[j]**2*(1-rho)/4
    ctrl=base-gain
    results.append(dict(adc=adc,run=h//20,order=h,b=b,rho=rho,idx=str(idx),k=k,actual=(base-post).mean(),expect=score.mean(),corrected=adj.mean(),ctrl_gain=gain,ctrl=ctrl.mean(),mix=post.mean(),rule=np.where(score>=gain,post,ctrl).mean(),adj=np.where(adj>=gain,post,ctrl).mean(),base=base.mean()))
write('stress.csv',results)
agg=[]
for rho in [0,.5,1]:
 for run in [-1]+list(range(10)):
  g=[r for r in results if r['rho']==rho and (run==-1 or r['run']==run)]
  for h in ([g,list({(r['adc'],r['idx'],r['k']):r for r in g}.values())] if run==-1 else [g]):
   rec=dict(rho=rho,run=run,N=len(h),**{m:np.sqrt(np.mean([r[m] for r in h])) for m in ['base','ctrl','mix','rule','adj']},**{m+'_hits':sum((r[m]>=r['ctrl_gain'])==(r['actual']>=r['ctrl_gain']) for r in h) for m in ['expect','corrected']},ctrl_hits=sum(r['actual']<r['ctrl_gain'] for r in h),sign=sum((r['expect']>0)==(r['actual']>0) for r in h))
   agg.append(rec)
   if run==-1:print(*[round(x,4) for x in rec.values()])
 print('wins both',sum(a['rule']<min(a['ctrl'],a['mix']) for a in agg if a['run']>=0 and a['rho']==rho))
write('rounds.csv',agg)
