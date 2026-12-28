from pathlib import Path
src=(Path(__file__).resolve().parents[1]/'ADC偏差复核_20261226/bias.py').read_text(encoding='utf-8-sig')
src=src.replace('ADC偏差复核_20261226','ADC轴向诊断_20261226')
exec(src.split('for ai,adc')[0])
axis=[];diag=[];panels=[]
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 exec('if True:\n'+src.split("enumerate(['OBI-992','Dato-DXd']):\n")[1].split(' for b in')[0])
 for i in T:
  for kind in ['ratio','dose','whole']:
   l,r=(i//6*6+1,i//6*6+5) if kind=='ratio' else (i%6,18+i%6)
   t=q if kind=='ratio' else x
   w=(t[i]-t[l])/(t[r]-t[l])
   assert 0<w<1 and not set([l,r])&set(T)
   a=np.zeros(24);a[l]=w-1;a[r]=-w
   if kind=='whole':a[0]=1-w;a[18]=w
   else:a[i//6*6]=1
   ref=mu[i//6*6]-mu[i];err=a@mu-ref
   var=(a*a)@(s*s+4/3)
   axis.append(dict(adc=adc,mode=kind,dose=d[i],pct=q[i],left=l,right=r,truth=ref,pred=a@mu,error=err,risk=err**2+var,future=err**2+var+s[i]**2+s[i//6*6]**2))
  # neither held mixture nor held control enters whole-dose predictions
 for mode,ids in [('ratio',[1,5,7,11,13,17,19,23])]+[('dose',[i for i in [1,2,3,4,5,19,20,21,22,23] if i%6!=skip]) for skip in (2,3,4)]:
  assert len(ids)==8 and not set(ids)&set(T)
  pred=fit(np.array(ids))[0]
  panels.append(dict(adc=adc,mode=mode,ids=str(ids),MSE=np.mean((pred-mu[T])**2+v)))
 for b in (8,12,17):
  for name,order in p['orders'].items():
   if not name.startswith('random'):continue
   ids=np.array(p['initial'][4:]+order[:b-8]);k=order[b-8];aug=np.r_[ids,k]
   assert not set(aug)&set(T)
   pre,best,excess=fit(ids)
   score=(planning_var(ids,s[ids])-planning_var(aug,np.r_[s[ids],np.median(s[ids])]))[best]
   control=s[j]**2/4
   post=fit(aug)[0]
   actual=((pre-mu[T])**2-(post-mu[T])**2).mean(1)
   for tag,z1 in [('variance',score),('adjusted',score+excess/(len(ids)+1))]:
    diag.append(dict(adc=adc,b=b,order=name,train=str(sorted(map(int,ids))),next=int(k),method=tag,forecast=z1.mean(),observed=actual.mean(),control=control,sign=int((z1.mean()>0)==(actual.mean()>0)),choice=int((z1.mean()>=control)==(actual.mean()>=control)),draw_choice=np.mean((z1>=control)==(actual>=control))))
 for mode in ['ratio','dose','whole']:
  g=[a for a in axis if a['adc']==adc and a['mode']==mode]
  print(adc,mode,*[round(np.sqrt(np.mean([a[k]**(2 if k=='error' else 1) for a in g])),3) for k in ['error','risk','future']],np.sqrt(np.mean([r['MSE'] for r in panels if r['adc']==adc and r['mode']==mode])) if mode!='whole' else '')
write('axis.csv',axis);write('diagnosis.csv',diag);write('panels.csv',panels)
ref=list(csv.DictReader((R/'ADC偏差复核_20261226/orders_MSE.csv').open(encoding='utf-8-sig')))
for r in diag:
 a,=[a for a in ref if a['adc']==r['adc'] and a['order']==r['order'] and int(a['b'])==r['b'] and float(a['rho'])==0]
 assert np.isclose(r['observed'],float(a['base'])-float(a['mix']))
for tag in ['variance','adjusted']:
 g=[r for r in diag if r['method']==tag]
 for h in [g,list({(r['adc'],r['train'],r['next']):r for r in g}.values())]:
  print(tag,len(h),sum(r['sign'] for r in h),sum(r['choice'] for r in h),sum(r['observed']<r['control'] for r in h),sum(r['observed']>0 for r in h),np.mean([r['draw_choice'] for r in h]))
 for b in [8,12,17]:
  h=[r for r in g if r['b']==b]
  print(b,sum(r['choice'] for r in h),*[round(np.mean([r[k] for r in h]),2) for k in ['forecast','observed']])
