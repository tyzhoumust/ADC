from pathlib import Path
import csv,numpy as np
O=Path(__file__).resolve().parent
P=O.parent/'ADC追加测量_20261223'
def read(f):
 with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
new=read(O/'summary_RMSE.csv');old=read(P/'summary_RMSE.csv')
assert len(new)==len(old)==18
for x,y in zip(new,old):
 assert all(x[k]==v for k,v in y.items())
 if x['rho']=='0': print(x['adc'],x['b'],x['adj_rate'],x['future_adj'])
for rho in ['0','0.5','1']:
 print(rho,[round(np.sqrt(np.mean([float(x[k])**2 for x in new if x['rho']==rho])),3) for k in ['ctrl','mix','rule','adjusted']])
# PDF clip at x0=1520,1710,2100 y0=2130 zoom 5. tick distance 506 px per unit.
data={
'T-DM1':([66,71,81,120,59,113,322,481],[80,92,83,110,44,170,334,493],[37,104,78,95,96,186,356,502],[105,93,80,86,105,153,375,507]),
'T-DXd':([116,91,137,132,87,147,164,287],[150,106,182,164,180,136,177,329],[167,194,214,199,214,214,244,365],[182,232,271,307,283,300,317,407]),
'T-MMAF':([212,239,237,304,230,206,246,525],[194,229,235,298,268,280,263,531],[229,276,257,319,280,305,300,530],[226,297,289,334,282,313,300,533])}
out=[]
for name,ys in data.items():
 a,b,t,h=np.array(ys)
 for i in range(8):
  if name=='T-DXd' and i<7:flag='clear_red'
  else:flag='overlap_possible'
  out.append([name,i+1,a[i],b[i],t[i],h[i],(t[i]-a[i])*100/506,((b[i]+h[i])/2-a[i])*100/506,flag])
for r in read(P/'prism_check.csv'):
 out.append(['T-MMAE',int(r['dose_rank']),*[float(r[k]) for k in ['mono_y','ratio15_y','ratio12_y','ratio11_y','delta_pp','pred_pp']], 'overlap_possible' if int(r['dose_rank'])>6 else 'clear_red'])
with (O/'prism32.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow('adc rank mono_y y15 y12 y11 proxy prediction flag error'.split())
 for r in out:w.writerow(r+[r[7]-r[6]])
for name in list(data)+['T-MMAE']:
 a=np.array([[r[6],r[7]] for r in out if r[0]==name]);e=a[:,1]-a[:,0]
 print(name,'RMSE MAE bias zeroRMSE',np.mean(e**2)**.5,np.mean(abs(e)),e.mean(),np.mean(a[:,0]**2)**.5)
