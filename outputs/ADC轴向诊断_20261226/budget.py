from pathlib import Path
import numpy as np,csv
O=Path(__file__).resolve().parent
g=[r for r in csv.DictReader((O/'stress.csv').open(encoding='utf-8-sig')) if r['rho']=='0']
assert len(g)==4000
with (O/'budget.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['adc','budget','control','mix','variance','adjusted','vs_best_fixed'])
 for a in ['OBI-992','Dato-DXd','all']:
  for b in ['all']+list(map(str,range(8,18))):
   h=[r for r in g if (a=='all' or r['adc']==a) and (b=='all' or r['b']==b)]
   m=[np.sqrt(np.mean([float(r[k]) for r in h])) for k in ['ctrl','mix','rule','adj']]
   w.writerow([a,b,*m,m[2]-min(m[:2])])
   if a=='all' or b=='all':print(a,b,*[round(x,4) for x in m])
