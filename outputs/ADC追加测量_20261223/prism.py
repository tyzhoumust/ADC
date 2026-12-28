import numpy as np,csv
from pathlib import Path
# PRISM 2023 HCC1806 T-MMAE, mmae.png. Y=0 at 547, 1.2 at 62.
a,b,t,h=np.array([[169,176,169,227,264,368,466,516],[253,289,291,328,424,465,494,518],[378,395,422,451,466,486,503,520],[456,469,482,485,500,501,508,522]],float)
scale=120/485
actual=(t-a)*scale
pred=((b+h)/2-a)*scale
err=pred-actual
with Path(__file__).with_name('prism_check.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('dose_rank mono_y ratio15_y ratio12_y ratio11_y delta_pp pred_pp error_pp'.split())
 w.writerows(zip(range(1,9),a,b,t,h,actual,pred,err))
for n in [8,6]:
 print(n,np.sqrt(np.mean(err[:n]**2)),np.mean(abs(err[:n])),np.mean(err[:n]))
print(actual,pred)
