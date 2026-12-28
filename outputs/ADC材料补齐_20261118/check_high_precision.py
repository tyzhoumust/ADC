import csv,json
from pathlib import Path
O=Path('outputs/ADC高精度配对复核_20261206')
r=list(csv.DictReader((O/'预算风险.csv').open(encoding='utf-8-sig')))
lookup={(x['adc'],x['order'],int(x['budget']),x['model']):x for x in r}
mx=0
for x in r:
 b=lookup[(x['adc'],x['order'],18,'triangular')]
 mx=max(mx,abs(float(x['paired_MSE_vs_full'])-(float(x['future_mean_RMSE'])**2-float(b['future_mean_RMSE'])**2)))
 assert float(x['paired_MC_SE'])>=0
 if x['model']=='triangular' and int(x['budget'])==18:assert float(x['paired_MC_SE'])==0 and float(x['paired_MSE_vs_full'])==0
assert mx<1e-8
checks=json.loads((O/'checks.json').read_text());checks.update(paired_MSE_identity_maxdiff=mx,reference_self_difference_zero=True,draws=20000,scenario_count=1)
(O/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(checks)
