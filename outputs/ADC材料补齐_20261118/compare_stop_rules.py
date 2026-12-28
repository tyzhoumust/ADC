import csv,json
from pathlib import Path
R=Path(__file__).resolve().parents[2]/'outputs'
A=R/'ADC逐步测量误停核验_20261214';B=R/'ADC保守停止试点_20261214'
read=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
key=lambda r:tuple(r[x] for x in ['adc','draw','strategy','model'])
old={key(r):r for r in read(A/'noise_stop_results.csv')};new={key(r):r for r in read(B/'noise_stop_results.csv')}
op={key(r):json.loads(r['path']) for r in read(A/'noise_measurement_paths.csv')};np={key(r):json.loads(r['path']) for r in read(B/'noise_measurement_paths.csv')}
assert old.keys()==new.keys()==op.keys()==np.keys()
rows=[]
for k,r in new.items():
 o=old[k];assert int(r['budget'])>=int(o['budget'])
 assert np[k][:len(op[k])]==op[k], 'Acquisition prefix changed between stopping rules'
 rows.append(dict(adc=k[0],draw=k[1],strategy=k[2],model=k[3],old_budget=o['budget'],new_budget=r['budget'],added_budget=int(r['budget'])-int(o['budget']),old_triggered=o['triggered'],new_triggered=r['triggered'],old_misstop=o['misstop'],new_misstop=r['misstop'],MSE_change=float(r['mean_proxy_MSE'])-float(o['mean_proxy_MSE'])))
with (B/'paired_rule_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(B/'paired_checks.json').write_text(json.dumps(dict(pairs=len(rows),same_draw_keys=True,identical_acquisition_prefixes=True,conservative_never_stops_earlier=True)),encoding='utf-8')
print('Paired checks passed:',len(rows))
