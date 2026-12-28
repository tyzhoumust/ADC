import csv,json
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC训练内选参比较_20261124'
rs=list(csv.DictReader((R/'outputs/ADC固定剂量_独立验证_20261031/Kopetz_target_negative_counts.csv').open(encoding='utf-8-sig')))
rs=[r for r in rs if r['source_sheet']=='Extended Data Figure 1']
def avg(p,t):
 a=[float(r['negative_cell_count']) for r in rs if float(r['p_positive_pct'])==p and r['treatment']==t];assert len(a)==2;return sum(a)/len(a)
p=750/1750*100;out=[]
for t in ['Precem-TcT','tusa.rav.a']:
 v0=100*avg(0,t)/avg(0,'untreated');vp=100*avg(p,t)/avg(p,'untreated')
 out.append(dict(treatment=t,dose_nM=1,time_h=144,p_pct=p,negative_only_relative_viability_pct=v0,mixed_negative_relative_viability_pct=vp,extra_response_pp=v0-vp,scope='same Extended Data Fig1; ratio of duplicate-well means; descriptive only',caveat='not independent biological replicates; same panel does not establish well pairing; total cell density differs; high-ratio Figure1b excluded'))
(O/'Kopetz同图局部计算.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
