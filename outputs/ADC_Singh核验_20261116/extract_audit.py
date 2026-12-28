"""Manual low-resolution figure picks; NOT eligible for confirmatory validation."""
from pathlib import Path
import csv,json,hashlib
H=Path(__file__).resolve().parent
old=H.parent/'ADC序贯选点试验_20261109'
# Original 600x540 image coordinates, not enlarged display coordinates.
# donor,p,x,x0,x500,y_control,y_treated,y_zero,y_200000
picks=[
('BT474',0,222.5,95,243,63,75,96,5),
('BT474',10,393,265,413,61,71,96,5),
('BT474',25,566,439,586,62,74,96,5),
('BT474',50,222,95,243,186,207,220,129),
('BT474',75,393.5,267,414,187,213,220,129),
('BT474',90,566.5,439,587,192,216,220,129),
('SKBR3',0,231,95,243,310,320,345,253),
('SKBR3',10,405,268,415,309,322,345,253),
('SKBR3',25,576,440,587,308,325,345,253),
('SKBR3',50,231,95,243,433,456,470,378),
('SKBR3',75,404,267,416,439,464,470,378),
('SKBR3',90,578,440,588,443,467,470,378)]
rows=[]
sha=hashlib.sha256((old/'Singh_Fig8.jpg').read_bytes()).hexdigest()
for donor,p,x,x0,x500,c,t,z,top in picks:
    # Axis origin is held fixed; this sensitivity does not include axis calibration error.
    v=(z-t)/(z-c)
    lo=(z-t-2)/(z-c+2); hi=(z-t+2)/(z-c-2)
    rows.append(dict(figure=8,donor=donor,p_positive_pct=p,dose_nM=500,x_pixel=x,x0_pixel=x0,x500_pixel=x500,time_from_axis_h=500*(x-x0)/(x500-x0),control_y=c,treated_y=t,zero_y=z,y200000=top,control_cells_approx=(z-c)/(z-top)*200000,treated_cells_approx=(z-t)/(z-top)*200000,viability=v,v_lo=lo,v_hi=hi,near_baseline_or_BLQ=z-t<=6,source_sha256=sha))
for r in rows:
    b=next(b for b in rows if b['donor']==r['donor'] and b['p_positive_pct']==0)
    r.update(deltaK_pp=100*(b['viability']-r['viability']),deltaK_pick_low_pp=100*(b['v_lo']-r['v_hi']) if r['p_positive_pct'] else 0,deltaK_pick_high_pp=100*(b['v_hi']-r['v_lo']) if r['p_positive_pct'] else 0,time_status='axis-estimated endpoint; exact schedule not confirmed',error_type='SD/SEM unavailable; +/-2px sensitivity is not confidence interval',strict_eligible=False)
    assert abs(r['viability']-r['treated_cells_approx']/r['control_cells_approx'])<1e-12
with (H/'Fig8_provisional_picks.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
audit=dict(status='provisional_extraction_only',new_conditions=12,nonzero_conditions=10,p0_controls=2,strict_eligible_conditions=0,model_validation_run=False,reason=['exact sampling times unconfirmed','low-resolution manual picks not independently re-digitized','several treatment signals near BLQ','recipient low HER2, not strict antigen negative'],source_sha256=sha,supplement5_sha256=hashlib.sha256((H/'supplement5.docx').read_bytes()).hexdigest())
(H/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
print(json.dumps([dict(donor=r['donor'],p=r['p_positive_pct'],time=round(r['time_from_axis_h'],1),delta=round(r['deltaK_pp'],2),low=round(r['deltaK_pick_low_pp'],2),high=round(r['deltaK_pick_high_pp'],2),near_BLQ=r['near_baseline_or_BLQ']) for r in rows]))
