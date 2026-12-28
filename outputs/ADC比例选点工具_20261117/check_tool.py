import csv,json,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(H/'ratio_tool.py')],check=True,capture_output=True)
old=list(csv.DictReader((H.parent/'ADC材料补齐_20261117/stratified_summary.csv').open(encoding='utf-8-sig')))
new=list(csv.DictReader((H/'demo_results/stratified_summary.csv').open(encoding='utf-8-sig')))
for a,b in zip(sorted(old,key=lambda x:(x['source_MAE'],x['budget'])),sorted(new,key=lambda x:(x['source_MAE'],x['budget']))):
    for key in ('tasks','source_MAE','geometry_MAE','source_wins','ties'):
        assert abs(float(a[key])-float(b[key]))<1e-9
assert len(old)==len(new)==4
with tempfile.TemporaryDirectory(dir=H) as tmp:
    p=Path(tmp); f=p/'bad.csv'
    head='study,adc,dose_nM,p_positive_pct,deltaK_neg_pp\n'
    for label,data in [('duplicate','s,a,1,25,3\ns,a,1,25,4\n'),('nan','s,a,1,25,nan\n'),('empty','')]:
        f.write_text(head+data,encoding='utf8')
        run=subprocess.run([sys.executable,str(H/'ratio_tool.py'),'--input',str(f),'--out',str(p/label)],capture_output=True)
        assert run.returncode!=0
        assert json.loads((p/label/'input_audit.json').read_text(encoding='utf8'))['status']=='blocked'
(H/'checks.json').write_text(json.dumps(dict(regression='4 summary rows agree with prior run',rejections=['duplicate','nonfinite','empty'],status='passed'),indent=2),encoding='utf8')
print('PASS: regression and invalid-input rejection')
