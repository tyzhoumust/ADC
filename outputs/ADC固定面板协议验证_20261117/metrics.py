import csv,json,html
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent
def read(n): return list(csv.DictReader((H/n).open(encoding='utf-8-sig')))
pred=read('predictions.csv'); curves=read('curve_results.csv'); rows=[]
for c in curves:
    for strategy in ('shared','geometry'):
        p=[r for r in pred if all(r[x]==c[x] for x in ('group','adc','dose','budget')) and r['strategy']==strategy]
        e=[float(r['abs_error']) for r in p]; k=int(c['budget']); n=len(e)+k
        assert e
        full=sum(e)/n
        assert abs(full-float(c[strategy+'_MAE'])*len(e)/n)<1e-9
        rows.append(dict(group=c['group'],adc=c['adc'],dose=c['dose'],budget=k,strategy=strategy,grid_n=n,unmeasured_n=len(e),full_MAE=full,unmeasured_MAE=mean(e),worst_error=max(e),pass5=max(e)<=5,pass10=max(e)<=10,pass15=max(e)<=15))
summary=[]
for g,k,s in sorted({(r['group'],r['budget'],r['strategy']) for r in rows}):
    rs=[r for r in rows if (r['group'],r['budget'],r['strategy'])==(g,k,s)]
    summary.append(dict(group=g,budget=k,strategy=s,curves=len(rs),full_MAE=mean(r['full_MAE'] for r in rs),unmeasured_MAE=mean(r['unmeasured_MAE'] for r in rs),worst_error=max(r['worst_error'] for r in rs),all_points_pass5=sum(r['pass5'] for r in rs),all_points_pass10=sum(r['pass10'] for r in rs),all_points_pass15=sum(r['pass15'] for r in rs)))
for name,data in [('curve_risk.csv',rows),('risk_summary.csv',summary)]:
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
old=list(csv.DictReader((H.parent/'ADC共享比例面板_20261116/summary.csv').open(encoding='utf-8-sig')))
assert read('summary.csv')==old
panels={}
for r in pred:
    key=(r['group'],r['adc'],r['budget'],r['strategy'])
    panels.setdefault(key,set()).add(r['panel'])
assert all(len(s)==1 for s in panels.values())
body='<h1>固定面板流程核验</h1><p>2026-11-17｜开发数据，不能作独立验证。面板不随测试比例变化，同一目标ADC全部剂量共用。</p><p>完整网格将已测点误差设为0，未传播测量噪声；因此必须同时看未测误差及最大误差。pass列表示整条曲线所有未测点均达标的曲线数。</p><table><tr>'+''.join('<th>'+x+'</th>' for x in summary[0])+'</tr>'
for r in summary:
    body+='<tr>'+''.join('<td>'+html.escape(f'{x:.2f}' if isinstance(x,float) else str(x))+'</td>' for x in r.values())+'</tr>'
body+='</table><p>结论：流程得到明确，但没有新增算法优势或外部证据。阈值是探索性的，不输出正式推荐。</p><p><a href="评价协议_v1.md">评价协议</a> · <a href="risk_summary.csv">汇总数据</a> · <a href="curve_risk.csv">曲线风险</a> · <a href="index.html">共同未测点与原始面板</a></p>'
(H/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>固定面板流程核验</title><style>body{font:16px system-ui;margin:32px;color:#19344b}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:8px}th{background:#eaf2f8}</style>'+body,encoding='utf8')
(H/'protocol_checks.json').write_text(json.dumps(dict(status='passed',curve_strategy_rows=len(rows),same_panel_across_doses=True,full_grid_identity=True,prior_run_regression=True,new_independent_validation=False),indent=2),encoding='utf8')
print(json.dumps(summary,indent=2))
