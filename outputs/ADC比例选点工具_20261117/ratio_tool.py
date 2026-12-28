"""Development audit: paired sentinel targets; no response-based exclusions."""
import csv, itertools, json, hashlib, argparse, html
from pathlib import Path
from statistics import mean
import numpy as np

BASE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description='ADC固定剂量比例选点开发验证；输入为已核验的ΔK均值数据')
ap.add_argument('--input', nargs='+', type=Path, help='CSV文件；省略时运行已有Li和Khera示例')
ap.add_argument('--out',type=Path,default=BASE/'demo_results')
args=ap.parse_args()
H=args.out; H.mkdir(parents=True,exist_ok=True)
paths=args.input or [BASE.parent/'ADC固定剂量_最少比例验证_20261031/audited_input.csv',BASE.parent/'ADC固定剂量_独立验证_20261031/Khera_DeltaK.csv']
C={}
issues=[]; seen=set(); fatal=[]
for p in paths:
    for r in csv.DictReader(p.open(encoding='utf-8-sig')):
        try:
            study=r['study']; adc=r['adc']; dose=float(r['dose_nM'])
            ratio=float(r['p_positive_pct']); response=float(r['deltaK_neg_pp'])
            if not all(np.isfinite(x) for x in [dose,ratio,response]) or dose<=0 or not 0<ratio<100:
                raise ValueError('要求剂量>0、0<非零比例<100，且全部数值有限')
            if not study or not adc: raise ValueError('study/adc不能为空')
            design=r.get('design') or 'unknown_design'
            time=r.get('time_h') or 'unknown_time'
            # Study + experimental system + design + endpoint/time form the analysis stratum.
            system=r.get('system_id') or 'unverified_system'
            endpoint=r.get('endpoint') or 'unverified_endpoint'
            g='|'.join([study,system,design,time,endpoint])
            key=(g,adc,str(dose)); unique=(key,ratio)
            if unique in seen: raise ValueError('重复条件；不能静默覆盖或当独立重复')
            seen.add(unique)
            C.setdefault(key,{})[ratio]=response
            if 'unknown' in g or 'unverified' in g or r.get('density_match')=='unknown':
                issues.append(g+': 实验条件字段不全，仅允许开发演示，禁止正式推荐')
        except (ValueError,KeyError) as e:
            fatal.append(str(p)+': '+str(e))
if not C: fatal.append('没有可用数据行')
for g in {key[0] for key in C}:
    grids={tuple(sorted(c)) for key,c in C.items() if key[0]==g}
    if len(grids)!=1: fatal.append(g+': 同组比例网格不一致；请按体系分组，不能自动补点')
audit=dict(status='blocked' if fatal else 'development_only',errors=fatal,warnings=sorted(set(issues)),formal_recommendation=False,
           note='输入ΔK须由人工核验匹配vehicle和p=0；工具不能仅凭数值验证其生物学匹配。未处理图估误差及共享对照协方差。')
(H/'input_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
if fatal: raise SystemExit('输入检查未通过，见input_audit.json')
def pred(c,s,t): return float(np.interp(t,[0]+list(s),[0]+[c[x] for x in s]))
def geom(grid,k):
    s=[max(grid)]
    while len(s)<k:
        bounds=sorted([0]+s)
        def score(t):
            a=max(x for x in bounds if x<t); b=min(x for x in bounds if x>t)
            return b-a,-abs(t-(a+b)/2),-t
        s.append(max((x for x in grid if x not in s),key=score))
    return tuple(sorted(s))
rows=[]
for key,c in C.items():
    group,adc,dose=key; grid=sorted(c)
    sources=[x for x in C if x[0]==group and x[1]!=adc]
    if not sources:
        issues.append(group+': 缺少其他ADC，跳过来源面板验证')
        continue
    for t in grid[:-1]:
        available=[x for x in grid if x!=t]
        for k in (2,3):
            if k>=len(available): continue # no source holdout left to rank panels
            panels=[s for s in itertools.combinations(available,k) if max(grid) in s]
            def score(s):
                return mean(mean(mean(abs(pred(C[x],s,z)-C[x][z]) for z in available if z not in s) for x in sources if x[1]==a) for a in sorted({x[1] for x in sources}))
            chosen=min(panels,key=lambda s:(score(s),s)); fixed=geom(available,k)
            assert t not in chosen and t not in fixed
            for strategy,s in [('source',chosen),('geometry',fixed)]:
                y=pred(c,s,t)
                a=max(x for x in [0]+list(s) if x<t); b=min(x for x in s if x>t)
                ya=0 if a==0 else c[a]
                assert abs(y-(ya+(c[b]-ya)*(t-a)/(b-a)))<1e-9
                rows.append(dict(group=group,adc=adc,dose=dose,budget=k,test_p=t,strategy=strategy,panel=';'.join(map(str,s)),actual=c[t],prediction=y,error=abs(y-c[t])))
summary=[]
for g,k in sorted({(r['group'],r['budget']) for r in rows}):
    a=[r for r in rows if r['group']==g and r['budget']==k and r['strategy']=='source']
    b=[r for r in rows if r['group']==g and r['budget']==k and r['strategy']=='geometry']
    assert [(r['adc'],r['dose'],r['test_p']) for r in a]==[(r['adc'],r['dose'],r['test_p']) for r in b]
    summary.append(dict(group=g,budget=k,tasks=len(a),source_MAE=mean(r['error'] for r in a),geometry_MAE=mean(r['error'] for r in b),source_wins=sum(x['error']<y['error']-1e-9 for x,y in zip(a,b)),ties=sum(abs(x['error']-y['error'])<1e-9 for x,y in zip(a,b)),source_pass10=sum(r['error']<=10 for r in a),geometry_pass10=sum(r['error']<=10 for r in b)))
for name,data in [('stratified_predictions.csv',rows),('stratified_summary.csv',summary)]:
    if not data: continue
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(H/'stratified_audit.json').write_text(json.dumps(dict(curves=len(C),studies=len({key[0].split('|')[0] for key in C}),excluded_curves=0,predictions=len(rows),checks='paired targets; excluded target ADC; sentinel absent from source ranking; independent interpolation arithmetic passed',independent_validation=False,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2),encoding='utf8')
def table(data):
    if not data: return '<p>数据不足，没有可比较任务。</p>'
    return '<table><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in data[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{v:.2f}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in data)+'</table>'
body='<h1>ADC比例选点：开发验证报告</h1><p>输入检查 → 按实验体系分组 → 留出目标ADC → 固定测试比例 → 选点与插值 → 同点比较</p>'
body+='<h2>当前结论：暂不输出正式推荐</h2><p>这是一项回顾性开发评估，不能保证新体系误差。所有合格曲线保留，不按预测误差删除。面板随测试比例变化，不代表全局最优固定面板。</p>'
body+='<p>曲线数：'+str(len(C))+'；配对任务数：'+str(len(rows)//2)+'。误差单位：百分点。p=0基线另计，最高非零比例必测；不评价外推。</p>'
body+='<h2>结果</h2>'+table(summary)+'<h2>需要核验的条件</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in sorted(set(issues)))+'</ul>'
body+='<p>10 pp为探索阈值；任务不是独立生物重复。不依据本报告作临床用药决定。输入为预计算ΔK，本版不从原始活细胞计数自动生成响应。</p><p>source：其他ADC选择；geometry：填最宽区间近中点；wins：来源策略胜出数；pass10：绝对误差≤10 pp的任务数。</p>'
body+='<h2>下载复核文件</h2>'+''.join(f'<p><a href="{n}">{n}</a></p>' for n in ['input_audit.json','stratified_summary.csv','stratified_predictions.csv','stratified_audit.json'])
(H/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>ADC比例选点报告</title><style>body{font:16px system-ui;margin:40px;color:#17324c}table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #ccd;padding:10px}th{background:#eaf2f8}li{margin:10px 0}</style>'+body,encoding='utf8')
audit['warnings']=sorted(set(issues))
(H/'input_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(dict(curves=len(C),paired_tasks=len(rows)//2,report=str(H/'report.html')),ensure_ascii=False))
