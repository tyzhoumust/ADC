import csv,json,hashlib,html
from pathlib import Path
H=Path(__file__).resolve().parent
def read(name):
 with (H/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
 with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Manual visual picks on the original 600x326 image. These are provisional,
# not automated identification of raw observations or inferred replicate values.
picks=[(0,216,61.5,65.5,122,6),(10,396,59,69.5,122,6),(25,575,59,74,122,6),
       (50,216,204,226.5,264.5,149),(75,396,213.5,242.5,264.5,149),(90,575,214.5,247,264.5,149)]
v0=(122-65.5)/(122-61.5);rows=[]
for p,x,c,t,z,ytop in picks:
 ratio=(z-t)/(z-c)
 rows.append(dict(study='Singh2016',figure='7',donor='N87',recipient='GFP-MCF7 low HER2',dose_nM=100,p_positive_pct=p,total_initial_cells=10000,
  nominal_time_h=480,time_status='approximately read from final marker; exact sampling schedule unconfirmed',
  x_pixel=x,control_y_pixel=c,treated_y_pixel=t,zero_y_pixel=z,y_200000_pixel=ytop,
  control_cells_approx=round((z-c)/(z-ytop)*200000),treated_cells_approx=round((z-t)/(z-ytop)*200000),
  viability_ratio=ratio,deltaK_pp=100*(v0-ratio),point_pick_uncertainty_px=2,
  error_type='unconfirmed; no SD/SEM inferred',replicates_description='six wells per ratio per Methods; raw repeats unavailable',
  strict_validation_eligible=False,reason='manual low-resolution picks and exact endpoint time pending confirmation',
  source_sha256=hashlib.sha256((H/'Singh_Fig7.jpg').read_bytes()).hexdigest()))
write('Singh_Fig7_provisional_endpoint.csv',rows)
audit=[]
for donor,fig,dose in [('N87',7,100),('BT474',8,500),('SKBR3',8,500)]:
 for p in [0,10,25,50,75,90]:
  audit.append(dict(study='Singh2016',figure=fig,donor=donor,recipient='GFP-MCF7 low HER2',p_positive_pct=p,dose_nM=dose,
   total_initial_cells=10000,negative_initial_cells=10000*(1-p/100),matched_untreated='yes per Methods',p0_same_readout='yes fluorescence',
   mean_extraction='provisional endpoint' if fig==7 else 'pending',exact_time='unconfirmed',strict_eligible=False))
write('Singh_pairing_audit.csv',audit)
# Independent arithmetic check of all reported predictions from persisted files.
curves={}
for folder,name in [('ADC固定剂量_最少比例验证_20261031','audited_input.csv'),('ADC固定剂量_独立验证_20261031','Khera_DeltaK.csv')]:
 with (H.parent/folder/name).open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):
   g='Li_development' if r['study'].startswith('Li') else 'Khera_'+r['design']
   curves.setdefault((g,r['adc'],r['dose_nM']),{0.:0.})[float(r['p_positive_pct'])]=float(r['deltaK_neg_pp'])
maxdiff=0
for r in read('predictions.csv'):
 curve=curves[r['group'],r['adc'],r['dose_nM']];xs=[0]+sorted(map(float,r['selected'].split(';')));p=float(r['sentinel_p'])
 assert p not in xs and len(xs)-1==int(r['budget'])
 a=max(x for x in xs if x<p);b=min(x for x in xs if x>p)
 estimate=curve[a]+(curve[b]-curve[a])*(p-a)/(b-a)
 maxdiff=max(maxdiff,abs(estimate-float(r['predicted'])))
 assert abs(float(r['observed'])-curve[p])<1e-9
assert maxdiff<1e-9
summary=read('budget_summary.csv');stops=read('stop_summary.csv')
labels={'fixed':'固定覆盖','random':'随机（100种子）','curvature':'斜率变化候选','disagreement':'模型分歧候选'}
def tab(rs,cols):
 return '<table><tr>'+''.join('<th>'+v+'</th>' for k,v in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(labels.get(r[k],r[k]))+'</td>' for k,v in cols)+'</tr>' for r in rs)+'</table>'
body='''<h1>ADC比例选点：序贯开发试验</h1><p>2026-11-09 · 对应周报下一步工作</p>
<p><strong>已跑通逐步选点与停测诊断；目前未证明自适应选点优于固定选点，停测规则也未达可靠应用要求。</strong></p>
<h2>完成与未完成</h2><p>已取得Singh图7/8，整理18个比例条件的对照配对信息，初提图7的6个末端条件（含p0）。末次点约480 h，但原文未列明确采样表；600像素宽原图带来读图不确定性，故单独标记为暂估，不计入严格独立验证。图8数值尚未提取，BT474与SKBR3分别保留。没有用AUEC系数替代统一时点终点。</p>
<p>已用Li与Khera的17条曲线运行固定、随机、斜率变化和模型分歧策略。每个任务永久留出一个非最高比例，仅用其他比例的已测值选下一点。59个哨兵任务、21,527条计算记录均来自已有数据，不是新增实验样本。Li与Khera已被看过，属于开发集。</p>
<h2>相同留出点的预算比较</h2><p>下表MAE单位pp，按研究/设计分别汇总。Khera每条仅4个非零比例，留出1档后最多可测3档；预算3时各方法必然用完同一查询池，结果一致不能证明策略等效。Li预算3仍有选点余地，但本次候选与固定覆盖的误差相同。</p>'''
view=[]
for r in summary:
 if r['budget'] in ('2','3'):
  view.append({**r,'MAE_pp':f"{float(r['MAE_pp']):.2f}",'within10':f"{100*float(r['within10']):.1f}%"})
body+=tab(view,[('group','研究/设计'),('strategy','策略'),('budget','非零比例预算'),('MAE_pp','MAE / pp'),('within10','误差≤10 pp')])
body+='''<h2>停测规则暴露出的风险</h2><p>候选规则为：至少测3档非零比例，已测内部点留一误差最大值≤10 pp时宣布停止。它未使用哨兵响应。Li固定策略在32个任务中17个宣布停测，其中2个哨兵误差仍超过10 pp（2/17=11.8%）；并非可靠精度保证。平均查询3.72档，满预算为4档。这些停测包含预算耗尽时宣布的情况，不全是提前节省。</p>
<p>更直接的提前停测指标：Li固定策略在32个任务中仅9个于预算3提前停止，其中2个错误停测（2/9=22.2%）。不能把预算耗尽后才满足内部指标的8个任务也算作节省。</p>
<p>Khera固定总量组18个任务仅3个宣布停止，固定阴性数组9个任务仅1个宣布停止，而且都已测完3档可查询比例；即使未观察到误停，也没有显示提前节省能力。随机种子结果是模拟均值，不用于生物学显著性推断。</p>
<h2>据此如何继续</h2><p>先补Singh的精确时间定位、灰/黑实验点和像素不确定性复核，再锁定独立评价输入。保留固定覆盖作为强基线，暂不把候选自适应规则作为工具默认推荐。优先解决错误停测：对每次停测同时输出证据量不足提示和哨兵验证结果，而不是仅根据内部拟合误差宣称已足够。</p>
<p>本轮已实现的是离线序贯回放程序，尚未接入网页交互工具，也未完成新独立来源上的方法验证。进一步方法调整不得再把Li或Khera称作未接触的测试数据。</p>
<h2>可核验文件</h2><ul>'''
for name in ['规则记录.md','budget_summary.csv','stop_summary.csv','predictions.csv','selection_trace.csv','stopping.csv','Singh_pairing_audit.csv','Singh_Fig7_provisional_endpoint.csv','Singh_Fig7.jpg','Singh_Fig8.jpg','download_manifest.json','run_sequential.py']:
 body+=f'<li><a href="{name}">{name}</a></li>'
body+='</ul><p>原始文献：<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC5112145/">Singh 2016，Methods及Fig7/8</a>。</p>'
(H/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ADC序贯开发试验</title><style>body{max-width:1150px;margin:40px auto;padding:0 24px;color:#18344a;font:17px/1.7 Microsoft YaHei,sans-serif}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #dbe3e9;text-align:left}th{background:#edf3f6}a{color:#1768a1}h2{margin-top:35px}</style>'+body,encoding='utf8')
(H/'复核.json').write_text(json.dumps(dict(status='passed',independent_prediction_max_difference=maxdiff,source_studies_development=2,strict_new_validation_studies=0,singh_conditions_audited=18,singh_provisional_endpoint_conditions=6),indent=2),encoding='utf8')
print('Packaged; independent arithmetic difference',maxdiff)
