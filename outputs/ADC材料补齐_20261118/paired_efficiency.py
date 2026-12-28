import csv,json,hashlib,html
from pathlib import Path
from collections import defaultdict
from statistics import median,mean
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC配对测量效率_20261204';O.mkdir(exist_ok=True)
src=R/'outputs/ADC同精度测量数量_20261204/逐顺序达标条件数.csv'
rows=list(csv.DictReader(src.open(encoding='utf-8-sig')))
keys=['adc','order','scenario','metric','target']
base={tuple(r[k] for k in keys):r for r in rows if r['model']=='triangular'}
protocol=dict(date='2026-12-04',source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),pairing=keys,primary='sustained_budget; random20; future_mean_RMSE; full_interpolation',sensitivity='first_budget; all thresholds/metrics/scenarios retained',net_saved='interpolation own attainment budget minus candidate attainment budget, only when both attain',unreached='four states retained; no budget19/18 imputation',interpretation='retrospective development comparison; not new training, independent validation or deployable stopping; no significance claim across correlated orders',MC='uses prior point estimates; does not claim threshold decisions resolved at Monte Carlo precision; previous asymmetric MC guard not used for net savings')
(O/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
def dump(n,data):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
pairs=[]
for r in rows:
 if r['model']=='triangular':continue
 b=base[tuple(r[k] for k in keys)];assert abs(float(r['threshold'])-float(b['threshold']))<1e-9
 for rule in ['sustained_budget','first_budget']:
  cb=None if r[rule]=='' else int(r[rule]);bb=None if b[rule]=='' else int(b[rule])
  status='both_reached' if cb is not None and bb is not None else 'candidate_only' if cb is not None else 'baseline_only' if bb is not None else 'neither_reached'
  pairs.append({k:r[k] for k in keys+['model','threshold']}|dict(rule=rule,status=status,baseline_budget='' if bb is None else bb,candidate_budget='' if cb is None else cb,net_saved='' if status!='both_reached' else bb-cb))
dump('逐顺序配对.csv',pairs)
groups=defaultdict(list)
for r in pairs:
 if r['order'].startswith('random'):groups[tuple(r[k] for k in ['adc','scenario','metric','target','model','rule'])].append(r)
summary=[]
for key,g in groups.items():
 both=[r for r in g if r['status']=='both_reached'];v=[r['net_saved'] for r in both]
 summary.append(dict(zip(['adc','scenario','metric','target','model','rule'],key))|dict(n=len(g),both_reached=len(v),candidate_only=sum(r['status']=='candidate_only' for r in g),baseline_only=sum(r['status']=='baseline_only' for r in g),neither_reached=sum(r['status']=='neither_reached' for r in g),fewer=sum(x>0 for x in v),same=sum(x==0 for x in v),more=sum(x<0 for x in v),median_net_saved='' if not v else median(v),mean_net_saved='' if not v else mean(v),min_net_saved='' if not v else min(v),max_net_saved='' if not v else max(v)))
dump('配对汇总.csv',summary)
main=[r for r in summary if r['scenario']=='rho0.0_digit2.0' and r['metric']=='future_mean_RMSE' and r['target']=='full_interpolation' and r['rule']=='sustained_budget']
sens=[]
for adc in ['OBI-992','Dato-DXd']:
 for model in ['ridge','weighted_ridge','GP_homoscedastic','GP_known_SEM']:
  q=[r for r in summary if r['adc']==adc and r['model']==model and r['metric']=='future_mean_RMSE' and r['target']=='full_interpolation' and r['rule']=='sustained_budget'];valid=[r['median_net_saved'] for r in q if r['median_net_saved']!='']
  sens.append(dict(adc=adc,model=model,min_fewer=min(r['fewer'] for r in q),max_fewer=max(r['fewer'] for r in q),min_median='' if not valid else min(valid),max_median='' if not valid else max(valid),scenarios_without_pairs=sum(r['both_reached']==0 for r in q)))
dump('十情景敏感性.csv',sens)
def table(data):
 ks=list(data[0]);return '<table><tr>'+''.join('<th>'+k+'</th>' for k in ks)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in ks)+'</tr>' for r in data)+'</table>'
doc='''<!doctype html><meta charset="utf-8"><title>相同精度：配对测量效率</title><style>body{max-width:1400px;margin:35px auto;font:16px/1.8 Microsoft YaHei;color:#18344a}table{border-collapse:collapse;font-size:12px}td,th{padding:6px;border-bottom:1px solid #ddd}</style><h1>相同精度下，模型比插值自身少测多少？</h1><p>2026-12-04。本次新增配对计算，复用已有达标预算，没有新增实验或重新训练。主线：剂量与初始阳性比例改变时预测阴性细胞额外响应，并尽量减少测量。</p><p>相同ADC、顺序、误差情景、指标、目标配对。净节约=插值自身达标条件数−候选达标条件数；正数代表少测。双方达标才计算差值。候选单独达标、插值单独达标、双方未达标均保留，不给未达标填18或19。持续达标要求直到18所有后续预算均达标；首次达标作为敏感性另报。</p><h2>主情景：持续达到插值预算18的未来观测风险</h2><p>n为20随机顺序；fewer/same/more为少测/相同/多测。median_net_saved是逐对差值的中位数，不是两个中位数相减。中位数只针对双方达标的配对，必须结合缺失状态解读。</p>'''+table(main)+'''<h2>十情景敏感性</h2>'''+table(sens)+'''<h2>如何解释</h2><p>这比“相对18少测多少”更严格，因为插值本身也能提前达到其预算18水平。比较仍使用开发数据的测试响应定义目标与达标，不能据此部署停止规则，不能声称外部验证。顺序不是独立生物重复，不做把20顺序当20样本的显著性推断。</p><p>阈值跨越可能对蒙特卡洛误差敏感，本轮是已有风险点估计的配对分析。前轮MC保护针对候选相对18，并非针对两者达标预算之差，不能借用为本轮净节约的置信证据。下一步需要对接近阈值的配对使用共同噪声增加模拟精度，再检验训练内可用的选点或停止规则。持续达标是回顾性稳定性定义，最后一档略高于目标就会判未持续达标，故保留首次达标结果而不隐藏反弹。</p><p>绝对阈值5/10/15/20pp、三个误差指标、全部22顺序及四个候选方法均在明细内保留；摘要仅随机20顺序。成本为归一化条件均值，不是孔数；达到插值水平不等于达到生物学所需精度。</p>'''+''.join('<p><a href="'+n+'">'+n+'</a></p>' for n in ['逐顺序配对.csv','配对汇总.csv','十情景敏感性.csv','protocol.json'])
(O/'配对测量效率报告.html').write_text(doc,encoding='utf-8')
assert len(pairs)==52800 and all(r['n']==20 for r in summary)
assert all(r['both_reached']+r['candidate_only']+r['baseline_only']+r['neither_reached']==20 for r in summary)
assert all(r['fewer']+r['same']+r['more']==r['both_reached'] for r in summary)
(O/'checks.json').write_text(json.dumps(dict(pair_rows=len(pairs),summary_rows=len(summary),thresholds_matched=True,status_counts_verified=True,no_missing_imputation=True)),encoding='utf-8')
print(json.dumps(main,ensure_ascii=False));print(json.dumps(sens,ensure_ascii=False))
