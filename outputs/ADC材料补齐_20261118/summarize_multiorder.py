import csv,json,html
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC多顺序误差传播_20261202'
read=lambda n:list(csv.DictReader((O/n).open(encoding='utf-8-sig')))
r=read('预算风险.csv');s=read('随机顺序汇总.csv')
lookup={(x['adc'],x['order'],x['budget'],x['scenario'],x['model']):x for x in r}
comparisons=[]
for x in r:
 if x['model']=='triangular':continue
 b=lookup[(x['adc'],x['order'],x['budget'],x['scenario'],'triangular')]
 comparisons.append({k:x[k] for k in ['adc','order','budget','scenario','model']}|{'future_RMSE_change':float(x['future_mean_RMSE'])-float(b['future_mean_RMSE']),'mean_proxy_RMSE_change':float(x['mean_proxy_RMSE'])-float(b['mean_proxy_RMSE'])})
with (O/'同条件相对插值变化.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
main=[x for x in s if x['scenario']=='rho0.0_digit2.0']
stability=[]
for adc in ['OBI-992','Dato-DXd']:
 for model in ['ridge','weighted_ridge','GP_homoscedastic','GP_known_SEM']:
  q=[x for x in comparisons if x['adc']==adc and x['model']==model and x['order'].startswith('random') and int(x['budget'])<18]
  scen=sorted(set(x['scenario'] for x in q));changes=[np.mean([x['future_RMSE_change'] for x in q if x['scenario']==sc]) for sc in scen]
  stability.append(dict(adc=adc,model=model,improved_scenarios=int(sum(v<0 for v in changes)),scenarios=len(scen),min_change=min(changes),max_change=max(changes)))
def table(data):
 keys=list(data[0]);return '<table><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x[k]))+'</td>' for k in keys)+'</tr>' for x in data)+'</table>'
text='''<!doctype html><meta charset="utf-8"><title>剂量×比例额外响应：多顺序误差传播</title><style>body{max-width:1150px;margin:40px auto;font:17px/1.8 Microsoft YaHei;color:#18344a}td,th{padding:8px;border-bottom:1px solid #ddd}table{font-size:14px;border-collapse:collapse}</style><h1>剂量×比例额外响应：多顺序误差传播</h1><p>2026-12-02 新计算。目标是预测靶阴性细胞额外响应，并为减少测量提供依据。沿用11月30日冻结的五个模型、22个顺序、预算8–18和相同测试点；未按结果筛模型或顺序。每情景2000次共同随机扰动，每次训练内重新选参。新增24200行风险、145200行逐条件预测与输入传播区间。</p><h2>主情景：独立未来观测风险是否下降</h2><p>每个随机顺序先对预算8–17等权，再对20顺序等权。表内为RMSE的平均，单位百分点；不是合并残差的RMSE。未来观测是独立n=3实验均值，未来测量方差解析积分，不叠加未来读图误差。SEM仅按既有情景设定，未从新实验估计。</p>'''+table(main)+'''<h2>十个误差假设下，相对插值的平均风险变化</h2><p>负数为风险下降；情景与顺序共享数据，胜出次数不是独立重复或显著性检验。</p>'''+table(stability)+'''<h2>解释边界与下一步</h2><p>均值参照仍是Li图估中心，不是真实潜在均值。所有结果来自已参与开发的数据，改变顺序不构成独立验证。输入传播区间不包含未知模型偏差；本轮没有输出已校准未来观测区间。协方差、SEM和数字化误差是假设情景；现有重复数不足以把SEM当无误差真值。小风险差异需结合模拟误差，不能按正负直接宣称优势。</p><p>本轮回答相同测量预算下预测风险是否改善，没有证明节约测量。下一步应在保留全部方法和顺序的前提下，报告多个预先指定精度阈值下的测量数，并明确未达到阈值的情况。当前预算包含四个单培养条件及已测混培养均值，不是孔数，也未计未处理归一化对照成本。</p><p>来源与误差构成：共享p0控制、每柱SEM、同剂量及跨剂量相关、读图误差；对照与混培养同时扰动。最终额外响应=p0存活率−混培养阴性细胞存活率。普通和加权Ridge及GP均使用原冻结参数网格。</p>'''+''.join('<p><a href="'+n+'">'+n+'</a></p>' for n in ['随机顺序汇总.csv','预算风险.csv','同条件相对插值变化.csv','逐条件预测与输入传播区间.csv','protocol.json','checks.json'])
(O/'多顺序误差传播报告.html').write_text(text,encoding='utf-8')
print(json.dumps(stability,ensure_ascii=False))

