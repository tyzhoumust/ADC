import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast,csv,json,html,hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
from matplotlib.tri import Triangulation
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC外部方法对照_20261130';O.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def dump(n,data):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
methods=[
dict(method='Singh 2016 ADC PD',purpose='阳性/阴性细胞群体的时间过程与旁观杀伤',input='共培养时间过程及细胞群体数据',use='生物学直接相关对照；当前单时点稀疏网格不足以公平估计完整动态模型',status='已查原文；未复现',url='https://pmc.ncbi.nlm.nih.gov/articles/PMC5112145/'),
dict(method='SynBa',purpose='广义 Hill 剂量响应、贝叶斯效力/效能及协同不确定性',input='两药剂量响应矩阵及先验',use='可借鉴概率响应面；比例不是药物剂量，必须重写变量语义和边界',status='已定位作者代码和文档；未安装或复现',url='https://github.com/HaotingZhang1/SynBa'),
dict(method='bayesynergy',purpose='零交互基准加 GP 交互曲面；提供噪声模型设置',input='单药和两药联合响应；重复数据有助于噪声估计',use='可借鉴基准加残差及不确定性；不能把原零交互药物假设套入 p',status='已查作者 Advanced topics；少重复时异方差模型可能难辨识；未复现',url='https://ocbe-uio.github.io/bayesynergy/articles/Advanced_topics.html'),
dict(method='BATCHIE',purpose='贝叶斯后验驱动的批次实验选择，PDBAL',input='候选实验、已测响应、概率模型与批次约束',use='主动选点阶段的外部参照；不能把当前固定顺序试验称为 BATCHIE',status='已查论文与作者代码入口；未复现',url='https://github.com/tansey-lab/batchie'),
dict(method='标准 GP 回归',purpose='连续输入响应面预测',input='剂量、比例、已测均值；可指定逐点噪声方差',use='本轮加入可比的成熟统计基线；RBF 与 Matern 3/2 核，训练内部选参',status='本地 NumPy 实现标准预测均值；不是 SynBa/bayesynergy 原实现',url='https://scikit-learn.org/stable/modules/gaussian_process.html')]
dump('外部方法对照.csv',methods)
coords=np.array([(d,p) for d in [.5,1,2,5] for p in [0,20,33.3,50,66.7,80]])
xy=np.column_stack([np.log10(coords[:,0]/.5),(coords[:,1]-20)/60]);test=[8,9,10,14,15,16]
for filename,names in [('budget_allocation.py',['feature','weights']),('coculture_models.py',['ridge'])]:
 tree=ast.parse((R/'outputs/ADC材料补齐_20261118'/filename).read_text(encoding='utf-8'))
 exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'<existing functions>','exec'))
initial=[0,6,12,18,1,5,19,23]
old=read(R/'outputs/ADC测量预算分配_20261129/每一步新增测量.csv')
remaining=[int(x['bar_index']) for x in old if x['strategy']=='control_first' and x['type']=='coculture' and int(x['bar_index']) not in initial]
rng=np.random.default_rng(2026113007)
orders={'previous':remaining,'reverse':remaining[::-1]}
for k in range(20):orders[f'random_{k:02d}']=list(map(int,rng.permutation(remaining)))
models=['triangular','ridge','weighted_ridge','GP_homoscedastic','GP_known_SEM']
grid=[(kernel,ell,amp) for kernel in ['RBF','Matern32'] for ell in [.2,.5,1.] for amp in [25.,50.,100.]]
protocol=dict(date='2026-11-30',scope='first mean prediction comparison only; not uncertainty validation or published-method reproduction',initial=initial,test=test,orders=orders,seed=2026113007,budgets=list(range(8,19)),models=models,GP_grid=grid,ridge_alphas=[.0001,.001,.01,.1,1,10],GP='training-mean intercept; kernel distances in normalized log-dose,p; known SEM diagonal or pooled training SEM^2; no optimizer; explicit inner leave-one-out preprocessing',selection='unweighted training LOO MSE; deterministic grid order ties; no outer-test tuning',primary='per ADC equal-weight mean MAE over budgets 8..17 and 20 random orders; shared budget18 terminal reported separately; previous/reverse descriptive',limitation='same Li development data, same initial geometry; orders not new independent studies; test SEM unused in this mean-only round')
(O/'冻结协议.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'协议sha256.txt').write_text(hashlib.sha256((O/'冻结协议.json').read_bytes()).hexdigest(),encoding='utf-8')
def gp(a,y,b,s,param,hetero):
 kernel,ell,amp=param
 def cov(x,z):
  q=np.sqrt(np.sum((x[:,None]-z[None,:])**2,axis=2))/ell
  return amp**2*(np.exp(-.5*q*q) if kernel=='RBF' else (1+np.sqrt(3)*q)*np.exp(-np.sqrt(3)*q))
 noise=np.maximum(s,1.)**2
 if not hetero:noise[:]=noise.mean()
 K=cov(a,a)+np.diag(noise)+np.eye(len(a))*1e-8
 return y.mean()+cov(b,a)@np.linalg.solve(K,y-y.mean())
source=read(R/'outputs/ADC测量预算分配_20261129/输入条件与用途.csv');rows=[];points=[];fitcache={}
for adc in ['OBI-992','Dato-DXd']:
 rr=[x for x in source if x['adc']==adc];mu=np.array([float(x['mean']) for x in rr]);sem=np.array([float(x['SEM']) for x in rr])
 for ordername,order in orders.items():
  for budget in range(8,19):
   selected=initial+order[:budget-8];mix=sorted(i for i in selected if coords[i,1]>0);a=xy[mix];y=mu[mix];s=sem[mix]
   assert not set(mix)&set(test)
   for model in models:
    key=(adc,tuple(mix),model)
    if key not in fitcache:
     if model=='triangular':
      mixed=mu[np.array(test)//6*6]-weights(tuple(sorted(selected)),'triangular')[0]@mu;setting='none';score=None
     else:
      params=grid if model.startswith('GP') else protocol['ridge_alphas'];loss=[]
      def predict(t,b,param):
       if model.startswith('GP'):return gp(a[t],y[t],b,s[t],param,model=='GP_known_SEM')
       return ridge(a[t],b,s[t],param,model=='weighted_ridge')@y[t]
      for param in params:
       losses=[]
       for j in range(len(mix)):
        tr=np.arange(len(mix))!=j;losses.append(float((predict(tr,a[[j]],param)[0]-y[j])**2))
       loss.append(np.mean(losses))
      k=int(np.argmin(loss));score=float(loss[k]);setting=json.dumps(params[k]);mixed=predict(np.ones(len(mix),bool),xy[test],params[k])
     fitcache[key]=(mixed,setting,score)
    mixed,setting,score=fitcache[key];err=mu[test]-mixed
    rows.append(dict(adc=adc,order=ordername,budget=budget,model=model,MAE=float(abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),chosen=setting,training_LOO_MSE=score))
    for j,i in enumerate(test):points.append(dict(adc=adc,order=ordername,budget=budget,model=model,dose=coords[i,0],p=coords[i,1],observed_delta=float(mu[i//6*6]-mu[i]),predicted_delta=float(mu[i//6*6]-mixed[j]),error=float(err[j])))
 print(adc+' done',flush=True)
dump('同条件方法比较.csv',rows);dump('逐条件预测.csv',points)
summary=[]
for adc in ['OBI-992','Dato-DXd']:
 for model in models:
  q=[x for x in rows if x['adc']==adc and x['model']==model and x['order'].startswith('random') and x['budget']<18]
  per=[np.mean([x['MAE'] for x in q if x['order']==name]) for name in orders if name.startswith('random')]
  summary.append(dict(adc=adc,model=model,mean_MAE=float(np.mean(per)),order_q10=float(np.quantile(per,.1)),order_q90=float(np.quantile(per,.9))))
dump('预定随机顺序汇总.csv',summary)
assert len(rows)==2420 and len(points)==14520
(O/'checks.json').write_text(json.dumps(dict(rows=len(rows),predictions=len(points),fixed_controls=True,test_disjoint=True,all_orders_reported=True,train_only_LOO=True,unique_fits=len(fitcache))),encoding='utf-8')
def table(data):
 keys=list(data[0]);return '<table><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{x[k]:.3f}' if isinstance(x[k],float) else str(x[k]))+'</td>' for k in keys)+'</tr>' for x in data)+'</table>'
doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>外部方法对照与首轮同条件验证</title><style>body{max-width:1200px;margin:35px auto;font:17px/1.8 Microsoft YaHei;color:#17334b}table{border-collapse:collapse;font-size:14px}td,th{padding:9px;border-bottom:1px solid #ddd;overflow-wrap:anywhere}a{color:#168783}</style><h1>外部方法对照与首轮同条件验证</h1><p>2026-11-30。目标：不只比较内部变体，同时引入成熟统计基线。研究范围仍为剂量×初始阳性比例预测额外响应、并为减少测量服务。</p><h2>方法来源与适配判断</h2>'''+table(methods)+'''<h2>本轮实际运行</h2><p>固定四个 p=0 对照和四个混培养角点；留出点、预算相同。测试上一轮顺序、反向顺序及20个预先固定随机顺序。五种方法全部在相同条件下运行。GP 为标准响应面基线，不是 SynBa、bayesynergy 或 BATCHIE 的原方法复现；没有把细胞比例当作第二种药物剂量。</p><p>主汇总按 ADC 分开：每个随机顺序先平均预算8–17的 MAE，再对20个顺序等权汇总。预算18所有顺序终点相同，完整结果保留但不重复计入主平均；分位数表示顺序敏感性，不是生物置信区间。</p>'''+table(summary)+'''<h2>边界与下一步</h2><p>本轮只完成均值预测比较，没有重新完成十情景的独立未来观测风险验证，也没有复现双药软件。标准GP预测均值和内层选参已实现；后验覆盖率及端到端扰动重选参仍需后续核验。当前“更好”只能针对表中图估均值误差，不是独立研究验证，不是方法创新成立。</p><p>后续保持本协议与所有顺序，进行误差传播和独立观测风险配对比较；不能按本表结果删去方法或困难顺序。原作者软件的运行验证与 ADC 语义改造应单独记录，不以通用GP冒名替代。</p><h2>交付</h2>'''+''.join(f'<p><a href="{n}">{n}</a></p>' for n in ['外部方法对照.csv','冻结协议.json','协议sha256.txt','同条件方法比较.csv','逐条件预测.csv','预定随机顺序汇总.csv','checks.json'])+'</html>'
(O/'外部方法对照报告.html').write_text(doc,encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))
