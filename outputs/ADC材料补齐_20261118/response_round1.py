import csv,json,itertools,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC剂量比例预测第一轮_20261128';O.mkdir(exist_ok=True)
src=R/'outputs/ADC固定剂量_最少比例验证_20261031/audited_input.csv';raw=list(csv.DictReader(src.open(encoding='utf-8-sig')))
protocol=dict(date='2026-11-28',inputs=40,adc_fit='separate',x='log10 dose, initial p fraction',target='digitized deltaK pp, NOT true latent mean',outer=['interior dose held out','interior ratio held out','dose row AND ratio column removed; intersection scored'],models=['dose_only','bilinear','quadratic_ridge'],ridge_alpha=[.0001,.001,.01,.1,1,10],tuning='inner grouped CV on training only; dose groups for dose task, ratio groups for ratio, both axis groups for joint; inner boundary groups may require extrapolation, outer targets always interior',independence='development reuse, not external validation',weighting='unweighted; no independent-repeat SEM available',p0='not added as training rows',sha256=hashlib.sha256(src.read_bytes()).hexdigest())
(O/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
def feat(a):
 d=np.log10(a[:,0]);p=a[:,1]/100
 return np.column_stack([np.ones(len(a)),d,p,d*d,d*p,p*p])
def ridge(a,y,b,alpha):
 X=feat(a);Z=feat(b);mean=X[:,1:].mean(0);sd=X[:,1:].std(0);sd[sd<1e-12]=1;X[:,1:]=(X[:,1:]-mean)/sd;Z[:,1:]=(Z[:,1:]-mean)/sd
 reg=np.eye(6)*alpha;reg[0,0]=0
 return Z@np.linalg.solve(X.T@X+reg,X.T@y)
def interp(a,y,b,twod):
 ds=np.unique(a[:,0]);ans=[]
 for d,p in b:
  vals=[]
  for v in ds:
   ix=np.where(a[:,0]==v)[0];ix=ix[np.argsort(a[ix,1])]
   vals.append(np.interp(p,a[ix,1],y[ix]) if twod else y[ix].mean())
  ans.append(np.interp(np.log10(d),np.log10(ds),vals))
 return np.array(ans)
pred=[];fits=[];checks=0
for adc in sorted({r['adc'] for r in raw}):
 rr=[r for r in raw if r['adc']==adc];a=np.array([[float(r['dose_nM']),float(r['p_positive_pct'])] for r in rr]);y=np.array([float(r['deltaK_neg_pp']) for r in rr]);ds=np.unique(a[:,0]);ps=np.unique(a[:,1]);assert len(a)==20
 folds=[('dose',d,None) for d in ds[1:-1]]+[('ratio',None,p) for p in ps[1:-1]]+[('joint',d,p) for d in ds[1:-1] for p in ps[1:-1]]
 for task,d,p in folds:
  tr=np.ones(len(a),bool)
  if d is not None:tr &= a[:,0]!=d
  if p is not None:tr &= a[:,1]!=p
  te=(a[:,0]==d) if task=='dose' else (a[:,1]==p) if task=='ratio' else ((a[:,0]==d)&(a[:,1]==p))
  A,Y,T=a[tr],y[tr],a[te];assert not np.any(tr&te)
  assert np.all((T>=A.min(0))&(T<=A.max(0)));checks+=1
  inner=[]
  for axis in ([0] if task=='dose' else [1] if task=='ratio' else [0,1]):
   for value in np.unique(A[:,axis]):
    valid=A[:,axis]==value;inner.append((~valid,valid))
  scores=[]
  for alpha in protocol['ridge_alpha']:
   losses=[np.mean((ridge(A[t],Y[t],A[v],alpha)-Y[v])**2) for t,v in inner];scores.append(np.mean(losses))
  alpha=protocol['ridge_alpha'][int(np.argmin(scores))];fits.append(dict(adc=adc,task=task,held_dose=d,held_p=p,alpha=alpha,training_rows=len(A),test_rows=len(T),inner_scores=list(map(float,scores))))
  outputs={'dose_only':interp(A,Y,T,False),'bilinear':interp(A,Y,T,True),'quadratic_ridge':ridge(A,Y,T,alpha)}
  for model,yp in outputs.items():
   for z,truth,estimate in zip(T,y[te],yp):pred.append(dict(adc=adc,task=task,held_dose=d,held_p=p,model=model,dose=float(z[0]),p=float(z[1]),observed=float(truth),predicted=float(estimate),error=float(estimate-truth)))
summary=[]
for task in ['dose','ratio','joint']:
 for model in ['dose_only','bilinear','quadratic_ridge']:
  r=[z for z in pred if z['task']==task and z['model']==model];e=np.array([z['error'] for z in r]);summary.append(dict(task=task,model=model,n=len(r),MAE=float(abs(e).mean()),RMSE=float(np.sqrt((e*e).mean())),worst=float(abs(e).max()),fraction_le10=float(np.mean(abs(e)<=10))))
for name,data in [('predictions',pred),('metrics',summary),('training_selection',fits),('failures_gt10',[r for r in pred if abs(r['error'])>10])]:
 (O/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
assert len(pred)==168 and len(fits)==22
(O/'checks.json').write_text(json.dumps(dict(outer_range_and_disjoint_checks=checks,predictions=len(pred),outer_fits=len(fits),leakage_control='hyperparameters and scaling use training only',same_model_test_points=True),indent=2),encoding='utf-8')
for task in ['dose','ratio','joint']:
 fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
 for model,color in [('dose_only','#94999c'),('bilinear','#12887c'),('quadratic_ridge','#d38428')]:
  r=[z for z in pred if z['task']==task and z['model']==model];ax.scatter([z['observed'] for z in r],[z['predicted'] for z in r],label=model,color=color,s=30,alpha=.7)
 ax.plot([-30,100],[-30,100],'k--',lw=1);ax.set(xlabel='Digitized observed deltaK (pp)',ylabel='Out-of-fold prediction (pp)',title=task+' holdout (development data)');ax.legend(fontsize=9);fig.savefig(O/(task+'.png'),dpi=180);plt.close(fig)
table=''.join('<tr>'+''.join(f'<td>{v}</td>' for v in [r['task'],r['model'],r['n'],round(r['MAE'],2),round(r['RMSE'],2),round(r['worst'],2)])+'</tr>' for r in summary)
doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>ADC剂量比例响应预测 第一轮</title><style>body{max-width:1100px;margin:40px auto;font:18px/1.7 Microsoft YaHei;color:#18334d}td,th{padding:12px;border-bottom:1px solid #ddd}img{max-width:100%}table{border-collapse:collapse;width:100%}</style><h1>ADC剂量×比例响应预测 第一轮</h1><p>2026-11-28。Li 40个图估条件，2种ADC分别建模。目标是阴性细胞额外响应ΔK，而非选出最优面板。三种模型使用相同训练/留出条件。保留负响应，不删除难预测点。</p><p>dose：整剂量1或2 nM留出；ratio：整比例33.3%、50%或66.7%留出；joint：同时删除对应剂量整行和比例整列，只评价交叉点。其余坐标处在训练范围内，不做外层外推。双线性模型在log10剂量轴与比例轴插值；剂量基线对训练比例取均值；二次响应面包括剂量、比例及交互项，用训练内部成组交叉验证选岭惩罚。内部边界折会外推，属于本轮选参限制。</p><table><tr><th>留出</th><th>模型</th><th>点数</th><th>MAE pp</th><th>RMSE pp</th><th>最大误差pp</th></tr>'''+table+'''</table><h2>观察值与预测值</h2><p>图估值作为参照，不是真实潜在均值；点为条件而非独立生物重复。每种任务单独展示。</p>'''+''.join(f'<img src="{t}.png" alt="{t} holdout">' for t in ['dose','ratio','joint'])+'''<h2>边界与交付</h2><p>56个留出条件×3模型=168条预测，22个外层拟合。不同任务会重复使用同一实测条件，不能合并当成独立样本。此数据已用于此前开发，不是确认性外部验证。本轮只分析图估均值，尚未加入误差传播或主动选点；没有据结果定义好预测子集。</p><p><a href="predictions.json">逐点预测</a> · <a href="failures_gt10.json">误差超过10 pp的条件</a> · <a href="training_selection.json">训练内部选参</a> · <a href="protocol.json">运行协议</a></p></html>'''
(O/'第一轮结果.html').write_text(doc,encoding='utf-8');print(json.dumps(summary,indent=2))
