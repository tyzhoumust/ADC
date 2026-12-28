import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import ast,csv,json,html
from pathlib import Path
from functools import lru_cache
import numpy as np
from matplotlib.tri import Triangulation
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC混培养预测比较_20261130';O.mkdir(exist_ok=True)
read=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
prior=R/'outputs/ADC测量预算分配_20261129'
protocol=json.loads((prior/'protocol.json').read_text(encoding='utf-8'))
coords=np.array([(d,p) for d in [.5,1,2,5] for p in [0,20,33.3,50,66.7,80]])
xy=np.column_stack([np.log10(coords[:,0]/.5),(coords[:,1]-20)/60]);test=protocol['test_coculture_bars']
# Reuse the existing interpolator verbatim without running its analysis or overwriting old results.
tree=ast.parse((R/'outputs/ADC材料补齐_20261118/budget_allocation.py').read_text(encoding='utf-8'))
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['feature','weights']],type_ignores=[]),'<reused predictors>','exec'))
steps=read(prior/'每一步新增测量.csv');order=[int(x['bar_index']) for x in steps if x['strategy']=='control_first']
source=read(prior/'输入条件与用途.csv');scenarios=protocol['scenarios'];alphas=[.0001,.001,.01,.1,1,10]
B=2000;rng=np.random.default_rng(20261130)
def dump(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ridge(a,b,s,alpha,weighted):
 X,Z=feature(a),feature(b);m,sd=X[:,1:].mean(0),X[:,1:].std(0);sd[sd<1e-12]=1
 X[:,1:]=(X[:,1:]-m)/sd;Z[:,1:]=(Z[:,1:]-m)/sd
 v=1/np.maximum(s,1.)**2 if weighted else np.ones(len(a));v=v/v.mean()
 penalty=np.eye(6)*alpha;penalty[0,0]=0
 return Z@np.linalg.solve(X.T@(v[:,None]*X)+penalty,X.T*v)
p=dict(date='2026-11-30',controls='all four measured p0 fixed, counted in every budget',budgets=list(range(8,19)),mixed_order='unchanged control_first schedule from Nov29',test=test,models=['triangular','ridge_LOO','weighted_ridge_LOO'],alpha=alphas,tuning='training-only leave-one-condition-out, unweighted validation MSE; refit preprocessing per inner fold; redo selection each noise draw',draws=B,seed=20261130,SEM='weighted model uses acquired mixed SEM only; test SEM used only for retrospective noise evaluation',limitations='development reuse; only one fixed acquisition sequence; LOO boundary extrapolation possible; SEM treated known; propagation intervals exclude unknown model discrepancy; future observation is independent n=3 mean, not single well',scenarios=scenarios)
(O/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
rows=[];points=[];tunes=[]
for adc in ['OBI-992','Dato-DXd']:
 rr=[x for x in source if x['adc']==adc];mu=np.array([float(x['mean']) for x in rr]);sem=np.array([float(x['SEM']) for x in rr])
 T=np.zeros((6,24));C=np.zeros_like(T)
 for j,i in enumerate(test):C[j,i//6*6]=1;T[j]=C[j];T[j,i]=-1
 truth=T@mu
 for budget in range(8,19):
  sel=order[:budget];mix=[i for i in sel if coords[i,1]>0];assert not set(mix)&set(test)
  fixed=weights(tuple(sorted(sel)),'triangular')[0]
  Ws={};Qs={};nominal={}
  for model in ['ridge_LOO','weighted_ridge_LOO']:
   w=model.startswith('weighted');mats=[];qs=[]
   for alpha in alphas:
    mats.append(ridge(xy[mix],xy[test],sem[mix],alpha,w))
    h=np.zeros((len(mix),len(mix)))
    for j in range(len(mix)):
     tr=np.arange(len(mix))!=j
     h[j,tr]=ridge(xy[np.array(mix)[tr]],xy[[mix[j]]],sem[np.array(mix)[tr]],alpha,w)[0]
     h[j,j]=-1
    qs.append(h.T@h/len(mix))
   Ws[model]=np.array(mats);Qs[model]=np.array(qs)
   scores=np.einsum('i,kij,j->k',mu[mix],Qs[model],mu[mix]);k=int(scores.argmin());nominal[model]=C@mu-Ws[model][k]@mu[mix]
   tunes.append(dict(adc=adc,budget=budget,model=model,alpha=alphas[k],LOO_MSE=float(scores[k])))
  nominal['triangular']=fixed@mu
  for sc in scenarios:
   corr=np.full((6,6),sc['rho']);np.fill_diagonal(corr,1);dc=np.full((4,4),sc['eta']);np.fill_diagonal(dc,1)
   cs=np.kron(dc,corr)*np.outer(sem,sem)*sc['scale']**2
   e=rng.multivariate_normal(np.zeros(24),cs,B)+rng.uniform(-sc['digit'],sc['digit'],(B,24));noisy=mu+e
   future=rng.multivariate_normal(np.zeros(6),T@cs@T.T,B)
   for model in ['triangular','ridge_LOO','weighted_ridge_LOO']:
    if model=='triangular':pred=noisy@fixed.T
    else:
     train=noisy[:,mix];scores=np.einsum('bi,kij,bj->bk',train,Qs[model],train,optimize=True);ix=scores.argmin(1)
     mixed=np.einsum('kti,bi->bkt',Ws[model],train,optimize=True)[np.arange(B),ix]
     pred=noisy@C.T-mixed
    err=nominal[model]-truth;pe=pred-truth;paired=pred-noisy@T.T;fe=pe-future
    v=np.quantile(pred,[.025,.975],axis=0);f=np.quantile(pred-future,[.025,.975],axis=0)
    rows.append(dict(adc=adc,budget=budget,n_mixed=len(mix),scenario=sc['name'],model=model,MAE=float(abs(err).mean()),RMSE=float(np.sqrt(np.mean(err**2))),mixed_MAE=float(abs(err).mean()),mean_proxy_RMSE=float(np.sqrt(np.mean(pe**2))),same_figure_RMSE=float(np.sqrt(np.mean(paired**2))),future_mean_RMSE=float(np.sqrt(np.mean(fe**2)))))
    for j,i in enumerate(test):points.append(dict(adc=adc,budget=budget,scenario=sc['name'],model=model,dose=coords[i,0],p=coords[i,1],observed=truth[j],predicted=nominal[model][j],mixed_observed=mu[i],mixed_predicted=float((C@mu)[j]-nominal[model][j]),error=err[j],input_lo=v[0,j],input_hi=v[1,j],future_mean_lo=f[0,j],future_mean_hi=f[1,j]))
 print(adc,flush=True)
dump('预算与误差.csv',rows);dump('逐条件预测.csv',points);dump('训练内选参.csv',tunes)
comparisons=[]
for r in rows:
 if r['model']=='triangular':continue
 base=next(x for x in rows if x['model']=='triangular' and all(x[k]==r[k] for k in ['adc','budget','scenario']))
 comparisons.append({k:r[k] for k in ['adc','budget','scenario','model']}|{k+'_change':r[k]-base[k] for k in ['MAE','mean_proxy_RMSE','future_mean_RMSE']})
dump('相对插值的变化.csv',comparisons)
assert len(rows)==660 and len(points)==3960
old=read(prior/'测量数量_预测误差曲线.csv')
for r in rows:
 if r['model']=='triangular':
  z=next(x for x in old if x['adc']==r['adc'] and x['strategy']=='control_first' and x['predictor']=='triangular' and int(x['budget'])==r['budget'] and x['scenario']==r['scenario'])
  assert abs(float(z['MAE'])-r['MAE'])<1e-8
summary=[]
for adc in ['OBI-992','Dato-DXd']:
 for model in ['ridge_LOO','weighted_ridge_LOO']:
  z=[r for r in comparisons if r['adc']==adc and r['model']==model]
  summary.append(dict(adc=adc,model=model,comparisons=len(z),MAE_wins=sum(r['MAE_change']<0 for r in z),future_wins=sum(r['future_mean_RMSE_change']<0 for r in z),mean_future_change=float(np.mean([r['future_mean_RMSE_change'] for r in z]))))
dump('改善稳定性.csv',summary)
def table(data):
 keys=list(data[0]);fmt=lambda v:f'{v:.2f}' if isinstance(v,float) else str(v)
 return '<table><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(r[k]))+'</td>' for k in keys)+'</tr>' for r in data)+'</table>'
doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>固定对照预算下的混培养预测比较</title><style>body{max-width:1200px;margin:35px auto;font:17px/1.8 Microsoft YaHei;color:#18344a}table{border-collapse:collapse;font-size:14px}td,th{padding:9px;border-bottom:1px solid #ddd}</style><h1>固定对照、预算和测试条件：混培养预测比较</h1><p>2026-11-30。两 ADC 分别建模。四个单培养对照均已获得并计入预算，混培养沿用前轮相同顺序，预算 8–18，每 ADC 固定六个内部测试条件。比较三角网插值、训练内 LOO 选参的二次 Ridge，以及使用已获得 SEM 加权的二次 Ridge。没有按测试结果挑 alpha；每次噪声扰动重新选参。</p><p>因对照完全相同且直接使用其图估中心，混培养名义误差与最终 ΔK 名义误差仅符号相反，两者 MAE 相等。它们不是两项独立成功证据。独立未来风险包含新 n=3 实验均值噪声，不是单孔风险。</p><h2>全预算和误差情景稳定性</h2><p>每行 11 预算×10 情景=110 项相关比较。负 change 表示优于插值；胜出次数不是独立重复或显著性检验。MAE 在十情景中相同，不能当作十次验证。</p>'''+table(summary)+'''<h2>主情景，各预算的结果</h2>'''+table([r for r in rows if r['scenario']=='rho0.0_digit2.0'])+'''<h2>边界</h2><p>仍是 Li 开发数据和同一初始/新增顺序，不能声称跨研究泛化。仅测试二次平滑候选，负结果不否定其他模型。均值代理与区间以图估中心为参照，未含未知模型偏差；SEM 当作已知，真实协方差、归一化分母和密度匹配未知。LOO 内层可能外推；外层测试在测量范围内。细小风险差异可能受 2000 次模拟波动影响。</p><h2>文件</h2>'''+''.join(f'<p><a href="{n}">{n}</a></p>' for n in ['预算与误差.csv','逐条件预测.csv','训练内选参.csv','相对插值的变化.csv','改善稳定性.csv','protocol.json'])+'</html>'
(O/'混培养预测比较报告.html').write_text(doc,encoding='utf-8')
(O/'checks.json').write_text(json.dumps(dict(rows=len(rows),point_predictions=len(points),baseline_MAE_reproduced=True,all_controls_fixed=True,test_not_acquired=True,retuning_per_draw=True),indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
