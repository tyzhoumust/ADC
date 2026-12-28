"""Paired fixed-panel benchmark. Nominal digitized means are proxies, not latent truth."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'outputs/ADC同点平滑比较_20261124';O.mkdir(exist_ok=True)
src=R/'outputs/图中数值提取_Li_ABL206_20261029/Li_Fig4A-C_means_and_SEM.csv'
raw=list(csv.DictReader(src.open(encoding='utf-8-sig')))
plans=list(csv.DictReader((R/'outputs/ADC固定面板协议验证_20261117/plans.csv').open(encoding='utf-8-sig')))
protocol=dict(date='2026-11-24',seed=20261124,draws=20000,amplitude_pp=50,length_scale_fraction=.4,mean_function=0,anchor='delta(0)=0 exact',kernel='RBF conditioned on f(0)=0',tuning='none; fixed exploratory prior, not selected on test results',rhos=[-.15,0,.5],digit_halfwidth_pp=[0,2],budgets=[2,3],same_split=True,input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),endpoints=['nominal_mean_proxy','joint_noisy_observation'],caution='heldout SEM used only for scoring covariance; no true latent means or independent replicate observations available')
(O/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
rng=np.random.default_rng(protocol['seed']);rows=[];pointrows=[];checks=0
def kernel(x,y):
 return 50**2*(np.exp(-.5*((x[:,None]-y[None,:])/.4)**2)-np.exp(-.5*(x[:,None]/.4)**2)*np.exp(-.5*(y[None,:]/.4)**2))
for adc in ['OBI-992','Dato-DXd']:
 for dose in [.5,1,2,5]:
  rs=sorted([r for r in raw if r['adc']==adc and float(r['dose_nM'])==dose],key=lambda r:float(r['target_positive_pct']))
  x=np.array([float(r['target_positive_pct'])/100 for r in rs]);mu=np.array([float(r['mean_pct']) for r in rs]);sem=np.array([float(r['error_pct']) for r in rs])
  D=np.zeros((6,6))
  for j in range(1,6):D[j,0]=1;D[j,j]=-1
  delta=D@mu
  for k in [2,3]:
   p=next(r for r in plans if r['group']=='Li' and r['target_adc']==adc and int(r['budget'])==k)
   selected=[int(np.where(np.isclose(x,float(v)/100))[0][0]) for v in p['geometry_panel'].split(';')];test=[j for j in range(1,6) if j not in selected]
   L=np.zeros((len(test),k));knots=[0]+selected
   for n,j in enumerate(test):
    lo=max(i for i in knots if i<j);hi=min(i for i in knots if i>j);w=(x[j]-x[lo])/(x[hi]-x[lo])
    if lo:L[n,selected.index(lo)]=1-w
    L[n,selected.index(hi)]=w
   for rho in protocol['rhos']:
    for digit in protocol['digit_halfwidth_pp']:
     corr=np.full((6,6),rho);np.fill_diagonal(corr,1);base=corr*np.outer(sem,sem);cov=base+np.eye(6)*digit**2/3;C=D@cov@D.T;Cs=C[np.ix_(selected,selected)]
     W=np.linalg.solve(kernel(x[selected],x[selected])+Cs,kernel(x[test],x[selected]).T).T
     # W uses only training coordinates and training noise covariance.
     perturbed=mu+rng.multivariate_normal(np.zeros(6),base,protocol['draws'])+rng.uniform(-digit,digit,(protocol['draws'],6));draw=perturbed@D.T
     assert np.all(draw[:,0]==0) and not set(selected)&set(test)
     for model,A in [('linear',L),('noise_aware_GP',W)]:
      nominal=A@delta[selected];pred=draw[:,selected]@A.T;b=nominal-delta[test]
      pmse=float(np.mean(b*b+np.diag(A@Cs@A.T)))
      residual=A@D[selected]-D[test];omse=float(np.mean(b*b+np.diag(residual@cov@residual.T)))
      assert np.isclose(np.mean((pred-delta[test])**2),pmse,rtol=.07,atol=.3)
      assert np.isclose(np.mean((pred-draw[:,test])**2),omse,rtol=.07,atol=.3);checks+=2
      for endpoint,err,mse in [('nominal_mean_proxy',pred-delta[test],pmse),('joint_noisy_observation',pred-draw[:,test],omse)]:
       rows.append(dict(adc=adc,dose=dose,budget=k,rho=rho,digit=digit,model=model,endpoint=endpoint,mse=mse,rmse=float(np.sqrt(mse)),mae=float(np.mean(abs(err))),all_points_pass10=float(np.mean(np.max(abs(err),axis=1)<=10)),nominal_mae=float(np.mean(abs(b))),prediction_variance=float(np.mean(np.diag(A@Cs@A.T)))))
      if rho==0 and digit==2:
       for j,n in enumerate(test):pointrows.append(dict(adc=adc,dose=dose,budget=k,model=model,p_pct=x[n]*100,reference_delta=float(delta[n]),prediction=float(nominal[j])))
summary=[]
for k in [2,3]:
 for endpoint in protocol['endpoints']:
  for rho in protocol['rhos']:
   for digit in protocol['digit_halfwidth_pp']:
    rr=[r for r in rows if r['budget']==k and r['endpoint']==endpoint and r['rho']==rho and r['digit']==digit]
    a=[r for r in rr if r['model']=='linear'];b=[r for r in rr if r['model']=='noise_aware_GP']
    summary.append(dict(budget=k,endpoint=endpoint,rho=rho,digit=digit,linear_rmse=float(np.sqrt(np.mean([r['mse'] for r in a]))),gp_rmse=float(np.sqrt(np.mean([r['mse'] for r in b]))),gp_wins=sum(v['mse']<u['mse'] for u,v in zip(a,b)),curves=8))
for name,data in [('curve_metrics',rows),('summary',summary),('nominal_predictions',pointrows)]:
 (O/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'checks.json').write_text(json.dumps(dict(analytic_mc_checks_passed=checks,same_test_points=True,disjoint_train_test=True,shared_baseline=True,test_response_used_for_fit=False),indent=2),encoding='utf-8')
table=''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in [r['budget'],'均值代理' if r['endpoint']=='nominal_mean_proxy' else '带噪声观测',r['rho'],r['digit'],round(r['linear_rmse'],2),round(r['gp_rmse'],2),str(r['gp_wins'])+'/8'])+'</tr>' for r in summary)
(O/'模型比较结果.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>同留出点模型比较</title><style>body{max-width:1100px;margin:40px auto;font:18px/1.7 Microsoft YaHei;color:#18334d}td,th{padding:10px;border-bottom:1px solid #ddd}table{width:100%;border-collapse:collapse}a{color:#13867e}</style><h1>线性插值与测量误差感知平滑模型</h1><p>2026-11-24实际运行。固定同一几何面板、同一留出点。平滑模型为在p=0锚定为0的高斯过程；零均值、幅度50 pp、长度尺度0.4，未用留出结果调参。测量误差包括SEM、假定相关性、读图扰动和共享p=0协方差。</p><p>8条Li开发曲线；2/3档预算；6情景；每情景20,000次。表中RMSE为8条曲线等权平均MSE后开方，单位pp，非MAE。胜出数只作配对描述，不是统计显著性。</p><table><tr><th>预算</th><th>评价对象</th><th>ρ</th><th>读图±pp</th><th>线性RMSE</th><th>平滑RMSE</th><th>平滑较优曲线</th></tr>'''+table+'''</table><h2>解释限制</h2><p>“均值代理”是以原图估均值固定为参考，不能解释为真实潜在均值验证。“带噪声观测”采用同一批共享基线的联合扰动，不是新实验独立观测。输入误差和参考误差有相关性。两模型的训练/留出点完全相同，2档与3档之间留出集合仍不同。所有模型拟合只用已测点；留出响应和SEM仅参与评分与评分噪声生成。</p><p>此模型是固定先验的探索性候选。没有证明最优超参数、所有平滑模型优劣或跨研究泛化。仍需要训练内部选参及新的外部数据。未输出未经校准的置信区间。</p><p><a href="summary.json">情景汇总</a> · <a href="curve_metrics.json">逐条件指标</a> · <a href="nominal_predictions.json">逐点预测</a> · <a href="protocol.json">运行协议</a> · <a href="checks.json">计算检查</a></p></html>''',encoding='utf-8')
print(json.dumps([r for r in summary if r['rho']==0 and r['digit']==2],indent=2))
