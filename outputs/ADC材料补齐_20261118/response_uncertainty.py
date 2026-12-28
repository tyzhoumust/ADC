"""Frozen round-1 folds; sensitivity propagation, not calibrated latent-truth inference."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import csv, json, hashlib, html
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/ADC剂量比例误差传播_20261129'
OUT.mkdir(exist_ok=True)
OLD = ROOT/'outputs/ADC剂量比例预测第一轮_20261128'
SRC = ROOT/'outputs/图中数值提取_Li_ABL206_20261029/Li_Fig4A-C_means_and_SEM.csv'
AUDIT = ROOT/'outputs/ADC固定剂量_最少比例验证_20261031/audited_input.csv'
read = lambda p: list(csv.DictReader(p.open(encoding='utf-8-sig')))
raw, audited = read(SRC), read(AUDIT)
previous = json.loads((OLD/'predictions.json').read_text(encoding='utf-8'))
fits = json.loads((OLD/'training_selection.json').read_text(encoding='utf-8'))
ALPHAS = [.0001, .001, .01, .1, 1, 10]
B = 5000
rng = np.random.default_rng(20261129)
scenarios = [dict(name=f'rho{r}_digit{d}',rho=r,digit=d,eta=0.,scale=1.)
             for r in [-.15,0.,.5] for d in [0.,2.]]
scenarios += [dict(name=f'crossdose_rho{r}',rho=r,digit=2.,eta=.5,scale=1.) for r in [0.,.5]]
scenarios += [dict(name=f'SEM_scale{s}',rho=0.,digit=2.,eta=0.,scale=s) for s in [.75,1.25]]
BASE = 'rho0.0_digit2.0'
rows, sources, tuning, diagnostic, checks = [], [], [], [], []

def feature(a):
    d,p=np.log10(a[:,0]),a[:,1]/100
    return np.column_stack([np.ones(len(a)),d,p,d*d,d*p,p*p])

def ridge_weights(a,b,alpha):
    x,z=feature(a),feature(b)
    m,s=x[:,1:].mean(0),x[:,1:].std(0);s[s<1e-12]=1
    x[:,1:]=(x[:,1:]-m)/s;z[:,1:]=(z[:,1:]-m)/s
    reg=np.eye(6)*alpha;reg[0,0]=0
    return z@np.linalg.solve(x.T@x+reg,x.T)

def linear_weights(a,b,twod):
    ds=np.unique(a[:,0]);w=[]
    for d,p in b:
        wp=[]
        for v in ds:
            ids=np.where(a[:,0]==v)[0];ids=ids[np.argsort(a[ids,1])]
            row=np.zeros(len(a))
            row[ids]=[np.interp(p,a[ids,1],np.eye(len(ids))[:,j]) for j in range(len(ids))] if twod else 1/len(ids)
            wp.append(row)
        wd=np.array([np.interp(np.log10(d),np.log10(ds),np.eye(len(ds))[:,j]) for j in range(len(ds))])
        w.append(wd@np.array(wp))
    return np.array(w)

def write_csv(name,data):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

for adc in ['Dato-DXd','OBI-992']:
    rr=[r for r in audited if r['adc']==adc]
    a=np.array([[float(r['dose_nM']),float(r['p_positive_pct'])] for r in rr])
    y=np.array([float(r['deltaK_neg_pp']) for r in rr])
    ds=np.unique(a[:,0]);ps=np.unique(a[:,1])
    bars=[next(r for r in raw if r['adc']==adc and float(r['dose_nM'])==d and float(r['target_positive_pct'])==p) for d in ds for p in [0.,*ps]]
    mu=np.array([float(r['mean_pct']) for r in bars]);sem=np.array([float(r['error_pct']) for r in bars])
    D=np.zeros((20,24))
    for i,(d,p) in enumerate(a):
        j=list(ds).index(d)*6;D[i,j]=1;D[i,j+1+list(ps).index(p)]=-1
    assert np.allclose(D@mu,y,atol=1e-10)
    baseline=mu.reshape(4,6)[:,0]
    for d in ds:
        diagnostic.append(dict(adc=adc,kind='baseline',dose=d,p=0.,observed=float(baseline[list(ds).index(d)]),predicted='',error='',baseline_error='',mixed_error=''))
    for fit in [f for f in fits if f['adc']==adc]:
        task,d,p=fit['task'],fit['held_dose'],fit['held_p']
        tr=np.ones(20,dtype=bool)
        if d is not None: tr &= a[:,0]!=d
        if p is not None: tr &= a[:,1]!=p
        te=a[:,0]==d if task=='dose' else a[:,1]==p if task=='ratio' else (a[:,0]==d)&(a[:,1]==p)
        A,T=a[tr],a[te];idx=np.flatnonzero(te)
        assert not np.any(tr&te) and np.all((T>=A.min(0))&(T<=A.max(0)))
        weights={'dose_only':linear_weights(A,T,False),'bilinear':linear_weights(A,T,True),'quadratic_ridge':ridge_weights(A,T,fit['alpha'])}
        allw=np.array([ridge_weights(A,T,alpha) for alpha in ALPHAS])
        # Training-only inner-CV quadratic forms allow re-selection on every simulated draw.
        inner=[]
        for axis in ([0] if task=='dose' else [1] if task=='ratio' else [0,1]):
            for v in np.unique(A[:,axis]):
                va=A[:,axis]==v;inner.append((~va,va))
        qs=[]
        for alpha in ALPHAS:
            q=np.zeros((len(A),len(A)))
            for it,iv in inner:
                h=np.zeros((sum(iv),len(A)));h[:,it]=ridge_weights(A[it],A[iv],alpha);h[:,iv]-=np.eye(sum(iv))
                q+=h.T@h/sum(iv)/len(inner)
            qs.append(q)
        qs=np.array(qs)
        scores=np.einsum('i,kij,j->k',y[tr],qs,y[tr])
        assert np.allclose(scores,fit['inner_scores']) and ALPHAS[int(scores.argmin())]==fit['alpha']
        for model,w in weights.items():
            nom=w@y[tr]
            for j,i in enumerate(idx):
                old=next(r for r in previous if r['adc']==adc and r['task']==task and r['model']==model and r['dose']==a[i,0] and r['p']==a[i,1])
                assert abs(nom[j]-old['predicted'])<1e-8
                if model=='bilinear':
                    h=w[j]@D[tr]-D[i];bc=np.arange(24)%6==0
                    diagnostic.append(dict(adc=adc,kind=task,dose=a[i,0],p=a[i,1],observed=y[i],predicted=nom[j],error=nom[j]-y[i],baseline_error=float(h[bc]@mu[bc]),mixed_error=float(h[~bc]@mu[~bc])))
        for sc in scenarios:
            corr=np.full((6,6),sc['rho']);np.fill_diagonal(corr,1.)
            dc=np.full((4,4),sc['eta']);np.fill_diagonal(dc,1.)
            cs=np.kron(dc,corr)*np.outer(sem,sem)*sc['scale']**2
            cg=np.eye(24)*sc['digit']**2/3
            cov=cs+cg
            eig=np.linalg.eigvalsh(cs);assert min(eig)>-1e-8
            err=rng.multivariate_normal(np.zeros(24),cs,B)+rng.uniform(-sc['digit'],sc['digit'],(B,24))
            Y=y[tr]+err@D[tr].T
            held=err@D[te].T
            # Future independently repeated n=3 mean, not a single well; no digitization added to the future measurement.
            future=rng.multivariate_normal(np.zeros(len(T)),D[te]@cs@D[te].T,B)
            inner_scores=np.einsum('bi,kij,bj->bk',Y,qs,Y,optimize=True)
            selected=inner_scores.argmin(1)
            cand=np.einsum('kti,bi->bkt',allw,Y,optimize=True)
            reselected=cand[np.arange(B),selected]
            counts=np.bincount(selected,minlength=len(ALPHAS))
            tuning.append(dict(adc=adc,task=task,held_dose=d,held_p=p,scenario=sc['name'],nominal_alpha=fit['alpha'],**{f'alpha_{v}_fraction':float(counts[k]/B) for k,v in enumerate(ALPHAS)}))
            for model in [*weights,'ridge_reselected']:
                w=weights['quadratic_ridge'] if model=='ridge_reselected' else weights[model]
                P=w@D[tr];H=P-D[te];nom=w@y[tr]
                if model=='bilinear' and task=='ratio':
                    assert np.allclose(H[:,np.arange(24)%6==0],0.,atol=1e-12)
                pred=reselected if model=='ridge_reselected' else Y@w.T
                ep=pred-nom;res=pred-y[te]-held
                pi=pred+future
                mean_ci=np.quantile(pred,[.025,.975],axis=0)
                obs_ci=np.quantile(pi,[.025,.975],axis=0)
                same_ci=np.quantile(res,[.025,.975],axis=0)
                vp=np.diag(P@cov@P.T);vt=np.diag(D[te]@cov@D[te].T);cx=np.diag(P@cov@D[te].T)
                var=np.diag(H@cov@H.T)
                assert np.allclose(var,vp+vt-2*cx)
                if model!='ridge_reselected':
                    # Verify exact analytic moments against simulation without overstating Monte Carlo precision.
                    empirical=np.mean(res**2,axis=0);expected=(nom-y[te])**2+var
                    z=np.abs(empirical-expected)/(np.std(res**2,axis=0,ddof=1)/np.sqrt(B)+1e-9)
                    assert max(z)<7
                    checks.append(float(max(z)))
                for j,i in enumerate(idx):
                    rows.append(dict(adc=adc,task=task,dose=a[i,0],p=a[i,1],model=model,scenario=sc['name'],rho=sc['rho'],crossdose_rho=sc['eta'],digit_halfwidth=sc['digit'],sem_scale=sc['scale'],observed_figure_mean=y[i],nominal_prediction=nom[j],nominal_error=nom[j]-y[i],sim_prediction_mean=float(pred[:,j].mean()),input_mean_lo=mean_ci[0,j],input_mean_hi=mean_ci[1,j],future_n3_mean_lo=obs_ci[0,j],future_n3_mean_hi=obs_ci[1,j],same_figure_error_lo=same_ci[0,j],same_figure_error_hi=same_ci[1,j],mean_proxy_expected_sqerror=float(np.mean((pred[:,j]-y[i])**2)),same_figure_expected_sqerror=float(np.mean(res[:,j]**2)),future_mean_expected_sqerror=float(np.mean((pi[:,j]-y[i])**2)),same_figure_prob_abs_error_le10=float(np.mean(abs(res[:,j])<=10)),prediction_variance_mc=float(pred[:,j].var()),heldout_variance=vt[j],prediction_heldout_cov_mc=float(np.mean((pred[:,j]-pred[:,j].mean())*(held[:,j]-held[:,j].mean())))))
                    if model!='ridge_reselected':
                        h=H[j];bc=np.arange(24)%6==0
                        diag=np.diag(cs)
                        basevar=float(np.sum(h[bc]**2*diag[bc]));mixvar=float(np.sum(h[~bc]**2*diag[~bc]))
                        cross=float(h@cs@h-basevar-mixvar);digitvar=float(h@cg@h)
                        assert np.isclose(basevar+mixvar+cross+digitvar,var[j])
                        sources.append(dict(adc=adc,task=task,dose=a[i,0],p=a[i,1],model=model,scenario=sc['name'],squared_nominal_residual=(nom[j]-y[i])**2,baseline_sem_variance=basevar,mixed_sem_variance=mixvar,sem_covariance_signed=cross,digit_variance=digitvar,total_error_variance=var[j],prediction_variance=vp[j],heldout_variance=vt[j],shared_covariance_correction=-2*cx[j],expected_same_figure_mse=(nom[j]-y[i])**2+var[j]))
    print(adc+' complete',flush=True)

write_csv('逐条件预测与不确定性.csv',rows)
write_csv('误差来源_固定参数解析分解.csv',sources)
write_csv('训练内重选参数频率.csv',tuning)
write_csv('插值误差_单培养与混培养分量.csv',diagnostic)

summary=[]
for sc in scenarios:
    for task in ['dose','ratio','joint']:
        for model in ['dose_only','bilinear','quadratic_ridge','ridge_reselected']:
            rr=[r for r in rows if r['scenario']==sc['name'] and r['task']==task and r['model']==model]
            summary.append(dict(scenario=sc['name'],task=task,model=model,n=len(rr),nominal_MAE=float(np.mean([abs(r['nominal_error']) for r in rr])),mean_proxy_RMSE=float(np.sqrt(np.mean([r['mean_proxy_expected_sqerror'] for r in rr]))),same_figure_RMSE=float(np.sqrt(np.mean([r['same_figure_expected_sqerror'] for r in rr]))),future_n3_mean_RMSE=float(np.sqrt(np.mean([r['future_mean_expected_sqerror'] for r in rr])))))
write_csv('情景汇总.csv',summary)
grouped=[]
nominal=[r for r in rows if r['scenario']==BASE and r['model']=='bilinear']
for axis in ['adc','dose','p']:
    for task in ['dose','ratio','joint']:
        for val in sorted({r[axis] for r in nominal if r['task']==task}):
            rr=[r for r in nominal if r['task']==task and r[axis]==val]
            grouped.append(dict(grouping=axis,value=val,task=task,n=len(rr),MAE=float(np.mean([abs(r['nominal_error']) for r in rr])),signed_error=float(np.mean([r['nominal_error'] for r in rr])),RMSE=float(np.sqrt(np.mean([r['nominal_error']**2 for r in rr])))))
write_csv('按ADC剂量比例分层误差.csv',grouped)
# Compare task difficulty on exactly the same 12 interior coordinates.
matched=[]
for task in ['dose','ratio','joint']:
    for adc in ['ALL','Dato-DXd','OBI-992']:
        rr=[r for r in nominal if r['task']==task and r['dose'] in [1.,2.] and r['p'] in [33.3,50.,66.7] and (adc=='ALL' or r['adc']==adc)]
        matched.append(dict(adc=adc,task=task,n=len(rr),MAE=float(np.mean([abs(r['nominal_error']) for r in rr])),RMSE=float(np.sqrt(np.mean([r['nominal_error']**2 for r in rr])))))
write_csv('相同12条件_任务比较.csv',matched)
protocol=dict(date='2026-11-29',seed=20261129,draws=B,scenarios=scenarios,source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),audit_sha256=hashlib.sha256(AUDIT.read_bytes()).hexdigest(),folds='exact original 22 folds, 56 overlapping target-task pairs; 40 distinct source conditions',models='original three plus ridge training-only re-selection sensitivity',mean_interval='central 95% input propagation only, no model discrepancy or calibrated latent coverage',future_interval='independent new n=3 experimental mean using SEM; NOT individual observation; no future digitization',same_figure='joint perturbation of existing training and test bars, retaining shared p0 and assumed correlation',covariance='24 bars per ADC, Kronecker dose-correlation x within-dose correlation, scaled by SEM; p0 shared exactly through difference map',digitization='independent uniform +/- halfwidth per bar; shared p0 bar digitization reused, not independent per delta',sem_sensitivity='SEM scales .75 and 1.25 are stress assumptions, not estimated error-bar uncertainty',unknown='normalization denominator covariance, real dose/ratio covariance, SEM sampling uncertainty and pixel-axis systematic effects not identified; Gaussian working model n=3; no causal decomposition or calibrated CI',truth='digitized centers only; mean-proxy risks are conditional sensitivity, not observed latent-mean accuracy',tuning='reselected for every draw using training only, no test labels used; fixed-alpha analytic decomposition separately labeled')
(OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'checks.json').write_text(json.dumps(dict(original_predictions_reproduced=168,outer_folds=22,simulation_rows=len(rows),analytic_mc_checks=len(checks),max_standardized_moment_difference=max(checks),covariance_identity=True,source_difference_reconstruction=True,training_only_reselection=True),indent=2),encoding='utf-8')

def table(rr,keys=None):
    keys=keys or list(rr[0])
    labels={'adc':'ADC','task':'留出任务','n':'条件数','model':'方法','scenario':'误差情景','kind':'记录类型','dose':'剂量 nM','p':'初始阳性比例 %','MAE':'MAE pp','RMSE':'RMSE pp','nominal_MAE':'图估中心 MAE pp','grouping':'分组依据','value':'分组值','signed_error':'平均有符号误差 pp','observed':'图估值 pp','predicted':'预测值 pp','error':'误差 pp','baseline_error':'单培养残差分量 pp','mixed_error':'混培养负残差分量 pp','mean_proxy_RMSE':'图估中心参照风险 RMSE pp','same_figure_RMSE':'共享对照验证风险 RMSE pp','future_n3_mean_RMSE':'独立重复均值风险 RMSE pp','squared_nominal_residual':'名义残差平方','baseline_sem_variance':'单培养 SEM 方差','mixed_sem_variance':'混培养 SEM 方差','sem_covariance_signed':'SEM 协方差项','digit_variance':'读图方差','prediction_variance':'预测方差','heldout_variance':'留出读数方差','shared_covariance_correction':'共享协方差修正','metric':'评价对象','dose_only':'仅剂量基线','bilinear':'二维线性插值','quadratic_ridge':'二次 Ridge 固定参数','ridge_reselected':'二次 Ridge 重选参数','observed_figure_mean':'实测图估中心','nominal_prediction':'名义预测','nominal_error':'名义误差','input_mean_lo':'均值传播下限','input_mean_hi':'均值传播上限','future_n3_mean_lo':'未来均值观测下限','future_n3_mean_hi':'未来均值观测上限','same_figure_error_lo':'同图验证误差下限','same_figure_error_hi':'同图验证误差上限'}
    def fmt(x): return f'{x:.2f}' if isinstance(x,(float,np.floating)) else str(x)
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(labels.get(k,k))+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(labels.get(str(r[k]),fmt(r[k])))+'</td>' for k in keys)+'</tr>' for r in rr)+'</table></div>'

base=[r for r in summary if r['scenario']==BASE]
robust=[]
for task in ['dose','ratio','joint']:
    for metric in ['mean_proxy_RMSE','same_figure_RMSE','future_n3_mean_RMSE']:
        wins={m:0 for m in ['dose_only','bilinear','quadratic_ridge','ridge_reselected']}
        for sc in scenarios:
            rr=[r for r in summary if r['task']==task and r['scenario']==sc['name']]
            wins[min(rr,key=lambda r:r[metric])['model']]+=1
        robust.append(dict(task=task,metric=metric,**wins))
write_csv('情景排名稳定性.csv',robust)
worst=sorted(nominal,key=lambda r:abs(r['nominal_error']),reverse=True)[:12]
decomp=[]
for task in ['dose','ratio','joint']:
    rr=[r for r in sources if r['scenario']==BASE and r['task']==task and r['model']=='bilinear']
    decomp.append(dict(task=task,**{k:float(np.mean([r[k] for r in rr])) for k in ['squared_nominal_residual','baseline_sem_variance','mixed_sem_variance','sem_covariance_signed','digit_variance','prediction_variance','heldout_variance','shared_covariance_correction']}))
doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>ADC剂量×比例预测：误差与不确定性</title><style>body{max-width:1250px;margin:36px auto;padding:0 24px;color:#163149;font:17px/1.75 "Microsoft YaHei",sans-serif}h1,h2{line-height:1.3}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #ccd6df;text-align:left}th{background:#eef4f8}.scroll{overflow-x:auto;margin:18px 0}.note{padding:18px;background:#edf6f4;border-left:4px solid #188475}a{color:#056998}code{word-break:break-all}</style><h1>ADC 剂量×比例预测：误差来源与不确定性</h1><p>2026-11-29｜延续第一轮固定留出协议｜Li 两种 ADC、40 个图估条件｜开发性干实验</p><div class="note">本轮完成逐条件预测误差、共享单培养基线与 SEM/数字化误差传播。没有新增独立数据，也没有声称已知真实潜在均值。所有区间都是指定误差模型下的传播结果，不含未知模型偏差，不能当作已校准的真实响应置信区间。</div>
<h2>1. 跨剂量是否确实更难：先用相同测试条件比较</h2><p>原先整剂量与整比例任务的测试坐标不同。本表限定到相同的 12 个内部条件（1、2 nM × 33.3%、50%、66.7% × 两个 ADC），比较二维线性插值；训练集仍遵循各自任务的行/列留出。因训练结构和数量不同，结果描述任务难度，不能解释为单独坐标的因果作用。</p>'''+table(matched)+'''<h2>2. 误差集中在哪里</h2><p>下表为二维线性插值；MAE/RMSE 为百分点，signed_error 正值表示高估额外响应。保留所有困难条件，不按误差筛掉数据。</p>'''+table(grouped)+'''<h2>3. 单培养基线为什么影响跨剂量</h2><p>ΔK = 单培养活性 − 混培养活性。对相同比例做跨剂量插值，误差可精确分成“单培养剂量曲线插值残差 − 混培养剂量曲线插值残差”；这只是算术分解，不能据此判断真实生物机制。同剂量的比例插值权重和为 1，共用的单培养基线在预测减实测时精确抵消；跨剂量留出时测试剂量的基线不在训练中，一般不能抵消。基线中心值与最差条件的分量见下表及 CSV。</p>'''+table([r for r in diagnostic if r['kind']=='baseline'])+table(sorted([r for r in diagnostic if r['kind']!='baseline'],key=lambda r:abs(r['error']),reverse=True)[:12])+'''<h2>4. 不确定性：三个不同问题</h2><p><b>图估均值预测：</b>input_mean_lo/hi 是训练柱均值受到 SEM 和读图扰动后的预测分布，含输入不确定性，不含未识别的模型偏差。mean_proxy_RMSE 以现有图估中心为参照，不是真实均值 RMSE。</p><p><b>带噪声观测预测：</b>future_n3_mean_lo/hi 对应独立重复的同规模 n=3 实验均值，用 SEM 加入新观测噪声；不是单孔/单次实验预测区间。未来实际测量不再加数字化噪声；训练仍含图估误差。</p><p><b>现有图表的配对验证：</b>same_figure_error_lo/hi 同时扰动训练与测试图柱，保留共享单培养基线及所假定的协方差。它与独立未来观测是不同问题。误差区间跨零不能解释为已经验证预测准确。</p><p>主情景为柱均值相关系数 0、每柱读图 ±2 pp，正态 SEM + 均匀读图误差。另测试同剂量相关 −0.15/0.5、无读图误差、跨剂量相关 0.5，以及 SEM ×0.75/1.25。共 10 情景，每情景每 ADC 5000 次模拟；跨情景是敏感性分析，不是十次独立验证。</p>'''+table(base)+'''<h2>5. 误差来源与协方差抵消</h2><p>下表单位为 pp²，是固定二维插值的解析分解。squared_nominal_residual 是对图估中心的残差平方，不是真实偏差平方。baseline/mixed 为单培养与混培养 SEM 方差，digit 为读图方差；协方差修正可以为负，不能强制解释为正的“贡献百分比”。</p>'''+table(decomp)+'''<h2>6. 哪些方法结论对误差假设稳健</h2><p>表内为各方法在 10 个情景中得到最低条件风险的次数；不是统计显著性检验。quadratic_ridge 固定第一轮训练所选参数；ridge_reselected 在每次模拟中仅用扰动后的训练数据重新调参，额外包含选参不稳定性。所有方法与情景保留完全相同的外层测试条件。</p>'''+table(robust)+'''<h2>7. 逐条件交付示例：误差最大的 12 个条件</h2><p>以下仅作定位，完整表保留全部条件和模型。名义误差为预测减图估值。</p>'''+table(worst,['adc','task','dose','p','observed_figure_mean','nominal_prediction','nominal_error','input_mean_lo','input_mean_hi','future_n3_mean_lo','future_n3_mean_hi','same_figure_error_lo','same_figure_error_hi'])+'''<h2>8. 适用范围与下一步</h2><p>目前只支持 Li 图中两个 ADC、对应细胞体系和读数下，0.5–5 nM、20–80% 训练范围内部的开发性插值评估。不能推广到其他 ADC、细胞组合、时间、端点比例、范围外剂量或人体剂量。两个 ADC 分别训练；数据已用于开发，不是独立验证。</p><p>SEM 估计本身、归一化分母的协方差、真实跨剂量/比例相关及共同坐标标定偏移均无法从现有图恢复。SEM 缩放与相关情景仅作压力测试；本轮没有模拟单孔误差，也没有证明 95% 区间具有真实覆盖率。图估残差可能混合真实非线性、抽样误差与数字化误差，不能仅凭分解认定生物机制。</p><p>接下来可在这套明确的预测终点和固定验证点上比较新增测量策略，优先检验是否能降低跨剂量预测误差；不能把本轮结果改写成“最优比例选点已解决”或“整个课题不可行”。</p><h2>完整文件</h2>'''+''.join(f'<p><a href="{f.name}">{f.name}</a></p>' for f in OUT.iterdir() if f.suffix in ['.csv','.json'])+'</html>'
conclusions='''<h2>本轮结论</h2><ul><li><b>跨剂量难点集中在 OBI-992。</b>同一组内部测试条件中，其跨剂量 MAE 16.90 pp、跨比例 5.10 pp；Dato-DXd 为 3.45 与 4.08 pp，不能概括为所有 ADC 跨剂量都更差。</li><li><b>单培养剂量曲线是重要误差来源。</b>OBI-992 在 1、2 nM 的单培养插值残差分别为 +19.85、−20.74 pp，解释了多比例同时高估/低估的算术结构。仍不能区分真实曲率与抽样或图估误差。</li><li><b>模型排名取决于预测对象。</b>跨剂量、联合留出中，二维插值在 10 个假设情景下均为本轮最低条件风险；跨比例的同图配对验证也如此。但跨比例的均值参照与未来独立观测风险中，重新调参 Ridge 与插值各在 5 个情景数值最低，尚不能声称稳定改善。</li><li><b>同图验证不能代替未来实验预测。</b>主情景下，比例插值的同图配对风险 RMSE 为 8.24 pp，而独立重复实验均值的风险为 13.12 pp；共享单培养对照的抵消使两者明显不同。这些是情景风险，不是新增实测误差。</li></ul>'''
doc=doc.replace('<h2>1. 跨剂量',conclusions+'<h2>1. 跨剂量')
doc=doc.replace('<h2>完整文件</h2>','<p>本轮用留出条件的图示 SEM 描述验证读数及未来同精度观测噪声；这些 SEM 没有用于模型拟合或调参，但因此区间属于回顾性误差传播，不能宣称已能为没有 SEM 的新条件自动给出可靠观测区间。5000 次模拟得到的细小排名差异可能受蒙特卡洛波动影响，未作显著性推断。</p><h2>完整文件</h2>')
(OUT/'误差与适用范围报告.html').write_text(doc,encoding='utf-8')
print(json.dumps(dict(matched=matched,base=base,robust=robust,checks=max(checks)),ensure_ascii=False,indent=2))
