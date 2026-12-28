"""Reuse paired benchmark; choose GP prior by training-only LOO log predictive score."""
from pathlib import Path
p=Path(__file__).with_name('compare_smoothing.py')
s=p.read_text(encoding='utf-8').replace("ADC同点平滑比较_20261124","ADC训练内选参比较_20261124")
s=s.replace("tuning='none; fixed exploratory prior, not selected on test results'","tuning='training-only LOO Gaussian predictive log score; amplitudes 25/50/100 pp and length scales .2/.4/.8; tie grid order; selected once from nominal training means'")
s=s.replace("def kernel(x,y):\n return 50**2*(np.exp(-.5*((x[:,None]-y[None,:])/.4)**2)-np.exp(-.5*(x[:,None]/.4)**2)*np.exp(-.5*(y[None,:]/.4)**2))", "def kernel(x,y,amp=50,ell=.4):\n return amp**2*(np.exp(-.5*((x[:,None]-y[None,:])/ell)**2)-np.exp(-.5*(x[:,None]/ell)**2)*np.exp(-.5*(y[None,:]/ell)**2))")
old="W=np.linalg.solve(kernel(x[selected],x[selected])+Cs,kernel(x[test],x[selected]).T).T"
new="""candidates=[]
     for amp in [25,50,100]:
      for ell in [.2,.4,.8]:
       Q=np.linalg.inv(kernel(x[selected],x[selected],amp,ell)+Cs)
       alpha=Q@delta[selected];variance=1/np.diag(Q);loo_residual=alpha/np.diag(Q)
       score=float(np.mean(np.log(variance)+loo_residual**2/variance))
       candidates.append((score,amp,ell))
     score,amp,ell=min(candidates,key=lambda z:z[0])
     selections.append(dict(adc=adc,dose=dose,budget=k,rho=rho,digit=digit,amplitude=amp,length_scale=ell,training_loo_score=score))
     W=np.linalg.solve(kernel(x[selected],x[selected],amp,ell)+Cs,kernel(x[test],x[selected],amp,ell).T).T"""
assert old in s;s=s.replace(old,new).replace("rows=[];pointrows=[];checks=0","rows=[];pointrows=[];checks=0;selections=[]")
s=s.replace("('summary',summary),","('summary',summary),('selected_parameters',selections),")
s=s.replace('零均值、幅度50 pp、长度尺度0.4，未用留出结果调参','零均值；幅度25/50/100 pp与长度尺度0.2/0.4/0.8，通过训练点内部留一预测评分选择，未用外层留出结果调参')
s=s.replace('此模型是固定先验的探索性候选。','此模型是训练内部选参的探索性候选。每条曲线只有2或3个训练比例，内部留一评分很不稳定。参数仅在名义训练均值上选择一次，扰动阶段固定，因此未传播模型选择不确定性。本数据已用于此前开发，不能视为未触碰的确认性测试。')
exec(compile(s,str(p),'exec'))
