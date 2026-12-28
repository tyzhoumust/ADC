from pathlib import Path
import numpy as np,csv,json,ast
R=Path(__file__).resolve().parents[2]/'outputs';O=R/'ADC共享对照比较_20261222';O.mkdir(exist_ok=True)
p=json.loads((R/'ADC逐步测量试点_20261214/protocol.json').read_text(encoding='utf8'))
def write(n,x):
 with (O/n).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
rows=list(csv.DictReader((R/'ADC测量预算分配_20261129/输入条件与用途.csv').open(encoding='utf-8-sig')))
test=np.array(p['test']);c=test//6*6;B=2000
(O/'protocol.json').write_text(json.dumps(dict(parent=p,seed=221226,draws=B,budgets=[8,12,18],order='previous',methods=['mixed','delta_diag','delta_gls'],primary='same six held points, proxy RMSE; independent Gaussian SEM + uniform digit +/-2; nested in training LOO alpha; full vs diagonal delta covariance',scope='development only'),indent=2))
out=[];pts=[];dec=[]
for ai,adc in enumerate(['OBI-992','Dato-DXd']):
 rr=[r for r in rows if r['adc']==adc];assert [int(r['bar_index']) for r in rr]==list(range(24))
 mu,s,d,q=np.array([[float(r[k]) for r in rr] for k in ['mean','SEM','dose_nM','positive_pct']])
 x=np.log10(d/.5);z=(q-20)/60;X=np.column_stack([x,z,x*x,x*z,z*z])
 rng=np.random.default_rng(221226+ai);Y=np.vstack([mu,mu+rng.normal(size=(B,24))*s+rng.uniform(-2,2,(B,24))]);truth=mu[c]-mu[test]
 for b in [8,12,18]:
  ids=np.array(sorted(p['initial'][4:]+p['orders']['previous'][:b-8]));assert not set(ids)&set(test)
  n=len(ids);ci=ids//6*6;v=s*s+4/3
  V=np.diag(v[ids])+(ci[:,None]==ci[None,:])*v[ci]
  for method in ['mixed','delta_diag','delta_gls']:
   mixed=method=='mixed';A=Y[:,ids] if mixed else Y[:,ci]-Y[:,ids]
   cov=np.diag(np.maximum(s[ids],1)**2) if mixed else np.diag(np.diag(V)) if method=='delta_diag' else V
   def weights(t,target,alpha):
    a=X[ids[t]];sd=a.std(0);sd[sd<1e-12]=1
    f=lambda u:np.column_stack([np.ones(len(u)),(u-a.mean(0))/sd])
    U=f(a);W=np.linalg.inv(cov[np.ix_(t,t)]);W/=np.diag(W).mean()
    return f(X[target])@np.linalg.solve(U.T@W@U+np.diag([0]+[alpha]*5),U.T@W)
   losses=[];pred=[]
   for alpha in p['alphas']:
    h=-np.eye(n)
    for j in range(n):
     t=np.delete(np.arange(n),j);h[j,t]=weights(t,[ids[j]],alpha)[0]
    losses.append(((A@h.T)**2).mean(1));pred.append(A@weights(np.arange(n),test,alpha).T)
   fit=np.array(pred)[np.argmin(losses,axis=0),np.arange(B+1)]
   delta=Y[:,c]-fit if mixed else fit;e=delta-truth;loss=(e[1:]**2).mean(1)
   if mixed:
    base=loss;u=Y[1:,c]-mu[c];m=fit[1:]-mu[test];parts=[(u*u).mean(),m.var(0).mean(),(m.mean(0)**2).mean(),-2*(u*m).mean()]
    assert abs(sum(parts)-loss.mean())<1e-8
    dec.append(dict(adc=adc,budget=b,control_MSE=parts[0],mixed_variance=parts[1],mixed_bias2_vs_proxy=parts[2],cross=parts[3],total=loss.mean(),control_only_RMS=np.sqrt(v[c].mean())))
   if method=='delta_diag':diag=loss
   diff=loss-(diag if method=='delta_gls' else base)
   out.append(dict(adc=adc,budget=b,method=method,nominal_RMSE=np.sqrt(np.mean(e[0]**2)),proxy_RMSE=np.sqrt(loss.mean()),future_RMSE=np.sqrt(loss.mean()+np.mean(s[c]**2+s[test]**2)),vs='delta_diag' if method=='delta_gls' else 'mixed',paired_MSE=diff.mean(),MCSE=diff.std(ddof=1)/np.sqrt(B)))
   for j,i in enumerate(test):
    lo,hi=np.quantile(delta[1:,j],[.025,.975]);pts.append(dict(adc=adc,budget=b,method=method,dose=d[i],p=q[i],observed=truth[j],nominal=delta[0,j],error=e[0,j],proxy_RMSE=np.sqrt(np.mean(e[1:,j]**2)),input_lo=lo,input_hi=hi))
write('comparison.csv',out);write('points.csv',pts);write('decomposition.csv',dec)
for a in out:print(a['adc'],a['budget'],a['method'],*[round(a[k],2) for k in ['nominal_RMSE','proxy_RMSE','future_RMSE','paired_MSE','MCSE']])
print(dec[2],dec[-1])
