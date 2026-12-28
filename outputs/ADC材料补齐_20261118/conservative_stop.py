"""Run a single prespecified conservative score, preserving prior noise seeds and paths."""
from pathlib import Path
p=Path(__file__).with_name('sequential_followup.py')
s=p.read_text(encoding='utf-8')
s=s.replace("ADC逐步测量误停核验_20261214","ADC保守停止试点_20261214")
marker='rawridge=ridge'
new='''def nested(a,y,s,w):
 losses=[]
 for j in range(len(y)):
  keep=np.arange(len(y))!=j
  pred,_=fit(a[keep],y[keep],s[keep],a[[j]],w)
  losses.append(float((pred[0]-y[j])**2))
 losses=np.array(losses)
 return float(np.sqrt(losses.mean()+2*losses.std(ddof=1)/np.sqrt(len(losses))))
'''
s=s.replace(marker,new+'\n'+marker)
s=s.replace("stop=protocol['stop']","stop='sqrt(mean nested LOO squared error + 2*SD(loss)/sqrt(n)) <=10pp twice; min6 mixed; cap18; fold dependence means this is a heuristic margin NOT a confidence bound'")
s=s.replace("small computational diagnostic, not stable Monte Carlo estimate; all prior nominal schedules retained in baseline; no threshold changes","single prespecified conservative candidate; same seeds, acquired-only score; mean-proxy target; 20 draws diagnostic only; nominal historical baseline files are unchanged historical comparisons, not conservative nominal reruns")
exec(compile(s,str(p),'exec'))
