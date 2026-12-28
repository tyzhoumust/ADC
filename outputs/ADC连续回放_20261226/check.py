from pathlib import Path
O=Path(__file__).parent
s=(O/'extra.py').read_text(encoding='utf-8-sig').split("write('extra_actions")[0]
s=s.replace("import pandas as pd","import pandas as pd\nB=5000").replace(" for rho in [0,.5,1]:"," for rho in [0]:").replace("replay(tuple(seq),'uniform',rho,h)","replay(tuple(ct)+path,'control_first',rho,h)").replace("261226+ai","271226+ai")
s=s.replace(" for rho in [0]:"," Y=mu+np.random.default_rng(271226+ai).normal(size=(B,24))*s+np.random.default_rng(771226+ai).uniform(-2,2,(B,24))\n for rho in [0]:")
exec(s)
f=pd.DataFrame(res).groupby(['adc','method','budget']).mse.mean().pow(.5).unstack()
print(f.round(3).to_string());f.to_csv(O/'check5000.csv')
