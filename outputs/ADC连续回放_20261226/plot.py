from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
O=Path(__file__).parent
d=pd.read_csv(O/'all_curve.csv');t=pd.read_csv(O/'all_targets.csv')
print(t.query("method=='full'").to_string(index=False))
print(d.query("method=='full' and rho==0 and adc=='OBI-992'").to_string(index=False))
fig,ax=plt.subplots(1,2,figsize=(12,5))
for a,adc in zip(ax,['OBI-992','Dato-DXd']):
 for m,l,col in [('uniform','随机','#9aa7b3'),('variance','原规则 / 先补对照再随机','#bf5c2b'),('control_geometry','先补对照再几何选点','#8252ac'),('ALC','ALC 改编','#1478bc'),('full','全候选方差规则','#008269')]:
  g=d[(d.adc==adc)&(d.rho==0)&(d.method==m)]
  a.plot(g.budget,g.rmse,'o-',lw=2,ms=4,label=l,color=col)
 a.axhline(10,ls='--',color='#233856',lw=1);a.set_xticks(range(8,19));a.set_ylim(4.5,14.5);a.set_title(adc,loc='left',fontweight='bold');a.set_xlabel('累计测量次数（含对照重复）');a.grid(axis='y',alpha=.14);a.spines[['top','right']].set_visible(False)
ax[0].set_ylabel('额外响应预测 RMSE（百分点）')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
fig.suptitle('连续测量回放  |  Li 图估开发集，假设对照重复独立，虚线为 10 pp',fontsize=14)
fig.tight_layout(rect=(0,.09,1,.95));fig.savefig(O/'curves.png',dpi=155)
