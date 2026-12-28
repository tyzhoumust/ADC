from pathlib import Path
import pandas as pd
d=pd.read_csv('value.csv')
assert len(d)==900 and (d.cost.round(6)==(d.b+d.confirm).round(6)).all()
for cuts in [[30],[20,30,40]]:
 z=d[d.cut.isin(cuts)].groupby(['method','b','margin']).agg(worst=('skipped_hit','max'),cost=('cost','max'),avg=('cost','mean')).reset_index()
 z.to_csv('joint'+str(len(cuts))+'.csv',index=False)
assert len(pd.read_csv('points.csv'))==360
print('OK')
