from pathlib import Path
import openpyxl as o,csv,collections,re,hashlib,statistics
f=next(Path('outputs').rglob('*04_150*.csv'));a=list(csv.DictReader(f.open(encoding='utf-8-sig')))
w=o.load_workbook(next(Path().glob('ADC*二轮*.xlsx')),read_only=True,data_only=True);v=list(w.worksheets[1].values)[1:];obs=list(w.worksheets[3].values)[1:]

out=Path(__file__).parent
def write(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as h:
  c=csv.DictWriter(h,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
src=list(o.load_workbook(next(Path().glob('*模板(1)*xlsx')),read_only=True).worksheets[1].values)[1:]
assert len(a)==len(v)==len(src)==150 and len(set(r[4] for r in v))==150
exp=list(w.worksheets[2].values)[1:]
notes={1:'剂量与比例分别做，单轴分析，不拼二维',3:'追溯第1篇，防止同来源重复计数',12:'Fig5 已进固定剂量比例回算，9曲线36条件',15:'核对Fig4比例剂量与读数，GFP和CCK8不能直接相减',18:'12月源表与早期文件相同；补表2第5、11行相同，暂隔离',43:'固定比例，阴性计数与单培养药敏分开',79:'条件培养液，机制辅助',67:'固定条件检查',92:'单培养密度差，不能自动配对',10:'评估有限条件下哪些参数可辨识',11:'比较贝叶斯实验设计目标与当前预测目标',103:'梳理主动学习基线',106:'检查训练内参数辨识与预测任务差异',111:'复合模型设计方法参考'}
rows=[]
for x,r,y in zip(src,v,a):
 i=r[0];assert str(i)==y['文献序号'] and x[0]==i
 ids=[t[1] for t in exp if t[0]==i]
 rows.append(dict(序号=i,题目=r[2],DOI=r[3],PMID=r[4],模板是否缺PMID=not x[4],二轮实验数=len(ids),二轮观测行数=sum(t[0] in ids for t in obs),二轮实验ID=' | '.join(ids),十月末证据层级=y['证据层级'],十月末判定=y['本轮判定'],十月末理由=y['逐篇排除或待核理由'],本次重点备注非全面更新=notes.get(i,'')))
write('150篇追溯.csv',rows)
assert sum(r['二轮观测行数'] for r in rows)==91
h=[hashlib.sha256(x.read_bytes()).hexdigest() for x in Path().rglob('*58266*xlsx')];assert len(set(h))==1 and len(h)>=2
k=next(Path('outputs').rglob('Khera_DeltaK.csv'))
z=list(csv.DictReader(k.open(encoding='utf-8-sig')))
old=list(csv.DictReader((k.parent/'external_summary.csv').open(encoding='utf-8-sig')))
res=[]
for panel in sorted(set(r['panel'] for r in z)):
 g=[r for r in z if r['panel']==panel];v1={float(r['p_positive_pct']):float(r['deltaK_neg_pp']) for r in g}
 lo,u,t,hi=sorted(v1);e=[v1[lo]+(v1[hi]-v1[lo])*(i-lo)/(hi-lo)-v1[i] for i in (u,t)]
 mae=sum(map(abs,e))/2
 match=[r for r in old if r['panel']==panel and r['strategy']=='fixed_endpoints_linear' and r['study']=='Khera2022']
 assert abs(float(match[0]['MAE_pp'])-mae)<1e-6
 res.append(dict(panel=panel,adc=g[0]['adc'],design=g[0]['design'],dose_nM=g[0]['dose_nM'],low=lo,high=hi,p1=u,p2=t,error1=e[0],error2=e[1],MAE_pp=mae))
write('第12篇复算.csv',res)
print([(r['adc'],r['design'],round(r['MAE_pp'],2)) for r in res]);print(statistics.median(r['MAE_pp'] for r in res),sum(r['MAE_pp']<=10 for r in res))

