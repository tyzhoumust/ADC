"""Evaluate the frozen Li-derived rule on independent Khera figure panels."""
import csv
import hashlib
import html
import importlib.util
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"ADC固定剂量_最少比例验证_20261031/run_ratio_budget.py"
spec=importlib.util.spec_from_file_location("li_ratio_budget", SOURCE)
li=importlib.util.module_from_spec(spec); spec.loader.exec_module(li)


def read(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def ratios(values):
    return ";".join(str(float(p)) for p in values)


def fixed_plan(levels, n):
    ideal=[levels[0]+(levels[-1]-levels[0])*i/(n-1) for i in range(n)]
    return min((s for s in itertools.combinations(levels,n) if s[-1]==levels[-1]),
               key=lambda s:(round(sum((p-q)**2 for p,q in zip(s,ideal)),8),s))


def weights(selected, target, model):
    return [li.predict({p:float(p==s) for p in selected},target,model) for s in selected]


bars=read("Khera_Fig5_digitized.csv")
data=read("Khera_DeltaK.csv")
curves={panel:{float(r["p_positive_pct"]):float(r["deltaK_neg_pp"]) for r in data if r["panel"]==panel}
        for panel in sorted({r["panel"] for r in data})}
bar_lookup={(r["panel"],float(r["p_positive_pct"])):r for r in bars if r["include"]=="True"}


def epsilon_pp(panel,p):
    r=bar_lookup[panel,p]
    if r["axis_segment"]=="upper": return 2*100/27
    return 2*100/(243 if panel in "GHI" else 180 if panel in "DEF" else 179)


predictions=[]
plans=[]
for panel,curve in curves.items():
    metadata=next(r for r in data if r["panel"]==panel)
    levels=sorted(curve)
    h=levels[-1]
    low=min(levels[:-1],key=lambda p:(abs(p-(33.3/80)*h),p))
    selected=(low,h)
    baseline=(levels[0],h)
    models=[("frozen_mean_rule","linear_interp",selected),
            ("frozen_worst_rule","quadratic_zero",selected),
            ("fixed_endpoints_linear","linear_interp",baseline),
            ("fixed_endpoints_quadratic","quadratic_zero",baseline),
            ("posthoc_three_geometry_linear","linear_interp",fixed_plan(levels,3))]
    for model in li.MODELS:
        models.extend(("random_two_"+model,model,s) for s in itertools.combinations(levels,2) if s[-1]==h)
    for strategy,model,s in models:
        plans.append({"study":"Khera2022","panel":panel,"adc":metadata["adc"],"design":metadata["design"],
                      "strategy":strategy,"model":model,"budget":len(s),"selected_p_pct":ratios(s),
                      "exact_Li_ratios_available":False,"selection_used_target_response":False,
                      "geometry_equals_endpoint_baseline":s==baseline})
        measured={p:curve[p] for p in s}
        for target,y in curve.items():
            if target in s: continue
            estimate=li.predict(measured,target,model)
            w=weights(s,target,model)
            # DeltaK shares one baseline. Propagate the common baseline once, with its combined coefficient.
            bound=abs(sum(w)-1)*epsilon_pp(panel,0)+sum(abs(v)*epsilon_pp(panel,p) for v,p in zip(w,s))+epsilon_pp(panel,target)
            error=abs(estimate-y)
            predictions.append({"study":"Khera2022","panel":panel,"adc":metadata["adc"],"dose_nM":metadata["dose_nM"],
                "design":metadata["design"],"strategy":strategy,"model":model,"budget":len(s),"selected_p_pct":ratios(s),
                "held_p_pct":target,"observed_DeltaK_pp":y,"predicted_DeltaK_pp":estimate,"absolute_error_pp":error,
                "abs_error_lower_2pixel_pp":max(0,error-bound),"abs_error_upper_2pixel_pp":error+bound,
                "pixel_bound_not_confidence_interval_pp":bound})

summary=[]
for panel in curves:
    for strategy in sorted({r["strategy"] for r in predictions if r["panel"]==panel}):
        rows=[r for r in predictions if r["panel"]==panel and r["strategy"]==strategy]
        result={k:rows[0][k] for k in ("study","panel","adc","dose_nM","design","strategy","model","budget")}
        result.update(selected_p_pct=rows[0]["selected_p_pct"] if not strategy.startswith("random") else "uniform_all_upper_anchored_pairs",
            n_distinct_evaluation_points=len({r["held_p_pct"] for r in rows}),
            MAE_pp=sum(r["absolute_error_pp"] for r in rows)/len(rows),
            max_abs_error_pp=max(r["absolute_error_pp"] for r in rows),
            MAE_lower_2pixel_pp=sum(r["abs_error_lower_2pixel_pp"] for r in rows)/len(rows),
            MAE_upper_2pixel_pp=sum(r["abs_error_upper_2pixel_pp"] for r in rows)/len(rows))
        for threshold in (5,10,15):
            result[f"passes_exploratory_MAE{threshold}"]=result["MAE_pp"]<=threshold
        summary.append(result)
write("external_predictions.csv",predictions);write("external_summary.csv",summary);write("external_plans.csv",plans)

# Compare budgets only on the same unmeasured target; the three-point arm is post hoc.
common=[]
for three in (r for r in predictions if r["strategy"]=="posthoc_three_geometry_linear"):
    two=next(r for r in predictions if r["strategy"]=="frozen_mean_rule" and
             r["panel"]==three["panel"] and r["held_p_pct"]==three["held_p_pct"])
    common.append({"study":"Khera2022","panel":three["panel"],"adc":three["adc"],"design":three["design"],
                   "held_p_pct":three["held_p_pct"],"two_selected_p_pct":two["selected_p_pct"],
                   "three_selected_p_pct":three["selected_p_pct"],
                   "two_abs_error_pp":two["absolute_error_pp"],"three_abs_error_pp":three["absolute_error_pp"],
                   "comparison_status":"posthoc_geometric_three_point_diagnostic; same held target"})
write("external_budget_common_targets.csv",common)

# Validate prediction implementation and the frozen protocol from persisted records.
import numpy as np
max_diff=0
for r in predictions:
    s=[float(p) for p in r["selected_p_pct"].split(";")]
    x=np.array(s); y=np.array([curves[r["panel"]][p] for p in s]); t=r["held_p_pct"]
    assert t not in s and len(s)==r["budget"] and max(s)<100
    if r["model"]=="linear_interp": pred=float(np.interp(t,np.r_[0,x],np.r_[0,y]))
    else:
        coef=np.linalg.lstsq(np.column_stack((x/100,(x/100)**2)),y,rcond=None)[0]
        pred=float(np.array([t/100,(t/100)**2])@coef)
    max_diff=max(max_diff,abs(pred-r["predicted_DeltaK_pp"]))
assert max_diff<1e-8
primary=[r for r in summary if r["strategy"]=="frozen_mean_rule"]
assert len(primary)==9 and all(r["n_distinct_evaluation_points"]==2 for r in primary)
audit={"status":"passed","external_study_count":1,"primary_fixed_total_panels":6,"secondary_fixed_negative_panels":3,
       "valid_nonzero_conditions":36,"excluded_p100_columns":6,"digitized_columns_including_controls":51,
       "exact_33_3_and_80_validation":False,"mean_rule_equals_endpoint_baseline_all_panels":True,
       "max_numpy_prediction_difference_pp":max_diff,"prediction_rows_not_samples":len(predictions),
       "frozen_protocol_sha256":hashlib.sha256((HERE/"验证规则冻结.md").read_bytes()).hexdigest(),
       "Li_source_script_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
       "figure_sha256":hashlib.sha256((HERE/"Khera2022_Fig5.jpg").read_bytes()).hexdigest(),
       "digitization_error":"deterministic +/-2 pixels per bar mean; not a statistical CI"}
(HERE/"external_verification.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
for r in primary: print(json.dumps(r,ensure_ascii=True))
print("PRIMARY_MEAN_MAE",np.mean([r["MAE_pp"] for r in primary if r["design"]=="fixed_total_10000"]))
print("SECONDARY_MEAN_MAE",np.mean([r["MAE_pp"] for r in primary if r["design"]=="fixed_negative_5000"]))

def display(r,k):
    if k=="selected_p_pct": return "; ".join(f"{float(p):.3f}".rstrip("0").rstrip(".") for p in r[k].split(";"))
    return f"{r[k]:.2f}" if isinstance(r[k],float) else str(r[k])


def tab(rows,fields):
    return "<div class='scroll'><table><thead><tr>"+"".join(f"<th>{html.escape(label)}</th>" for _,label in fields)+"</tr></thead><tbody>"+"".join(
        "<tr>"+"".join("<td>"+html.escape(display(r,k))+"</td>" for k,_ in fields)+"</tr>" for r in rows)+"</tbody></table></div>"
fields=[("adc","ADC"),("dose_nM","剂量/nM"),("selected_p_pct","测量比例/%"),("MAE_pp","未测MAE/pp"),
        ("max_abs_error_pp","最大误差/pp"),("MAE_lower_2pixel_pp","2像素扰动下MAE下界"),("MAE_upper_2pixel_pp","2像素扰动下MAE上界")]
doc="""<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>固定剂量比例方案：独立研究验证</title><style>body{font:16px/1.65 'Microsoft YaHei',sans-serif;background:#f3f6f8;color:#19334b;margin:0}main{max-width:1180px;margin:auto;padding:28px 20px}h1{font-size:28px}h2{font-size:21px}section{background:white;border:1px solid #d8e2ea;border-radius:10px;padding:20px;margin:18px 0}.note{background:#fff0da;padding:17px;border-left:5px solid #ae5a18}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #dbe4eb;text-align:left;white-space:nowrap}th{background:#eef3f7}a{color:#14659e}img{max-width:100%;height:auto}@media print{body{background:white}section{break-inside:avoid}main{padding:0}}</style><main>
<h1>两档靶阳性比例方案：独立研究验证</h1><p>2026-10-31 · Li来源规则 → Khera 2022独立研究 · 固定剂量</p>
<div class='note'>已完成外部来源检查。两档方案在部分载荷上明显失效，不能将Li中的候选当成通用最少方案。Khera横坐标与Li不同，本轮验证的是预先记录的网格适配规则，不是精确33.3%/80%的复现。</div>
<section><h2>主分析：固定总量10,000细胞/孔</h2><p>每个ADC为一个已知剂量下的独立面板，测25%和90%并保留p=0，预测50%与75%。使用在Li中固定的分段线性插值。六个面板同属一篇研究，不能算成六个独立研究。</p>"""+tab([r for r in primary if r["design"]=="fixed_total_10000"],fields)+"""<p>断轴分别标定；100%阳性组排除，因为没有初始靶阴性细胞。图示误差类型未明确，表中扰动界只是读图敏感性范围。</p></section>
<section><h2>次分析：固定5,000个靶阴性细胞/孔</h2><p>供体数0/1000/2500/5000/7500换算为p=0/16.667/33.333/50/60%。本设计总密度变化，与上表分别报告。</p>"""+tab([r for r in primary if r["design"]=="fixed_negative_5000"],fields)+"""</section>
<section><h2>本轮能说明什么</h2><p>外部研究包含快速饱和、渐变和非单调曲线。相同两档预算不足以覆盖全部形状。部分图估活性超过1，因此DeltaK可以为负或超过100 pp；这是归一化信号之差，不能直接称绝对死亡率。</p><p>适配后的两档恰好与端点基线重合，所以本数据不能证明比例选择优于端点选点。已有插值或二次拟合也不构成新模型创新。</p><p><a href='结果解读.md'>完整结果解读与后续安排</a> · <a href='external_summary.csv'>所有方法汇总</a> · <a href='external_predictions.csv'>逐点预测</a> · <a href='Khera_Fig5_digitized.csv'>均值与误差条提取</a> · <a href='Kopetz2025_source_data.xlsx'>新取得的作者源数据表</a> · <a href='固定剂量候选复核.csv'>候选复核记录</a> · <a href='验证规则冻结.md'>规则记录</a></p></section>
<section><h2>可核验原图</h2><p><a href='https://pmc.ncbi.nlm.nih.gov/articles/PMC8832507/'>Khera原文</a>；作者已公开的图像，图值数字化为本项目计算。</p><img src='Khera2022_Fig5.jpg' alt='Khera Figure 5 original published figure'></section></main></html>"""
(HERE/"index.html").write_text(doc,encoding="utf-8")
