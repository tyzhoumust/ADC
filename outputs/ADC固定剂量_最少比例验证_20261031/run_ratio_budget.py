"""Retrospective fixed-dose ratio-budget benchmark. Python standard library only."""
import csv
import hashlib
import html
import itertools
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "图中数值提取_Li_ABL206_20261029"
LEVELS = (20.0, 33.3, 50.0, 66.7, 80.0)
ADCS = ("OBI-992", "Dato-DXd")
MODELS = ("linear_interp", "quadratic_zero")
LABELS = {"fixed_linear": "固定比例＋线性插值", "fixed_quadratic": "固定比例＋二次模型",
          "selected_linear": "来源ADC选比例＋线性插值", "selected_quadratic": "来源ADC选比例＋二次模型",
          "selected_joint": "来源ADC同时选比例与模型", "random_linear": "随机比例＋线性插值（穷举期望）",
          "random_quadratic": "随机比例＋二次模型（穷举期望）"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    if not rows:
        return
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratios(selected):
    return ";".join(f"{p:g}" for p in selected)


def load_data():
    raw_path = INPUT / "Li_Fig4A-C_means_and_SEM.csv"
    delta_path = INPUT / "Li_DeltaK_approx_SEM.csv"
    raw = read(raw_path)
    lookup = {(r["adc"], float(r["dose_nM"]), float(r["target_positive_pct"])): r for r in raw}
    assert len(lookup) == len(raw) == 90, "Raw means must have 90 unique conditions"
    curves = {a: defaultdict(dict) for a in ADCS}
    audit = []
    for r in read(delta_path):
        a, d, p = r["adc"], float(r["dose_nM"]), float(r["target_positive_pct"])
        base, mixed = lookup[a, d, 0.0], lookup[a, d, p]
        recomputed = float(base["mean_pct"]) - float(mixed["mean_pct"])
        given = float(r["DeltaK_additional_target_negative_killing_pp"])
        assert math.isclose(recomputed, given, abs_tol=0.11), (a, d, p, recomputed, given)
        if a in ADCS:
            assert p not in curves[a][d], "Duplicate response condition"
            curves[a][d][p] = given
            audit.append({"study": "Li2025_Fig4", "adc": a, "dose_nM": d, "p_positive_pct": p,
                          "deltaK_neg_pp": given, "recomputed_from_means_pp": round(recomputed, 6),
                          "p0_mean_pct": base["mean_pct"], "mixed_mean_pct": mixed["mean_pct"],
                          "approx_SEM_pp": r["approximate_SEM_of_difference_pp"],
                          "data_type": "figure_digitized_mean", "density_match": "unknown"})
    for a in ADCS:
        assert set(curves[a]) == {0.5, 1.0, 2.0, 5.0}
        assert all(set(c) == set(LEVELS) for c in curves[a].values())
    assert len(audit) == 40
    return curves, audit, (raw_path, delta_path)


def options(pool, budget):
    # Retain the upper boundary to avoid extrapolating to 80%; p=0 is a required baseline.
    return [s for s in itertools.combinations(sorted(pool), budget) if s[-1] == LEVELS[-1]]


def fixed_plan(pool, budget):
    ideal = [LEVELS[0] + (LEVELS[-1] - LEVELS[0]) * i / (budget - 1) for i in range(budget)]
    return min(options(pool, budget), key=lambda s: (round(sum((p - q) ** 2 for p, q in zip(s, ideal)), 8), s))


def predict(measured, target, model):
    """Only selected readings are passed to the fitter; target labels are unavailable."""
    assert target not in measured and 0 < target <= max(measured)
    if model == "linear_interp":
        points = [(0.0, 0.0)] + sorted(measured.items())
        for (p0, y0), (p1, y1) in zip(points, points[1:]):
            if p0 <= target <= p1:
                return y0 + (y1 - y0) * (target - p0) / (p1 - p0)
        raise ValueError("Target outside interpolation interval")
    if model != "quadratic_zero":
        raise ValueError(model)
    # Closed-form two-coefficient OLS, matching the earlier zero-anchored quadratic.
    points = [(p / 100.0, y) for p, y in measured.items()]
    s2, s3, s4 = (sum(p ** n for p, _ in points) for n in (2, 3, 4))
    t1, t2 = (sum(p ** n * y for p, y in points) for n in (1, 2))
    det = s2 * s4 - s3 * s3
    if det < 1e-12:
        raise ValueError("Unidentifiable quadratic")
    a, b = (t1 * s4 - t2 * s3) / det, (t2 * s2 - t1 * s3) / det
    p = target / 100.0
    return a * p + b * p * p


def scoring(curves, selected, model, focus=None):
    by_dose = []
    for curve in curves.values():
        measured = {p: curve[p] for p in selected}
        targets = (focus,) if focus is not None else tuple(p for p in LEVELS if p not in selected)
        errors = [abs(predict(measured, p, model) - curve[p]) for p in targets]
        by_dose.append(sum(errors) / len(errors))
    return sum(by_dose) / len(by_dose), max(by_dose)


def choose(curves, pool, budget, models=MODELS, focus=None, criterion="mean"):
    candidates = []
    for model in models:
        for s in options(pool, budget):
            avg, worst = scoring(curves, s, model, focus)
            rank = (avg, worst) if criterion == "mean" else (worst, avg)
            candidates.append((rank, MODELS.index(model), s, model, avg, worst))
    result = min(candidates)
    return result[2], result[3], result[4], result[5]


def strategies(source, pool, budget, focus):
    fixed = fixed_plan(pool, budget)
    out = [("fixed_linear", fixed, MODELS[0]), ("fixed_quadratic", fixed, MODELS[1])]
    for strategy, models in (("selected_linear", (MODELS[0],)), ("selected_quadratic", (MODELS[1],)),
                             ("selected_joint", MODELS)):
        s, model, _, _ = choose(source, pool, budget, models, focus)
        out.append((strategy, s, model))
    for strategy, model in (("random_linear", MODELS[0]), ("random_quadratic", MODELS[1])):
        out.extend((strategy, s, model) for s in options(pool, budget))
    return out


def evaluate(target_curves, selected, model, focus, metadata):
    output = []
    for dose, curve in sorted(target_curves.items()):
        measured = {p: curve[p] for p in selected}
        targets = (focus,) if focus is not None else tuple(p for p in LEVELS if p not in selected)
        for p in targets:
            assert p not in selected
            estimate = predict(measured, p, model)
            output.append({**metadata, "selected_p_pct": ratios(selected), "model": model, "dose_nM": dose,
                           "target_p_pct": p, "observed_pp": curve[p], "predicted_pp": estimate,
                           "signed_error_pp": estimate - curve[p], "absolute_error_pp": abs(estimate - curve[p])})
    return output


def metrics(rows):
    abs_errors = [r["absolute_error_pp"] for r in rows]
    by_dose = defaultdict(list)
    for r in rows:
        by_dose[r["dose_nM"]].append(r["absolute_error_pp"])
    return {"MAE_pp": sum(abs_errors) / len(rows),
            "RMSE_pp": math.sqrt(sum(e * e for e in abs_errors) / len(rows)),
            "max_abs_error_pp": max(abs_errors),
            "worst_dose_MAE_pp": max(sum(v) / len(v) for v in by_dose.values()),
            "fraction_within_5pp": sum(e <= 5 for e in abs_errors) / len(rows),
            "fraction_within_10pp": sum(e <= 10 for e in abs_errors) / len(rows),
            "fraction_within_15pp": sum(e <= 15 for e in abs_errors) / len(rows),
            "prediction_rows_not_replicates": len(rows),
            "unique_target_conditions": len({(r["dose_nM"], r["target_p_pct"]) for r in rows})}


def self_check(curves):
    assert [len(options(LEVELS, k)) for k in (2, 3, 4)] == [4, 6, 4]
    assert fixed_plan(LEVELS, 3) == (20.0, 50.0, 80.0)
    for k in (2, 3, 4):
        for selected in options(LEVELS, k):
            for p in set(LEVELS) - set(selected):
                assert math.isclose(predict({x: 2 * x for x in selected}, p, MODELS[0]), 2 * p, abs_tol=1e-8)
                f = lambda x: 20 * (x / 100) + 80 * (x / 100) ** 2
                assert math.isclose(predict({x: f(x) for x in selected}, p, MODELS[1]), f(p), abs_tol=1e-8)
    # Metamorphic check: changing withheld target labels cannot alter selection or predictions.
    source, target = curves[ADCS[0]], curves[ADCS[1]]
    selected, model, _, _ = choose(source, LEVELS, 3)
    altered = {d: {p: y if p in selected else y + 10000 for p, y in c.items()} for d, c in target.items()}
    before = evaluate(target, selected, model, None, {})
    after = evaluate(altered, selected, model, None, {})
    assert [r["predicted_pp"] for r in before] == [r["predicted_pp"] for r in after]
    assert choose(source, LEVELS, 3)[:2] == (selected, model)
    return "analytical interpolation/quadratic checks and withheld-label perturbation passed"


def table(rows, columns):
    def cell(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)
    return "<div class='scroll'><table><thead><tr>" + "".join(f"<th>{html.escape(label)}</th>" for _, label in columns) + \
        "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(cell(r[k]))}</td>" for k, _ in columns) + "</tr>" for r in rows) + "</tbody></table></div>"


def make_report(summary, plans, decisions, checks):
    sections = []
    one = [r for r in summary if r["task"] == "one_level_reference"]
    sections.append("<section><h2>一档参照：仅测80%并保留p=0</h2><p>用0与80%两端作线性插值；二次模型在此预算下不可识别。这项检查在首轮2/3/4档计算后补充，已记录在分析口径中。</p>" + table(one, [
        ("target_adc", "评价ADC"), ("MAE_pp", "其余四档MAE / pp"), ("worst_dose_MAE_pp", "最差剂量MAE / pp"),
        ("max_abs_error_pp", "最大误差 / pp")]) + "</section>")
    shown = ("fixed_linear", "fixed_quadratic", "selected_joint", "random_linear", "random_quadratic")
    for task, title in (("panel", "一套比例方案：在另一ADC上评价"), ("sentinel", "相同待预测比例：公平预算检查")):
        for adc in ADCS:
            rows = [{**r, "strategy_name": LABELS[r["strategy"]]} for r in summary
                    if r["task"] == task and r["target_adc"] == adc and r["strategy"] in shown]
            sections.append(f"<section><h2>{title} · {adc}</h2>" + table(rows, [("budget", "非零比例档数"), ("strategy_name", "方法"),
                ("MAE_pp", "未测MAE / pp"), ("worst_dose_MAE_pp", "最差剂量MAE / pp"), ("max_abs_error_pp", "最大误差 / pp"),
                ("unique_target_conditions", "不同评价条件数")]) + "</section>")
    chosen = [r for r in plans if r["task"] == "panel" and r["strategy"] == "selected_joint"]
    sections.append("<section><h2>实际选出的比例方案</h2>" + table(chosen, [("source_adc", "方案来源"), ("target_adc", "评价ADC"),
        ("budget", "非零比例档数"), ("selected_p_pct", "测量比例 / %"), ("model", "模型"), ("source_MAE_pp", "来源误差 / pp"),
        ("MAE_pp", "评价误差 / pp")]) + "</section>")
    sections.append("<section><h2>只在来源ADC决定最小预算，再看评价结果</h2>" + table(decisions, [
        ("source_adc", "来源"), ("target_adc", "评价"), ("criterion", "来源判定指标"), ("threshold_pp", "探索阈值 / pp"),
        ("selected_budget", "选定档数"), ("selected_p_pct", "测量比例 / %"), ("target_MAE_pp", "评价MAE / pp"),
        ("target_worst_dose_MAE_pp", "评价最差剂量MAE / pp"), ("target_pass_same_criterion", "评价是否满足同标准")]) + "</section>")
    doc = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<title>固定剂量：最少比例测量验证</title><style>body{font:16px/1.65 'Microsoft YaHei',sans-serif;background:#f2f5f8;color:#183048;margin:0}main{max-width:1200px;margin:auto;padding:30px 20px}h1{font-size:29px}h2{font-size:21px}.note{background:#fff2dc;border-left:5px solid #b96b18;padding:16px}section{background:white;border:1px solid #dce3eb;padding:20px;margin:20px 0;border-radius:10px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #dde4ea;text-align:left;white-space:nowrap}th{background:#eef3f7}a{color:#1764a3}.small{font-size:14px;color:#53677a}@media print{body{background:white}main{max-width:none;padding:0}section{break-inside:avoid;padding:10px}table{font-size:10px}th,td{padding:4px;white-space:normal}}</style><main>
<h1>剂量已知时，最少测哪些靶阳性比例？</h1><p>Li 2025 图估数据 · 固定剂量的回顾性预算验证 · 2026-10-31</p>
<div class='note'>本轮已实际计算；数据来自同一研究的两个ADC。所有误差都是对论文图估均值的重建误差，尚未完成独立研究验证。这里的“最少”受比例网格、插值范围和误差要求约束。</div>
<!--RESULT_LEAD-->
<section><h2>这轮如何避免选点与评价混用</h2><p>用一个ADC的4条比例曲线选方案，固定后在另一个ADC上评价；目标ADC只开放所选比例的读数用于拟合。分段线性插值与过原点二次模型同台比较，固定网格及全部随机子集作为基线。</p>
<p>预算2/3/4指非零比例档数，每个剂量还要测p=0基线，并保留比例匹配未处理组；不代表孔数。所有方案含80%作为上界，p=0是定义边界，不强制测20%。不预测新剂量。</p>
<p>完整方案的未测点随选点改变；第二项检查固定32个待预测任务，使不同预算的评价对象一致。第二项会为不同目标比例分别选方案，不能将其当作一套通用面板。</p></section>
""" + "".join(sections) + """<section><h2>解释限制</h2><p>5/10/15个百分点只是探索性误差要求，没有作为生物学合格标准。SEM不是逐重复原始数据；共享对照协方差和密度匹配仍不清楚。不报告显著性、置信区间或跨研究泛化。两个ADC的图估条件不作为独立生物学重复。</p>
<p>随机策略行是对所有可行子集等概率平均的结果；最大误差是其中最坏的一个，不能把重复计分行理解为新增数据。预算增大后的未测MAE不保证单调。</p>
<p><a href='结果解读.md'>结果解读</a> · <a href='分析口径.md'>分析口径</a> · <a href='summary.csv'>完整汇总CSV</a> · <a href='plans.csv'>选点方案CSV</a> · <a href='predictions.csv'>逐点预测CSV</a> · <a href='budget_decisions.csv'>预算决策CSV</a> · <a href='run_ratio_budget.py'>复算代码</a></p></section>
<p class='small'>""" + html.escape(checks) + "</p></main></html>"
    lead = "<section><h2>两档预算：本轮的具体候选</h2><p>方案在另一ADC数据上选定，再在下表目标ADC上评价；每个剂量另保留p=0基线。平均MAE通过10 pp探索要求，未通过5 pp要求。最大单点误差仍可超过10 pp。</p>" + table(
        [r for r in chosen if r["budget"] == 2], [("target_adc", "评价ADC"), ("selected_p_pct", "候选非零比例 / %"),
        ("model", "来源数据选定模型"), ("MAE_pp", "未测MAE / pp"), ("max_abs_error_pp", "最大单点误差 / pp")]) + \
        "<p><a href='结果解读.md'>完整结果解读</a> · <a href='summary.csv'>下载计算结果</a> · <a href='../ADC_Bystander_Mapper_MVP_20261027/index.html'>打开数据工具</a></p>" + \
        "<p class='small'>来源ADC的完整先导矩阵成本未计入目标预算。当前流程是一次性选比例方案，并非实时反馈的主动学习；图估误差与独立研究验证仍待解决。</p></section>"
    (HERE / "index.html").write_text(doc.replace("<!--RESULT_LEAD-->", lead), encoding="utf-8")


def main():
    curves, audit, inputs = load_data()
    checks = self_check(curves)
    predictions, plans, candidate_rows, stability = [], [], [], []
    for target_adc in ADCS:
        source_adc = next(a for a in ADCS if a != target_adc)
        assert source_adc != target_adc
        source, target = curves[source_adc], curves[target_adc]
        predictions.extend(evaluate(target, (80.0,), "linear_interp", None,
            {"task": "one_level_reference", "source_adc": "none_fixed_design", "target_adc": target_adc,
             "budget": 1, "strategy": "single_80_linear"}))
        for budget in (2, 3, 4):
            for selected in options(LEVELS, budget):
                for model in MODELS:
                    avg, worst = scoring(source, selected, model)
                    candidate_rows.append({"source_adc": source_adc, "target_adc": target_adc, "budget": budget,
                        "selected_p_pct": ratios(selected), "model": model, "source_MAE_pp": avg, "source_worst_dose_MAE_pp": worst})
            for task, focus in [("panel", None)] + [("sentinel", p) for p in LEVELS[:-1]]:
                pool = tuple(p for p in LEVELS if p != focus)
                for strategy, selected, model in strategies(source, pool, budget, focus):
                    meta = {"task": task, "source_adc": source_adc, "target_adc": target_adc, "budget": budget, "strategy": strategy}
                    rows = evaluate(target, selected, model, focus, meta)
                    predictions.extend(rows)
                    avg, worst = scoring(source, selected, model, focus)
                    plans.append({**meta, "focus_p_pct": "all_unmeasured" if focus is None else focus,
                        "selected_p_pct": ratios(selected), "model": model, "source_MAE_pp": avg, "source_worst_dose_MAE_pp": worst,
                        **metrics(rows)})
            for omitted in sorted(source):
                reduced = {d: c for d, c in source.items() if d != omitted}
                selected, model, avg, worst = choose(reduced, LEVELS, budget)
                stability.append({"source_adc": source_adc, "target_adc": target_adc, "budget": budget,
                    "omitted_source_dose_nM": omitted, "selected_p_pct": ratios(selected), "model": model,
                    "source_MAE_pp": avg, "source_worst_dose_MAE_pp": worst})

    grouped = defaultdict(list)
    for row in predictions:
        grouped[row["task"], row["target_adc"], row["budget"], row["strategy"]].append(row)
    summary = []
    for (task, target_adc, budget, strategy), rows in sorted(grouped.items()):
        m = metrics(rows)
        if task == "sentinel":
            expected = {(d, p) for d in curves[target_adc] for p in LEVELS[:-1]}
            assert {(r["dose_nM"], r["target_p_pct"]) for r in rows} == expected
            counts = Counter((r["dose_nM"], r["target_p_pct"]) for r in rows)
            assert len(set(counts.values())) == 1, "Sentinel tasks must have equal weights"
        summary.append({"task": task, "target_adc": target_adc, "budget": budget, "strategy": strategy, **m,
                        "full_grid_reconstruction_MAE_pp": m["MAE_pp"] * (5 - budget) / 5 if task != "sentinel" else "",
                        "evaluation_scope": "same_study_fixed_design_no_source_selection" if task == "one_level_reference"
                        else "same_study_other_ADC_design_transfer_with_target_calibration"})

    decisions = []
    for target_adc in ADCS:
        source_adc = next(a for a in ADCS if a != target_adc)
        for criterion in ("mean", "worst_dose"):
            for threshold in (5, 10, 15):
                result = {"source_adc": source_adc, "target_adc": target_adc, "criterion": criterion, "threshold_pp": threshold,
                    "selected_budget": "none", "selected_p_pct": "", "model": "", "source_criterion_pp": "",
                    "target_MAE_pp": "", "target_worst_dose_MAE_pp": "", "target_pass_same_criterion": "not_evaluable"}
                for budget in (1, 2, 3, 4):
                    allowed_models = (MODELS[0],) if budget == 1 else MODELS
                    selected, model, avg, worst = choose(curves[source_adc], LEVELS, budget, models=allowed_models, criterion=criterion)
                    score = avg if criterion == "mean" else worst
                    if score <= threshold:
                        m = metrics(evaluate(curves[target_adc], selected, model, None, {}))
                        value = m["MAE_pp"] if criterion == "mean" else m["worst_dose_MAE_pp"]
                        result.update(selected_budget=budget, selected_p_pct=ratios(selected), model=model, source_criterion_pp=score,
                            target_MAE_pp=m["MAE_pp"], target_worst_dose_MAE_pp=m["worst_dose_MAE_pp"],
                            target_pass_same_criterion=value <= threshold)
                        break
                decisions.append(result)

    for name, rows in (("audited_input.csv", audit), ("predictions.csv", predictions), ("summary.csv", summary),
                       ("plans.csv", plans), ("selection_candidates.csv", candidate_rows),
                       ("source_selection_stability.csv", stability), ("budget_decisions.csv", decisions)):
        write(name, rows)
    make_report(summary, plans, decisions, checks)
    manifest = {"run_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "platform": platform.platform(),
        "input_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "protocol_sha256": hashlib.sha256((HERE / "分析口径.md").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_active_conditions": len(audit), "independent_studies": 1, "prediction_rows_not_replicates": len(predictions),
        "checks": checks + "; raw mean pairing, complete grid, equal sentinel task sets passed",
        "random_method": "exact uniform enumeration; no Monte Carlo seed required"}
    (HERE / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    for task in ("panel", "sentinel"):
        for r in summary:
            if r["task"] == task and r["strategy"] in {"fixed_linear", "fixed_quadratic", "selected_joint"}:
                print(task, r["target_adc"], r["budget"], r["strategy"], f'MAE={r["MAE_pp"]:.3f}', f'worst-dose={r["worst_dose_MAE_pp"]:.3f}')


if __name__ == "__main__":
    main()
