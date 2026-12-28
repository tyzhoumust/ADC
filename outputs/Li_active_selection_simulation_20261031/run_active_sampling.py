"""Retrospective active-sampling simulation on the Li et al. figure-digitized grid.

This is a within-study design exercise, not independent validation. It uses only
the standard library and does not infer replicate-level data from SEM bars.
"""
import csv
import itertools
import math
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs" / "图中数值提取_Li_ABL206_20261029" / "Li_DeltaK_approx_SEM.csv"
OUT = Path(__file__).resolve().parent
METRICS_OUT = OUT / "Li_active_sampling_metrics.csv"
SEQUENCE_OUT = OUT / "Li_active_sampling_sequences.csv"
REPORT_OUT = OUT / "Li_active_sampling_report.md"
ACTIVE_ADCS = ("OBI-992", "Dato-DXd")
BUDGETS = (6, 9, 12, 15, 18)
N_RANDOM = 500
DIGITIZATION_SD_PP = 2.0


def solve(a, b):
    """Gauss-Jordan solve for the small 4-parameter system."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(m[row][col]))
        if abs(m[pivot][col]) < 1e-14:
            raise ValueError("Singular design matrix; add a dose/proportion anchor.")
        m[col], m[pivot] = m[pivot], m[col]
        scale = m[col][col]
        m[col] = [v / scale for v in m[col]]
        for row in range(n):
            if row == col:
                continue
            scale = m[row][col]
            m[row] = [m[row][j] - scale * m[col][j] for j in range(n + 1)]
    return [m[i][-1] for i in range(n)]


def inverse(a):
    n = len(a)
    cols = []
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        cols.append(solve(a, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def quad(x, m, y=None):
    mx = [dot(row, x) for row in m]
    return dot(x if y is None else y, mx)


def main():
    records = {adc: {} for adc in ACTIVE_ADCS}
    with INPUT.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            adc = row["adc"]
            if adc not in records:
                continue
            dose = float(row["dose_nM"])
            p_pct = float(row["target_positive_pct"])
            y = float(row["DeltaK_additional_target_negative_killing_pp"])
            sem = float(row["approximate_SEM_of_difference_pp"])
            sigma = math.sqrt(sem * sem + DIGITIZATION_SD_PP * DIGITIZATION_SD_PP)
            records[adc][(dose, p_pct)] = (y, sigma)

    doses = sorted({d for values in records.values() for d, _ in values})
    proportions = sorted({p for values in records.values() for _, p in values})
    points = [(d, p) for d in doses for p in proportions]
    z_min, z_max = math.log10(doses[0]), math.log10(doses[-1])
    raw_features = {}
    for d, p_pct in points:
        p = p_pct / 100.0
        z = (math.log10(d) - z_min) / (z_max - z_min)
        raw_features[(d, p_pct)] = [p, p * p, p * z, p * p * z]
    scales = [math.sqrt(sum(raw_features[q][j] ** 2 for q in points) / len(points)) for j in range(4)]
    features = {q: [v / scales[j] for j, v in enumerate(raw_features[q])] for q in points}

    dose_index = {d: i for i, d in enumerate(doses)}
    prop_index = {p: i for i, p in enumerate(proportions)}
    p_anchor = [proportions[i] for i in (0, 2, 4)]
    base = [(doses[i], p) for i in (0, 3) for p in p_anchor]

    # Pre-specified nested fixed grid: 2x3 anchors, then 3x3, then 4x3;
    # remaining cells are added in a balanced, deterministic order.
    fixed = list(base)
    for di in (2, 1):
        for p in p_anchor:
            fixed.append((doses[di], p))
    for p in (proportions[1], proportions[3]):
        for di in (0, 3, 2, 1):
            fixed.append((doses[di], p))
    fixed = list(dict.fromkeys(fixed))
    assert len(fixed) == len(points)

    def fit(adc, selected):
        gram = [[0.0] * 4 for _ in range(4)]
        rhs = [0.0] * 4
        for q in selected:
            y, sigma = records[adc][q]
            w = 1.0 / (sigma * sigma)
            x = features[q]
            for i in range(4):
                rhs[i] += w * x[i] * y
                for j in range(4):
                    gram[i][j] += w * x[i] * x[j]
        for i in range(4):
            gram[i][i] += 1e-10
        cov = inverse(gram)
        beta = solve(gram, rhs)
        chisq = 0.0
        for q in selected:
            y, sigma = records[adc][q]
            chisq += ((y - dot(features[q], beta)) / sigma) ** 2
        phi = max(1.0, chisq / max(1, len(selected) - 4))
        cov = [[v * phi for v in row] for row in cov]
        return beta, cov, gram

    def score_next(adc, selected, candidate):
        _, cov, _ = fit(adc, selected)
        xc = features[candidate]
        yc, sigma_c = records[adc][candidate]
        denom = sigma_c * sigma_c + quad(xc, cov)
        total = 0.0
        for q in points:
            xq = features[q]
            covariance = quad(xq, cov, xc)
            total += covariance * covariance / denom
        return total

    def active_path(adc):
        selected = list(base)
        remaining = set(points) - set(selected)
        path = list(selected)
        while remaining:
            candidate = max(remaining, key=lambda q: (score_next(adc, selected, q), -dose_index[q[0]], -prop_index[q[1]]))
            selected.append(candidate)
            path.append(candidate)
            remaining.remove(candidate)
        return path

    def evaluate(adc, selected):
        beta, cov, _ = fit(adc, selected)
        held = [q for q in points if q not in set(selected)]
        errors = []
        covered = []
        for q in held:
            y, sigma = records[adc][q]
            x = features[q]
            pred = dot(x, beta)
            err = y - pred
            errors.append(err)
            pred_sd = math.sqrt(max(0.0, quad(x, cov)) + sigma * sigma)
            covered.append(abs(err) <= 1.96 * pred_sd)
        mae = sum(abs(e) for e in errors) / len(errors) if errors else float("nan")
        rmse = math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else float("nan")
        within10 = sum(abs(e) <= 10.0 for e in errors) / len(errors) if errors else float("nan")
        coverage = sum(covered) / len(covered) if covered else float("nan")
        baseline_n = len({d for d, _ in selected})
        return {
            "mae": mae,
            "rmse": rmse,
            "within10": within10,
            "coverage95": coverage,
            "held_n": len(held),
            "mix_n": len(selected),
            "baseline_n": baseline_n,
            "condition_n": len(selected) + baseline_n,
        }

    # Geometry-based fixed continuation after the common six-point anchor.
    fixed_path = fixed
    metric_rows = []
    sequence_rows = []
    paths = {}
    for adc in ACTIVE_ADCS:
        apath = active_path(adc)
        paths[(adc, "active_I_opt")]=apath
        paths[(adc, "fixed_grid")]=fixed_path

        for strategy, path in (("fixed_grid", fixed_path), ("active_I_opt", apath)):
            for i, q in enumerate(path, start=1):
                previous_doses = {d for d, _ in path[:i-1]}
                sequence_rows.append({
                    "adc": adc,
                    "strategy": strategy,
                    "selection_order": i,
                    "dose_nM": q[0],
                    "target_positive_pct": q[1],
                    "new_p0_baseline_condition": int(q[0] not in previous_doses),
                    "rationale": "common 2x3 anchor; fixed nested grid" if strategy == "fixed_grid" and i <= 6 else ("pre-specified balanced grid expansion" if strategy == "fixed_grid" else ("common 2x3 anchor" if i <= 6 else "maximum expected integrated prediction-variance reduction")),
                })

        rng = random.Random(20261031 + (0 if adc == "OBI-992" else 1))
        random_metrics = {b: [] for b in BUDGETS}
        remaining_base = list(set(points) - set(base))
        for _ in range(N_RANDOM):
            rng.shuffle(remaining_base)
            rpath = list(base) + list(remaining_base)
            for budget in BUDGETS:
                random_metrics[budget].append(evaluate(adc, rpath[:budget]))

        for budget in BUDGETS:
            for strategy, path in (("fixed_grid", fixed_path), ("active_I_opt", apath)):
                result = evaluate(adc, path[:budget])
                metric_rows.append({
                    "adc": adc,
                    "strategy": strategy,
                    "mixed_culture_conditions": budget,
                    "p0_baseline_dose_conditions": result["baseline_n"],
                    "total_conditions_per_adc": result["condition_n"],
                    "held_out_grid_points": result["held_n"],
                    "mae_pp": round(result["mae"], 3),
                    "rmse_pp": round(result["rmse"], 3),
                    "held_out_within_10pp_fraction": round(result["within10"], 3),
                    "approx_95pct_predictive_interval_coverage": round(result["coverage95"], 3),
                    "simulation_repeats": 1,
                })
            rs = random_metrics[budget]
            mae_vals = sorted(v["mae"] for v in rs)
            mae_mean = sum(mae_vals) / len(mae_vals)
            mae_sd = math.sqrt(sum((v - mae_mean) ** 2 for v in mae_vals) / len(mae_vals))
            base_counts = [v["baseline_n"] for v in rs]
            metric_rows.append({
                "adc": adc,
                "strategy": "random_500_paths",
                "mixed_culture_conditions": budget,
                "p0_baseline_dose_conditions": round(sum(base_counts) / len(base_counts), 2),
                "total_conditions_per_adc": round(budget + sum(base_counts) / len(base_counts), 2),
                "held_out_grid_points": 20 - budget,
                "mae_pp": round(mae_mean, 3),
                "rmse_pp": round(sum(v["rmse"] for v in rs) / len(rs), 3),
                "held_out_within_10pp_fraction": round(sum(v["within10"] for v in rs) / len(rs), 3),
                "approx_95pct_predictive_interval_coverage": round(sum(v["coverage95"] for v in rs) / len(rs), 3),
                "random_mae_sd_pp": round(mae_sd, 3),
                "random_mae_q05_pp": round(mae_vals[int(0.05 * (len(mae_vals)-1))], 3),
                "random_mae_q95_pp": round(mae_vals[int(0.95 * (len(mae_vals)-1))], 3),
                "simulation_repeats": N_RANDOM,
            })

    metric_fields = [
        "adc", "strategy", "mixed_culture_conditions", "p0_baseline_dose_conditions",
        "total_conditions_per_adc", "held_out_grid_points", "mae_pp", "rmse_pp",
        "held_out_within_10pp_fraction", "approx_95pct_predictive_interval_coverage",
        "random_mae_sd_pp", "random_mae_q05_pp", "random_mae_q95_pp", "simulation_repeats",
    ]
    with METRICS_OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=metric_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(metric_rows)
    with SEQUENCE_OUT.open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["adc", "strategy", "selection_order", "dose_nM", "target_positive_pct", "new_p0_baseline_condition", "rationale"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sequence_rows)

    def fmt(v):
        return f"{v:.1f}"

    lines = [
        "# Li 2025 矩阵的主动选点模拟（回顾式先导）", "",
        "日期：2026-10-31。目标是估计同一公开体系内，少测若干剂量×比例组合后能否预测未测网格；这是基于完整图估均值的回顾式遮点模拟，不是前瞻性或跨研究验证。", "",
        "## 数据与响应", "",
        "- OBI-992、Dato-DXd 分开建模；每个 ADC 有 4 个非零剂量（0.5、1、2、5 nM）×5 个非零靶阳性比例（20、33.3、50、66.7、80%），每个响应面 20 个目标点。原始论文另有 0% 靶阳性单培养基线，按每个剂量共用一次。",
        "- 目标为 `ΔK_neg = V(p+=0,d) − V(p+>0,d)`，单位百分点；正值代表共培养时靶阴性响应增加。原始输入来自图估均值，差值 SEM 是按独立均值近似计算。",
        "- 计数口径：每个选中共培养点计 1 个条件；每个出现过的非零剂量另计 1 个 p+=0 基线条件。数值是每个 ADC 的 assay condition 数，不是孔数或独立实验重复数。",
        "- 论文报告 n=3 独立实验及 mean±SEM；此处无逐孔/逐重复原始数据。总播种密度未核实，结果只适用于该研究标定的读数口径。",
        "", "## 预先定义的模型与选择规则", "",
        "模型为 `ΔK = β1·p + β2·p² + β3·p·z + β4·p²·z`，其中 `p` 为靶阳性比例、`z` 为 log10(dose) 在观察区间的线性缩放；模型强制 `p=0` 时 `ΔK=0`。使用图估差值 SEM 加 2 pp 数字化误差（平方和开方）作为加权拟合/选点的近似测量误差。",
        "三个策略从同一 6 点锚定网格开始：0.5 和 5 nM × p+=20、50、80%。固定策略再按预先指定的剂量行扩展；随机策略在剩余点中均匀抽样 500 条顺序；主动策略每步选择使全网格积分预测方差下降最多的点（I-optimal greedy），不使用未测响应值。",
        "", "## 结果：未测组合的点估计误差", "",
        "MAE/RMSE 以百分点计；随机为 500 条选点顺序的平均 MAE，并报告其 5–95% 范围。10 pp 仅作为便于读表的探索阈值，不是已论证的生物学或决策标准。", "",
        "本轮没有显示主动策略稳定优于固定网格：OBI-992 在 9/12 个共培养点时，固定网格 MAE 为 9.7/8.6 pp，主动策略为 11.3/12.6 pp；Dato-DXd 的结果则随预算改变，主动策略有时略好、有时略差。预算 18 时只剩 2 个留出点，误差高度受剩余点位置影响，不用于判断最小设计。当前不建议把这套 I-optimal 规则当作已验证的选点方法。", "",
        "| ADC | 策略 | 共培养点数 | p+=0 基线数 | 总条件数/ADC | 留出 MAE | 留出 RMSE | 留出点在±10 pp内 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for adc in ACTIVE_ADCS:
        for budget in BUDGETS:
            for strategy in ("fixed_grid", "active_I_opt", "random_500_paths"):
                row = next(r for r in metric_rows if r["adc"] == adc and r["mixed_culture_conditions"] == budget and r["strategy"] == strategy)
                mae = row["mae_pp"]
                if strategy == "random_500_paths":
                    mae = f"{mae} ({row['random_mae_q05_pp']}–{row['random_mae_q95_pp']})"
                lines.append(f"| {adc} | {strategy} | {budget} | {row['p0_baseline_dose_conditions']} | {row['total_conditions_per_adc']} | {mae} | {row['rmse_pp']} | {row['held_out_within_10pp_fraction']} |")
    lines += ["", "## 主动策略的下一批点", "", "共同前 6 个锚点之后，主动策略根据图示 SEM 权重和当前模型不确定性选出的顺序如下。剂量基线在新剂量首次出现时需额外测一次。", ""]
    for adc in ACTIVE_ADCS:
        rows = [r for r in sequence_rows if r["adc"] == adc and r["strategy"] == "active_I_opt" and 7 <= r["selection_order"] <= 12]
        lines.append(f"### {adc}")
        lines.append("")
        lines.append("| 顺序 | 剂量 nM | p+ % | 新增 p+=0 基线 |")
        lines.append("|---:|---:|---:|---:|")
        for r in rows:
            lines.append(f"| {r['selection_order']} | {r['dose_nM']} | {r['target_positive_pct']} | {r['new_p0_baseline_condition']} |")
        lines.append("")
    lines += [
        "## 结论边界", "",
        "- 这轮能比较“在哪些网格点布点更省”，但不能据此宣称已经找到普适的最少测量数；可接受 MAE/区间覆盖率需由研究用途预先规定。",
        "- 主动选点与固定网格若表现相近，应选择更容易执行的固定网格；模拟只在两个 ADC 的同一篇论文图估曲面上做，外推到新 ADC、细胞对或实验室的性能未知。",
        "- 图估均值是本次遮点的参照面，SEM 不是逐孔真值；其误差条和额外 2 pp 数字化误差假设无法恢复配对协方差。总细胞密度缺失也限制因果解释。",
        "- 原文确认剂量、比例、靶阴性 GFP 读数、未处理对照和 n=3；未提供逐孔数值。本模拟不把 Guo 2024 的未映射曲线或其他研究拼入训练。",
        "", "## 文件", "",
        f"- 汇总指标：`{METRICS_OUT.name}`",
        f"- 固定/主动选点序列：`{SEQUENCE_OUT.name}`",
        f"- 可复算脚本：`{Path(__file__).name}`",
        "- Li et al. 2025 原文：<https://pmc.ncbi.nlm.nih.gov/articles/PMC11791482/>",
    ]
    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"matrix points per ADC: {len(points)}; random paths per ADC: {N_RANDOM}")
    print(f"metrics: {METRICS_OUT}")
    print(f"sequences: {SEQUENCE_OUT}")
    print(f"report: {REPORT_OUT}")


if __name__ == "__main__":
    main()
