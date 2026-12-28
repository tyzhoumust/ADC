"""Synchronize the existing local MVP with audited means and link the new run."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent / "ADC_Bystander_Mapper_MVP_20261027"
page = TOOL / "index.html"
text = page.read_text(encoding="utf-8")
backup = HERE / "legacy_tool_before_update.html"
if not backup.exists():
    backup.write_bytes(page.read_bytes())
with (HERE / "audited_input.csv").open(encoding="utf-8-sig", newline="") as f:
    data = list(csv.DictReader(f))
rows = []
for adc, dose in sorted({(r["adc"], float(r["dose_nM"])) for r in data}):
    entries = [(0.0, 0.0)] + sorted((float(r["p_positive_pct"]), float(r["deltaK_neg_pp"]))
                                    for r in data if r["adc"] == adc and float(r["dose_nM"]) == dose)
    for p, y in entries:
        rows.append({"study": "Li2025_Fig4", "paper": "Li et al. 2025 Fig. 4A-B", "adc": adc, "dose_nM": dose,
            "p_positive_pct": p, "deltaK_neg_pp": y, "data_type": "figure_digitized_mean", "p0_control_available": "yes",
            "density_match": "unknown", "source_note": "2026-10-29 re-extraction; audited 2026-10-31; density match unknown"})
start = text.index("const DEMO_ROWS = ")
end = text.index("\n", start)
text = text[:start] + "const DEMO_ROWS = " + json.dumps(rows, ensure_ascii=False) + ";" + text[end:]

replacements = [
    ("const peers=groups.filter(g=>g!==train);", "const peers=groups.filter(g=>g!==train && g.study===train.study);"),
    ("function transferMAE(target,selected){return reconstructionMAE(target,selected);}",
     "function transferMAE(target,selected){for(const pm of target.doses.values()){if(!pm.has(0)||selected.some(p=>!pm.has(p))||Math.max(...pm.keys())>Math.max(...selected))return NaN;}return reconstructionMAE(target,selected);}"),
    ('if(!adc||!Number.isFinite(dose)', 'if(["dose_nm","p_positive_pct","deltak_neg_pp"].some(k=>x[k]==null||String(x[k]).trim()==="")||!adc||!Number.isFinite(dose)'),
    ("固定剂量下的最少比例测量方案", "比例子集探索（早期算法）"),
    ("建议测量 p+ (%)", "候选测量 p+ (%)"),
    ("下载最少比例方案 CSV", "下载候选比例方案 CSV"),
    ("比例留出预测与最少比例测量方案", "比例留出预测与候选比例方案"),
    ("误差阈值和子集由输入数据决定；跨 ADC 结果仅为同研究内迁移检查。",
     "默认10 pp只是探索阈值；内部选点误差偏乐观。此早期算法强制保留最低和最高非零比例；新版1/2/3/4档验证见上方报告。同研究跨ADC评分不等于独立验证，目标缺少所选比例时不计分。")]
for old, new in replacements:
    if old in text:
        text = text.replace(old, new)
    elif new not in text:
        raise ValueError("Expected edit target missing: " + old)
if 'id="latest-run"' not in text:
    text = text.replace("<main>", """<main>
  <section class="card" id="latest-run"><h2>2026-10-31：固定剂量比例预算验证已运行</h2>
  <p>已用重提取数据比较1/2/3/4档预算，并将方案选择与评价分开；本页示例已同步。下方保留早期探索算法，新结果请打开完整报告。</p>
  <a href="../ADC固定剂量_最少比例验证_20261031/index.html">打开本轮计算报告、选点和误差</a></section>""", 1)
page.write_text(text, encoding="utf-8")
with (TOOL / "demo_matrix.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
readme = TOOL / "README.md"
notes = readme.read_text(encoding="utf-8")
heading = "## 2026-10-31 更新"
if heading not in notes:
    notes += "\n" + heading + "\n\n示例数据已同步到10月29日重提取版本（40个非零条件与8个p=0定义基线）。本页原有子集搜索保留为早期探索算法，不作为已验证的最少方案。修正了跨研究误标同研究、目标缺少所选比例仍计分和空数值被当0的问题。\n\n新增[固定剂量预算验证报告](../ADC固定剂量_最少比例验证_20261031/index.html)：来源ADC选方案、目标ADC校准与评价，固定待预测比例检查，以及1档参照；所有计算仅支持同研究图估数据中的探索结论。\n"
    readme.write_text(notes, encoding="utf-8")
assert len(rows) == 48
print("Synced 48 demo rows; linked run report; preserved legacy HTML backup.")
