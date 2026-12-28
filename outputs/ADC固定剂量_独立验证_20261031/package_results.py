"""Package audited external validation without changing the frozen predictions."""
import csv
import html
import json
import re
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TOOL=ROOT/"ADC_Bystander_Mapper_MVP_20261027"
LI=ROOT/"ADC固定剂量_最少比例验证_20261031"

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

old=read(TOOL/"筛查批次04_150篇逐篇资格筛查.csv")
assert len(old)==150
screen=[]
for r in old:
    verdict="待按固定剂量新标准复核"
    why="旧二维矩阵排除结论不自动适用于本问题；本轮尚未重新逐图核验。"
    level="仅迁移前轮记录；未作本轮全文复核"
    if any(t in r["本轮判定"] for t in ("综述/概述","模型/方法","通用计算","计算载荷分类","PK/PD模型")):
        verdict="保留方法/背景；当前没有可纳入的独立实测条件"
        why="依据前轮题录/证据分类，未新增全文核验；引用到的原始实验须另外查源。"
    special={
        "1":("优先补提取：单剂量多比例", "比例实验可单独使用；100 nM N87或500 nM其他供体，固定总量10000、GFP特异读出。需提取统一时点的各比例及p0；正文AUEC旁观系数不能充当单时点DeltaK。", "本轮复核本地全文Methods/正文；统一时点图值未提取"),
        "12":("已纳入：固定剂量独立来源验证", "Fig5 A–F固定总量、G–I固定阴性数分别评价；9面板各4个有效非零比例，36条件；100%阳性排除。", "本轮全文方法+公开原图像素提取+独立数值复算"),
        "15":("现有证据不足：非零比例仅2档且基线读出不配", "沿用已核验的Fig4E两档比例；共培养GFP与p0 CCK-8不可直接匹配，不能验证测2档预测未测比例。", "沿用前轮全文/Methods核验；本轮未补到更多可匹配条件"),
        "26":("优先待补全文：不能沿用缺二维矩阵排除", "前轮仅题录/摘要；按本轮标准需要查有无单剂量至少3档非零比例及特异p0读出。", "未新增全文证据"),
        "43":("现有证据不足：仅1档非零比例", "沿用前轮10 nM、单一混合比例记录；不足以验证比例预算。", "沿用前轮全文核验；本轮未重读全文"),
    }
    if r["文献序号"] in special: verdict,why,level=special[r["文献序号"]]
    screen.append({"文献序号":r["文献序号"],"题目":r["题目"],"DOI":r["DOI"],
        "原二维判定":r["本轮判定"],"原证据层级":r["证据层级"],"固定剂量新状态":verdict,
        "新状态依据":why,"本轮证据范围":level})
for identifier,title,doi,status,reason,level in [
    ("补充-Li2025","Li 2025 Fig4（已有开发数据）","", "开发来源，不能再算独立验证", "2 ADC×4剂量×5非零比例，40个图估条件；沿用10月29日重提取。", "已有审计数据与本地运行结果"),
    ("补充-ABL206","ABL206（前轮提取记录）","", "现有证据不足：仅2档非零比例", "测2档后没有未测比例可评价；不能充作两档方案的独立验证。", "沿用前轮提取记录，本轮未新增图值"),
    ("补充-Kopetz2025","Precemtabart tocentecan, an anti-CEACAM5 antibody-drug conjugate, in metastatic colorectal cancer: a phase 1 trial","10.1038/s41591-025-03843-z", "取得作者源表；不满足两档预测验证", "1 nM下p=42.857/75%两档非零比例；已提取18条阴性细胞计数；高比例与p0来自不同图面板，同批匹配未证实。", "本轮Methods+Source Data XLSX具体单元格复核")]:
    screen.append({"文献序号":identifier,"题目":title,"DOI":doi,"原二维判定":"补充来源/已有项目数据",
        "原证据层级":"见本轮证据范围","固定剂量新状态":status,"新状态依据":reason,"本轮证据范围":level})
write(HERE/"固定剂量候选复核.csv",screen)

# Input for the existing importer: density_match explicitly means equal initial
# target-negative counts relative to p0, not equal total counts.
bars=read(HERE/"Khera_Fig5_digitized.csv")
base={r["panel"]:float(r["mean_viability_fraction"]) for r in bars if float(r["p_positive_pct"])==0}
toolrows=[]
for r in bars:
    if r["include"]!="True":continue
    fixed_neg=r["design"]=="fixed_negative_5000"
    toolrows.append({"study":"Khera2022_"+r["design"],"paper":"Khera2022 Fig5 panel "+r["panel"],
        "adc":r["adc"],"dose_nM":r["dose_nM"],"p_positive_pct":r["p_positive_pct"],
        "deltaK_neg_pp":round(100*(base[r["panel"]]-float(r["mean_viability_fraction"])),3),
        "data_type":"figure_digitized_mean","p0_control_available":"yes",
        "density_match":"yes" if fixed_neg else "no", "design":r["design"],
        "density_match_definition":"initial_target_negative_count_equal_to_p0",
        "total_density_match":"no" if fixed_neg else "yes",
        "source_note":"Matched untreated for each ratio; 144 h; pixel estimated; error type unknown; study id suffix separates designs, NOT independent studies"})
assert len(toolrows)==45
write(HERE/"Khera_tool_input.csv",toolrows)

s=read(HERE/"external_summary.csv")
frozen=[r for r in s if r["strategy"]=="frozen_mean_rule"]
quad={r["panel"]:r for r in s if r["strategy"]=="frozen_worst_rule"}
common=read(HERE/"external_budget_common_targets.csv")
checks=json.loads((HERE/"external_verification.json").read_text(encoding="utf-8"))

def md_table(rows):
    out=["| 面板 / ADC | 剂量 nM | 两档线性 MAE / pp | 二次模型 MAE / pp | 线性最大单点误差 / pp |",
         "|---|---:|---:|---:|---:|"]
    for r in rows:
        q=quad[r["panel"]]
        out.append(f'| {r["panel"]} / {r["adc"]} | {r["dose_nM"]} | {float(r["MAE_pp"]):.2f} | {float(q["MAE_pp"]):.2f} | {float(r["max_abs_error_pp"]):.2f} |')
    return "\n".join(out)

report=f"""# 固定剂量下少测哪些靶阳性比例：独立研究验证

日期：2026-10-31。主线保持为 **ADC比例预算与选点工具**，本轮完成一篇独立研究上的规则迁移检查。

**结论：两档比例方案不能作为通用默认推荐。** Li数据上固定的线性方案，经预先记录的网格适配后，在Khera2022固定总播种量的6条曲线中仅3条达到探索性MAE≤10 pp；固定阴性细胞数的另3条曲线中仅1条达到。两组设计分开报告。这是一个独立研究来源的回顾性检查，不是9篇研究，也不是前瞻盲测。

## 1. 这次实际完成了什么

- 重新打开第12篇：旧问题要求完整剂量×比例交叉，故曾排除；新问题剂量已知，因此单剂量多比例数据可以纳入。
- 取得公开Fig5原图，分段标定断轴，提取51个柱均值及可读上误差条。保留9个p0基线，排除6个p=100%组，留下36个有效非零比例条件。近零柱被标记为分辨率内不可区分，不能解释为精确零。
- 用Li两个ADC共8条曲线选定的规则，在目标面板仅读取被选中的两档响应做校准，再预测未测档；没有用待预测响应重新选比例或模型。
- 导出{checks['prediction_rows_not_samples']}条算法预测记录，并用NumPy另一种实现逐条复算；最大数值差{checks['max_numpy_prediction_difference_pp']:.2g} pp。计算记录数不等于生物样本量。
- 另外取得Kopetz2025作者公开Source Data表，逐单元格提取18条实际靶阴性细胞计数。该来源只有2档非零比例，不能验证“测2档预测其他档”。

## 2. 固定的方案和终点

主模型：在Li来源合并数据上选择33.3%/80%与分段线性插值。预定敏感性模型为同两档的过原点二次模型。外部数据没有这两个精确比例，因此将最高有效非零比例记为h，较低一档选最接近(33.3/80)×h的可用比例；只使用横坐标。

Khera固定总量组因此选25%和90%，预测50%和75%；固定阴性数组选16.667%和60%，预测33.333%和50%。**该适配恰好等于端点基线，不能据此证明选点策略优于端点。** 每个ADC另保留同剂量p0及各比例未处理对照；“两档”只计算非零比例，不等于只做两个孔。

终点为 `DeltaK(d,p) = 100 × [V(d,0) − V(d,p)]`，其中V是对应比例下处理组阴性细胞数 / 未处理组阴性细胞数。单位pp，是**归一化阴性细胞响应差**；V可能大于1，DeltaK可以为负或超过100，不截断成0–100，也不直接称为绝对死亡率或纯payload因果效应。

## 3. 主分析：总量固定10,000细胞/孔

HCC1954阳性与MDA-MB-468阴性共培养，144 h，流式区分细胞，按对应比例未处理组归一化。每条曲线有2个未测比例用于评分。

{md_table([r for r in frozen if r['design']=='fixed_total_10000'])}

线性模型3/6达到MAE≤10 pp；二次模型仅1/6达到。CaliD和PBD的线性MAE显示为0，是因为非零比例柱均在图像基线附近，**不是已经证明零预测误差**；±2像素读图扰动下其MAE保守上界约2.22 pp。

T-May和T-DM1中间比例的归一化阴性活性较高，端点无法还原该形状；T-MMAE存在陡变。二次模型在CaliD/PBD这类早期饱和曲线上出现过冲。所有载荷均保留，没有事后删掉失败曲线。

## 4. 次分析：阴性细胞固定5,000个/孔

阳性细胞数0/1000/2500/5000/7500转换为p=0/16.667/33.333/50/60%。本设计总密度随p变化，不能与固定总量实验混为同一种比例干预。

{md_table([r for r in frozen if r['design']=='fixed_negative_5000'])}

线性模型1/3达到MAE≤10 pp；二次模型0/3达到。未进行显著性检验，各面板不是独立研究重复。

## 5. 误差和附加诊断

图5可用图注没有明确给出本共培养面板的误差条类型或独立重复数，不能借用其他实验的triplicate/SD声明。本轮保存上误差条但不据此反推重复，也不生成统计置信区间。

每个柱均值±2像素只是人为设定的读图敏感性检查。上下断轴分别换算；共享p0误差在预测残差中按合并系数传播一次。`external_summary.csv`提供误差的保守上下界，并列出5/10/15 pp探索阈值。该范围不涵盖生物变异、归一化分母误差或批次差异，10 pp也不是已认可的生物学合格标准。

看过图值后补加了三档几何选点诊断，明确属于探索性分析。新增一档后与两档模型在**同一未测比例**比较，见`external_budget_common_targets.csv`。例如T-MMAE在75%点的绝对误差由{float(common[0]['two_abs_error_pp']):.2f}降至{float(common[0]['three_abs_error_pp']):.2f} pp，但T-May、T-DM1仍有大误差。不能用这个补充结果宣称三档普适最少，也不能用不同预算下不同测试点的平均误差直接证明增益。

## 6. 新得到的数据与筛查范围

`固定剂量候选复核.csv`包含150条旧记录的新标准状态，以及Li、ABL206、Kopetz三条项目来源记录。**这不是本轮重新读完150篇全文。** 未重新核验的条目明确标记待复核，综述/方法类仅沿用原分类；旧的“缺二维矩阵”排除不自动继承。

- 第1篇Singh2016：固定剂量多比例实验成为优先候选，需提取统一时间点的阴性特异读数和p0；正文AUEC旁观系数是另一终点，未拼入本次DeltaK。正文数值在冻结前已可见，不宣称完全未接触该研究。
- 第15篇Guo：现有两档非零比例不足以验证两档预测，且p0与共培养读出不配；未据此补造基线。
- ABL206：现有两档非零比例，保留前轮提取，不计入本轮验证。
- Kopetz2025：1 nM、6天，42.857%与75%两档比例、阴性单培养与各比例未处理计数可定位至作者表。18条计数是代表性实验的重复孔，不是18个独立实验；高比例主图与p0扩展图是否同批未证实，故归一化结果仅为探索性输出。

## 7. 对工具主线的具体调整

当前可交付的是数据核验、比例留出计算和方案比较原型；**自动证明“最少两档”或“最少三档”的功能尚未成立**。不能把插值/二次拟合本身当成模型创新，亦无依据承诺论文分区。

下一步集中在一个功能：**给定已测比例，判断候选稀疏方案是否在留出比例上达标；未达标则要求补测或拒绝给出最少档数。** 对照校验应分开记录总播种量、阴性初始数和读出匹配。固定总量组阴性数随p变化；固定阴性数组总量变化，二者都不能用一个“密度匹配”布尔量概括。

数据工作优先提取Singh的统一时点曲线作为后续独立来源；方法工作可以用Li和已揭示结果的Khera作开发，比较逐步加入比例与固定/随机选点。若据Khera失败形状改模型，Khera此后属于开发数据，**不能再次称为该新模型的未接触外部测试**。在新增独立来源上锁定规则后比较误差与节省比例数，才有资格声称工具节省了测量。

## 8. 文件及复现

- `index.html`：可直接打开的汇报页（含原图）。
- `Khera_Fig5_digitized.csv`：像素坐标、柱均值、上误差条和纳入标记。
- `Khera_DeltaK.csv`：36个有效非零条件。
- `Khera_tool_input.csv`：45行可导入旧工具的CSV，含9个p0。study后缀仅隔离设计，不代表不同研究；density_match指初始阴性数与p0是否相同，总量另列。
- `external_predictions.csv`、`external_summary.csv`、`external_plans.csv`：逐点预测、全部方法和选点记录。
- `external_verification.json`：独立数值复算与来源哈希。
- `Kopetz2025_source_data.xlsx`、`Kopetz_target_negative_counts.csv`：作者源表与单元格对应。
- `download_manifest.json`：公开下载URL、文件哈希及尝试记录。

本地Python需NumPy、Pillow。已下载源文件后，依次运行`inspect_assets.py`（准备作者表单元格）、`extract_external.py`、`run_external_validation.py`、`package_results.py`；运行脚本会重建派生CSV/报告，不修改源图或作者工作簿。比例方案的冻结说明见`验证规则冻结.md`；这是内部回顾性记录，不是外部预注册。

## 原始来源

1. Khera et al. [Cellular-Resolution Imaging of Bystander Payload Tissue Penetration from Antibody-Drug Conjugates](https://pmc.ncbi.nlm.nih.gov/articles/PMC8832507/)，Methods和Fig5；DOI 10.1158/1535-7163.MCT-21-0580。
2. Singh et al. [Quantitative characterization of in vitro bystander effect of antibody-drug conjugates](https://pmc.ncbi.nlm.nih.gov/articles/PMC5112145/)，比例实验方法；DOI 10.1007/s10928-016-9495-8。
3. Kopetz et al. [Precemtabart tocentecan…: a phase 1 trial](https://www.nature.com/articles/s41591-025-03843-z)，Methods及Source Data；DOI 10.1038/s41591-025-03843-z。
"""
(HERE/"结果解读.md").write_text(report,encoding="utf-8")

# Add concise complete conclusions to the shareable page; retained after every run.
page=(HERE/"index.html").read_text(encoding="utf-8")
extra="""<section id='validation-decision'><h2>主线调整：先验证，再推荐少测</h2>
<p><strong>主分析两档线性方案3/6达到MAE≤10 pp，预定二次模型1/6达到；次分析分别为1/3和0/3。</strong> 10 pp是探索阈值，不能当作已公认的生物学标准。CaliD/PBD图估误差为0源于柱高接近基线，不能解释为零实验误差。</p>
<p>这轮验证不支持通用“两档就够”，但已给工具提供可核查的失败案例。下一步功能仍聚焦：给定比例测量预算，检验未测比例误差；未通过时要求补测或拒绝给出最少档数。自动选点的节省效果尚未证明。</p>
<p>固定总量与固定阴性数分别建档；总量匹配不等于阴性数匹配。这里的DeltaK为归一化细胞读数之差，不能直接称绝对死亡率或纯payload因果效应。</p>
<p>第1篇Singh的同一时间点比例曲线为下一优先来源；其AUEC指标尚未并入。新取得的Kopetz作者表仅两档非零比例，不冒充独立验证矩阵。150条旧记录仅做状态迁移，未重新阅读全文。</p>
<p><a href='Khera_tool_input.csv'>可导入工具的数据</a> · <a href='external_budget_common_targets.csv'>三档补充诊断：相同留出点比较</a> · <a href='external_verification.json'>数值复核记录</a></p></section>"""
if "id='validation-decision'" not in page:
    page=page.replace("<section><h2>可核验原图</h2>",extra+"<section><h2>可核验原图</h2>")
(HERE/"index.html").write_text(page,encoding="utf-8")

newcard='''  <section class="card" id="independent-run"><h2>2026-10-31：独立研究检验已完成</h2>
  <p>新增Khera2022的36个非零比例条件。适配后的两档线性方案在固定总量6条曲线中仅3条达到探索性MAE≤10 pp，不能直接推荐为通用最少方案。下方交互算法仍为早期探索，不代表新验证流程。</p>
  <a href="../ADC固定剂量_独立验证_20261031/index.html">打开独立验证报告、原图与失败案例</a> · <a href="../ADC固定剂量_独立验证_20261031/Khera_tool_input.csv">下载Khera导入数据</a></section>'''
tool=(TOOL/"index.html").read_text(encoding="utf-8")
if 'id="independent-run"' not in tool:
    tool=tool.replace('<section class="card" id="latest-run">',newcard+'\n  <section class="card" id="latest-run">',1)
(TOOL/"index.html").write_text(tool,encoding="utf-8")

notice="""<div class='note' id='external-update'>后续独立来源检查已完成：适配后的两档方案在Khera固定总量6条曲线中仅3条达到MAE≤10 pp。下方保留Li试点原结果；不能据它宣称通用最少两档。<a href='../ADC固定剂量_独立验证_20261031/index.html'>查看独立验证</a></div>"""
oldpage=(LI/"index.html").read_text(encoding="utf-8")
if "id='external-update'" not in oldpage:
    oldpage=oldpage.replace("<section>",notice+"<section>",1)
(LI/"index.html").write_text(oldpage,encoding="utf-8")

for folder in (LI,TOOL):
    p=folder/("结果解读.md" if folder==LI else "README.md")
    text=p.read_text(encoding="utf-8")
    if "独立来源验证更新" not in text:
        text += "\n\n## 独立来源验证更新（2026-10-31）\n\nKhera固定总量6条曲线中，网格适配后的两档线性方案仅3条达到探索性MAE≤10 pp。原试点结果保留；不能据此推荐通用最少两档。见[独立验证报告](../ADC固定剂量_独立验证_20261031/index.html)。\n"
    p.write_text(text,encoding="utf-8")

# Local links must resolve. Remote literature links are verified from source acquisition.
missing=[]
for filename in (HERE/"index.html",TOOL/"index.html",LI/"index.html"):
    for target in re.findall(r'(?:href|src)=[\'\"]([^\'\"]+)',filename.read_text(encoding="utf-8")):
        if target.startswith(("https:","http:","#","data:")):continue
        if not (filename.parent/target).exists():missing.append(str(filename)+" -> "+target)
assert not missing,missing
verification={"status":"passed","old_screen_records":len(old),"relabelled_plus_supplemental_records":len(screen),
    "all_150_full_text_reread":False,"tool_input_rows":len(toolrows),"study_count_Khera":1,
    "new_status_counts":dict(Counter(r['固定剂量新状态'] for r in screen)),"missing_local_links":missing}
(HERE/"package_verification.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(verification,ensure_ascii=True))
