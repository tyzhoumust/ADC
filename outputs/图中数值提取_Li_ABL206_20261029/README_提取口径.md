# Li 与 ABL206 图中数值及误差提取

提取日期：2026-10-29。以下均为公开论文图表的数字化估读值，不是作者提供的原始重复数据。

## 文件

- `Li_Fig4A-C_means_and_SEM.csv`：Li 论文 Fig. 4A–C 的 90 个柱均值及图示 SEM。包括 OBI-992、Dato-DXd 和 control ADC。
- `ABL206_Fig3D_means_and_SD.csv`：ABL206 Fig. 3D 的 20 个柱均值及图示 SD。
- `Li_DeltaK_approx_SEM.csv`：由 Li 图读数计算的剂量×靶阳性比例额外响应，共 60 条。
- `ABL206_DeltaK_SD_components.csv`：由 ABL206 共培养和靶阴性单培养读数计算的额外响应，共 6 条，并保留两侧 SD。
- `extract_figure_values.ps1`：提取和计算脚本，含使用的轴刻度、图像像素位置和读图均值。

## 读数含义

### Li et al., Fig. 4A–C

读数是靶阴性 ES-2/GFP 细胞相对活性，图中已经按相同比例的未处理组归一化。剂量为 0、0.5、1、2、5 nM；BxPC-3:ES-2/GFP 比例 0:1、0.25:1、0.5:1、1:1、2:1、4:1 分别映射为靶阳性比例 0%、20%、33.3%、50%、66.7%、80%。论文注明图中误差为 mean ± SEM，n=3 次独立实验。

额外靶阴性杀伤定义为：

`ΔK_pp = V(p+=0, dose) − V(p+>0, dose)`

其中 `V` 是相对活性百分比；因此 ΔK 的单位是百分点（pp），正值表示共培养靶阳性细胞后，靶阴性细胞活性进一步下降。`Li_DeltaK_approx_SEM.csv` 中的差值 SEM 采用 `sqrt(SEM_p0² + SEM_mix²)` 近似，假定两组均值独立。真实差值误差需要重复层级的配对读数及协方差，不能从图中恢复。Control ADC 也保留在提取表中，便于核对非特异性背景。

### ABL206, Fig. 3D

图示读数是 6 天时靶阴性 CHO-GFP 的相对 GFP 面积百分比。共培养比例 1:1 和 3:1 分别对应靶阳性比例 50% 和 75%；每个比例另有靶阴性单培养对照。图示为 mean ± SD。数据表中的 NT、isotype 和 ABL206 10、100、500 nM 均按柱子逐一估读；isotype 浓度按图中 500 nM 记录。

额外响应按 `ΔK_pp = V_negative-only − V_co-culture` 计算。差值表保留共培养及单培养各自的 SD；另列的平方和开方只是“独立 SD 尺度”描述量，并非差值的标准误或置信区间。公开图示/可访问方法未给出该图的重复数与两组重复间协方差；论文方法明确 2,000 cells/well 用于共培养，但单培养对照的起始细胞数在对应方法文字中未明确，因此 ΔK 仅作探索性读图比较。

## 数字化精度与缺失值

- 坐标轴由图中刻度线做线性像素标定；Li 均值按柱顶估读，误差按图中误差条上端估读。ABL206 均值沿用已记录的柱顶像素坐标，误差条上端由像素位置追踪。
- 受图像分辨率、线宽、抗锯齿及误差线遮挡影响，均值和误差约有 1–2 个百分点的读图不确定性。不要把 CSV 小数位当作实验精度。
- Li control ADC 的 5 nM、2:1 条件的误差帽无法可靠辨认，`error_pct` 留空；空白不代表 0。
- 误差条提供的是图示 SEM 或 SD；不应混用，也不能据此反推出原始重复值或重新计算统计显著性。

## 更正记录

ABL206 的 isotype 和 ABL206 都有 500 nM 条件。当前 `ABL206_DeltaK_SD_components.csv` 按处理类型及剂量共同匹配了靶阴性单培养柱。曾有一版预览误把 500 nM isotype 作为 ABL206 500 nM 对照；该版 500 nM ΔK 已由当前 CSV 更正。当前读图差值为靶阳性比例 50% 时 31.0 pp、75% 时 50.1 pp。

## 来源

- Li et al. OBI-992 / Dato-DXd 论文：[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11791482/)。Fig. 4 图例给出 mean ± SEM（n=3）；方法列出细胞比例、剂量及按对应未处理组归一化。
- Jung et al. ABL206 论文：[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13577293/)。Fig. 3D 与方法描述 GFP 面积读数、共培养比例、6 天观察及 mean ± SD。
