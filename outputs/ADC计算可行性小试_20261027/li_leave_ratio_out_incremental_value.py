"""Compare dose-only and dose-plus-proportion predictions on Li et al. Fig. 4.

The response values are figure-digitized means. This is a within-study,
leave-one-nonzero-proportion-level-out pilot, not an independent validation.
"""
from csv import DictWriter
from math import sqrt
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent.parent.parent
PILOT_XLSX = ROOT / "outputs" / "adc_computational_pilot_20261027" / "ADC旁观者效应_计算小试_留组验证.xlsx"
OUT_DIR = Path(__file__).resolve().parent
PRED_OUT = OUT_DIR / "Li_leave_ratio_out_prediction_comparison.csv"
SUMMARY_OUT = OUT_DIR / "Li_leave_ratio_out_summary.csv"

wb = load_workbook(PILOT_XLSX, data_only=True, read_only=False)
ws = wb.worksheets[2]  # Audited source matrix

matrix = {}
for row in ws.iter_rows(min_row=3, values_only=True):
    adc, dose, p_percent, y = row[0], row[1], row[2], row[3]
    if adc not in {"OBI-992", "Dato-DXd"}:
        continue
    matrix.setdefault((adc, float(dose)), {})[float(p_percent) / 100] = float(y)

predictions = []
for (adc, dose), values in sorted(matrix.items()):
    for p_test in sorted(p for p in values if p > 0):
        train = [(p, y) for p, y in values.items() if p != p_test]
        p_mean = mean(p for p, _ in train)
        y_mean = mean(y for _, y in train)
        variance_p = sum((p - p_mean) ** 2 for p, _ in train)
        slope = sum((p - p_mean) * (y - y_mean) for p, y in train) / variance_p
        intercept = y_mean - slope * p_mean
        observed = values[p_test]
        dose_only = y_mean
        dose_plus_p = intercept + slope * p_test
        predictions.append({
            "source": "Li et al. 2025 Fig. 4A-C; figure-digitized mean",
            "adc": adc,
            "dose_nM": dose,
            "held_out_p_positive": round(p_test * 100, 1),
            "observed_deltaK_pp": observed,
            "dose_only_prediction_pp": round(dose_only, 3),
            "dose_only_absolute_error_pp": round(abs(observed - dose_only), 3),
            "dose_plus_p_linear_prediction_pp": round(dose_plus_p, 3),
            "dose_plus_p_linear_absolute_error_pp": round(abs(observed - dose_plus_p), 3),
            "training_points_at_same_dose": len(train),
        })

with PRED_OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = DictWriter(f, fieldnames=predictions[0].keys())
    writer.writeheader()
    writer.writerows(predictions)

summaries = []
for adc in ("OBI-992", "Dato-DXd"):
    rows = [r for r in predictions if r["adc"] == adc]
    for model, err_key in [
        ("dose only", "dose_only_absolute_error_pp"),
        ("dose + p+ linear", "dose_plus_p_linear_absolute_error_pp"),
    ]:
        errors = [r[err_key] for r in rows]
        summaries.append({
            "adc": adc,
            "model": model,
            "held_out_predictions_n": len(errors),
            "mae_pp": round(mean(errors), 2),
            "rmse_pp": round(sqrt(mean(e * e for e in errors)), 2),
            "validation_scope": "leave one nonzero p+ level out within each known dose; same paper/cell system",
        })

with SUMMARY_OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = DictWriter(f, fieldnames=summaries[0].keys())
    writer.writeheader()
    writer.writerows(summaries)

for row in summaries:
    print(row)
print(f"predictions: {PRED_OUT}")
print(f"summary: {SUMMARY_OUT}")
