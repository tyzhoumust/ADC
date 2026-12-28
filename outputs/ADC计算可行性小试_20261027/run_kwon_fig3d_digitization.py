"""Reproduce the exploratory digitization and ratio-holdout check for Kwon et al. Fig. 3D."""
from csv import DictWriter
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Kwon2026_Fig3D_digitized_conditions.csv"
PRED_OUT = ROOT / "Kwon2026_Fig3D_ratio_holdout_predictions.csv"

# Estimated top-edge y coordinates (pixels) read from the downloaded 1260x830 crop.
# Bar order per group: untreated (NT), isotype, ABL206 10, 100, 500 nM.
TOPS = {
    ("1:1", "co-culture"): [256.3, 277.8, 300.3, 340.1, 380.2],
    ("1:1", "negative-only"): [256.0, 266.9, 242.5, 249.1, 274.8],
    ("3:1", "co-culture"): [255.2, 273.8, 372.2, 390.3, 432.1],
    ("3:1", "negative-only"): [253.3, 260.0, 266.1, 261.5, 261.9],
}
TICK_Y = [184.5, 252.0, 320.0, 388.0, 456.0, 524.0, 592.0]
TICK_V = [120, 100, 80, 60, 40, 20, 0]
DOSES = [None, None, 10, 100, 500]
RATIO_P = {"1:1": 0.50, "3:1": 0.75}

# Least-squares pixel-to-axis calibration from the seven y-axis tick marks.
ym = mean(TICK_Y)
vm = mean(TICK_V)
slope = sum((y - ym) * (v - vm) for y, v in zip(TICK_Y, TICK_V)) / sum(
    (y - ym) ** 2 for y in TICK_Y
)
intercept = vm - slope * ym

bars = {
    key: [intercept + slope * y for y in tops]
    for key, tops in TOPS.items()
}

rows = []
for ratio, p in RATIO_P.items():
    mix = bars[(ratio, "co-culture")]
    neg = bars[(ratio, "negative-only")]
    mix_nt, neg_nt = mix[0], neg[0]
    for idx, dose in enumerate([10, 100, 500], start=2):
        r_mix = mix[idx] / mix_nt
        r_neg = neg[idx] / neg_nt
        k_mix = 1 - r_mix
        k_neg = 1 - r_neg
        rows.append({
            "paper": "Kwon et al. 2026 Fig. 3D",
            "adc": "ABL206",
            "dose_nM": dose,
            "positive_to_negative_ratio": ratio,
            "target_positive_fraction": p,
            "digitized_relative_GFP_area_coculture_pct_of_own_NT": round(100 * r_mix, 2),
            "digitized_relative_GFP_area_negative_only_pct_of_own_NT": round(100 * r_neg, 2),
            "Kneg_coculture_pct_points": round(100 * k_mix, 2),
            "Kneg_p0_pct_points": round(100 * k_neg, 2),
            "DeltaKneg_apparent_extra_response_pct_points": round(100 * (k_mix - k_neg), 2),
            "status": "figure-digitized; not raw replicates; negative-only starting density not confirmed",
        })

with OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Leave one non-zero mixture ratio out at a time, predicting the held-out ratio
# either by proportional scaling from p=0 (DeltaK = a(dose)*p) or by no p effect.
by_dose = {}
for row in rows:
    by_dose.setdefault(row["dose_nM"], {})[row["target_positive_fraction"]] = row[
        "DeltaKneg_apparent_extra_response_pct_points"
    ]

prop_errors = []
flat_errors = []
prediction_rows = []
for dose, vals in by_dose.items():
    y50, y75 = vals[0.5], vals[0.75]
    for train_p, test_p, train_y, test_y in [
        (0.5, 0.75, y50, y75),
        (0.75, 0.5, y75, y50),
    ]:
        pred_prop = train_y * test_p / train_p
        pred_flat = train_y
        err_prop = abs(test_y - pred_prop)
        err_flat = abs(test_y - pred_flat)
        prop_errors.append(err_prop)
        flat_errors.append(err_flat)
        prediction_rows.append({
            "dose_nM": dose,
            "train_p_positive": train_p,
            "test_p_positive": test_p,
            "observed_apparent_DeltaK_pp": round(test_y, 2),
            "predicted_proportional_p_pp": round(pred_prop, 2),
            "absolute_error_proportional_p_pp": round(err_prop, 2),
            "predicted_no_p_effect_pp": round(pred_flat, 2),
            "absolute_error_no_p_effect_pp": round(err_flat, 2),
        })

with PRED_OUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = DictWriter(f, fieldnames=prediction_rows[0].keys())
    writer.writeheader()
    writer.writerows(prediction_rows)

print(f"pixel calibration: value = {intercept:.4f} + ({slope:.6f} * y)")
print(f"CSV: {OUT}")
print(f"holdout predictions: {PRED_OUT}")
print(f"proportional-p holdout MAE (6 predictions): {mean(prop_errors):.2f} pp")
print(f"no-p-effect baseline MAE (6 predictions): {mean(flat_errors):.2f} pp")
print("dose,p50_deltaK_pp,p75_deltaK_pp")
for dose, vals in sorted(by_dose.items()):
    print(f"{dose},{vals[0.5]:.2f},{vals[0.75]:.2f}")
