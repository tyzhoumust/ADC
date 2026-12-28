"""Run small grouped holdout checks on the digitized Li and ABL206 figures."""
import csv
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def solve(matrix, vector):
    """Small Gauss-Jordan solver for the 2–3 coefficient OLS fits below."""
    a = [list(map(float, row)) + [float(value)] for row, value in zip(matrix, vector)]
    n = len(a)
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ArithmeticError("singular least-squares system")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [value / scale for value in a[col]]
        for row in range(n):
            if row == col:
                continue
            scale = a[row][col]
            a[row] = [v - scale * p for v, p in zip(a[row], a[col])]
    return [a[row][-1] for row in range(n)]


def ols(features, values):
    p = len(features[0])
    xtx = [[sum(row[i] * row[j] for row in features) for j in range(p)] for i in range(p)]
    xty = [sum(row[i] * value for row, value in zip(features, values)) for i in range(p)]
    return solve(xtx, xty)


def predict(features, beta):
    return sum(x * b for x, b in zip(features, beta))


predictions = []


def add_prediction(study, adc, task, model, dose, p, observed, estimate, sem=None, edge=""):
    residual = float(estimate) - float(observed)
    predictions.append({
        "study": study,
        "adc": adc,
        "validation_task": task,
        "model": model,
        "held_out_dose_nM": dose,
        "held_out_p_positive_pct": p,
        "observed_DeltaK_pp": round(float(observed), 3),
        "predicted_DeltaK_pp": round(float(estimate), 3),
        "signed_error_pp": round(residual, 3),
        "absolute_error_pp": round(abs(residual), 3),
        "approx_SEM_DeltaK_pp": "" if sem in (None, "") else sem,
        "absolute_error_over_approx_SEM": "" if sem in (None, "") or float(sem) <= 0 else round(abs(residual) / float(sem), 3),
        "holdout_location": edge,
    })


def logdose(row):
    return math.log10(float(row["dose_nM"]))


li = read_csv("Li_DeltaK_approx_SEM.csv")
li_by_adc = defaultdict(list)
for row in li:
    if row["adc"] in {"OBI-992", "Dato-DXd"}:
        item = dict(row)
        item["dose"] = float(row["dose_nM"])
        item["p"] = float(row["target_positive_pct"]) / 100
        item["y"] = float(row["DeltaK_additional_target_negative_killing_pp"])
        li_by_adc[row["adc"]].append(item)

# At known dose: test whether the measured mixture fraction adds information.
for adc, rows in li_by_adc.items():
    by_dose = defaultdict(list)
    for row in rows:
        by_dose[row["dose"]].append(row)
    for dose, group in by_dose.items():
        for test in group:
            train = [row for row in group if row is not test]
            p_values = [row["p"] for row in train]
            y_values = [row["y"] for row in train]
            beta_free = ols([[1.0, row["p"]] for row in train], y_values)
            beta_quad = ols([[row["p"], row["p"] ** 2] for row in train], y_values)
            beta_zero = sum(row["p"] * row["y"] for row in train) / sum(row["p"] ** 2 for row in train)
            edge_measured = "p extrapolation" if test["p"] < min(p_values) or test["p"] > max(p_values) else "p interpolation"
            # The zero-anchored models know DeltaK(d, 0) = 0 by definition.
            edge_anchored = "p extrapolation" if test["p"] > max([0.0] + p_values) else "p interpolation"
            sem = test["approximate_SEM_of_difference_pp"]
            add_prediction("Li Fig. 4A-B", adc, "leave-one-p-at-known-dose", "p-agnostic training mean", dose,
                           test["p"] * 100, test["y"], sum(y_values) / len(y_values), sem, edge_measured)
            add_prediction("Li Fig. 4A-B", adc, "leave-one-p-at-known-dose", "linear p, free intercept", dose,
                           test["p"] * 100, test["y"], predict([1.0, test["p"]], beta_free), sem, edge_measured)
            add_prediction("Li Fig. 4A-B", adc, "leave-one-p-at-known-dose", "quadratic p, anchored at zero", dose,
                           test["p"] * 100, test["y"], predict([test["p"], test["p"] ** 2], beta_quad), sem, edge_anchored)
            add_prediction("Li Fig. 4A-B", adc, "leave-one-p-at-known-dose", "proportional p, through zero", dose,
                           test["p"] * 100, test["y"], beta_zero * test["p"], sem, edge_anchored)

# Leave a whole dose layer out. Compare independent dose curves at each p with
# one shared, zero-anchored quadratic-in-p surface with linear log-dose
# modulation (4 coefficients).
for adc, rows in li_by_adc.items():
    doses = sorted({row["dose"] for row in rows})
    p_levels = sorted({row["p"] for row in rows})
    for held_dose in doses:
        train = [row for row in rows if row["dose"] != held_dose]
        test_rows = [row for row in rows if row["dose"] == held_dose]
        location = "dose extrapolation" if held_dose in {min(doses), max(doses)} else "dose interpolation"
        beta_shared = ols(
            [[row["p"], row["p"] ** 2, row["p"] * logdose(row), row["p"] ** 2 * logdose(row)] for row in train],
            [row["y"] for row in train],
        )
        for test in test_rows:
            same_p = [row for row in train if row["p"] == test["p"]]
            beta_curve = ols([[1.0, logdose(row)] for row in same_p], [row["y"] for row in same_p])
            add_prediction("Li Fig. 4A-B", adc, "leave-one-dose-layer-out", "separate log-dose line per p", held_dose,
                           test["p"] * 100, test["y"], predict([1.0, logdose(test)], beta_curve),
                           test["approximate_SEM_of_difference_pp"], location)
            features = [test["p"], test["p"] ** 2, test["p"] * logdose(test), test["p"] ** 2 * logdose(test)]
            add_prediction("Li Fig. 4A-B", adc, "leave-one-dose-layer-out", "p quadratic × linear log-dose, anchored p=0", held_dose,
                           test["p"] * 100, test["y"], predict(features, beta_shared),
                           test["approximate_SEM_of_difference_pp"], location)

abl = read_csv("ABL206_DeltaK_SD_components.csv")
abl_items = []
for row in abl:
    item = dict(row)
    item["dose"] = float(row["dose_nM"])
    item["p"] = float(row["target_positive_pct"]) / 100
    item["y"] = float(row["DeltaK_additional_target_negative_killing_pp"])
    abl_items.append(item)

# ABL206 has only two nonzero fractions. Its proportional-p rule is therefore
# a deliberately tiny descriptive check, not a fitted general response surface.
by_dose = defaultdict(list)
for row in abl_items:
    by_dose[row["dose"]].append(row)
for dose, group in by_dose.items():
    train, test = group[0], group[1]
    for held, observed, other in ((test, test, train), (train, train, test)):
        edge_flat = "p extrapolation"
        edge_proportional = "p interpolation" if held["p"] < other["p"] else "p extrapolation"
        add_prediction("ABL206 Fig. 3D", "ABL206", "leave-one-p-at-known-dose", "copy other p response", dose,
                       held["p"] * 100, held["y"], other["y"], None, edge_flat)
        add_prediction("ABL206 Fig. 3D", "ABL206", "leave-one-p-at-known-dose", "proportional p, through zero", dose,
                       held["p"] * 100, held["y"], other["y"] * held["p"] / other["p"], None, edge_proportional)

# Dose holdout in ABL206 is only an exploratory six-point stress check.
doses = sorted({row["dose"] for row in abl_items})
for held_dose in doses:
    train = [row for row in abl_items if row["dose"] != held_dose]
    test_rows = [row for row in abl_items if row["dose"] == held_dose]
    location = "dose extrapolation" if held_dose in {min(doses), max(doses)} else "dose interpolation"
    beta_shared = ols([[row["p"], row["p"] * logdose(row)] for row in train], [row["y"] for row in train])
    for test in test_rows:
        same_p = [row for row in train if row["p"] == test["p"]]
        beta_curve = ols([[1.0, logdose(row)] for row in same_p], [row["y"] for row in same_p])
        add_prediction("ABL206 Fig. 3D", "ABL206", "leave-one-dose-layer-out", "separate log-dose line per p",
                       held_dose, test["p"] * 100, test["y"], predict([1.0, logdose(test)], beta_curve), None, location)
        add_prediction("ABL206 Fig. 3D", "ABL206", "leave-one-dose-layer-out", "shared p × linear log-dose",
                       held_dose, test["p"] * 100, test["y"], predict([test["p"], test["p"] * logdose(test)], beta_shared), None, location)


def metrics(rows):
    errors = [float(row["signed_error_pp"]) for row in rows]
    absolute = [abs(error) for error in errors]
    standardized = [float(row["absolute_error_over_approx_SEM"]) for row in rows if row["absolute_error_over_approx_SEM"] != ""]
    return {
        "n_predictions_not_replicates": len(rows),
        "MAE_pp": round(sum(absolute) / len(absolute), 3),
        "RMSE_pp": round(math.sqrt(sum(error * error for error in errors) / len(errors)), 3),
        "mean_signed_error_pp": round(sum(errors) / len(errors), 3),
        "standardized_RMSE_by_approx_SEM": round(math.sqrt(sum(value * value for value in standardized) / len(standardized)), 3) if standardized else "",
    }


groups = defaultdict(list)
for row in predictions:
    groups[(row["study"], row["adc"], row["validation_task"], row["model"])].append(row)
metric_rows = []
for (study, adc, task, model), rows in groups.items():
    for subset in ("all", "p interpolation", "p extrapolation", "dose interpolation", "dose extrapolation"):
        selected = rows if subset == "all" else [row for row in rows if row["holdout_location"] == subset]
        if not selected:
            continue
        metric_rows.append({
            "study": study, "adc": adc, "validation_task": task, "model": model,
            "subset": subset, **metrics(selected),
        })

for filename, records in (("model_prediction_records.csv", predictions), ("model_metrics.csv", metric_rows)):
    with (ROOT / filename).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

control = [float(row["DeltaK_additional_target_negative_killing_pp"]) for row in li if row["adc"] == "Control ADC"]
print(f"prediction records: {len(predictions)}")
print(f"metric rows: {len(metric_rows)}")
print(f"Li control ADC: mean |DeltaK|={sum(abs(v) for v in control)/len(control):.2f} pp; range={min(control):.1f} to {max(control):.1f} pp")
for row in metric_rows:
    if row["subset"] == "all":
        print(row)
