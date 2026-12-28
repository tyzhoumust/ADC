"""Independently check exported predictions with NumPy, without the benchmark fitter."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


observed = {(r["adc"], float(r["dose_nM"]), float(r["p_positive_pct"])): float(r["deltaK_neg_pp"])
            for r in read("audited_input.csv")}
rows = read("predictions.csv")
max_difference = 0.0
task_keys = {}
for r in rows:
    adc, dose, target = r["target_adc"], float(r["dose_nM"]), float(r["target_p_pct"])
    selected = [float(p) for p in r["selected_p_pct"].split(";")]
    assert r["source_adc"] != adc and target not in selected
    assert len(selected) == int(r["budget"]) and selected[-1] == 80
    y = np.array([observed[adc, dose, p] for p in selected])
    if r["model"] == "linear_interp":
        estimate = float(np.interp(target, [0.0] + selected, np.r_[0.0, y]))
    else:
        p = np.array(selected) / 100
        coefficients = np.linalg.lstsq(np.column_stack((p, p * p)), y, rcond=None)[0]
        estimate = float(np.array([target / 100, (target / 100) ** 2]) @ coefficients)
    discrepancy = abs(estimate - float(r["predicted_pp"]))
    max_difference = max(max_difference, discrepancy)
    assert discrepancy < 1e-8
    assert observed[adc, dose, target] == float(r["observed_pp"])
    assert abs(abs(estimate - observed[adc, dose, target]) - float(r["absolute_error_pp"])) < 1e-8
    if r["task"] == "sentinel":
        key = (adc, r["budget"], r["strategy"])
        task_keys.setdefault(key, Counter())[dose, target] += 1
assert all(len(v) == 16 and len(set(v.values())) == 1 for v in task_keys.values())
for adc in ("OBI-992", "Dato-DXd"):
    sets = [set(v) for (a, _, _), v in task_keys.items() if a == adc]
    assert all(s == sets[0] for s in sets)

# Check all reported means from the exported errors, separately from the analysis code.
for summary in read("summary.csv"):
    selection = [r for r in rows if all(r[k] == summary[k] for k in ("task", "target_adc", "budget", "strategy"))]
    errors = np.array([float(r["absolute_error_pp"]) for r in selection])
    assert abs(float(errors.mean()) - float(summary["MAE_pp"])) < 1e-10
    assert abs(float(np.sqrt(np.mean(errors ** 2))) - float(summary["RMSE_pp"])) < 1e-10

manifest = json.loads((HERE / "run_manifest.json").read_text(encoding="utf-8"))
assert hashlib.sha256((HERE / "run_ratio_budget.py").read_bytes()).hexdigest() == manifest["script_sha256"]
report = {"status": "passed", "prediction_rows_checked_not_samples": len(rows),
          "max_prediction_discrepancy_pp": max_difference, "numpy_version": np.__version__,
          "checks": ["independent numpy.interp/lstsq agreement", "source ADC differs from target ADC",
                     "evaluation ratios absent from fit inputs", "same sentinel tasks and weights",
                     "reported metrics recalculated from exported errors", "analysis script hash"]}
(HERE / "independent_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
