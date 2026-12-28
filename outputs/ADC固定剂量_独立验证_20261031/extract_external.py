"""Audit figure pixels and published source cells; never reconstruct experimental replicates."""
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
im = np.array(Image.open(HERE / "Khera2022_Fig5.jpg").convert("RGB"))
assert im.shape == (1800, 1692, 3)
CONFIG = {
    "A": ("T-MMAE", 1, [212,272,332,392,452,512], "top"),
    "B": ("T-May", 1, [762,822,882,942,1002,1062], "top"),
    "C": ("T-DM1", 1, [1326,1386,1446,1506,1566,1626], "top"),
    "D": ("T-CaliD", .05, [219,279,339,399,459,519], "middle"),
    "E": ("T-PBD", .5, [771,831,891,951,1011,1071], "middle"),
    "F": ("T-CaliG", 1, [1322,1382,1442,1502,1562,1622], "middle"),
    "G": ("T-Exatecan", 10, [219,292,365,438,511], "bottom"),
    "H": ("T-DXd", .25, [764,837,910,983,1056], "bottom"),
    "I": ("T-SN38", 10, [1325,1398,1471,1544,1617], "bottom"),
}
# Exact image pixel coordinates; y tick centers determined from dark horizontal ticks.
AXES = {"top": {"zero":435.5, "one":256.5, "upper_two":126, "upper_four":72,
                 "bands":[(71,140),(167,438)]},
        "middle": {"zero":1032.5, "one":852.5, "upper_two":721.5, "upper_four":667.5,
                    "bands":[(666,736),(762,1036)]},
        "bottom": {"zero":1628.5, "one":1385.5, "bands":[(1263,1631)]}}


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def groups(ys):
    out=[]
    for y in ys:
        if out and y == out[-1][-1]+1: out[-1].append(int(y))
        else: out.append([int(y)])
    return out


def bar_y(x, axis):
    for lo, hi in axis["bands"]:
        dark = im[lo:hi, x-21:x+22].max(2) < 70
        runs = groups(np.flatnonzero(dark.sum(1)>=37)+lo)
        valid = [r for r in runs if len(r)>=2]
        if valid:
            return float(np.mean(valid[0]))
    raise ValueError((x, axis))


def value(y, axis):
    if "upper_two" in axis and y < axis["bands"][0][1]:
        return 2 + 2 * (axis["upper_two"] - y) / (axis["upper_two"] - axis["upper_four"])
    if y < axis["bands"][-1][0]:
        raise ValueError("Pixel lies in axis break")
    return max(0.0, (axis["zero"] - y) / (axis["zero"] - axis["one"]))


def error_tip(x, mean_y, axis):
    for lo, hi in axis["bands"]:
        hi = min(hi, int(mean_y)-3)
        if hi <= lo: continue
        dark = im[lo:hi, x-12:x+13].max(2) < 70
        runs = groups(np.flatnonzero(dark.sum(1)>=18)+lo)
        if runs:
            return float(np.mean(runs[0]))
    return None


def extract_khera():
    bars=[]
    for panel, (adc,dose,xs,row) in CONFIG.items():
        axis=AXES[row]
        counts=[0,1000,2500,5000,7500] if row=="bottom" else None
        ps=[100*n/(5000+n) for n in counts] if counts else [0,25,50,75,90,100]
        for i,(x,p) in enumerate(zip(xs,ps)):
            y=bar_y(x,axis); v=value(y,axis)
            tip=error_tip(x,y,axis)
            err=None if tip is None else max(0.0,value(tip,axis)-v)
            bars.append({"study":"Khera2022", "panel":panel, "adc":adc, "dose_nM":dose, "time_h":144,
                "p_positive_pct":p, "positive_cells":counts[i] if counts else 10000*p/100,
                "negative_cells":5000 if counts else 10000*(1-p/100),
                "design":"fixed_negative_5000" if counts else "fixed_total_10000",
                "mean_viability_fraction":round(v,4), "upper_error_fraction":"" if err is None else round(err,4),
                "error_type":"unreported_in_available_caption", "replicate_n":"unknown_for_this_panel",
                "bar_x_px":x, "mean_y_px":y, "upper_error_y_px":"" if tip is None else tip,
                "axis_segment":"upper" if "upper_two" in axis and y<axis["bands"][0][1] else "lower",
                "near_axis_unresolved":abs(axis["zero"]-y)<4,
                "include":p<100, "exclusion_reason":"no_initial_target_negative_cells_at_p100" if p==100 else "",
                "data_type":"figure_digitized_mean", "image_sha256":hashlib.sha256((HERE/"Khera2022_Fig5.jpg").read_bytes()).hexdigest()})
    write("Khera_Fig5_digitized.csv",bars)
    delta=[]
    for r in bars:
        if not r["include"] or r["p_positive_pct"]==0: continue
        base=next(x for x in bars if x["panel"]==r["panel"] and x["p_positive_pct"]==0)
        delta.append({"study":r["study"],"panel":r["panel"],"adc":r["adc"],"dose_nM":r["dose_nM"],
            "time_h":144,"p_positive_pct":r["p_positive_pct"],"deltaK_neg_pp":round(100*(base["mean_viability_fraction"]-r["mean_viability_fraction"]),3),
            "p0_viability_fraction":base["mean_viability_fraction"],"mixed_viability_fraction":r["mean_viability_fraction"],
            "design":r["design"],"uncertainty":"digitized; error type and covariance unconfirmed", "data_type":"figure_digitized_mean"})
    assert len(bars)==51 and len(delta)==36
    write("Khera_DeltaK.csv",delta)
    (HERE/"pixel_calibration.json").write_text(json.dumps(AXES,indent=2),encoding="utf-8")
    for r in bars: print(r["panel"],r["p_positive_pct"],r["mean_y_px"],r["mean_viability_fraction"],r["upper_error_fraction"])


def extract_kopetz():
    cells=json.loads((HERE/"Kopetz_source_cells.json").read_text(encoding="utf-8"))
    sheets={k:{r["cell"]:r["value"] for r in v} for k,v in cells.items()}
    records=[]
    blocks=[("2",75,"D","E",4,5,6,"Fig1b; high-ratio condition identified via Methods/figure"),
            ("7",750/1750*100,"D","E",5,6,7,"ExtendedData1; 750 positive + 1000 negative"),
            ("7",0,"J","K",5,6,7,"ExtendedData1; 1000 negative only")]
    for sheet,p,c1,c2,unt,pre,tus,note in blocks:
        for treatment,row in (("untreated",unt),("Precem-TcT",pre),("tusa.rav.a",tus)):
            for replicate,col in enumerate((c1,c2),1):
                address=f"{col}{row}"
                records.append({"study":"Kopetz2025","source_sheet":"Figure 1b" if sheet=="2" else "Extended Data Figure 1",
                    "source_cell":address,"dose_nM":0 if treatment=="untreated" else 1,"time_h":144,
                    "p_positive_pct":p,"treatment":treatment,"duplicate_well_column":replicate,
                    "negative_cell_count":int(sheets[sheet][address]),"source_note":note,
                    "replicate_scope":"two duplicate wells of a representative experiment; not two independent experiments"})
    write("Kopetz_target_negative_counts.csv",records)
    normalized=[]
    for adc in ("Precem-TcT","tusa.rav.a"):
        vals={}
        for p in sorted({r["p_positive_pct"] for r in records}):
            observed=[r["negative_cell_count"] for r in records if r["treatment"]==adc and r["p_positive_pct"]==p]
            control=[r["negative_cell_count"] for r in records if r["treatment"]=="untreated" and r["p_positive_pct"]==p]
            vals[p]=sum(observed)/sum(control)
        for p,v in vals.items():
            normalized.append({"study":"Kopetz2025","adc":adc,"dose_nM":1,"time_h":144,"p_positive_pct":p,
                "negative_viability_ratio_of_means":v,"deltaK_neg_pp":100*(vals[0]-v),
                "normalization":"ratio of mean treated counts to mean matching untreated counts; no paired-well covariance assumed",
                "design":"fixed_negative_1000; varying_total", "eligibility":"only_two_nonzero_ratios; cannot validate two-ratio prediction",
                "cross_panel_batch_alignment":"high ratio main Fig1b vs baseline ExtendedData1; same run not confirmed"})
    write("Kopetz_normalized_exploratory.csv",normalized)


if __name__=="__main__":
    extract_khera()
    extract_kopetz()
