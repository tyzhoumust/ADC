import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
image = np.array(Image.open(HERE / "Khera2022_Fig5.jpg").convert("RGB"))
print("IMAGE", image.shape)
# Centers and row bands located on the unmodified full-size figure; inspect masks before extraction.
panels = {
    "A": ([212,272,332,392,452,512], (40,440)),
    "B": ([762,822,882,942,1002,1062], (40,440)),
    "C": ([1326,1386,1446,1506,1566,1626], (40,440)),
    "D": ([219,279,339,399,459,519], (640,1037)),
    "E": ([771,831,891,951,1011,1071], (640,1037)),
    "F": ([1322,1382,1442,1502,1562,1622], (640,1037)),
    "G": ([219,292,365,438,511], (1250,1632)),
    "H": ([764,837,910,983,1056], (1250,1632)),
    "I": ([1325,1398,1471,1544,1617], (1250,1632)),
}
for panel, (centers, (low, high)) in panels.items():
    print("PANEL", panel)
    for x in centers:
        strip = image[low:high, x-17:x+18].astype(float)
        gray = (strip.max(2)-strip.min(2)<10) & (strip.mean(2)>90) & (strip.mean(2)<185)
        ys = np.flatnonzero(gray.sum(1)>=18) + low
        runs = []
        for y in ys:
            if runs and y == runs[-1][-1]+1: runs[-1].append(int(y))
            else: runs.append([int(y)])
        print(x, [(r[0],r[-1]) for r in runs if len(r)>=3])

# Read-only workbook inspection using its XML; keep source cell addresses for traceability.
z = zipfile.ZipFile(HERE / "Kopetz2025_source_data.xlsx")
ns = {"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
strings = ["".join(e.itertext()) for e in ET.fromstring(z.read("xl/sharedStrings.xml"))]
sheets = {}
for sheet in (2,7):
    cells = []
    root = ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml"))
    for c in root.findall(".//s:c", ns):
        v = c.find("s:v", ns)
        if v is None: continue
        value = strings[int(v.text)] if c.get("t")=="s" else v.text
        cells.append({"cell":c.get("r"), "value":value})
    sheets[str(sheet)] = cells
    print("SHEET", sheet, json.dumps(cells, ensure_ascii=True))
(HERE / "Kopetz_source_cells.json").write_text(json.dumps(sheets, ensure_ascii=False, indent=2), encoding="utf-8")

supp = HERE.parent.parent / "ADC学习资料/ADC数据采集/sources/012_assets/khera_supplement.docx"
with zipfile.ZipFile(supp) as z:
    root = ET.fromstring(z.read("word/document.xml"))
    paragraphs = ["".join(p.itertext()) for p in root.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p")]
    text = "\n".join(paragraphs)
    (HERE / "Khera_supplement_text.txt").write_text(text, encoding="utf-8")
    print("SI_MATCHES", "\n".join(p for p in paragraphs if re.search(r"standard deviation|standard error|triplicate|replicate|co-culture",p,re.I)))
