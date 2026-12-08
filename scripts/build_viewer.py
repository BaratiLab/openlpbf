"""Build the interactive 3D machine viewer (docs/viewer/index.html).

The page embeds the solids from ``openlpbf.machine3d`` and scan paths from the
slicer, so the viewer and the Python model cannot drift apart.

Usage: python scripts/build_viewer.py [output.html]
"""
import json
import sys
from pathlib import Path

from shapely.geometry import Point, box

import openlpbf as ol
from openlpbf import machine3d
from openlpbf.preprocess.slicer import layer_from_polygon

root = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "docs" / "viewer" / "index.html"

# Demo part: a 110 x 70 mm bracket with a bore and a slot. Real hatch spacing is
# 0.1 mm; the viewer draws one line in 20 (2 mm spacing).
part = box(-0.055, -0.035, 0.055, 0.035).difference(Point(0.022, 0.0).buffer(0.018, 48)).difference(
    box(-0.044, -0.020, -0.020, 0.020))
shown = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=2e-3, layer_thickness=40e-6)
layers = []
for i in range(3):
    layer = layer_from_polygon(i, 0.0, part, shown, beam_diameter=100e-6)
    layers.append([[round(c, 5) for c in (*v.start, *v.end)] for v in layer.vectors])
demo = dict(outline=[[round(x, 5), round(y, 5)] for x, y in part.exterior.coords],
            holes=[[[round(x, 5), round(y, 5)] for x, y in ring.coords] for ring in part.interiors],
            layers=layers)
html = (root / "docs" / "viewer" / "template.html").read_text()
html = html.replace("/*MODEL*/null", json.dumps(machine3d.model_dict("eos_m290")))
html = html.replace("/*DEMO*/null", json.dumps(demo))
out.write_text(html)
print(out, len(html) // 1024, "KiB")
