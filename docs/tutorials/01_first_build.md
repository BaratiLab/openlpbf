# Tutorial 1: from a mesh to a build record

```python
import trimesh
import openlpbf as ol

part = trimesh.creation.box(extents=(10, 10, 5))            # mm
params = ol.ProcessParams(power=240, speed=1.0, hatch_spacing=100e-6, layer_thickness=40e-6)
build = ol.Build("eos_m290", "316L", params).from_mesh(part)

pool = build.melt_pool()                 # depth, width, length, keyhole number, tier
report = build.defect_report()           # regime and lack-of-fusion index
record = build.full_record()             # every fast tier in one dictionary
```

`full_record()` slices the part, evaluates the melt pool and defect criteria,
runs the layer-lumped thermal history and the inherent-strain distortion, flies
the spatter, and returns one dictionary. Three keys matter when you read it:

- `tiers` names the model that produced each block.
- `validation_status` says what each model has and has not been checked against.
- `calibration_source` says where the absorptivity came from.

Scan strategy is set in `ProcessParams`: `strategy="meander"` (default),
`"stripes"` or `"islands"`, with `rotation_deg` between layers.
`ol.best_orientation(mesh)` searches for the orientation needing the least support.

`examples/demo_build.py` runs this for one bracket in 316L, Ti-6Al-4V and
IN718 and writes the records to `docs/demo/`.
