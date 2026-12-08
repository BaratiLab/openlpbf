# OpenLPBF

Open-source simulation of laser powder bed fusion, from part file to build record.
A sibling of OpenWAAM from the Barati Farimani Lab at Carnegie Mellon University.

**Status: early development (0.1.0.dev0).** The fast tiers of pre-processing,
melt pool and defect criteria work. Powder spreading, chamber gas flow, spatter,
part-level thermal history and the detailed tiers are not implemented yet.

## Install

```bash
pip install -e ".[dev]"
pytest
```

## Quick start

```python
import trimesh
import openlpbf as ol

params = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=40e-6)
build = ol.Build("eos_m290", "316L", params).from_mesh(trimesh.load("part.stl"))
record = build.run()
record.to_json("record.json")
print(build.melt_pool(), record.defects)
```

All quantities are SI (m, s, W, K). Meshes are read in mm by default
(`mesh_units="mm"`). Every result carries a `tier` field naming the model that
produced it.

## What is implemented

| Module | Contents | Tier |
| --- | --- | --- |
| `materials` | 316L, Ti-6Al-4V, IN718 with constant effective properties | fast |
| `machine` | EOS M290-class preset (nominal specifications) | fast |
| `preprocess` | Mesh slicing (even-odd fill, holes), contours, meander hatching with 67 degree rotation, G-code reader | build scale |
| `meltpool.analytical` | Steady-state Eagar-Tsai melt-pool depth, width, length | fast |
| `meltpool.transient` | Transient Eagar-Tsai along arbitrary scan directions (from `amdt`) | fast |
| `meltpool.calibrate` | Effective-absorptivity fit against measured melt pools | - |
| `defects` | Lack-of-fusion index, normalized enthalpy, regime label | fast |
| `build` | Layer loop, build time, JSON build record | build scale |

## Validation against MeltpoolNet

`scripts/validate_meltpoolnet.py` compares the steady Eagar-Tsai model with the
laser powder-bed rows of MeltpoolNet (Akbari et al., 2022). One effective
absorptivity is fitted per alloy on conduction-mode rows (width measured,
depth/width <= 0.5, not labelled keyhole). Results from 2026-12-07
(`docs/validation/`):

| Alloy | Fitted absorptivity | Fit rows | Depth error (median abs) | Width error (median abs) | Depth error on all other rows |
| --- | --- | --- | --- | --- | --- |
| 316L | 0.34 | 66 | 11.6 % | 6.5 % | 56 %, under-predicted |
| Ti-6Al-4V | 0.12 | 63 | 13.6 % | 22.3 % | 67 %, under-predicted |
| IN718 | not fitted | 4 | - | - | - |

What this shows:

- In conduction mode the model reproduces 316L melt pools well with an
  absorptivity of 0.34, next to the 0.33 default.
- The Ti-6Al-4V fit (0.12) is lower than physically expected and leaves a 22 %
  width error, so depth and width cannot both be matched with constant
  properties. The default (0.26) is kept; this alloy needs
  temperature-dependent properties.
- IN718 has only four usable conduction rows; no value is adopted.
- Outside conduction mode the model under-predicts depth by roughly half. It
  has no vapour depression, so this is expected. Because of this, the
  lack-of-fusion index from this tier errs towards flagging lack of fusion.
- The normalized-enthalpy keyhole criterion did not separate rows labelled
  keyhole from rows labelled desirable in the pooled data (balanced accuracy
  0.59). The keyhole threshold is therefore an uncalibrated default and the
  keyhole label should not be relied on yet.

The MeltpoolNet tables are not shipped with OpenLPBF. Get them from
https://github.com/BaratiLab/MeltpoolNet and pass the `Data` folder to the script.

## Roadmap

1. Part-level thermal history and distortion.
2. Keyhole-depth correction and temperature-dependent properties for the melt pool.
3. Powder spreading (DEM patch) and the statistical build-scale layer.
4. Chamber gas flow and spatter, with layer-to-layer feedback.
5. Detailed tiers: free-surface melt pool, ray-traced laser.
6. Website, tutorials and a demonstration build.

## Credits

The transient Eagar-Tsai solver and the G-code segmentation logic are adapted
from the lab's `amdt` package by Peter Pak and Francis Ogoke. See `NOTICE`.

MIT licence.
