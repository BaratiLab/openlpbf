# OpenLPBF

Open-source simulation of laser powder bed fusion, from part file to build record.
A sibling of OpenWAAM from the Barati Farimani Lab at Carnegie Mellon University.

**Status: early development (0.1.0.dev0).** The fast tiers of pre-processing,
melt pool and defect criteria work, with the limits listed under Validation. Powder spreading, chamber gas flow, spatter,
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
| `materials` | 316L, Ti-6Al-4V, IN718; two-point temperature tables for 316L and Ti-6Al-4V | fast |
| `machine` | EOS M290-class preset (nominal specifications) | fast |
| `preprocess` | Mesh slicing (even-odd fill, holes), contours, meander hatching with 67 degree rotation, G-code reader | build scale |
| `meltpool.analytical` | Steady-state Eagar-Tsai melt-pool depth, width, length | fast |
| `meltpool.keyhole` | Keyhole number, keyhole-depth scaling, default combined model | fast |
| `meltpool.transient` | Transient Eagar-Tsai along arbitrary scan directions (from `amdt`) | fast |
| `meltpool.calibrate` | Effective-absorptivity fit against measured melt pools | - |
| `defects` | Lack-of-fusion index, Keyhole number, regime label (keyhole label not validated) | fast |
| `build` | Layer loop, build time, JSON build record | build scale |

## Melt-pool model

The default model (`ol.melt_pool`, tier `fast/eagar-tsai+keyhole-scaling`):

- evaluates density, specific heat and conductivity at the melting point from
  a two-point table (316L and Ti-6Al-4V; IN718 has no table yet and keeps
  constant properties);
- takes width and length from the steady Eagar-Tsai conduction solution;
- takes depth as the larger of the Eagar-Tsai depth and the vapour-depression
  depth of Gan et al. (Nat. Commun. 12, 2379, 2021),
  `d = 0.4 (Ke - 1.4) r0`, with the published constants and no refitting.

`ol.melt_pool(..., model="conduction")` returns Eagar-Tsai alone.

## Validation against MeltpoolNet

`scripts/validate_meltpoolnet.py` compares the models with the laser
powder-bed rows of MeltpoolNet (Akbari et al., 2022). One effective
absorptivity per alloy is fitted on conduction-mode rows (width measured,
depth/width <= 0.5, not labelled keyhole), matching depth and width jointly.
Results from 2026-12-07 (`docs/validation/`); errors are median absolute.

| Alloy | Absorptivity | Conduction rows: depth, Eagar-Tsai | Conduction rows: width | Other rows: depth, Eagar-Tsai | Other rows: depth, default model |
| --- | --- | --- | --- | --- | --- |
| 316L | 0.44 (fitted, 66 rows) | 12.4 % | 6.3 % | 56.1 % (316 rows) | 32.8 % |
| Ti-6Al-4V | 0.38 (fitted, 63 rows) | 20.2 % | 4.6 % | 56.8 % (224 rows) | 37.8 % |
| IN718 | 0.178 (default, not fitted) | 4 rows only | 4 rows only | 58.6 % (93 rows) | 48.2 % |

What this shows, and what it does not:

- With near-melting properties the fitted absorptivities are physically
  plausible (0.44 and 0.38) and conduction-mode width is matched to about 5 %.
  With room-temperature properties the Ti-6Al-4V fit needed 0.16.
- The keyhole term removes most of the depth under-prediction on the rows that
  are not conduction mode (316L signed error from -50 % to +3 %).
- The same term over-predicts depth on the conduction-mode subset (316L +183 %,
  Ti-6Al-4V +110 %). Those rows have a high Keyhole number yet shallow pools.
  The model cannot tell them apart from the others using power, speed and the
  tabulated beam diameter, so a variable not recorded in the table (most likely
  the true spot size at the surface) matters. Use `model="conduction"` when the
  process is known to be in conduction mode.
- The Keyhole number does not reproduce the keyhole/desirable labels in this
  data set (balanced accuracy 0.54 for 316L, 0.55 for Ti-6Al-4V, 0.79 for IN718
  with only 6 desirable rows). The keyhole defect label is therefore not
  validated and should not be relied on yet.
- IN718 is uncalibrated: no property table and too few conduction rows.

A second check used the 316L depth equation published in Ajenifujah and
Barati Farimani (arXiv:2501.08922, Table 4) over 150-350 W and 0.6-1.5 m/s,
assuming a 100 um beam and units of W, mm/s and um (the paper's text states
neither): median depth error 45 % for Eagar-Tsai alone and 19 % for the
default model. Because of those assumptions this is an indication, not a
validation.

MeltpoolNet mixes many machines and beam definitions. A firm validation needs
single-source data with a measured spot size.

The MeltpoolNet tables are not shipped with OpenLPBF. Get them from
https://github.com/BaratiLab/MeltpoolNet and pass the `Data` folder to the script.

## Roadmap

1. Part-level thermal history and distortion.
2. Single-source melt-pool validation (measured spot size); IN718 property table.
3. Powder spreading (DEM patch) and the statistical build-scale layer.
4. Chamber gas flow and spatter, with layer-to-layer feedback.
5. Detailed tiers: free-surface melt pool, ray-traced laser.
6. Website, tutorials and a demonstration build.

## Credits

The transient Eagar-Tsai solver and the G-code segmentation logic are adapted
from the lab's `amdt` package by Peter Pak and Francis Ogoke. See `NOTICE`.

MIT licence.
