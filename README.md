# OpenLPBF

Open-source simulation of laser powder bed fusion, from part file to build record.
A sibling of OpenWAAM from the Barati Farimani Lab at Carnegie Mellon University.

**Status: early development (0.1.0.dev0).** Milestones 1 and 2 of the design are
in place: pre-processing (slicing, three scan strategies, orientation and
support estimates) and part-scale models (layer-lumped thermal history and
inherent-strain distortion). The fast melt-pool tier, defect criteria, a machine
model and powder models also work. Every model's limits are listed below.
Chamber gas flow, spatter and the detailed tiers are not implemented.

A 30 s animated tour of the machine model is in `docs/media/openlpbf_machine.mp4`
(made by `scripts/animate_machine.py`).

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
| `machine` | EOS M290-class preset (nominal specifications) and a schematic chamber layout (assumed dimensions) | fast |
| `machine3d` | 3D solids at EOS M 290 size; GLB/STL/OBJ/JSON export; interactive viewer | - |
| `powder` | Size distribution, uniform powder layer, dosing check, blade recoater, 2D discrete-element spreading patch | fast / patch |
| `preprocess` | Mesh slicing (even-odd fill, holes), contours, meander, stripe and island hatching with layer rotation, G-code reader, orientation search, overhang and support estimate, voxelizer | build scale |
| `part.thermal` | Layer-lumped conduction on a voxel grid: interlayer temperature, overheating map, probes | fast |
| `part.mechanics` | Inherent-strain distortion on a voxel grid, with release from the plate and a recoater-clearance check | fast |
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

## Part-scale models

```python
build = ol.Build("eos_m290", "316L", params).from_mesh(mesh)
thermal = build.thermal(pitch=1e-3)            # ThermalResult
hot = thermal.overheated(threshold=600.0)      # boolean voxel map
dist = build.distortion(pitch=1e-3, inherent_strain=ol.InherentStrain(-0.003, -0.003, 0.0),
                        release="all")         # DistortionResult
```

**Thermal.** Each voxel layer stands for several real layers. The energy
absorbed while scanning them is released in the new voxel layer over the real
scan time, then the part cools for the real recoating time. Checked against
exact solutions in the tests: energy is conserved to 1e-9 with insulated
boundaries, the steady 1D profile is reproduced to 1e-6, and lumped cooling to
1 %.

**Distortion.** Linear-elastic hexahedra, one per voxel; each new layer gets an
inherent strain and the structure built so far is re-equilibrated on the plate;
cutting from the plate releases the constraint. Checked in the tests: uniform
inherent strain gives exact free expansion, and a two-layer strip reproduces
Timoshenko's curvature within 5 % (Poisson's ratio 0) and 10 % (0.3).

Demonstration (`examples/part_scale.py`, figure in `docs/validation/`):

| Case | 1.0 mm voxels | 0.5 mm voxels |
| --- | --- | --- |
| Interlayer temperature at the top of a 4 x 4 x 25 mm pin on a base, 353 K plate | 389 K | 374 K |
| Free-end rise of a 60 x 6 x 6 mm cantilever after release (assumed inherent strain) | 0.229 mm | 0.259 mm |

Limits:

- **Not validated against experiment.** No published cantilever or thermocouple
  data has been compared yet.
- **The inherent strain is an input**, and the default (-0.003 in plane) is an
  assumed order of magnitude. Distortions are illustrative until it is
  calibrated for the alloy, parameters and scan strategy.
- **Voxel size matters.** In the demonstration the temperature rise above the
  plate changed by about 40 % and the cantilever deflection by 13 % between
  1.0 and 0.5 mm voxels.
- The thermal model gives layer-scale heat accumulation only. The layer
  temperature at the end of a scan depends strongly on voxel size and is not a
  melt-pool or peak temperature.
- Constant properties, no latent heat, no plasticity, no supports, powder
  treated as an insulator, and elastic constants at room temperature.

## Pre-processing extras

- `strategy="stripes"` or `"islands"` in `ProcessParams` (with `stripe_width`,
  `island_size`) in addition to the default meander.
- `ol.overhang_report(mesh)` gives overhang area, a support-volume estimate and
  build height; `ol.best_orientation(mesh)` searches rotations for the least
  support. The support volume is the vertical prism under each overhanging
  facet down to the plate, so it over-estimates for internal overhangs.
- `ol.voxelize(mesh, pitch)` returns the occupancy grid used by the part-scale
  models.

## 3D machine model

`openlpbf.machine3d` describes the machine as a list of solids at EOS M 290
size. `machine3d.export("m290.glb")` writes a GLB (also STL, OBJ or JSON), and
`scripts/build_viewer.py` builds `docs/viewer/index.html`, an interactive page
with perspective, top, front and side or bottom views and a time-lapse build
cycle.

Published by the vendor and used as given: outer dimensions 2500 x 1300 x
2190 mm, build volume 250 x 250 x 325 mm (height includes the build plate),
400 W Yb fibre laser, F-theta lens, 100 um focus diameter, scan speed up to
7 m/s. Everything inside the housing is estimated to fit that envelope:
work-plane height, chamber size, dispenser and collector sizes and sides, the
recoating direction, gas inlet and outlet positions and flow direction, and
scanner height. It is not a vendor drawing.

`scripts/render/render.py` renders a 29 s product-style animation of the model
(`docs/media/openlpbf_machine_3d.mp4`) with three.js in headless Chrome: exterior,
cut-away, one recoating and laser pass, and a time-lapse of the part growing.
The machine in it is a generic design at the published envelope; no vendor
branding or styling is reproduced.

`scripts/render/blender_film.py` builds a more detailed version of the same
machine in Blender (`pip install bpy`) and path-traces a 13 s film with Cycles
(`docs/media/openlpbf_machine_pathtraced.mp4`; about 70 minutes on two CPU cores at
8 samples per pixel with denoising). Known flaw in the current film: the
scanner housing and recoater carriage share a material with the outer panels,
so they fade out with the housing in the cut-away shots.

## Powder and recoater

- `PowderSpec`: log-normal size distribution from d10, d50, d90, plus friction,
  restitution and a cohesion (Bond) number. The defaults describe a typical
  15-45 um gas-atomized powder and are assumed values.
- `PowderLayer`: fast tier. A uniform layer with a stated packing density
  (default 0.5, assumed); the powder actually spread is `t / packing` thick.
- `dose_check`: compares the powder the dispenser pushes up with what a layer needs.
- `spread_patch`: a 2D (x-z) soft-sphere discrete-element run of a blade
  spreading a heap over a rough surface. Returns the laid layer's area
  fraction, coverage, height and roughness, and optional animation frames.

Results of `spread_patch` with the default powder, three seeds each
(2026-12-07):

| Blade gap | Area fraction (2D) | Surface covered |
| --- | --- | --- |
| 60 um | 0.18 to 0.19 | 41 to 45 % |
| 90 um | 0.19 to 0.33 | 55 to 94 % |

Limits of the patch model:

- It is two-dimensional. Particles cannot pass around each other, so jamming
  under the blade is exaggerated and area fractions are not 3D packing densities.
- It is not validated against spreading experiments.
- Thin-layer results depend on the softened contact stiffness: at a 60 um gap
  the area fraction fell from 0.18 to 0.08 when the stiffness was tripled,
  while at 90 um it was unchanged (0.24). Treat gaps below about twice the
  median particle size as qualitative.
- No rolling resistance, no particle rotation, no gas or electrostatic forces.

## Roadmap

1. Calibrate the inherent strain and validate distortion and temperature against published benchmarks.
2. Single-source melt-pool validation (measured spot size); IN718 property table.
3. 3D powder spreading with rotation, validated against published spreading data; coupling of the layer to the melt pool.
4. Chamber gas flow and spatter, with layer-to-layer feedback.
5. Detailed tiers: free-surface melt pool, ray-traced laser.
6. Website, tutorials and a demonstration build.

## Credits

The transient Eagar-Tsai solver and the G-code segmentation logic are adapted
from the lab's `amdt` package by Peter Pak and Francis Ogoke. See `NOTICE`.

MIT licence.
