<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/openlpbf_logo_dark.svg">
    <img src="docs/logo/openlpbf_logo_light.svg" alt="OpenLPBF" width="460">
  </picture>
</p>

# OpenLPBF

Open-source simulation of laser powder bed fusion, from part file to build record.
A sibling of OpenWAAM from the Barati Farimani Lab at Carnegie Mellon University.

**Status: development version (0.1.0.dev0).** Milestones 1 to 5 of the design
are built, milestone 6 in part, and the milestone 7 material (demonstration
build, tutorials, a website page in `docs/`) exists. It is not a validated
release: the melt-pool flow solver has no deforming surface, and several models have
only been checked against exact solutions. Each section below lists its limits.

- Overview film (1 min 40 s, rendered from solver output): `docs/media/openlpbf_overview.mp4`; made by the scripts in `scripts/film/` (`prepare.py`, `prepare_part2.py`, then `render.py`, `render_part2.py`, then joined with ffmpeg)
- Tutorials: [first build](docs/tutorials/01_first_build.md),
  [melt pool and process map](docs/tutorials/02_melt_pool_and_process_map.md),
  [powder, gas and spatter](docs/tutorials/03_powder_gas_spatter.md)
- Demonstration build in three alloys: `examples/demo_build.py`, records in `docs/demo/`
- Website page: `docs/index.html` (served by GitHub Pages once Pages is enabled for the `docs` folder)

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
| `detailed` | Ray-traced absorption; 2D solved gas flow; melt-pool flow with Marangoni shear; melt pool with a vapour cavity | detailed |
| `vapor` | Alloy vapour pressure, recoil pressure and evaporation from handbook element data | |
| `pores`, `viz3d` | Part-level pore map; 3D meshes of results for export and the web viewer | fast |
| `chamber`, `spatter` | Prescribed gas profile; empirical ejection, drag flight, landing map, flaw sites on the next layer | fast |
| `powder3d` | 3D DEM blade spreading with rotation; statistical layer map over the plate | patch / fast |
| `meltpool.numerical`, `processmap` | Conduction with latent heat on a moving grid; power-speed process map | mid / fast |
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

## Numerical melt pool and process map

```python
pool = ol.conduction_track(ol.get_material("316L"), 200, 0.8, 100e-6, absorptivity=0.40)   # about 10 s
pm = ol.process_map("316L", powers, speeds, beam_diameter=100e-6, hatch_spacing=100e-6, layer_thickness=40e-6)
pm.plot(); pm.fastest_desirable()
```

`conduction_track` (tier `mid/enthalpy-conduction`) solves conduction with
latent heat and temperature-dependent properties on a grid that travels with
the beam. With constant properties and no latent heat it reproduces the
Eagar-Tsai depth and width within 5 % (a test). `process_map` evaluates the
fast model and the defect criteria on a power-speed grid
(`examples/process_map.py`, figure in `docs/validation/process_map.png`).

On the MeltpoolNet conduction-mode rows, each model at its own fitted
absorptivity (`scripts/validate_enthalpy.py`):

| Alloy (rows) | Model | Fitted absorptivity | Depth error (median) | Width error (median) |
| --- | --- | --- | --- | --- |
| 316L (66) | Eagar-Tsai | 0.44 | 12.4 % | 6.3 % |
| 316L (66) | Enthalpy model | 0.40 | 11.6 % | 6.3 % |
| Ti-6Al-4V (63) | Eagar-Tsai | 0.38 | 20.2 % | 4.6 % |
| Ti-6Al-4V (63) | Enthalpy model | 0.32 | 29.5 % | 4.5 % |

- **The numerical model is not more accurate than Eagar-Tsai on this data**: equal
  for 316L and worse in depth for Ti-6Al-4V. It adds latent heat, variable
  properties and a temperature field, not accuracy.
- These are fits on the same rows, not held-out tests, and the data mix many
  machines and beam sizes.
- Conduction only: no flow, no vapour depression. Its peak temperature is not physical.
- The process map inherits the unvalidated keyhole boundary.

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
  data has been compared yet. One published identification (AlSi10Mg, arXiv:2008.06153)
  reports inherent strains of -0.25 in plane and 0 in the build direction, which the
  paper gives without units; if that is per cent it is close to the default here. The
  specimen dimensions and deflections are only in that paper's figures, so no
  benchmark could be run from it.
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

## 3D powder spreading and the build-scale layer

```python
patch = ol.spread_patch_3d(gap=90e-6, length=0.8e-3, width=0.3e-3, recoater=ol.Recoater(speed=0.1))   # minutes
patch.packing_fraction, patch.coverage, patch.roughness, patch.packing_map, patch.height_map
bed = ol.sample_layer(patch, extent=(0.25, 0.25))      # PowderBedMap over the plate
```

`spread_patch_3d` is a 3D soft-sphere DEM with particle rotation, tangential
contact springs, rolling resistance and optional cohesion, periodic across the
blade. `sample_layer` tiles the plate with shuffled copies of the patch's
packing map. Blade-gap sweep for the default 15-45 um powder
(`scripts/spreading_study.py`, figure `docs/validation/spreading_gap_sweep.png`):

| Blade gap / d90 | Packing at 100 mm/s | Coverage at 100 mm/s | Packing at 30 mm/s | Coverage at 30 mm/s |
| --- | --- | --- | --- | --- |
| 1 | 0.07 | 0.13 | 0.14 | 0.30 |
| 1.5 | 0.09 | 0.24 | | |
| 2 | 0.15 | 0.48 | 0.30 | 0.89 |
| 3 | 0.20 | 0.77 | | |
| 4 | 0.23 | 0.96 | 0.40 | 1.00 |

Published values for comparison: about 0.25 to 0.45 for 60 to 180 um layers,
0.44 to 0.56 measured on a machine (Wischeropp et al. 2019), and packing that
rises with layer thickness (Meier et al. 2019).

**Benchmark against Meier et al. (2019)**, their non-cohesive Ti-6Al-4V case
(D10/D50/D90 = 20/34/44 um, 150 um nominal layer), three seeds per speed
(`scripts/benchmark_meier.py`, results in `docs/validation/meier_benchmark_k1.json`):

| Quantity | Meier et al. (stated in text) | This model, mean of 3 seeds (seed std) |
| --- | --- | --- |
| Packing fraction by actual layer height, 10 mm/s | almost 0.60 | 0.63 (0.00) |
| Mean layer height / nominal, 10 mm/s | about 0.9 | 0.71 (0.01) |
| Spread of packing across 100 um bins, 10 mm/s | 0.025 | 0.05 to 0.08 |
| Mean layer height / nominal, 100 mm/s | less than 0.5 | 0.33 (0.01) |

- **Packing inside the layer agrees; the layer is thinner than theirs.** At
  10 mm/s the mean height is 0.71 of nominal against their 0.9. Their set-up
  differs (smooth plate discretized with finite elements, sizes cut at 20-44 um,
  3 x 1 mm window, softer contacts), and which difference causes the gap is not known.
- **The strong blade-speed effect is confirmed by the reference**: both models
  lose more than half the layer at 100 mm/s. So the low packing in the 100 mm/s
  sweep above is expected for a cohesionless powder over a bare plate, not an artefact.
- Only numbers stated in the paper's text were used; its curves were not digitized.
- Quadrupling the stiffness (1 to 4 N/m) at 100 mm/s changed the height ratio from 0.338 to 0.330.
- Tripling the contact stiffness changed packing from 0.136 to 0.133 at a 90 um gap.
- The sweep table is one seed per point; in the benchmark the seed-to-seed spread was
  below 0.01. The 30 mm/s runs used a smaller patch.
- Spheres only, a flat-bottomed blade, a fixed rough plate, no gas or
  electrostatic forces. The heap is dropped under ten times gravity to shorten runs.
- `sample_layer` has no plate-scale trends (short feed, blade wear, part edges).
- A run takes 3 to 12 minutes on one core.

## Gas flow and spatter (fast tiers)

```python
flow = ol.gas_profile(build.machine, speed=2.0)        # prescribed profile over the plate
res = build.spatter(flow=flow, seed=1)                 # SpatterBuildResult
res.fraction_on_plate, res.fraction_on_part, res.sites, res.landing_count
```

Spatter is sampled per metre of scan track (rate, size, speed and angle
distributions that shift from backward to near-vertical as the keyhole number
rises), flown as point particles with gravity and sphere drag in the gas
profile, and binned where it lands. A landed particle wider than the melt-pool
depth that lies where the next layer will be scanned is recorded as a flaw site.
The flight integrator reproduces the vacuum trajectory to 1e-5 and Stokes
settling to 3 % (tests).

Example (`examples/spatter_map.py`, 20 x 20 mm 316L part, 200 W, 0.8 m/s;
figure `docs/validation/spatter_landing.png`):

| Gas speed | Lands on the plate | Lands on the part's next layer | Flaw sites per cm2 per layer |
| --- | --- | --- | --- |
| 0 m/s | 87 % | 21.5 % | 123 |
| 2 m/s | 4.5 % | 0.02 % | 0.65 |
| 4 m/s | 0.4 % | 0 % | 0 |

- **Not validated, and the numbers above are not predictions.** The ejection
  rates and distributions are assumed orders of magnitude. The milestone's
  check against imaging statistics has not been done: it needs counts, sizes
  and angles from one data set (the lab's spatter frames or RAISE-LPBF).
- The gas profile is prescribed, uniform across the plate, and assumed. The
  near-total removal at 2 m/s follows from that assumption.
- Not modelled: powder entrained by the vapour jet, the plume, particle cooling
  and oxidation, bouncing, denudation.
- Feedback is one-way so far: flaw sites are recorded for the next layer, but
  landed spatter does not change the powder layer or the melt pool.

## Detailed tiers (partial)

```python
from openlpbf.detailed import absorb_in_cavity, absorb_in_powder, solve_chamber
absorb_in_cavity(depth=200e-6, radius=50e-6, beam_diameter=100e-6, absorptivity=0.3).absorptivity
absorb_in_powder(patch.positions, patch.radius, 100e-6, centre=(x, y), absorptivity=0.3)
flow = solve_chamber(speed=2.0)                      # about 15 s
build.spatter(flow=flow)                             # spatter flown in the solved flow
```

**Ray-traced absorption.** Parallel rays with a Gaussian power distribution,
specular multiple reflections, a constant or Fresnel absorbed fraction per hit.
Checked exactly: a flat surface returns the single-hit value, and a 45 degree
cone returns 1 - (1 - A)^2 with exactly two hits.

**Solved gas flow.** Steady 2D flow from an inlet slot to an outlet slot across
the chamber cross-section. Checked against Poiseuille flow (profile within
0.4 % of the parabola) and for equal flux through every section.

Results from `examples/detailed_tiers.py` (figure `docs/validation/detailed_tiers.png`),
with 0.30 absorbed per hit:

| Case | Result |
| --- | --- |
| Conical cavity, depth / mouth diameter 0.5, 1, 2, 4 | absorbs 0.48, 0.61, 0.80, 0.89 |
| Spread layer, 60 um gap (coverage 0.45) | absorbs 0.41 (0.03 spread over 6 spots) |
| Spread layer, 120 um gap (coverage 0.95) | absorbs 0.59 (0.01 spread) |
| Gas speed over the plate centre, inlet 2 m/s | 0.34 m/s at 1 cm, 0.99 m/s at 3 cm |
| Spatter landing on the plate, prescribed profile / solved flow | 4.7 % / 30.7 % |

- **The melt-pool flow solver has a flat, fixed surface** (next section). A
  deforming surface with a vapour depression is still missing, so the cavity in
  the ray tracer is a given cone, spatter is not launched from a simulated pool,
  and the keyhole-depth check against X-ray data cannot be run. No adapter to
  an external code exists either.
- Absorption results are not compared with measurements. Boley et al. (2015)
  report from ray tracing that powder absorbs significantly more than a flat
  surface, which is what the model shows; their numbers were not reproduced here.
- The gas solve is laminar at a slot Reynolds number of 150 in an empty 2D box;
  the real flow is turbulent and 3D. It gives a flow pattern, not a machine prediction.
- **The gas-flow assumption dominates the spatter result**: the share landing
  on the plate changes from 5 % to 31 % between the two flow models.

## Melt-pool flow solver

```python
from openlpbf.detailed import melt_pool_flow
r = melt_pool_flow(ol.get_material("316L"), 120, 0.6, 100e-6, absorptivity=0.40)     # about 1 min
r.pool, r.max_speed, r.peak_temperature, r.evaporated_power, r.flat_surface_valid, r.T, r.u, r.v, r.w
```

Coupled heat and incompressible flow in the liquid on a grid that travels with
the beam: enthalpy with latent heat, Navier-Stokes on a staggered grid with a
pressure projection on the liquid cells, thermocapillary (Marangoni) shear on
the top surface, a Gaussian laser flux and evaporative cooling.

Checks (tests): with flow switched off it reproduces the conduction model's
depth and width within 3 %; a negative surface-tension coefficient makes the
pool shallower and wider and a positive one deeper and narrower, as known from
welding; the velocity field is divergence-free to 1e-5.

316L at 120 W and 0.6 m/s (`examples/melt_pool_flow.py`, figure
`docs/validation/melt_pool_flow.png`): conduction only gives 44 um deep and
119 um wide; with flow 27 um deep and 138 um wide, surface speed 2.3 m/s, peak
temperature 3880 K, 6.5 W of 48 W absorbed lost to evaporation.

- **The top surface is flat and fixed.** Recoil pressure is computed but does
  not push the surface in, so there is no vapour depression or keyhole. The
  result carries `flat_surface_valid`, which is False when the peak recoil
  pressure exceeds the capillary pressure. That is the case for most practical
  parameters: of the cases tried it was True only at 60 W and 0.5 m/s. Where
  it is False the solver under-predicts depth, and the fast tier with keyhole
  scaling is the better depth estimate.
- **Not grid-converged.** At 200 W and 0.8 m/s, going from 10.8 to 6.9 to
  5.1 um cells changed depth from 32.4 to 29.7 to 28.0 um and peak speed from
  1.7 to 2.4 to 3.0 m/s. The thermocapillary boundary layer is under-resolved
  and advection is first order.
- **Not compared with measurements.**
- Liquid viscosity, surface tension and its temperature coefficient, and
  the latent heat of vaporization are approximate literature values; the
  coefficient depends strongly on sulphur and oxygen content.
- No buoyancy, powder, multiple reflections or vapour plume.

### Compiled core and grid refinement

The time loop also exists in C (`backend="c"`, the default when a C compiler is present; built on first use and
cached). It reproduces the numpy implementation to the printed digits and makes fine grids affordable: 3.4 million
cells in about 25 minutes on one core. Refinement at 316L, 300 W, 1.0 m/s, absorptivity 0.30:

| Cell (um) | Cells | Depth (um) | Width (um) | Peak T (K) | Max speed (m/s) | Region >= 2800 K, length / width (um) |
|---|---|---|---|---|---|---|
| 8 | 0.10 M | 28.5 | 136 | 4530 | 2.0 | 96 / 112 |
| 5 | 0.42 M | 26.7 | 144 | 4490 | 3.0 | 100 / 110 |
| 4 | 0.82 M | 25.8 | 146 | 4480 | 3.4 | 108 / 112 |
| 3 | 1.93 M | 25.1 | 146 | 4460 | 4.1 | 105 / 114 |
| 2.5 | 3.35 M | 24.3 | 147 | 4450 | 4.5 | 105 / 115 |
| 4, flow off | 0.82 M | 31.7 | 120 | 4710 | 0 | 116 / 88 |
| Measured | | 78.9 | 161 | | | at most 220 / 170 (video) |

- Width, peak temperature and hot-region size are grid-converged to a few per cent from 5 um down. Depth is still
  falling by about 3 % per step, and the surface speed is not converged (the thermocapillary boundary layer is
  thinner than the cells).
- Resolving the flow does not close the gap to the measurement. Surface-tension-driven flow spreads heat sideways:
  it widens the pool (120 -> 147 um, measured 161) and makes it shallower (32 -> 24 um, measured 79).
- So no flat-surface model can give the measured depth at this condition. The missing depth has to come from the
  surface being pushed in by recoil pressure. Results: `docs/validation/flow_grid_refinement.json`.

## Melt pool with a vapour cavity

```python
from openlpbf.detailed import keyhole_track
r = keyhole_track(ol.get_material("316L"), 200, 0.8, 100e-6)        # seconds to a minute
r.pool.depth, r.cavity_depth, r.cavity_width, r.absorptivity, r.mode, r.T, r.cavity
```

The conduction solver with a cavity: cells that reach boiling, from the surface
down, form the vapour cavity; the beam lands on the cavity floor; enthalpy above
boiling is handed downward; and the absorbed fraction is recomputed by ray
tracing the cavity as it deepens. Two defaults (0.30 absorbed per hit, liquid
conductivity times 3 to stand in for convection) were chosen on 24 MeltpoolNet
rows. On the other 116 rows of the sample (`scripts/validate_keyhole.py`,
figure `docs/validation/keyhole_parity.png`), median depth error:

| Held-out rows | This model (bias) | Fast tier (bias) |
| --- | --- | --- |
| Labelled keyhole, 316L and Ti-6Al-4V (58) | 19.8 % (-8 %) | 34.1 % (-33 %) |
| Not labelled keyhole (58) | 155 % (+155 %) | 92 % (+92 %) |

- **Use it for keyhole-mode depth, not below the keyhole threshold.** On rows
  the data set does not label keyhole it over-predicts depth by a factor of
  about 2.5: it opens a cavity as soon as the surface boils, with no force
  balance to resist it. No combination of the two defaults fitted both groups.
- The sample is 140 labelled rows drawn at random from a literature compilation
  that mixes machines, beam sizes and powders.
- No fluid flow, recoil force balance or surface tension; the cavity is
  single-valued in depth, so it cannot neck, collapse, trap pores or launch spatter.

## Vapour pressure and keyhole onset: what was verified

**Vapour pressure** (`scripts/verify_vapor_pressure.py`, figure
`docs/validation/vapor_pressure_check.png`). The one-species formula first used
by the solvers was compared with handbook data for the elements, and with each
alloy as an ideal solution of them:

| Alloy | Formula / pure base element at 3000 K | Formula / alloy at 3000 K | Boiling point: formula, base element, alloy |
| --- | --- | --- | --- |
| 316L | 1.24 (Fe) | 0.72 | 3090, 3132, 3017 K |
| Ti-6Al-4V | 1.04 (Ti) | 0.23 | 3560, 3558, 3297 K |
| IN718 | 1.00 (Ni) | 0.65 | 3190, 3184, 3098 K |

- The formula reproduces the base elements within 25 % above 3000 K, but it
  under-states the alloys, most of all Ti-6Al-4V, whose vapour is about 70 %
  aluminium at the boiling point.
- `openlpbf.vapor` now holds the handbook element data and gives alloy vapour
  pressure, recoil pressure and evaporation; the flow solver uses it.
- The ideal-solution alloy is itself an estimate: no activity coefficients and
  no surface depletion of Mn or Al, so it is an upper bound on their share.
- The cavity model still uses the single boiling point it was calibrated with.
  Switching Ti-6Al-4V to the alloy value (3297 K) deepens its pool by 23 to
  35 % in two test cases; for 316L the change is 3 to 10 %.

**Keyhole onset against labelled tracks** (`scripts/verify_keyhole_events.py`,
70 literature tracks, 34 labelled keyhole). Not verified:

| Criterion | AUC | Keyhole rows caught | Other rows cleared |
| --- | --- | --- | --- |
| Keyhole number > 6 | 0.54 | 0.74 | 0.19 |
| Cavity model says keyhole | 0.57 | 0.79 | 0.19 |
| Measured depth / width > 0.5 (39 rows with width) | | 0.85 | 0.85 |

Neither model separates the labels better than chance, while the measured
aspect ratio does. The rows not labelled keyhole report much smaller beam
diameters (median 39 um against 74 um), which gives them high keyhole numbers;
beam-size definitions probably differ between source papers, so this
compilation cannot settle the question. A single-source data set with a known
beam is needed.

**Cavity depth against the X-ray scaling law** (`scripts/verify_keyhole_scaling.py`,
30 runs). Gan et al. (2021) give depth / radius = 0.4 (Ke - 1.4). The cavity
model opens at Ke of about 2.5 instead of 1.4 and deepens with a slope of 0.77
instead of 0.4; its depth is 0.2 to 1.8 times the law's (median 1.06). It
matches on average and has the wrong shape: too shallow near onset, too deep
at high Ke. Ke here uses an absorptivity of 0.30, which may not be the value
used in that paper.

**Not covered:** time-resolved keyhole events (fluctuation, collapse, pore
formation). No model here can produce them, and no such data was used.

## Surface temperature against two-colour thermal imaging

Myers et al. (Additive Manufacturing 73, 2023, 103663) imaged bare-plate 316L
tracks (100 um beam; 300 W at 0.4 to 1.6 m/s; 150, 300 and 450 W at 1.0 m/s)
and report peak surface temperatures between 3300 K and 3700 K, rising with
power. The models were run at the same conditions (`scripts/compare_myers2023.py`,
figure `docs/validation/myers2023_comparison.png`):

| 316L case | Flow solver peak, absorptivity 0.30 / 0.44 | Conduction only, 0.30 | Measured |
| --- | --- | --- | --- |
| 150 W, 1.0 m/s | 3700 / 4180 K | 5200 K | 3300 to 3700 K |
| 300 W, 0.4 to 1.6 m/s | 4500 to 4610 / 5010 to 5370 K | 7700 to 12900 K | 3300 to 3700 K |
| 450 W, 1.0 m/s | 5300 / 6160 K | 13300 K | 3300 to 3700 K |

- **Peak temperature is over-predicted at 300 W and above**, by about 900 to
  1600 K with an absorptivity of 0.30. At 150 W the flow solver lands on the
  upper edge of the measured range. Flow and evaporation remove most of the
  conduction-only error but not all of it.
- **The hot tail is too short.** The model's centre line falls below 2050 K
  (the camera's floor) 150 to 250 um behind the beam; the paper's profiles stay
  above it to roughly 450 um at 300 W and 600 um at 450 W (read from its Fig. 8).
- The trend with power is right; the paper's near-independence of speed is reproduced.
- In every one of these cases the solver's own flag says a flat surface is not
  valid (recoil pressure 9 to 770 times the capillary pressure). The measured
  tracks have a vapour depression that spreads the beam over its walls and
  stores heat deeper; that is the likely cause of both errors, not yet shown.
- The paper's own FLOW-3D runs span about 4000 to 8000 K at the peak depending
  on two poorly known coefficients, and it reports that only some of the
  combinations that fit the track geometry also fit the temperatures.
- IN718 and Ti-6Al-4V at 300 W, 1.0 m/s give model peaks of 6890 K and 4970 K;
  the paper reports temperatures comparable to 316L, with the Ti-6Al-4V image saturated.

**Tuning attempt** (`scripts/tune_myers2023.py`, results in
`docs/validation/myers2023_tuning_stage1.json`). Absorptivity (0.10 to 0.30)
and an evaporation coefficient (0.5 to its physical limit of 1.22) were fitted
to the measured peak range at 150, 300 and 450 W. No pair fits: the best
(0.15, 1.22) gives 2690, 3680 and 4200 K, a mean miss of 370 K. The model's
peak rises by about 1500 K from 150 to 450 W where the measurement stays
within a 400 K band, the evaporation coefficient moves the peak by only about
100 K, and lowering absorptivity shortens the already too-short hot tail (to
about 90 um at 300 W). The mismatch is structural, not a matter of
coefficients: the flat surface lets peak temperature follow the absorbed flux,
where a real vapour depression holds the surface near boiling.

### The 6.67 us thermal video

`scripts/digitize_myers2023_video.py` reads the paper's supplementary video (316L, 300 W, four speeds; 964 usable
frames) back into numbers through its own colour bar and axis ticks. The video is not in this repository; the
measurements are in `docs/validation/myers2023_video_6p67us.json`.

| Speed (m/s) | Video, region >= 2800 K, length / width (um) | Flat-surface flow solver | Blank (saturated) core, length / width | Measured track width |
|---|---|---|---|---|
| 0.4 | 194 / 178 | 114 / 126 | 123 / 103 | 260 |
| 0.7 | 240 / 172 | 102 / 112 | 167 / 91 | 174 |
| 1.0 | 220 / 170 | 105 / 86 | 123 / 90 | 161 |
| 1.6 | 197 / 172 | 97 / 79 | 106 / 84 | 148 |

![Thermal video against the model](docs/validation/myers2023_video_6p67us.png)

- The model's hot region is about half as long and half to two-thirds as wide as the video's.
- At this exposure the core is blank in over 90 % of frames, so the video gives no peak temperature.
- The video's hot width stays near 175 um at every speed while the track width falls from 260 to 148 um, and at
  1.6 m/s it is wider than the track. A region above 2800 K cannot be wider than what melted, so the mapped area
  is broadened by something other than the melt surface (blur, glare from the saturated core, or the plume).
  The video's sizes are an upper bound for the model, not a target.
- Limits of the reading: temperatures come from a compressed video's colours (roughly +/-100 K), and the
  deforming-surface solver was not compared because its saved surface fields were not kept in a usable form.

### Evaporation coefficient 0.05

The paper's FLOW-3D fit used an accommodation coefficient of 0.05, outside the 0.5 to 1.22 scanned above. At 0.05
(316L, 1.0 m/s, 150 / 300 / 450 W, per-hit absorptivity 0.30) the peak surface temperature moves further from the
measured 3300 to 3700 K, not closer:

| Model | Coefficient 1 | Coefficient 0.05 |
|---|---|---|
| Flat-surface flow solver | 3710 / 4650 / 5330 K | 3970 / 5420 / 6310 K |
| Deforming surface, evaporation and recoil both scaled | 3800 / 5000-5270 / 5680 K | 3620 / 6530 / 7940 K |
| Deforming surface, evaporation only scaled | | 6300 / 7340 / 7890 K |

With both scaled, the deforming-surface melt depths are 30 / 91 / 156 um against 31 / 78.9 / 155 um measured, and
widths 104 / 120 / 138 um against 105 / 161 / 181 um. That is three conditions on one grid (60,000 cells), not a
validation, and the 450 W run evaporates 59 % of the absorbed power (106 % with evaporation only scaled, which is
not a steady state). `melt_pool_free_surface` gained `recoil_coefficient` (default 1) for this test.
Results: `docs/validation/myers2023_accommodation_0.05.json`.

## Track cross-sections of Myers et al. (2023)

The paper's supplementary Table S4 gives the measured cross-section of each 316L bare-plate track (mean of six
measurements). `scripts/calibrate_myers2023.py` compares the cavity model with it, using the paper's own score:
the mean of the absolute errors in cross-sectional area and in width-to-depth ratio.

| Power, speed | Measured depth / width (µm) | Cavity model, defaults | Cavity model, refitted |
|---|---|---|---|
| 300 W, 0.4 m/s | 197 / 260 | 255 / 228 | 193 / 255 |
| 300 W, 0.7 m/s (held out) | 121 / 174 | 155 / 181 | 86 / 170 |
| 300 W, 1.0 m/s | 78.9 / 161 | 99 / 150 | 70 / 145 |
| 300 W, 1.6 m/s | 45.2 / 148 | 54 / 122 | 42 / 117 |
| 150 W, 1.0 m/s | 31.0 / 105 | 33 / 102 | 33 / 102 |
| 450 W, 1.0 m/s (held out) | 155 / 181 | 232 / 182 | 156 / 188 |
| Score, four fitted / two held out / all six | | 21.9 / 27.8 / 23.9 % | 12.0 / 19.1 / 14.4 % |

The refit changes one number, the liquid conductivity factor, from 3 to 5 (per-hit absorptivity stays 0.30; chosen
from a 3 x 2 x 2 grid on four conditions, grid of 30,000 cells). The paper's FLOW-3D model, with two coefficients
fitted to all six conditions, scored 17.7 % (their Figure S1c).

**The refit is not the package default.** On 39 held-out tracks from the literature compilation the factor of 5
makes keyhole-labelled depths worse (median error 10 % -> 36 %, bias -36 %, 19 tracks) and the other tracks less
over-predicted (+115 % -> +71 %, 13 "desirable" tracks). One factor does not serve both data sets; pass
`liquid_k_factor=5.0` for this machine and beam. Using the alloy boiling point instead of the single-species one
changed the score by about one point either way and was not adopted. On the same six tracks the fast tier
over-predicts depth by a median 36 %, plain conduction under-predicts by 31 %, the flat-surface flow solver by
66 %, and the deforming-surface solver over-predicts depth by 24 % and under-predicts width by 22 %.
Results: `docs/validation/myers2023_calibration.json`, `myers2023_calibration_crosscheck.csv`.

## Melt pool with a deforming surface

```python
from openlpbf.detailed import melt_pool_free_surface
r = melt_pool_free_surface(ol.get_material("316L"), 300, 1.0, 100e-6)      # 20 s to 5 min
r.pool.depth, r.depression_depth, r.peak_surface_temperature, r.absorptivity, r.surface_temperature, r.depression
```

The flow solver with a surface that recoil pressure can push in: the depth of
the depression is the quasi-static balance of recoil pressure against surface
tension and gravity, limited to the liquid; cells above it are empty; the beam
lands on the surface cell of each column; evaporation acts on every exposed
face; reflections in the depression raise absorption; and the liquid flows
around the depression as it travels. Vapour pressure is the alloy's, from
handbook data.

It runs and forms a depression that deepens with power, but **it does not yet
improve agreement with measurements**:

| Check | Result |
| --- | --- |
| Peak surface temperature, 316L at 150 / 300 / 450 W, 1.0 m/s (Myers et al.: 3300 to 3700 K) | 3800 / 5000 to 5270 / 5680 K: no better than the flat surface |
| Surface above 2050 K behind the beam at 300 W (paper: roughly 450 um) | 60 to 90 um: shorter than the flat surface |
| Depth, 19 held-out keyhole-labelled literature tracks | 40 % median error (cavity model 11 %, fast tier 32 % on the same rows) |
| Depth, 20 held-out tracks not labelled keyhole | +94 % (cavity model +142 %, fast tier +92 %) |
| Grid check, 300 W, 1.0 m/s, 12.5 to 8.7 um cells | depression 70 to 116 um, melt depth 92 to 132 um: not converged |

- Evaporation carries off 40 to 60 % of the absorbed power at 300 W and above,
  which is implausibly high: the model keeps the bottom of the depression flat
  and hot instead of steep and deep.
- No coefficient has been tuned; the per-hit absorptivity is 0.30.
- Likely missing pieces, not yet shown: recoil-driven flow (the surface shape
  is quasi-static, so recoil pressure does not push liquid), angle-dependent
  absorption, beam rays that follow the walls, and a rim for displaced liquid.
- Single-valued surface: no necking, collapse, pores or spatter.

## Spatter: amount from symbolic regression, flight in solved gas flow, cooling in flight

Three pieces combine in `examples/spatter_thermal.py`:

- **How much.** `spatter_volume_sr(length, width, depth)` is the degree-3 symbolic-regression equation of Ajenifujah
  and Barati Farimani (arXiv:2501.08922, Table 5; R^2 0.80 training, 0.71 test, 281 simulated 316L tracks) for the
  volume of melt flagged as spatter. `SpatterModel.from_symbolic_regression(pool, efficiency=0.2)` turns it into an
  ejection rate by assuming that volume is renewed once per pool length of travel and that a fraction `efficiency`
  of it leaves as particles.
- **Where.** `transport` flies each particle through the solved argon flow of `solve_chamber` with gravity and drag.
- **How hot.** With `material=...`, `transport` cools each particle as a lumped capacitance: Ranz-Marshall
  convection to the gas, grey-body radiation, latent heat released at the melting point. `Landing.temperature` and
  `Landing.solid_fraction` give the state at landing.

One 20 x 20 mm layer of 316L at 300 W and 1.0 m/s (4 m of track, 2 m/s argon):

| Quantity | Value |
|---|---|
| Spatter volume from the equation | 7.6 x 10^5 um^3 (pool 586 x 142 x 118 um, fast tier) |
| Ejection rate at efficiency 0.2 | 742 particles per metre of track, 3,038 in the layer |
| Landing on the plate / back on the part | 30 % / 0.5 % |
| Landing temperature | median 323 K; 90 % below 734 K |
| Landing at least partly liquid | 0.7 %, all larger than 80 um |
| Median flight time and distance | 0.24 to 0.36 s, 130 to 240 mm |
| Largest Biot number | 1.1 x 10^-3 (the lumped model needs well below 0.1) |

The cooling step agrees with the analytic exponential for a still gas within 2 %.

What is assumed, and so what the numbers depend on: the efficiency (the rate is proportional to it); the particle
size, speed and angle distributions; the ejection temperature (3,000 +/- 300 K here); emissivity 0.4; gas
properties at room temperature. Three points about the equation itself: the paper prints no units (micrometres
are inferred from its other equations), does not state the fitted range, and its other spatter equation (in
log-transformed dimensions) is printed with a constant that cannot be right, so it is not used. Not modelled: the
hot plume, powder picked up by the vapour jet, bouncing, chamber walls and ceiling (some paths rise past the
450 mm ceiling). Nothing here has been compared with spatter imaging.

### Calibrated against two EOS M290 studies

`scripts/calibrate_spatter_m290.py` ties the spatter model to O'Brien, Weaver, Singh and Beuth (Additive
Manufacturing 127, 2026, 105303: 292,167 particles from one layer of a 25 x 10 mm nickel alloy 625 coupon at 300 W
and 250 mm/s, captured where they landed) and O'Brien, Singh and Beuth (Additive Manufacturing 113, 2025, 105013:
ejection speeds and angles used for their CFD-DPM model). IN718 properties stand in for alloy 625.

| What | How it was set | Result |
|---|---|---|
| Size distribution | log-normal by number, fitted to five reported numbers | median 21.7 um, log-sd 0.604; gives area-weighted D10/D50/D90 of 20.8 / 45.0 / 97.5 um (reported 22.3 / 45.0 / 103), 3.9 % above 63 um (3.9 %), 33 above 200 um (35) |
| Speed and direction | taken from the 2025 paper | 0.32 to 2.21 m/s falling to 1.26 m/s above 114 um; all headings, elevations 0 to 90 degrees |
| Ejection efficiency | fitted so ejected volume equals captured volume | 0.71 of the symbolic-regression spatter volume (was assumed 0.2): 129,000 particles per metre of track |
| Gas over the plate | wall jet added to the solved flow (`WallJetFlow`), speed fitted to travel distance within 1 to 3 m/s | 3 m/s |
| Drag of particles above 100 um | multiplier fitted within the 4 to 10 the 2026 paper computes for agglomerates | 10 |

Check against the measured histogram of travel distance (25 to 150 mm, read from the paper's Fig. 11e): the
distributions differ by 12 % for all sizes, 19 % above 63 um and 26 % above 200 um (total-variation distance).
The model's peak landing density is about 40 particles per mm^2 just downstream of the part; the paper's map
scale tops out at 50.

![Calibrated spatter in the M290-size chamber](docs/validation/spatter_m290.png)

What this does not establish:

- Both fitted transport numbers ended at the top of their published ranges, and without the wall jet the solved
  laminar flow moves spatter a median of only 11 to 26 mm. The model needs more carrying than its physics
  supplies; the vapour plume and powder entrainment are the likely missing pieces.
- The model's landing band is narrow (99.9 % within 75 mm to the side) and almost entirely downstream; the capture
  plate shows a broader spread, with particles up to 100 mm to the side.
- The measured histogram depends on which areas of the plate were imaged; that footprint is not reproduced, and
  the first 25 mm is left out because of the plate's cut-out. The captured count is a lower bound on what was ejected.
- The efficiency compares a melt-based volume with a capture that is mostly powder-sized particles (71 to 77 % by
  area below 63 um), much of it probably powder blown away without melting.
- One experiment, one alloy, one parameter set. The gas field is two-dimensional and used at every position across
  the chamber. Landing temperatures assume every particle left molten, so they are upper bounds: on that basis
  3.4 % land at least partly liquid, 87 % of those above 100 um.

`examples/spatter_m290_3d.py` runs the calibrated layer and `scripts/film/spatter_m290_3d.py` renders it in 3D
(`docs/media/openlpbf_spatter_chamber_3d.mp4`).

### Machine, melt pool and spatter in one chain

`examples/machine_meltpool_spatter.py` links three scales for 316L at 300 W and 1.0 m/s:

1. the moving free-surface solver gives the pool (831 x 160 x 88 um) and its liquid surface temperature (2,240 +/- 440 K);
2. the symbolic-regression equation turns the pool size into a spatter volume (5.4 x 10^5 um^3), which at the
   calibrated efficiency is 16,800 particles per metre of track, ejected at the pool's surface temperature;
3. one 20 x 20 mm layer (67,900 particles) flies through the gas flow of a chamber with the machine model's
   dimensions: 38 % land on the plate, 4.1 % back on the part, median travel 170 mm, 3.0 % land at least partly
   liquid (73 % of those above 100 um).

`scripts/film/machine_meltpool_spatter.py` draws the spatter over a path-traced frame of the machine model
(`scripts/render/chamber_backdrop.py`, same camera) after that model's fly-in, with three windows: the melt pool,
the landing sites coloured by state (solid, partly solid, molten), and a side view of how high the particles fly
(`docs/media/openlpbf_machine_meltpool_spatter.mp4`). At landing 97.0 % are solid, 1.5 % partly solid and 1.6 %
molten; half of the particles peak below 3 mm, 95 % below 20 mm, and the highest reaches 60 mm, so nearly all stay
inside the fast gas layer over the plate. The efficiency, size, speed and angle distributions, the
3 m/s gas layer and the agglomerate drag are carried over from the nickel-alloy calibration above and are not
validated for 316L. The pool length includes the long shallow trough behind the beam, and the equation's fitted
range is not published, so the spatter volume may be an extrapolation.

## Melt pool with a moving free surface (recoil-driven)

`melt_pool_free_flow` (tier `detailed/dynamic-free-surface-flow`, compiled C core, needs a C compiler) is the first
model here in which recoil pressure drives the liquid: the pressure on the free surface is recoil plus surface
tension, the surface is a height function that moves with the liquid and conserves its volume, the beam is ray
traced onto the current surface, and evaporation cools every exposed face.

```python
from openlpbf.detailed import melt_pool_free_flow
r = melt_pool_free_flow(ol.get_material("316L"), 300, 1.0, 100e-6, preheat=299.0, dx=8e-6)
r.pool.depth, r.pool.width, r.depression_depth, r.absorptivity, r.peak_temperature
```

**It has one fitted numerical parameter.** Left alone, the scheme grows grid-scale liquid jets and drills without
limit (300 W, 1.0 m/s ran to 370 um deep). A volume-conserving smoothing of the surface between liquid columns
(`surface_diffusivity`) stops that, and the answer depends on it strongly: at 300 W, 1.0 m/s the depth is 104, 80,
72 and 56 um for 2, 3, 5 and 10 x 10^-6 m^2/s. `scripts/calibrate_free_flow.py` fitted it to four of the six
measured tracks of Myers et al. (2023) and held two out; everything else is at its default (per-hit absorptivity
0.30, evaporation and recoil coefficients 1).

| Power, speed | Measured depth / width / area (um, um, um^2) | Model (3 x 10^-6 m^2/s, 8 um cells) | Absorbed | Peak T (K) |
|---|---|---|---|---|
| 150 W, 1.0 m/s | 31 / 105 / 2310 | 32 / 112 / 2690 | 0.30 | 3100 |
| 300 W, 1.6 m/s | 45 / 148 / 4550 | 56 / 144 / 5120 | 0.43 | 3770 |
| 300 W, 1.0 m/s | 79 / 161 / 9350 | 80 / 160 / 8580 | 0.48 | 3750 |
| 300 W, 0.4 m/s | 197 / 260 / 31500 | 216 / 288 / 32770 | 0.68 | 3760 |
| 300 W, 0.7 m/s (held out) | 121 / 174 / 15700 | 128 / 208 / 15490 | 0.57 | 3670 |
| 450 W, 1.0 m/s (held out) | 155 / 181 / 20500 | 136 / 224 / 16900 | 0.60 | 3960 |

- Score (the paper's: mean error in area and in width-to-depth ratio): 8.6 % on the four fitted tracks, 18.2 % on the
  two held out, 11.8 % on all six. The paper's FLOW-3D fit, with two coefficients fitted to all six, scored 17.7 %.
- Peak temperature was not fitted. It is 3100 K at 150 W and 3670 to 3960 K from 300 to 450 W, against a measured
  3300 to 3700 K, and no longer climbs with power as it does in the flat-surface models (3710 to 5330 K).
- The surface stays above 2050 K for 240 to 1100 um behind the beam at 300 W and above (the paper shows roughly
  450 to 600 um; the flat-surface solver gave 140 um).
- Grid check at 5 um cells: 150 W, 1.0 m/s gives 30 / 110 / 2600 and 300 W, 1.6 m/s gives 55 / 140 / 4850, within
  5 % of the 8 um runs. The deeper cases were not rerun at 5 um.

Limits: the surface is single-valued, so the keyhole cannot close on itself and no pores or spatter form; surface
cells are whole cells; the contact line is pinned at the solid; no plume, gas flow, powder or buoyancy. Widths of
the two held-out tracks are 20 to 24 % too wide. The solidified bead stands 18 to 32 um above the plate in the
300 W and 450 W runs, which looks too high and was not compared with a measurement. The fit is to one alloy, one
machine and one beam size: other alloys, beams and powder are unvalidated. Run times at 8 um cells on one core:
13 s to 5 min, and 17 min at 0.4 m/s. Results: `docs/validation/free_flow_calibration_8um.json`.

## Part-level pore map

```python
pm = build.pore_map(pitch=1e-3, spatter=build.spatter())      # PoreMap
pm.relative_density, pm.lack_of_fusion, pm.keyhole, pm.pores, pm.summary()
```

Expected porosity per voxel, and one random draw of discrete pores (position,
size, kind). Lack of fusion is the unmelted fraction of the geometric model
behind the Tang et al. criterion (it is zero exactly where the criterion says
no flaw; a test), evaluated with the melt pool at each voxel's interlayer
temperature. Keyhole porosity uses an assumed slope above the unstable-keyhole
number. Spatter flaw sites are added as individual pores. Example: the base
with a pin at 200 W, 1.0 m/s and 110 um hatch (lack-of-fusion index 1.14)
gives an expected relative density of 98.44 %.

- **Not validated against CT or density measurements.** The lack-of-fusion part
  rests on a published geometric model; its melt-pool variability (8 %), the
  pore sizes and the whole keyhole part are assumed.
- In that example the map is nearly uniform (1.57 % at the base, 1.30 % at the
  top of the pin) because the thermal model gives only 27 K of extra preheat.
- No porosity from gas entrapment, contour-hatch gaps, turnaround points or stripe overlaps.

## 3D models

`openlpbf.viz3d` turns results into meshes: `voxel_mesh` (a part coloured by any
field, optionally displaced), `isosurface` (a melt pool or cavity) and
`pore_spheres`. `scripts/build_models.py` writes five GLB files and a viewer
page to `docs/models/` (melt pool with cavity, melt pool with flow, interlayer
temperature, pore map, distortion); on the website at `models/index.html`.

## A whole part with every model

`examples/full_part.py` builds the demonstration bracket (24 x 10 x 12 mm, 300 layers of 40 um, 316L, 300 W,
1.0 m/s, 100 um hatch) and passes each model's output to the next. It takes about six minutes on two cores.

![Finished part: heat build-up, distortion and flaws](docs/demo/full_part.png)

| Step | Tier | Result |
| --- | --- | --- |
| Slicing and scan paths | fast | 300 layers, 326 m of track, 0.92 h |
| Powder layer | patch (DEM) | packing 0.14, coverage 0.48, mean height 42 um |
| Melt pool | detailed (moving free surface) | 831 x 160 x 88 um; 2.2 layers deep, 1.6 hatches wide |
| Spatter amount | symbolic regression | 16,800 particles per metre, 5.5 million in the build |
| Spatter flight and cooling | fast, in the wall-jet gas flow | 38 % on the plate, 2.4 % on the next layer; 97 % solid at landing |
| Spatter flaw sites | fast | 56,400 particles wider than the pool depth, 2,285 land on the part |
| Heat build-up | fast (layer-lumped) | hottest layer start 356 K on a 353 K plate |
| Distortion | fast (inherent strain) | 41 um on the plate, 76 um after release |
| Pore map | fast | relative density 99.73 %, no lack of fusion |

The spatter census flies every tenth layer at one particle in eight; particles wider than the pool depth are drawn
for every layer (`eject(..., min_diameter=...)` samples only that tail), and those that land on the part become
flaw sites in the pore map. Three layers (20, 110, 250) keep full flight records for the film,
`scripts/film/full_part.py` -> `docs/media/openlpbf_full_part.mp4`. The record is in
`docs/demo/record_full_part_316L.json`.

Read these numbers with their limits:

- Compared with published CT, distortion and thermography data in the next section; the fast tiers do not pass.
- The two melt-pool tiers disagree here. The fast tier gives 118 um depth and labels the track "keyhole"; the
  free-surface solver, which was fitted to measured tracks at this power and speed, gives 88 um. The pore map's
  0.27 % porosity comes entirely from the fast tier's keyhole label and an assumed pore rate, so it is not a prediction.
- The DEM packing of 0.14 is far below measured powder beds (about 0.5), a known weakness of the patch model.
- Spatter sizes, speeds, efficiency and the 3 m/s gas layer are carried over from a nickel-alloy experiment.
- "Too large to remelt" is a size threshold (wider than the pool depth), not a simulation of the remelting.
- Distortion uses an assumed inherent strain of -0.3 %, and heat build-up is small because the part is small.

## Part-scale checks against published CT, distortion and microstructure data

No measurements from this lab were used; everything here is from open publications, tabulated in
`docs/validation/data` or quoted in the scripts. Summary: the fast tiers do **not** pass.

### Porosity against X-ray CT (`scripts/validate_porosity.py`)

![Model against CT porosity](docs/validation/porosity_validation.png)

| Data | Result |
| --- | --- |
| Ti-6Al-4V, 35 CT values (Data in Brief 2023, doi:10.1016/j.dib.2023.108911; ProX DMP 320, hatch 82 um, layer 60 um) | rank correlation 0.09; 49 % within a factor of 3; the model calls none of the 35 samples dense, CT finds below 0.1 % for most at 1.0 to 1.6 m/s |
| 316L, 13 CT values (Anwar et al., Materials 18, 435, 2025; Concept Laser M2) | rank correlation 0.65; none within a factor of 3; 3 of 7 lack-of-fusion samples and 2 of 2 dense samples labelled correctly |
| EOS M290 vendor sets for Ti-6Al-4V, IN718, 316L (values as widely quoted; not re-checked against a source) | Ti-6Al-4V and IN718 are called lack of fusion (7.8 % and 2.3 %), 316L dense |

What this shows: the lack-of-fusion boundary is too pessimistic (pools about 5 to 16 % too small where CT says the
part is dense), and the keyhole number does not order the measured porosity (rank correlation 0.17), while scan speed
does (-0.60). An empirical fit, porosity ~ P^1.25 v^-4.7, predicts held-out Ti-6Al-4V values to a factor of 2.5; it is
reported in the JSON and is not used by the package. The spot size of that machine is assumed (80 um). No tabulated CT
data was found for IN718.

### Pore model refitted on half the CT data (`scripts/calibrate_porosity.py`)

![Calibration of the pore model](docs/validation/porosity_calibration.png)

Three corrections, held in `openlpbf.pores.PoreCalibration` and off by default: a powder-bed absorptivity factor,
a fill factor on the geometric lack-of-fusion fraction, and a keyhole law 10^a Ke^b v^c in place of the assumed
slope. Fitted on 18 of the 35 Ti-6Al-4V CT values and tested on the other 17:

| Held-out 17 | Before | After | Constant (no model) |
| --- | --- | --- | --- |
| RMS error of log10 porosity | 0.83 | 0.57 | 0.51 |
| Within a factor of 2 / 3 | 35 % / 53 % | 53 % / 76 % | |
| Rank correlation | -0.13 | 0.47 | |

Over 200 random splits the median held-out error is 0.58 (before 0.83, constant 0.63), better than the constant in
75 % of splits. One sample decides much of this: 475 W at 1.6 m/s measured 4.7 % and the model gives 0.07 %, probably
a humping or balling regime the model does not have; without it the held-out error of the fixed split is 0.37.
Applied unchanged to data it never saw, the fit on all 35 (`TI64_LUO2023`: factor 1.3, fill 0.07, keyhole law
-2.62, 2.01, -3.22) brings the 316L CT error from 1.63 to 0.58 and makes all three vendor sets dense (below 0.15 %).
A fill of 0.07 means the geometric lack-of-fusion term carries little information as it stands. This is an
improvement, not a validation: it barely beats a constant on RMS, rests on one machine with an assumed spot size,
and has no keyhole data outside Ti-6Al-4V.

### Distortion: AM-Bench 2018-01 bridge (`scripts/validate_ambench_bridge.py`)

![AM-Bench bridge](docs/validation/ambench_bridge.png)

The IN625 bridge (75 x 5 x 12 mm, twelve legs) deflects 1.276 mm at ridge 1 after the legs are cut. One parameter was
fitted to that one number: an in-plane inherent strain of -0.0012 (the package default, -0.003, gives 3.2 mm). With
that strain the stress near the top of the bridge on the plate is 259 MPa (neutron diffraction: about 250 MPa;
contour method: about 600 MPa) and the elastic strain there is 1.2e-3 (X-ray: 6e-4 to 2e-3). Near the plate the
model gives +81 MPa where the measurements give 0 to -200 MPa. Leg spacing, the attached end and the deflection
profile between ridges were not available as numbers, so the geometry is approximate and the profile shape is
unchecked. `simulate_distortion` now also returns the stress on the plate.

### Microstructure (`openlpbf.microstructure`, `scripts/validate_microstructure.py`)

![Solidification model](docs/validation/microstructure_validation.png)

`solidification()` is new: thermal gradient, solidification rate and cooling rate along the trailing liquidus
boundary of the conduction field, cell spacing from the Kurz-Fisher relation or a published power law, and a
martensite flag for Ti-6Al-4V. Against the AM-Bench 2018-02 IN625 tracks (thermography):

| Track | Pool length, measured / model (um) | Cooling rate solidus to 1273 K, measured / model (K/s) |
| --- | --- | --- |
| 150 W, 0.4 m/s | 659 / 296 | 6.2e5 / 1.5e6 |
| 195 W, 0.8 m/s | 782 / 356 (free-surface solver: 413) | 9.4e5 / 2.3e6 |
| 195 W, 1.2 m/s | 754 / 341 | 1.3e6 / 3.4e6 |

The pool is half the measured length and the solid cools 2.4 to 2.7 times too fast, in both tiers for length. The
trend with speed is right. Cell spacing for the 195 W, 0.8 m/s track is 0.9 to 1.4 um with the theoretical
prefactor (measured 0.2 to 1.0 um). For IN718 the predicted cell size, 0.23 to 0.78 um falling with speed, lies in
the 0.3 to 0.8 um range plotted by Huynh et al. (2022); only the range and trend could be compared. Grain structure,
texture and phases are not modelled, and nothing was compared for 316L or Ti-6Al-4V microstructure.

## Whole-part defect maps for three alloys

`examples/defect_maps.py` builds the bracket at 42 combinations of power (100 to 400 W) and speed (0.4 to 2.0 m/s)
for Ti-6Al-4V, IN718 and 316L with the same beam (100 um), hatch (100 um) and layer (40 um), and maps expected
lack-of-fusion and keyhole porosity through the part (`docs/demo/defect_maps.json`).

![Defect maps](docs/demo/defect_maps.png)

| Alloy | Lack of fusion / desirable / keyhole points | Fastest desirable point | At 250 W, 1.0 m/s |
| --- | --- | --- | --- |
| Ti-6Al-4V | 19 / 8 / 15 | 350 W, 2.0 m/s | desirable, 0.009 % |
| IN718 | 27 / 5 / 10 | 400 W, 1.6 m/s | lack of fusion, 1.5 % |
| 316L | 17 / 5 / 20 | 300 W, 1.6 m/s | keyhole, 0.06 % |

The ordering follows from the inputs: 316L has the highest fitted absorptivity (0.44) and reaches the keyhole
threshold first; IN718 uses an uncalibrated absorptivity of 0.18, so its lack-of-fusion region is the largest and
is the least reliable of the three. Within this small part the map is uniform to four digits, because the
layer-start temperature varies by less than 3 K; the model has no edge, overhang or turnaround effects. Given the
CT comparison above, read the regime boundaries as pessimistic on both sides and the percentages as relative only.

With `--calibrated` the same example uses the pore model fitted to the Ti-6Al-4V CT data for all three alloys and
calls a point dense below 0.2 % (`docs/demo/defect_maps_calibrated.json`). A dense band now runs through each map:
18, 15 and 18 dense points of 42 for Ti-6Al-4V, IN718 and 316L, against 8, 5 and 5 before. For IN718 and 316L this
is a transfer from Ti-6Al-4V, and the slow, high-power corner (for example 350 W at 0.4 m/s, 9 to 16 %) lies outside
the fitted data. The whole-process film uses these maps.

![Defect maps with the CT-fitted pore model](docs/demo/defect_maps_calibrated.png)

`scripts/film/whole_process.py` puts the whole chain into one film in the layout of the OpenWAAM film, as seven
numbered steps: machine, slicing, the build, the finished part, laser parameters against defects, three alloys, and
the checks against published measurements (`docs/media/openlpbf_whole_process.mp4`).

The logo (`docs/logo/openlpbf_logo_dark.svg`, `_light.svg`, `openlpbf_mark.svg`) shows a melt pool in section; the other proposals are kept beside it.

## Full build record

`build.full_record()` runs every fast tier and returns one dictionary with the
melt pool, defect regime, thermal summary, distortion, spatter, the tier behind
each block and a `validation_status` entry per model. The demonstration bracket
(24 x 10 x 12 mm, 300 layers) gives:

| Alloy | Power, speed | Regime | Pool depth / width | Build time |
| --- | --- | --- | --- | --- |
| 316L | 240 W, 1.0 m/s | desirable | 89 / 130 um | 0.92 h |
| Ti-6Al-4V | 260 W, 1.0 m/s | desirable | 77 / 138 um | 0.92 h |
| IN718 | 285 W, 0.96 m/s | desirable | 79 / 119 um | 0.93 h |

The parameters were picked from the package's own process map, so "desirable"
is self-consistent, not an independent result. Distortion (39 um on the plate,
79 um after release) is the same for all three because it uses one assumed
inherent strain. IN718 uses an uncalibrated absorptivity.

## Roadmap

1. Calibrate the inherent strain and validate distortion and temperature against published benchmarks.
2. Single-source melt-pool validation (measured spot size); IN718 property table.
3. Spreading: find why the layer is thinner than the Meier et al. reference, add cohesion cases, then couple the layer to the melt pool.
4. Chamber gas flow and spatter, with layer-to-layer feedback.
5. Detailed tiers: free-surface melt pool, ray-traced laser.
6. Website, tutorials and a demonstration build.

## Credits

The transient Eagar-Tsai solver and the G-code segmentation logic are adapted
from the lab's `amdt` package by Peter Pak and Francis Ogoke. See `NOTICE`.

MIT licence.
