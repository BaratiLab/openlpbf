# OpenLPBF M1 + M3 (fast tiers) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pip-installable `openlpbf` package that takes a mesh to scan paths, predicts melt-pool dimensions with a calibrated analytical model, flags defect regimes, and writes a build record.

**Architecture:** `src/` layout, one module per stage of the design doc. `Machine` and `Material` are frozen dataclasses; `Build` runs the layer loop and owns the record. Every stage is usable alone. This plan covers milestones M1 (skeleton, pre-processing) and the fast tiers of M3 (melt pool, defect criteria); M2 and M4-M7 get their own plans.

**Tech Stack:** Python >= 3.10, numpy, scipy, trimesh, shapely. Optional: pandas (calibration), matplotlib (plots). pytest for tests.

**Spec:** "OpenLPBF design" (Claude Doc, https://claude.ai/artifact/1iBa4eCenqmxWBm2EGosDM); summary in `docs/superpowers/specs/2026-12-07-openlpbf-design.md`.

## Global Constraints

- Core install is pure Python wheels; no external solver is required.
- Machine-learning models are optional plug-ins; the physics path runs without them.
- No dependency in either direction between OpenLPBF and OpenWAAM.
- SI units inside the package (m, s, W, K, kg). Helpers convert at the edges.
- Every result states which fidelity tier produced it (`tier` field).
- Every calibrated coefficient records the data set it came from.
- MeltpoolNet data is not redistributed (its repository has no licence file); it is read from a user-supplied path.
- Code adapted from the lab's `amdt` package (Peter Pak, Francis Ogoke; MIT) is credited in the file header and in NOTICE.

## Review Focus

- A mesh that is not watertight or is empty at a slice height: the slicer returns an empty layer, it does not crash.
- Process parameters too weak to melt: melt-pool dimensions are all zero and the defect check reports lack of fusion.
- Zero or negative power, speed, hatch or layer thickness: `ValueError` naming the argument.
- A hatch spacing wider than the part: one layer may have no hatch vectors; contours still appear.
- Unknown material or machine name: `KeyError` listing the available names.

---

### Task 1: Package skeleton, materials, machine
**Files:** `pyproject.toml`, `README.md`, `LICENSE`, `NOTICE`, `src/openlpbf/{__init__,materials,machine}.py`, `tests/test_materials_machine.py`
**Produces:** `Material(name, density, specific_heat, conductivity, melting_point, boiling_point, absorptivity, source)` with `.diffusivity`; `get_material(name) -> Material`; `Machine(name, max_power, beam_diameter, build_volume, recoat_time, recoater, gas, source)`; `get_machine(name) -> Machine`.
- [ ] Tests: `get_material("316L").density == 8000`; diffusivity = k/(rho cp); unknown name raises `KeyError` listing names; `get_machine("eos_m290").max_power == 400`.
- [ ] Implement, run `pytest tests/test_materials_machine.py`, commit.

### Task 2: Scan-path data model, hatching, slicing
**Files:** `src/openlpbf/preprocess/{__init__,scanpath,hatch,slicer}.py`, `tests/test_preprocess.py`
**Produces:** `ScanVector(start, end, power, speed, kind)` with `.length`; `Layer(index, z, vectors)` with `.scan_length`, `.scan_time`; `hatch_polygon(polygon, spacing, angle_deg) -> list[LineString]`; `ProcessParams(power, speed, hatch_spacing, layer_thickness, rotation_deg=67.0, contours=1, beam_compensation=None)`; `slice_mesh(mesh, params) -> list[Layer]`.
- [ ] Tests: 10 mm square at 0.1 mm hatch, 0 deg gives 100 +/- 1 lines, total length 1000 mm +/- 2 %; lines alternate direction; rotating by 67 deg keeps total length within 3 %; 10 mm cube at 0.05 mm layers gives 200 layers; layer n hatch angle = n * 67 mod 360; bad parameters raise `ValueError`; empty slice gives empty layer.
- [ ] Implement, run, commit.

### Task 3: G-code reader (adapted from amdt)
**Files:** `src/openlpbf/preprocess/gcode.py`, `tests/test_gcode.py`
**Produces:** `read_gcode(path, power, speed) -> list[Layer]`; G1 moves with E > 0 become scan vectors, others are jumps; a Z change starts a layer.
- [ ] Tests: a 2-layer G-code string gives 2 layers with the expected vector counts and lengths.

### Task 4: Analytical melt pool (Eagar-Tsai), fast tier
**Files:** `src/openlpbf/meltpool/{__init__,analytical,transient}.py`, `tests/test_meltpool.py`
**Produces:** `MeltPool(depth, width, length, peak_temperature, tier)`; `eagar_tsai(material, power, speed, beam_diameter, absorptivity=None, preheat=293.0) -> MeltPool`; `temperature_field(...)`; `rosenthal_width(...)`; `EagarTsaiTransient` (the amdt class, cleaned).
- [ ] Tests: width within 10 % of the Rosenthal point-source width when the beam is small against the pool; depth and width increase with power and decrease with speed; power too low gives all zeros; depth/width <= 0.5 + tolerance in the conduction limit; bad inputs raise `ValueError`.

### Task 5: Defect criteria
**Files:** `src/openlpbf/defects.py`, `tests/test_defects.py`
**Produces:** `lack_of_fusion_index(pool, hatch, layer)`, `normalized_enthalpy(material, power, speed, beam_diameter, absorptivity=None)`, `classify(material, pool, power, speed, beam_diameter, hatch, layer, thresholds=Thresholds()) -> DefectReport(regime, lof_index, normalized_enthalpy, length_to_width, tier)`.
- [ ] Tests: zero pool is `lack_of_fusion`; wide deep pool with tight hatch is `desirable`; enthalpy above threshold is `keyhole`; LOF index formula matches (h/W)^2 + (t/D)^2.

### Task 6: Build object and record
**Files:** `src/openlpbf/build.py`, `tests/test_build.py`, `examples/cube.py`
**Produces:** `Build(machine, material, params)`; `.from_mesh(mesh)`, `.run() -> BuildRecord`; `BuildRecord.to_json(path)`, fields: layers, scan length, build time, melt pool, defect report, tier, calibration source.
- [ ] Tests: cube build has 200 layers, positive build time, JSON round-trips; power above machine maximum raises `ValueError`.

### Task 7: Calibration and validation against MeltpoolNet
**Files:** `src/openlpbf/meltpool/calibrate.py`, `scripts/validate_meltpoolnet.py`, `tests/test_calibrate.py`
**Produces:** `load_meltpoolnet(path) -> DataFrame` (SI units, powder-bed laser rows); `fit_absorptivity(df, material) -> CalibrationResult(absorptivity, n, median_abs_pct_error, source)`; script prints a per-alloy table and writes a parity plot.
- [ ] Tests: synthetic data generated at absorptivity 0.4 is recovered within 0.02.
- [ ] Run the script on the real data and record the numbers in README.
