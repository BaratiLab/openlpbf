"""Whole-part defect maps across laser power and scan speed, for Ti-6Al-4V, IN718 and 316L.

Usage: python examples/defect_maps.py OUT_DIR [--calibrated]
With --calibrated the pore model uses the corrections fitted to Ti-6Al-4V CT data (openlpbf.pores.TI64_LUO2023)
for all three alloys, and a point is called dense when its porosity is below 0.2 %; otherwise it is named after
the larger term. For IN718 and 316L that is a transfer the CT data only partly supports.
The same bracket (24 x 10 x 12 mm) is built on the same machine with the same hatch spacing (100 um) and layer
thickness (40 um) for every alloy, so the only things that change are the alloy and the laser parameters.
For each (power, speed) the part-scale thermal model gives the local preheat and the pore model gives the
expected lack-of-fusion and keyhole porosity in every voxel and one random draw of pores.

All fast tier. The comparison with CT data in docs/validation shows how far to trust it: the lack-of-fusion
boundary is roughly placed, porosity magnitudes are not predictive, and the keyhole term is an assumed rate.
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import openlpbf as ol

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
CAL = "--calibrated" in sys.argv
from openlpbf.pores import TI64_LUO2023
TAG, DENSE = ("_calibrated" if CAL else ""), 0.2
HATCH, LAYER, PITCH = 100e-6, 40e-6, 1e-3
POWERS, SPEEDS = np.arange(100.0, 401.0, 50.0), np.array([0.4, 0.7, 1.0, 1.3, 1.6, 2.0])
SHOWN = {"low energy": (150.0, 1.6), "middle": (250.0, 1.0), "high energy": (350.0, 0.4)}
ALLOYS = ("Ti-6Al-4V", "IN718", "316L")
foot = trimesh.creation.box(extents=(24, 10, 4)); foot.apply_translation((12, 5, 2))
upright = trimesh.creation.box(extents=(4, 10, 8)); upright.apply_translation((2, 5, 8))
mesh = trimesh.util.concatenate([foot, upright])

result, pores_shown = {}, {}
for alloy in ALLOYS:
    t0 = time.time(); rows = []
    for P in POWERS:
        for v in SPEEDS:
            b = ol.Build("eos_m290", alloy, ol.ProcessParams(power=float(P), speed=float(v), hatch_spacing=HATCH, layer_thickness=LAYER)).from_mesh(mesh)
            th = b.thermal(pitch=PITCH); pm = b.pore_map(pitch=PITCH, thermal=th, seed=1, calibration=TI64_LUO2023 if CAL else None); s = pm.summary(); pool = b.melt_pool(); rep = b.defect_report()
            por = pm.porosity[pm.grid]
            regime = rep.regime
            if CAL:
                tot = 100 * (1 - s["relative_density"])
                regime = "desirable" if tot < DENSE else ("lack_of_fusion" if s["lack_of_fusion_porosity"] > s["keyhole_porosity"] else "keyhole")
            rows.append({"power_W": float(P), "speed_m_s": float(v), "regime": regime, "keyhole_number": round(rep.keyhole_number, 2), "lof_index": round(min(rep.lof_index, 99.0), 3),
                         "pool_depth_um": round(pool.depth * 1e6, 1), "pool_width_um": round(pool.width * 1e6, 1),
                         "porosity_pct": round(100 * (1 - s["relative_density"]), 4), "lack_of_fusion_pct": round(100 * s["lack_of_fusion_porosity"], 4), "keyhole_pct": round(100 * s["keyhole_porosity"], 4),
                         "porosity_pct_min_max_in_part": [round(100 * float(por.min()), 4), round(100 * float(por.max()), 4)],
                         "hottest_layer_start_K": round(float(np.nanmax(th.cell_interlayer)), 1), "build_rate_cm3_h": round(v * HATCH * LAYER * 3.6e9, 1), "pores_drawn": s["pores_drawn"]})
            for name, (Ps, vs) in SHOWN.items():
                if (P, v) == (Ps, vs):
                    pores_shown[(alloy, name)] = (pm.pores, np.asarray(pm.origin), rows[-1])
    ok = [r for r in rows if r["regime"] == "desirable"]
    best = max(ok, key=lambda r: r["build_rate_cm3_h"]) if ok else None
    result[alloy] = {"absorptivity": b.absorptivity, "absorptivity_source": b.calibration_source, "grid": rows,
                     "desirable_points": len(ok), "fastest_desirable": best and {k: best[k] for k in ("power_W", "speed_m_s", "build_rate_cm3_h")}}
    print(alloy, f"{time.time() - t0:.0f} s", "desirable", len(ok), "fastest", result[alloy]["fastest_desirable"], flush=True)
result["settings"] = {"machine": "eos_m290 (100 um beam)", "hatch_um": HATCH * 1e6, "layer_um": LAYER * 1e6, "part": "24 x 10 x 12 mm bracket", "voxel_mm": PITCH * 1e3,
                      "tiers": "fast/eagar-tsai+keyhole-scaling, fast/layer-lumped-conduction, fast/geometric-lof+assumed-keyhole"}
result["settings"]["pore_model"] = (TI64_LUO2023.source + "; applied to all three alloys; dense means below 0.2 %") if CAL else "uncalibrated"
json.dump(result, open(out / f"defect_maps{TAG}.json", "w"), indent=1)
shown = {}
for (alloy, name), (pores, origin, r) in pores_shown.items():
    n = len(pores); k = min(n, max(int(round(3000 * min(r["porosity_pct"] / 10.0, 1.0))), 3)); pick = np.random.default_rng(0).choice(n, k, replace=False) if n else []
    shown[(alloy, r["power_W"], r["speed_m_s"])] = dict(xyz=((pores[pick, :3] - origin) * 1e3).astype(np.float32), kind=pores[pick, 4].astype(int), porosity=r["porosity_pct"], regime=r["regime"])
pickle.dump(shown, open(out / f"shown{TAG}.pkl", "wb"))

# figure: one row per alloy; the process map of part porosity, then the part at three parameter sets
fig = plt.figure(figsize=(17, 12.5)); REG = {"lack_of_fusion": "#4C78A8", "desirable": "#59A14F", "keyhole": "#E15759"}
edges = lambda a, b: [(a, b)]
def outline(ax):
    X = [(0, 24, 24, 4, 4, 0, 0)]; Z = [(0, 0, 4, 4, 12, 12, 0)]
    for y in (0, 10):
        ax.plot(X[0], [y] * 7, Z[0], color="0.35", lw=0.7)
    for x, z in zip(X[0][:-1], Z[0][:-1]):
        ax.plot([x, x], [0, 10], [z, z], color="0.35", lw=0.7)
for i, alloy in enumerate(ALLOYS):
    rows = result[alloy]["grid"]; ax = fig.add_subplot(3, 4, 4 * i + 1)
    por = np.array([r["porosity_pct"] for r in rows]).reshape(len(POWERS), len(SPEEDS))
    pc = ax.pcolormesh(SPEEDS, POWERS, np.maximum(por, 1e-3), norm=LogNorm(1e-3, 50), cmap="magma_r", shading="nearest", edgecolors="w", linewidth=0.4)
    for r in rows:
        ax.plot(r["speed_m_s"], r["power_W"], "s", ms=5, color=REG[r["regime"]], mec="w", mew=0.5)
    for name, (Ps, vs) in SHOWN.items():
        ax.plot(vs, Ps, "o", ms=19, mfc="none", mec="k", mew=2.6); ax.plot(vs, Ps, "o", ms=19, mfc="none", mec="w", mew=1.2)
    cb = fig.colorbar(pc, ax=ax); cb.set_label("mean porosity of the part (%)")
    ax.set(xlabel="scan speed (m/s)", ylabel="laser power (W)"); ax.set_title(f"{alloy}: part porosity and regime", fontsize=11)
    if i == 0:
        fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=c, label="regime: " + k.replace("_", " ")) for k, c in REG.items()] + [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="k", ms=10, label="parameter sets shown at right")],
                   fontsize=8, loc="upper left", bbox_to_anchor=(0.01, 0.925), ncol=4, frameon=False)
    for j, name in enumerate(SHOWN):
        a3 = fig.add_subplot(3, 4, 4 * i + 2 + j, projection="3d"); pores, origin, r = pores_shown[(alloy, name)]
        outline(a3); n = len(pores); rng = np.random.default_rng(0); pick = rng.choice(n, min(n, max(int(round(5000 * min(r["porosity_pct"] / 10.0, 1.0))), 3)), replace=False) if n else []
        if n:
            p = pores[pick]; xyz = (p[:, :3] - origin) * 1e3
            for kind, col, lab in ((0, "#2b5c94", "lack of fusion"), (1, "#d62f31", "keyhole")):
                k = p[:, 4] == kind
                if k.any(): a3.scatter(xyz[k, 0], xyz[k, 1], xyz[k, 2], s=2.5, color=col, alpha=0.55, linewidths=0, label=lab)
            a3.legend(fontsize=7, loc="upper right", markerscale=3)
        a3.set_box_aspect((24, 10, 12)); a3.view_init(22, -62); a3.set_axis_off()
        drawn = r["pores_drawn"]; tot = drawn["lack_of_fusion"] + drawn["keyhole"]
        a3.set_title(f"{alloy}, {name}: {r['power_W']:.0f} W, {r['speed_m_s']} m/s\n{r['regime'].replace('_', ' ')}, porosity {r['porosity_pct']:.2g} %, "
                     f"{len(pick):,} dots", fontsize=9)
note = ("Pore model with the corrections fitted to Ti-6Al-4V CT data, applied to all three alloys; green: below 0.2 %." if CAL
        else "Fast-tier model: against CT data the boundaries are too pessimistic and the magnitudes are not predictive (docs/validation).")
fig.suptitle("Whole-part defect maps: same bracket, hatch 100 um, layer 40 um, 100 um beam. Dots in proportion to porosity (full at 10 %).\n" + note, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.945)); fig.savefig(out / f"defect_maps{TAG}.png", dpi=120)
