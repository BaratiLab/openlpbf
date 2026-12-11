"""AM-Bench 2018-01 bridge (IN625): fit the inherent strain to the measured deflection, then check stress and strain.

Usage: python scripts/validate_ambench_bridge.py [out_dir]
Measured (NIST AM-Bench, CHAL-AMB2018-01-PD and Phan et al., Integr. Mater. Manuf. Innov. 8, 2019): after the legs
are cut from the plate by wire EDM the bridge deflects upward, 1.276 mm at ridge 1 (part 625-CBM-B1-P3). On the
plate, the longitudinal stress by the contour method is about -200 MPa at the bottom and 600 MPa at the top
(z = 12 mm), by neutron diffraction about zero at z = 0.7 mm and 250 MPa at z = 11 mm; X-ray longitudinal strain
near the top is 6e-4 to 2e-3.

Geometry from the NIST description: 75 x 5 x 12 mm; twelve legs (5, 0.5 and 2.5 mm wide, repeated four times) up
to 5 mm, 45-degree overhangs from 5 to 7 mm, solid from 7 to 12 mm. ASSUMED here: equal gaps between legs, no
tapered end, and the last leg stays attached while legs 1 to 11 are cut.
"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openlpbf as ol
from openlpbf.part.mechanics import InherentStrain, simulate_distortion

out_dir = sys.argv[1] if len(sys.argv) > 1 else "docs/validation"
MEASURED = 1.276e-3
def run(pitch):
    nx, ny, nz = int(round(75e-3 / pitch)), int(round(5e-3 / pitch)), int(round(12e-3 / pitch))
    xc, zc = (np.arange(nx) + 0.5) * pitch * 1e3, (np.arange(nz) + 0.5) * pitch * 1e3
    widths = [5.0, 0.5, 2.5] * 4; gap = (75.0 - sum(widths)) / 11.0
    solid = np.zeros((nx, nz), bool); legs, x0 = [], 0.0
    for w in widths:
        legs.append((x0, x0 + w)); x0 += w + gap
    for a, b in legs:
        grow = np.clip(zc - 5.0, 0.0, None)[None, :]                      # 45-degree overhang above 5 mm
        solid |= (xc[:, None] >= a - grow) & (xc[:, None] <= b + grow) & (zc[None, :] < 7.0)
    solid |= zc[None, :] >= 7.0
    for a, b in legs:                                                     # a leg narrower than a voxel still exists
        if not solid[(xc >= a) & (xc <= b), 0].any():
            solid[np.argmin(np.abs(xc - 0.5 * (a + b))), zc < 7.0] = True
    grid = np.repeat(solid[:, None, :], ny, axis=1)
    keep = np.zeros((nx + 1, ny + 1), bool); keep[(np.arange(nx + 1) * pitch * 1e3 >= legs[-1][0] - 1e-9), :] = True
    r = simulate_distortion(grid, pitch, ol.get_material("IN625"), InherentStrain(-0.003, -0.003, 0.0), "partial", keep)
    return grid, legs, r, xc, zc

results = {}
for pitch in (0.5e-3, 0.25e-3) if "--fine" in sys.argv else (0.5e-3,):
    grid, legs, r, xc, zc = run(pitch)
    nodes = r.nodes(); top = np.isclose(nodes[:, 2], 12e-3) & np.isclose(nodes[:, 1], 2.5e-3, atol=pitch / 2)
    dz = (r.released - r.displacement)[top, 2]; xt = nodes[top, 0]
    order = np.argsort(xt); xt, dz = xt[order], dz[order]
    tip = float(np.interp(2.5e-3, xt, dz))                                 # ridge 1 sits over the first leg
    scale = MEASURED / tip; strain = -0.003 * scale
    e = r.elements; mid = (np.abs((e[:, 0] + 0.5) * pitch - 37.5e-3) < 12e-3) & (np.abs((e[:, 1] + 0.5) * pitch - 2.5e-3) < 1.5e-3)
    sx = np.array([r.stress[mid & (e[:, 2] == k), 0].mean() for k in range(grid.shape[2])]) * scale
    ex_top = float((sx[-2:].mean()) / 208e9)
    results[f"{pitch * 1e3:.2f} mm"] = {"elements": int(grid.sum()), "deflection_at_ridge_1_for_strain_-0.003_mm": round(tip * 1e3, 3),
        "fitted_inherent_strain": round(strain, 5), "stress_xx_MPa": {"z=0.25-0.75 mm": round(float(sx[zc < 1.0].mean() / 1e6)), "z=11-12 mm": round(float(sx[zc > 11.0].mean() / 1e6)),
        "z=8 mm (bottom of the solid bridge)": round(float(sx[np.argmin(np.abs(zc - 8.0))] / 1e6))}, "elastic_strain_xx_top": float(f"{ex_top:.2g}")}
    keepr = (xt, dz * scale, sx, zc, strain)
xt, dzs, sx, zc, strain = keepr
out = {"measured": {"deflection_ridge_1_mm": 1.276, "stress_xx_MPa": {"contour_bottom": -200, "contour_top": 600, "neutron_z0.7": 0, "neutron_z11": 250, "contour_uncertainty": 50},
                    "xray_strain_xx_top": [6e-4, 2e-3]},
       "model": results, "fitted_to": "deflection at ridge 1 (one number, one parameter)", "independent_checks": "stress and strain on the plate; shape of the deflection profile is model only",
       "assumptions": "equal leg gaps, no tapered end, last leg stays attached, isotropic in-plane inherent strain, linear elastic, no plasticity on release",
       "yield_note": "as-built IN625 yields near 700 MPa; a linear-elastic result above that is not physical"}
json.dump(out, open(f"{out_dir}/ambench_bridge.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(xt * 1e3, dzs * 1e3, "-", color="#4C78A8", label=f"model, inherent strain {strain:.4f} (fitted)"); ax[0].plot([2.5], [1.276], "ko", label="measured at ridge 1 (CMM)")
ax[0].set(xlabel="position along the bridge (mm)", ylabel="upward deflection after cutting (mm)", title="AM-Bench IN625 bridge: deflection"); ax[0].legend(fontsize=8)
ax[1].plot(sx / 1e6, zc, "-", color="#4C78A8", label="model (same fitted strain)")
ax[1].errorbar([-200, 600], [0.2, 11.8], xerr=50, fmt="s", color="k", label="contour method"); ax[1].plot([0, 250], [0.7, 11.0], "^", color="#E15759", label="neutron diffraction")
ax[1].axvline(700, color="0.6", ls=":", lw=0.8); ax[1].text(705, 1.0, "approx. yield", fontsize=7, color="0.4", rotation=90)
ax[1].set(xlabel="longitudinal stress on the plate (MPa)", ylabel="height z (mm)", title="Residual stress through the height (mid-length)"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{out_dir}/ambench_bridge.png", dpi=130)
print(json.dumps(out, indent=1))
