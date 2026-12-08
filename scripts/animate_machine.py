"""Animated tour of the OpenLPBF machine model.

Three scenes, each computed from the package:
  1. machine cycle  - platform drop, recoating, laser scan (scan vectors from the slicer)
  2. powder patch   - frames of the 2D discrete-element spreading run
  3. melt pool      - Eagar-Tsai temperature field and the default-model depth

Usage: python scripts/animate_machine.py OUT_DIR [--stills]
The side view of scene 1 is a schematic: vertical layer steps are exaggerated.
"""
import math
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.patches import FancyArrow, Polygon as MplPolygon, Rectangle
from shapely.geometry import Point, box

import openlpbf as ol
from openlpbf.meltpool.analytical import unit_fields
from openlpbf.preprocess.slicer import layer_from_polygon

FPS, W, H = 30, 1280, 720
BG, INK, MUTED = "#f6f5f1", "#22262b", "#6b7178"
POWDER, SOLID, WALL, LASER, GAS, ACCENT = "#cdbb9d", "#47525e", "#9aa0a6", "#d6402b", "#3b78b5", "#b5651d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

MACHINE = ol.get_machine("eos_m290")
MATERIAL = ol.get_material("316L")
PARAMS = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=40e-6)
POOL = ol.melt_pool(MATERIAL, PARAMS.power, PARAMS.speed, MACHINE.beam_diameter)


def new_fig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.patch.set_facecolor(BG)
    return fig


def render(name, out, n_frames, setup, draw, stills=None):
    """Render one scene to OUT/name.mp4 (or only the listed still frames)."""
    fig = new_fig()
    state = setup(fig)
    if stills is not None:
        for k in stills:
            draw(state, min(k, n_frames - 1))
            fig.savefig(out / f"{name}_{k:04d}.png", facecolor=BG)
        plt.close(fig)
        return None
    tmp, final = out / f"{name}.part.mp4", out / f"{name}.mp4"
    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(tmp), dpi=100):
        for k in range(n_frames):
            draw(state, k)
            writer.grab_frame(facecolor=BG)
    plt.close(fig)
    tmp.rename(final)
    return final


# ----------------------------------------------------------------- scene 1 --
PART = box(-4e-3, -3e-3, 4e-3, 3e-3).difference(Point(1.6e-3, 0.0).buffer(1.5e-3)).difference(
    box(-3.2e-3, -1.8e-3, -1.4e-3, 1.8e-3))
N_LAYERS_SHOWN = 3
LAYERS = [layer_from_polygon(i, (i + 1) * PARAMS.layer_thickness, PART, PARAMS, MACHINE.beam_diameter)
          for i in range(N_LAYERS_SHOWN)]
T_DROP, T_SWEEP, T_BACK, T_SCAN = 0.7, 1.9, 0.6, 2.4
T_LAYER = T_DROP + T_SWEEP + T_BACK + T_SCAN
S1_FRAMES = int(round((N_LAYERS_SHOWN * T_LAYER + 0.8) * FPS))
LY = MACHINE.layout
DISP = (120.0, 120.0 + LY.dispenser_width * 1e3)
BUILD = (400.0, 400.0 + MACHINE.build_volume[0] * 1e3)
OVER = (690.0, 690.0 + LY.overflow_width * 1e3)
PART_X = (480.0, 570.0)
STEP_B, STEP_D, WELL = 9.0, 13.0, 235.0


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def s1_setup(fig):
    ax = fig.add_axes([0.02, 0.05, 0.60, 0.80])
    ax.set_xlim(0, 800); ax.set_ylim(-265, 440); ax.set_aspect("equal"); ax.axis("off")
    top = fig.add_axes([0.665, 0.37, 0.31, 0.44])
    top.set_aspect("equal"); top.set_xlim(-4.6, 4.6); top.set_ylim(-3.6, 3.6)
    top.set_xticks([-4, -2, 0, 2, 4]); top.set_yticks([-2, 0, 2]); top.set_facecolor("#efe9dc")
    top.set_xlabel("mm"); top.tick_params(labelsize=9)
    fig.text(0.03, 0.93, "OpenLPBF machine model", fontsize=21, fontweight="bold")
    fig.text(0.03, 0.885, f"{MACHINE.name.upper().replace('_', ' ')} preset, {MATERIAL.name}.  "
             "Side view is schematic: layer steps exaggerated.", fontsize=11.5, color=MUTED)
    return dict(fig=fig, ax=ax, top=top, texts=[])


def s1_draw(st, k):
    ax, top, fig = st["ax"], st["top"], st["fig"]
    for a in (ax,):
        for art in list(a.patches) + list(a.lines) + list(a.texts) + list(a.collections):
            art.remove()
    for art in list(top.patches) + list(top.lines) + list(top.collections) + list(top.texts):
        art.remove()
    for t in st["texts"]:
        t.remove()
    st["texts"] = []
    t = k / FPS
    n = min(int(t // T_LAYER), N_LAYERS_SHOWN - 1)
    tl = t - n * T_LAYER
    done = t >= N_LAYERS_SHOWN * T_LAYER
    if done:
        tl = T_LAYER
    u_drop = ease(tl / T_DROP)
    u_sweep = ease((tl - T_DROP) / T_SWEEP)
    u_back = ease((tl - T_DROP - T_SWEEP) / T_BACK)
    u_scan = min(max((tl - T_DROP - T_SWEEP - T_BACK) / T_SCAN, 0.0), 1.0)
    phase = 0 if tl < T_DROP else 1 if tl < T_DROP + T_SWEEP else 2 if tl < T_DROP + T_SWEEP + T_BACK else 3
    depth_b = 22.0 + STEP_B * (n + u_drop)              # build piston below the work plane
    depth_d = 205.0 - STEP_D * (n + u_drop)             # dispenser piston below the work plane
    blade_x = 92.0 + (OVER[0] - 5 - 92.0) * (u_sweep - u_back) if phase >= 1 else 92.0

    # chamber shell and work plane
    ax.add_patch(Rectangle((8, -WELL - 22), 784, WELL + 22 + 425, fc="#ffffff", ec=WALL, lw=2.5, zorder=0))
    for x0, x1 in ((8, DISP[0]), (DISP[1], BUILD[0]), (BUILD[1], OVER[0]), (OVER[1], 792)):
        ax.add_patch(Rectangle((x0, -WELL - 22), x1 - x0, WELL + 22, fc="#dfe1e3", ec="none", zorder=1))
    # dispenser: powder column, piston
    proud = STEP_D * u_drop * (1.0 if phase == 0 else 1.0)
    ax.add_patch(Rectangle((DISP[0], -depth_d), DISP[1] - DISP[0], depth_d, fc=POWDER, ec="none", zorder=2))
    if phase <= 1:                                        # powder standing proud, scraped by the blade
        x_cut = min(max(blade_x + 7, DISP[0]), DISP[1]) if phase == 1 else DISP[0]
        if x_cut < DISP[1]:
            ax.add_patch(Rectangle((x_cut, 0), DISP[1] - x_cut, STEP_D * u_drop if phase == 0 else STEP_D,
                                   fc=POWDER, ec="none", zorder=2))
    ax.add_patch(Rectangle((DISP[0], -depth_d - 12), DISP[1] - DISP[0], 12, fc=SOLID, ec="none", zorder=3))
    ax.add_patch(Rectangle((0.5 * sum(DISP) - 9, -WELL - 22), 18, WELL + 22 - depth_d - 12, fc=WALL, ec="none", zorder=2))
    # build well: powder, part, piston
    fresh_top = 0.0 if phase >= 2 else None
    ax.add_patch(Rectangle((BUILD[0], -depth_b), BUILD[1] - BUILD[0], depth_b - STEP_B * (1 if phase < 2 else 0) * (u_drop if phase == 0 else 1),
                           fc=POWDER, ec="none", zorder=2))
    if phase == 1:                                        # fresh layer laid behind the blade
        x_laid = min(max(blade_x - 7, BUILD[0]), BUILD[1])
        ax.add_patch(Rectangle((BUILD[0], -STEP_B), x_laid - BUILD[0], STEP_B, fc=POWDER, ec="none", zorder=2))
    solid_layers = n + (u_scan if phase == 3 else 0.0)
    base_h = 22.0 - 4.0
    part_top = -depth_b + base_h + STEP_B * n
    ax.add_patch(Rectangle((PART_X[0], -depth_b), PART_X[1] - PART_X[0], base_h + STEP_B * n, fc=SOLID, ec="none", zorder=3))
    if phase == 3 and u_scan > 0:
        ax.add_patch(Rectangle((PART_X[0], part_top), (PART_X[1] - PART_X[0]) * u_scan, STEP_B, fc=SOLID, ec="none", zorder=3))
    ax.add_patch(Rectangle((BUILD[0], -depth_b - 12), BUILD[1] - BUILD[0], 12, fc="#2f373f", ec="none", zorder=3))
    ax.add_patch(Rectangle((0.5 * sum(BUILD) - 9, -WELL - 22), 18, WELL + 22 - depth_b - 12, fc=WALL, ec="none", zorder=2))
    # overflow bin
    fill = 18 + 7 * (n + (u_sweep if phase >= 1 else 0))
    ax.add_patch(Rectangle((OVER[0], -WELL), OVER[1] - OVER[0], WELL, fc="#ffffff", ec="none", zorder=1))
    ax.add_patch(Rectangle((OVER[0], -WELL), OVER[1] - OVER[0], fill, fc=POWDER, ec="none", zorder=2))
    ax.plot([8, 792], [0, 0], color=MUTED, lw=0.8, zorder=1)
    # recoater blade and the heap it pushes
    ax.add_patch(Rectangle((blade_x - 7, 0.6), 14, LY.blade_height * 1e3, fc="#1f2429", ec="none", zorder=6))
    ax.add_patch(Rectangle((blade_x - 16, LY.blade_height * 1e3), 32, 16, fc="#5d6670", ec="none", zorder=6))
    if phase == 1 and DISP[0] < blade_x < OVER[0]:
        gathered = min((blade_x - DISP[0]) / (DISP[1] - DISP[0]), 1.0)
        spent = min(max((blade_x - BUILD[0]) / (BUILD[1] - BUILD[0]), 0.0), 1.0)
        size = 30.0 * math.sqrt(max(gathered - 0.55 * spent, 0.05))
        ax.add_patch(MplPolygon([(blade_x + 7, 0), (blade_x + 7 + 1.7 * size, 0), (blade_x + 7, size)],
                                fc=POWDER, ec="none", zorder=5))
    # optics and laser beam
    ox, oz = 0.5 * sum(PART_X), 395.0
    ax.add_patch(Rectangle((ox - 90, oz), 180, 34, fc="#3a4149", ec="none", zorder=6))
    ax.text(ox, oz + 17, "scanner + laser", color="white", ha="center", va="center", fontsize=9.5, zorder=7, clip_on=False)
    layer = LAYERS[n]
    vec_i = None
    if phase == 3 and not done:
        lengths = np.array([v.length for v in layer.vectors])
        cum = np.concatenate([[0.0], np.cumsum(lengths)])
        s = u_scan * cum[-1]
        vec_i = min(int(np.searchsorted(cum, s, side="right") - 1), len(lengths) - 1)
        f = (s - cum[vec_i]) / max(lengths[vec_i], 1e-12)
        v = layer.vectors[vec_i]
        px = v.start[0] + f * (v.end[0] - v.start[0]); py = v.start[1] + f * (v.end[1] - v.start[1])
        sx = PART_X[0] + (px + 4e-3) / 8e-3 * (PART_X[1] - PART_X[0])
        ax.plot([ox, sx], [oz, 1.5], color=LASER, lw=2.2, alpha=0.9, zorder=5, solid_capstyle="round")
        ax.plot([sx], [1.5], "o", color="#ffd27a", mec=LASER, mew=1.5, ms=9, zorder=7)
        rng = np.random.default_rng(k)
        ang = rng.uniform(0.25, 2.9, 5); ln = rng.uniform(8, 26, 5)
        ax.add_collection(LineCollection([[(sx, 2), (sx + l * math.cos(a), 2 + l * math.sin(a))] for a, l in zip(ang, ln)],
                                         colors="#f08a24", lw=1.0, alpha=0.8, zorder=6))
    # shielding gas
    for zg in (48, 78, 108):
        ax.add_patch(FancyArrow(668, zg, -250, 0, width=1.6, head_width=9, head_length=14, fc=GAS, ec="none", alpha=0.55, zorder=4))
    ax.add_patch(Rectangle((752, 30), 40, 100, fc="#c7d6e6", ec="none", zorder=1))
    ax.add_patch(Rectangle((8, 30), 40, 100, fc="#c7d6e6", ec="none", zorder=1))
    ax.text(772, 138, "gas in", ha="center", fontsize=9, color=GAS)
    ax.text(28, 138, "gas out", ha="center", fontsize=9, color=GAS)
    ax.text(540, 122, f"shielding gas, {LY.gas_speed:g} m/s (assumed)", ha="center", fontsize=9.5, color=GAS)
    for xc, lab in ((0.5 * sum(DISP), "dispenser"), (0.5 * sum(BUILD), "build platform"), (0.5 * sum(OVER), "overflow")):
        ax.text(xc, -WELL - 12, lab, ha="center", va="center", fontsize=10, color=INK, zorder=8)
    ax.text(blade_x, LY.blade_height * 1e3 + 24, "recoater", ha="center", fontsize=9.5, color=INK, zorder=8)

    # top view of the current layer
    geoms = [PART] if PART.geom_type == "Polygon" else list(PART.geoms)
    for g in geoms:
        top.add_patch(MplPolygon(np.array(g.exterior.coords) * 1e3, fc="#e2d7c0", ec=MUTED, lw=1.0))
        for hole in g.interiors:
            top.add_patch(MplPolygon(np.array(hole.coords) * 1e3, fc="#efe9dc", ec=MUTED, lw=1.0))
    if phase == 3 or done:
        upto = len(layer.vectors) if done else vec_i
        segs = [[(v.start[0] * 1e3, v.start[1] * 1e3), (v.end[0] * 1e3, v.end[1] * 1e3)] for v in layer.vectors[:upto]]
        cols = [ACCENT if v.kind == "contour" else SOLID for v in layer.vectors[:upto]]
        top.add_collection(LineCollection(segs, colors=cols, lw=1.1))
        if not done:
            v = layer.vectors[vec_i]
            top.plot([v.start[0] * 1e3, px * 1e3], [v.start[1] * 1e3, py * 1e3], color=LASER, lw=1.6)
            top.plot([px * 1e3], [py * 1e3], "o", color="#ffd27a", mec=LASER, mew=1.3, ms=7)
    top.set_title(f"Layer {n + 1} scan path from the slicer   (hatch at {layer.hatch_angle_deg:.0f}°)", fontsize=11, loc="left")

    steps = ["Platform drops one layer, dispenser rises", "Recoater spreads a fresh powder layer",
             "Recoater returns", "Laser melts the cross-section"]
    for i, lab in enumerate(steps):
        on = (i == phase) and not done
        st["texts"].append(fig.text(0.665, 0.27 - 0.045 * i, ("●  " if on else "○  ") + lab, fontsize=12,
                                    color=INK if on else "#a3a8ad", fontweight="bold" if on else "normal"))
    info = (f"{PARAMS.power:.0f} W   {PARAMS.speed * 1e3:.0f} mm/s   hatch {PARAMS.hatch_spacing * 1e6:.0f} µm   "
            f"layer {PARAMS.layer_thickness * 1e6:.0f} µm\n"
            f"melt pool (fast tier): depth {POOL.depth * 1e6:.0f} µm, width {POOL.width * 1e6:.0f} µm\n"
            f"layer scan length {layer.scan_length * 1e3:.0f} mm, {len(layer.vectors)} vectors")
    st["texts"].append(fig.text(0.665, 0.035, info, fontsize=10, color=MUTED, linespacing=1.5))


# ----------------------------------------------------------------- scene 2 --
def s2_setup_factory(res, stride):
    def setup(fig):
        ax = fig.add_axes([0.05, 0.14, 0.90, 0.60])
        ax.set_aspect("equal"); ax.set_facecolor("#ffffff")
        ax.set_ylabel("height (µm)"); ax.set_xlabel("distance along the recoating direction (µm)")
        fig.text(0.05, 0.92, "Powder spreading, patch model", fontsize=21, fontweight="bold")
        fig.text(0.05, 0.875, "2D discrete-element simulation: blade pushing 15-45 µm powder over a rough surface.  "
                 "Not yet validated against experiment.", fontsize=11.5, color=MUTED)
        return dict(fig=fig, ax=ax, res=res, stride=stride, note=None)
    return setup


def s2_draw(st, k):
    ax, res = st["ax"], st["res"]
    for art in list(ax.patches) + list(ax.collections) + list(ax.texts) + list(ax.lines):
        art.remove()
    t, blade, x, z = res.frames[min(k * st["stride"], len(res.frames) - 1)]
    um = 1e6
    span = 1400.0
    x_lo = max(blade * um - 0.72 * span, -150.0)
    ax.set_xlim(x_lo, x_lo + span); ax.set_ylim(-20, 420)
    d = 2 * res.radius * um
    ec = EllipseCollection(d, d, np.zeros(len(d)), units="xy", offsets=np.column_stack([x * um, z * um]),
                           transOffset=ax.transData, facecolors=POWDER, edgecolors="#8c7a5c", linewidths=0.5)
    ax.add_collection(ec)
    fr = 2 * res.floor_radius * um
    ax.add_collection(EllipseCollection(np.full(len(res.floor_x), fr), np.full(len(res.floor_x), fr), np.zeros(len(res.floor_x)),
                                        units="xy", offsets=np.column_stack([res.floor_x * um, np.zeros(len(res.floor_x))]),
                                        transOffset=ax.transData, facecolors=SOLID, edgecolors="none"))
    ax.add_patch(Rectangle((x_lo - 50, -40), span + 100, 40, fc=SOLID, ec="none"))
    ax.add_patch(Rectangle((blade * um - 200, res.gap * um), 200, 600, fc="#1f2429", ec="none"))
    ax.text(blade * um - 100, 300, "blade", color="white", ha="center", fontsize=11, rotation=90, va="center")
    ax.plot([x_lo, x_lo + span], [res.gap * um] * 2, ls=(0, (4, 4)), color=LASER, lw=0.9)
    ax.text(x_lo + span - 8, res.gap * um + 8, f"blade gap {res.gap * um:.0f} µm", color=LASER, ha="right", fontsize=10)
    if st["note"] is None:
        st["note"] = st["fig"].text(0.05, 0.035,
            f"Blade speed 100 mm/s.  Laid layer in this run: area fraction {res.area_fraction:.2f} (2D), "
            f"{res.coverage * 100:.0f}% of the surface covered, surface roughness {res.roughness * um:.0f} µm.",
            fontsize=11, color=MUTED)


# ----------------------------------------------------------------- scene 3 --
def s3_setup(fig):
    hot = MATERIAL.near_melting()
    f = unit_fields(hot, PARAMS.speed, MACHINE.beam_diameter, hot.absorptivity * PARAMS.power, n_xi=560, n_lat=110, scale=1.9)
    q = hot.absorptivity * PARAMS.power
    surf = 293.0 + q * f.surface
    cen = 293.0 + q * f.centre
    # same µm-per-pixel scale in both panels: 1500 µm across, 300 µm and 150 µm tall
    ax1 = fig.add_axes([0.07, 0.455, 0.86, 0.86 * W / H * 300 / 1500]); ax2 = fig.add_axes([0.07, 0.19, 0.86, 0.86 * W / H * 150 / 1500])
    fig.text(0.05, 0.92, "Melt pool, fast tier", fontsize=21, fontweight="bold")
    fig.text(0.05, 0.875, f"Steady Eagar-Tsai temperature field with near-melting properties, {MATERIAL.name}, "
             f"{PARAMS.power:.0f} W, {PARAMS.speed * 1e3:.0f} mm/s, {MACHINE.beam_diameter * 1e6:.0f} µm beam.",
             fontsize=11.5, color=MUTED)
    fig.text(0.05, 0.035, f"Conduction depth {ol.melt_pool(MATERIAL, PARAMS.power, PARAMS.speed, MACHINE.beam_diameter, model='conduction').depth * 1e6:.0f} µm.  "
             f"Default model adds the keyhole-depth law (Gan et al. 2021): {POOL.depth * 1e6:.0f} µm at Keyhole number "
             f"{POOL.keyhole_number:.1f}.  Width {POOL.width * 1e6:.0f} µm.", fontsize=11, color=MUTED)
    return dict(fig=fig, ax1=ax1, ax2=ax2, f=f, surf=surf, cen=cen, Tm=hot.melting_point)


def s3_draw(st, k):
    ax1, ax2, f = st["ax1"], st["ax2"], st["f"]
    ax1.clear(); ax2.clear()
    um = 1e6
    span, t = 1500.0, k / FPS
    travel = 1150.0
    pos = 250.0 + travel * (t / 5.0)
    xi = f.xi * um + pos
    lat = f.lateral * um
    lev = np.linspace(293, 3200, 30)
    y = np.concatenate([-lat[::-1], lat[1:]])
    surf = np.concatenate([st["surf"][:, ::-1], st["surf"][:, 1:]], axis=1)
    ax1.set_facecolor("#000004"); ax2.set_facecolor("#000004")
    ax1.contourf(xi, y, np.clip(surf.T, 293, 3200), levels=lev, cmap="inferno")
    ax1.contour(xi, y, surf.T, levels=[st["Tm"]], colors="white", linewidths=1.6)
    half = POOL.width * um / 2
    ax1.fill_between([0, max(pos - POOL.length * um * 0.9, 0)], -half, half, color="#7d8791", alpha=0.55, lw=0)
    ax1.set_xlim(0, span); ax1.set_ylim(-150, 150)
    ax1.set_ylabel("y (µm)"); ax1.set_title("Top surface (white line: melting isotherm; grey band: solidified track)", loc="left", fontsize=11)
    ax1.tick_params(labelbottom=False)
    ax2.contourf(xi, -lat, np.clip(st["cen"].T, 293, 3200), levels=lev, cmap="inferno")
    ax2.contour(xi, -lat, st["cen"].T, levels=[st["Tm"]], colors="white", linewidths=1.6)
    ax2.plot([pos - 60, pos + 60], [-POOL.depth * um] * 2, color="#7fd4ff", lw=2.0)
    ax2.plot([pos, pos], [0, -POOL.depth * um], color="#7fd4ff", lw=1.0, ls=(0, (3, 3)))
    ax2.text(pos + 70, -POOL.depth * um, "default-model depth\n(keyhole law)", color="#7fd4ff", fontsize=9.5, va="center")
    ax2.set_xlim(0, span); ax2.set_ylim(-150, 0)
    ax2.set_ylabel("z (µm)"); ax2.set_xlabel("x along the scan direction (µm)")
    ax2.set_title("Section along the track centre", loc="left", fontsize=11)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    stills = "--stills" in sys.argv
    # scene 2 data: run once to learn the duration, then again saving one snapshot per video frame
    probe = ol.spread_patch(gap=90e-6, seed=1)
    dt = 0.05 * math.pi * math.sqrt(0.5 * (8000 * 4 / 3 * math.pi * probe.radius.min() ** 3) / 10.0)
    n2 = 7 * FPS
    res = ol.spread_patch(gap=90e-6, seed=1, frame_interval=probe.steps * dt / n2)
    files = []
    if stills:
        render("s1_machine", out, S1_FRAMES, s1_setup, s1_draw, stills=[10, 45, 100, 150, S1_FRAMES - 1])
        render("s2_powder", out, n2, s2_setup_factory(res, 1), s2_draw, stills=[5, 120, n2 - 1])
        render("s3_meltpool", out, 5 * FPS, s3_setup, s3_draw, stills=[75])
        return
    files.append(render("s1_machine", out, S1_FRAMES, s1_setup, s1_draw))
    files.append(render("s2_powder", out, n2, s2_setup_factory(res, 1), s2_draw))
    files.append(render("s3_meltpool", out, 5 * FPS, s3_setup, s3_draw))
    lst = out / "scenes.txt"
    lst.write_text("".join(f"file '{f.name}'\n" for f in files))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(out / "openlpbf_machine.part.mp4")], check=True)
    (out / "openlpbf_machine.part.mp4").rename(out / "openlpbf_machine.mp4")


if __name__ == "__main__":
    main()
