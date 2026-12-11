# Part of the model-against-experiment film (docs: README, 'Melt pool with a moving free surface'). Works in /tmp/film3;
# exp.py needs the paper's supplementary video mmc4 (not in this repository). Order: sim.py per speed, exp.py, render.py.
import sys, pickle, json, subprocess, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
BG, FG, MUTE, ACC = "#0f1419", "#e8eaed", "#9aa4af", "#ffb454"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.edgecolor": MUTE, "axes.labelcolor": FG, "xtick.color": MUTE,
                     "ytick.color": MUTE, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "font.size": 11})
CM = plt.get_cmap("turbo").copy(); CM.set_under("#1b222b"); CM.set_bad("#1b222b")
MEAS = {(300.0, 0.4): (31500, 260, 197), (300.0, 0.7): (15700, 174, 121), (300.0, 1.0): (9350, 161, 78.9), (300.0, 1.6): (4550, 148, 45.2),
        (150.0, 1.0): (2310, 105, 31.0), (450.0, 1.0): (20500, 181, 155)}
EXP = pickle.load(open("/tmp/film3/exp.pkl", "rb"))
FPS = 30

def writer(path):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1280x720", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)

def emit(fig, w):
    fig.canvas.draw(); w.stdin.write(fig.canvas.buffer_rgba())

def model_maps(sim, fr):
    """surface temperature (full width) and centre section, aligned so x = 0 is the front edge of the region above 2300 K"""
    dx = sim["dx"] * 1e6; Ts = fr["surface_temperature"]; x = sim["x"] * 1e6
    hot = np.where((Ts >= 2300).any(axis=1))[0]
    front = x[hot.max()] + dx / 2 if hot.size else 0.0
    full = np.concatenate([Ts[:, ::-1], Ts], axis=1).T                # (2ny, nx)
    return full, x - front, dx, front

def scene_speed(v, path=None, still=None, seconds=8.0):
    sim = pickle.load(open(f"/tmp/film3/sim_300_{v}.pkl", "rb")); exp = EXP[v]
    area, width, depth = MEAS[(300.0, v)]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.035, 0.94, f"316L bare plate  ·  300 W  ·  {v} m/s  ·  100 µm beam", fontsize=19, weight="bold")
    fig.text(0.035, 0.895, "Experiment: two-colour thermal imaging (Myers et al. 2023)     Model: OpenLPBF moving free-surface solver", fontsize=11, color=MUTE)
    axE = fig.add_axes([0.05, 0.50, 0.40, 0.34]); axM = fig.add_axes([0.50, 0.50, 0.40, 0.34]); cax = fig.add_axes([0.915, 0.50, 0.012, 0.34])
    axS = fig.add_axes([0.05, 0.09, 0.56, 0.31]); axT = fig.add_axes([0.66, 0.06, 0.31, 0.36]); axT.axis("off")
    ext = [-330, 50, -130, 130]
    e0 = exp[0].astype(float); e0[e0 == 0] = np.nan
    imE = axE.imshow(np.where(e0 < 0, np.nan, e0), extent=ext, origin="upper", cmap=CM, vmin=2000, vmax=4000, interpolation="nearest")
    satE = axE.imshow(np.where(exp[0] < 0, 1.0, np.nan), extent=ext, origin="upper", cmap=ListedColormap(["#d9dde2"]), interpolation="nearest")
    full, xr, dx, front = model_maps(sim, sim["frames"][-1]); ny2 = full.shape[0]
    imM = axM.imshow(np.where(full < 2000, np.nan, full), extent=[xr[0] - dx / 2, xr[-1] + dx / 2, -ny2 * dx / 2, ny2 * dx / 2], origin="lower", cmap=CM,
                     vmin=2000, vmax=4000, interpolation="bilinear")
    for ax, t in ((axE, "Experiment, surface temperature (6.67 µs exposure)"), (axM, "Model, surface temperature")):
        ax.set_xlim(-330, 50); ax.set_ylim(-130, 130); ax.set_title(t, fontsize=12, loc="left", pad=6); ax.set_xlabel("µm behind the pool front"); ax.set_aspect("equal")
        ax.set_xticks([-300, -200, -100, 0]); ax.set_xticklabels(["300", "200", "100", "0"]); ax.set_yticks([-100, 0, 100])
    axE.set_ylabel("µm"); axE.text(-322, -118, "light grey: saturated pixels, no reading", fontsize=9, color="#d9dde2")
    axM.text(50, 138, "scan direction →", fontsize=9.5, color=MUTE, ha="right", va="bottom")
    cb = fig.colorbar(imM, cax=cax, extend="min"); cb.set_label("K"); cb.outline.set_edgecolor(MUTE)
    # centre section
    z = sim["z"] * 1e6; zmax = max(1.45 * depth, 90.0); zmin = -45.0
    sec0 = np.full((len(z), len(xr)), np.nan)
    imS = axS.imshow(sec0, extent=[xr[0] - dx / 2, xr[-1] + dx / 2, z[-1] + dx / 2, z[0] - dx / 2], origin="upper", cmap=CM, vmin=2000, vmax=4000, interpolation="nearest", aspect="auto")
    solid = axS.imshow(sec0, extent=[xr[0] - dx / 2, xr[-1] + dx / 2, z[-1] + dx / 2, z[0] - dx / 2], origin="upper", cmap="gray", vmin=-2500, vmax=2600, interpolation="nearest", aspect="auto")
    axS.set_xlim(-330, 90); axS.set_ylim(zmax, zmin); axS.set_title("Model, section along the track centre line", fontsize=12, loc="left", pad=6)
    axS.set_xlabel("µm behind the pool front"); axS.set_ylabel("depth, µm"); axS.set_xticks([-300, -200, -100, 0]); axS.set_xticklabels(["300", "200", "100", "0"])
    axS.axhline(depth, color=ACC, ls="--", lw=1.6); axS.text(85, depth - 0.025 * (zmax - zmin), f"measured melt depth {depth:g} µm", color=ACC, fontsize=10, va="bottom", ha="right")
    axS.axhline(0, color=MUTE, lw=0.6, ls=":")
    axS.text(-325, zmax - 0.04 * (zmax - zmin), "grey: metal below 2,000 K (lighter is hotter)", color="#20262e", fontsize=9, va="bottom")
    beam = axS.axvspan(0, 1, ymin=0, ymax=1, color="#ff5a5a", alpha=0.18, lw=0); beamtxt = axS.text(0, zmin + 4, "laser", color="#ff8a8a", fontsize=9, ha="center", va="top")
    lines = [("", "measured", "model"), ("melt depth, µm", f"{depth:g}", f"{sim['depth'] * 1e6:.0f}"), ("melt width, µm", f"{width:g}", f"{sim['width'] * 1e6:.0f}"),
             ("section area, µm²", f"{area:,}", f"{sim['area'] * 1e12:,.0f}"), ("peak surface T, K", "3,300–3,700*", f"{sim['peak']:,.0f}"), ("absorbed fraction", "n/a", f"{sim['A']:.2f}")]
    for r, (a, b, c) in enumerate(lines):
        y = 0.93 - 0.135 * r; col = MUTE if r == 0 else FG
        axT.text(0.0, y, a, fontsize=11.5, color=col, transform=axT.transAxes); axT.text(0.74, y, b, fontsize=11.5, color=col, ha="right", transform=axT.transAxes, weight="bold" if r else "normal")
        axT.text(0.98, y, c, fontsize=12, color=ACC if r else MUTE, ha="right", transform=axT.transAxes, weight="bold" if r else "normal")
    axT.text(0.0, 0.10, "* range reported for 150 to 450 W at 1.0 m/s, shorter exposure", fontsize=8.5, color=MUTE, transform=axT.transAxes)
    stat = axT.text(0.0, 0.0, "", fontsize=10, color=MUTE, transform=axT.transAxes)
    nfr = int(seconds * FPS); nm = len(sim["frames"]); ne = len(exp)
    def draw(i):
        fr = sim["frames"][min(int(i / (nfr - 1) * (nm - 1) + 0.5), nm - 1)]
        full, xr, dx, front = model_maps(sim, fr)
        imM.set_data(np.where(full < 2000, np.nan, full)); imM.set_extent([xr[0] - dx / 2, xr[-1] + dx / 2, -ny2 * dx / 2, ny2 * dx / 2])
        e = exp[(i // 2) % ne].astype(float)
        imE.set_data(np.where(e <= 0, np.nan, e)); satE.set_data(np.where(e < 0, 1.0, np.nan))
        T = fr["T_mid"].T.astype(float); ty = fr["type_mid"].T
        imS.set_data(np.where((ty != 2) & (T >= 2000), T, np.nan)); solid.set_data(np.where((ty != 2) & (T < 2000), T, np.nan))
        for im in (imS, solid): im.set_extent([xr[0] - dx / 2, xr[-1] + dx / 2, z[-1] + dx / 2, z[0] - dx / 2])
        bx = -front; beam.set_x(bx - 50); beam.set_width(100); beamtxt.set_x(bx)
        stat.set_text(f"model: {fr['travel'] * 1e6:,.0f} µm travelled since the laser switched on")
    if still is not None:
        draw(int(still * (nfr - 1))); fig.savefig(path, dpi=100); plt.close(fig); return
    w = writer(path)
    for i in range(nfr): draw(i); emit(fig, w)
    w.stdin.close(); w.wait(); plt.close(fig)


def hot_dims(sim, thr=2800.0):
    L, Wd = [], []
    for fr in sim["frames"][len(sim["frames"]) // 2:]:
        Ts = fr["surface_temperature"]; m = Ts >= thr
        if not m.any(): continue
        rows = m.sum(0); cols = m.sum(1)
        L.append(np.percentile(rows[rows > 0], 90) * sim["dx"] * 1e6); Wd.append(2 * np.percentile(cols[cols > 0], 90) * sim["dx"] * 1e6)
    return float(np.median(L)), float(np.median(Wd))

def card(path, title, lines, seconds, sub=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.07, 0.72 if sub else 0.66, title, fontsize=30, weight="bold")
    if sub: fig.text(0.07, 0.635, sub, fontsize=15, color=ACC)
    for i, l in enumerate(lines): fig.text(0.07, 0.53 - 0.062 * i, l, fontsize=14, color=FG if not l.startswith(" ") else MUTE)
    fig.savefig(path + ".png", dpi=100); plt.close(fig)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", path + ".png", "-vf", f"format=yuv420p,loop=-1:1,trim=duration={seconds}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), path + ".tmp.mp4"], check=True)
    os.replace(path + ".tmp.mp4", path)

def scene_charts(path=None, still=None, seconds=20.0):
    cal = json.load(open("/home/claude/openlpbf/docs/validation/free_flow_calibration_8um.json"))
    order = [(150.0, 1.0), (300.0, 1.6), (300.0, 1.0), (300.0, 0.7), (300.0, 0.4), (450.0, 1.0)]
    runs = {(r["power"], r["speed"]): r for r in cal["runs"] if r["D"] == cal["best_surface_diffusivity"]}
    labels = [f"{int(p)} W\n{v} m/s" for p, v in order]; held = [o in ((300.0, 0.7), (450.0, 1.0)) for o in order]
    sims = {v: pickle.load(open(f"/tmp/film3/sim_300_{v}.pkl", "rb")) for v in (0.4, 0.7, 1.0, 1.6)}
    hm = {v: hot_dims(sims[v]) for v in sims}
    video = {0.4: (194, 178), 0.7: (240, 172), 1.0: (220, 170), 1.6: (197, 172)}; flat = {0.4: (114, 126), 0.7: (102, 112), 1.0: (105, 86), 1.6: (97, 79)}
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.035, 0.94, "Model against experiment, six quantities", fontsize=19, weight="bold")
    fig.text(0.035, 0.895, "316L bare plate, 100 µm beam. Orange: OpenLPBF moving free-surface solver. White: measured (Myers et al. 2023). "
             "Hatched: conditions held out of the fit.", fontsize=10.5, color=MUTE)
    axs = [fig.add_axes([0.06 + 0.325 * c, 0.52 - 0.44 * r, 0.26, 0.29]) for r in range(2) for c in range(3)]
    xs = np.arange(6); bw = 0.38; arts = []
    def bars(ax, key, idx, title, unit):
        m = [MEAS[o][idx] for o in order]; mod = [runs[o][key] for o in order]
        b1 = ax.bar(xs - bw / 2, m, bw, color="#e8eaed"); b2 = ax.bar(xs + bw / 2, mod, bw, color=ACC)
        for b, h in zip(b2, held):
            if h: b.set_hatch("///"); b.set_edgecolor(BG)
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7.5); ax.set_title(title, fontsize=12, loc="left"); ax.set_ylabel(unit)
        ax.set_ylim(0, 1.18 * max(max(m), max(mod)))
        return [(b, b.get_height()) for b in list(b1) + list(b2)]
    arts.append(bars(axs[0], "depth", 2, "Melt depth", "µm")); arts.append(bars(axs[1], "width", 1, "Melt width", "µm"))
    arts.append(bars(axs[2], "area", 0, "Cross-section area", "µm²"))
    ax = axs[3]; pw = [150, 300, 450]
    ax.axhspan(3300, 3700, color="#e8eaed", alpha=0.25, lw=0); ax.text(152, 3490, "measured range", fontsize=9, color=FG, va="center")
    l1, = ax.plot(pw, [3710, 4650, 5330], "s--", color="#7aa2f7", label="flat-surface solver"); l2, = ax.plot(pw, [runs[(p, 1.0)]["peak"] for p in (150.0, 300.0, 450.0)], "o-", color=ACC, lw=2.2, label="moving free surface")
    ax.set_xticks(pw); ax.set_xlabel("power at 1.0 m/s, W"); ax.set_ylabel("K"); ax.set_ylim(2700, 5600); ax.set_title("Peak surface temperature (not fitted)", fontsize=12, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left"); arts.append([l1, l2])
    ax = axs[4]; sp = [0.4, 0.7, 1.0, 1.6]
    a1, = ax.plot(sp, [video[v][0] for v in sp], "o-", color="#e8eaed", label="thermal video (upper bound)"); a2, = ax.plot(sp, [flat[v][0] for v in sp], "s--", color="#7aa2f7", label="flat-surface solver")
    a3, = ax.plot(sp, [hm[v][0] for v in sp], "o-", color=ACC, lw=2.2, label="moving free surface")
    ax.set_xticks(sp); ax.set_xlabel("scan speed at 300 W, m/s"); ax.set_ylabel("µm"); ax.set_ylim(0, 300); ax.set_title("Length of surface above 2,800 K", fontsize=12, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left"); arts.append([a1, a2, a3])
    ax = axs[5]; names = ["cavity model\n(defaults)", "FLOW-3D fit\n(paper)", "cavity model\n(refitted)", "moving free\nsurface"]; vals = [23.9, 17.7, 14.4, cal["all_six_score_pct"]]
    bb = ax.bar(range(4), vals, 0.6, color=["#7aa2f7", "#e8eaed", "#7aa2f7", ACC]); ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8); ax.set_ylabel("%")
    ax.set_ylim(0, 28); ax.set_title("Cross-section error, six tracks", fontsize=12, loc="left"); ax.text(3.4, 26.3, "lower is better", fontsize=9, color=MUTE, ha="right")
    lab = [ax.text(i, v + 0.6, f"{v:g}", ha="center", fontsize=10, color=FG) for i, v in enumerate(vals)]
    arts.append([(b, b.get_height()) for b in bb] + lab)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3)
    json.dump({str(v): hm[v] for v in hm}, open("/tmp/film3/hot_model.json", "w"))
    nfr = int(seconds * FPS); grow = 2.0 * FPS; gap = 2.4 * FPS
    def draw(i):
        for n, (ax, group) in enumerate(zip(axs, arts)):
            f = min(max((i - n * gap) / grow, 0.0), 1.0); f = f * f * (3 - 2 * f)
            ax.set_visible(f > 0)
            for a in group:
                if isinstance(a, tuple): a[0].set_height(a[1] * f)
                else: a.set_alpha(f)
    if still is not None:
        draw(int(still * (nfr - 1))); fig.savefig(path, dpi=100); plt.close(fig); return
    w = writer(path)
    for i in range(nfr): draw(i); emit(fig, w)
    w.stdin.close(); w.wait(); plt.close(fig)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "still": scene_speed(float(sys.argv[2]), sys.argv[4], still=float(sys.argv[3]))
    elif mode == "speed":
        tmp = sys.argv[3] + ".tmp.mp4"; scene_speed(float(sys.argv[2]), tmp); os.replace(tmp, sys.argv[3])
    elif mode == "chartstill": scene_charts(sys.argv[2], still=1.0)
    elif mode == "charts":
        tmp = sys.argv[2] + ".tmp.mp4"; scene_charts(tmp); os.replace(tmp, sys.argv[2])
    elif mode == "cards":
        card("/tmp/film3/sc_title.mp4", "Moving free-surface melt-pool model\nagainst experiment", [
             "Model: OpenLPBF, recoil-driven free surface with a ray-traced laser (tier detailed/dynamic-free-surface-flow).",
             "Experiment: 316L single tracks on bare plate, cross-sections and two-colour thermal imaging,",
             "Myers et al., Additive Manufacturing 73 (2023) 103663.",
             " One numerical parameter of the model was fitted to four of the six tracks; two were held out."], 5.0)
        card("/tmp/film3/sc_end.mp4", "What the comparison shows", [
             "Melt depth, width and area: 8.6 % error on the four fitted tracks, 18.2 % on the two held out.",
             "Peak surface temperature, not fitted: 3,100 to 3,960 K against a measured 3,300 to 3,700 K.",
             "The hot surface region is still too small: about half the length seen in the thermal video.",
             "At 0.4 m/s the model leaves an open trench behind the beam with little liquid in it; a real keyhole refills.",
             "Isolated cold cells on the model surface are an artefact of its whole-cell surface.",
             " Fitted to one alloy, one machine and one beam size. No powder, plume, pores or spatter."], 11.0)
