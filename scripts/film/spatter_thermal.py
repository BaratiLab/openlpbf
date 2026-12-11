"""Film of the spatter example: flight in the solved argon flow, cooling, and landing map.

Usage:  python examples/spatter_thermal.py fig.png run.npz ;  python scripts/film/spatter_thermal.py run.npz out.mp4 [still_fraction still.png]
"""
import os, subprocess, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BG, FG, MUTE, ACC = "#0f1419", "#e8eaed", "#9aa4af", "#ffb454"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.edgecolor": MUTE, "axes.labelcolor": FG, "xtick.color": MUTE,
                     "ytick.color": MUTE, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "font.size": 11})
FPS, SLOW, SIDE, PLATE, TM = 30, 5.0, 20.0, 125.0, 1683.0
z = np.load(sys.argv[1]); out = sys.argv[2]
t, pos, T, launch, d = z["t"], z["pos"] * 1e3, z["T"], z["launch"], z["d"] * 1e6
land, tland, Tland, on, part, fs = z["land"] * 1e3, z["tland"], z["Tland"], z["on"], z["part"], z["fs"]
n = len(d); dt_rec = t[1] - t[0]; t_end = float((launch + tland).max()) + 0.15
GAS = LinearSegmentedColormap.from_list("gas", [BG, "#132a3e", "#1f4d70", "#3f86b8"])
HOT = LinearSegmentedColormap.from_list("hot", [(0.0, "#8fd0ff"), (0.26, "#b48be0"), (0.51, "#ff5a3c"), (0.8, "#ffc14d"), (1.0, "#fff6c8")])

def card(path, title, lines, seconds):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.07, 0.70, title, fontsize=30, weight="bold")
    for i, l in enumerate(lines): fig.text(0.07, 0.56 - 0.062 * i, l, fontsize=14, color=MUTE if l.startswith(" ") else FG)
    fig.savefig(path + ".png", dpi=100); plt.close(fig)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", path + ".png", "-vf", f"format=yuv420p,loop=-1:1,trim=duration={seconds}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), path + ".tmp.mp4"], check=True)
    os.replace(path + ".tmp.mp4", path)

def main(path, still=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.035, 0.94, "Spatter from one 20 × 20 mm layer: flight, cooling and landing", fontsize=19, weight="bold")
    fig.text(0.035, 0.895, "316L, 300 W, 1.0 m/s. Amount: symbolic regression (Ajenifujah & Barati Farimani). Gas: solved 2D argon flow, 2 m/s inlet. "
             "Cooling: lumped capacitance.", fontsize=10.5, color=MUTE)
    axS = fig.add_axes([0.055, 0.44, 0.50, 0.40]); axP = fig.add_axes([0.61, 0.44, 0.30, 0.40]); cax = fig.add_axes([0.925, 0.47, 0.010, 0.34])
    axD = fig.add_axes([0.055, 0.09, 0.36, 0.25]); axT = fig.add_axes([0.47, 0.05, 0.50, 0.30]); axT.axis("off")
    axS.pcolormesh((z["x"] - z["x"][-1] / 2) * 1e3, z["z"] * 1e3, np.hypot(z["u"], z["w"]).T, cmap=GAS, vmin=0, vmax=2.2, shading="auto", rasterized=True)
    axS.set(xlim=(-400, 400), ylim=(0, 450), xlabel="x, mm", ylabel="height, mm"); axS.set_title("Chamber cross-section: argon flows right to left (brighter is faster)", fontsize=12, loc="left")
    axS.plot([-PLATE, PLATE], [1.5, 1.5], color=MUTE, lw=3); axS.text(PLATE + 8, 12, "build plate", color=MUTE, fontsize=9)
    scS = axS.scatter([], [], c=[], cmap=HOT, vmin=300, vmax=3000, s=[], lw=0)
    axP.add_patch(plt.Rectangle((-PLATE, -PLATE), 2 * PLATE, 2 * PLATE, fill=False, ec=MUTE, lw=1.2))
    axP.add_patch(plt.Rectangle((-SIDE / 2, -SIDE / 2), SIDE, SIDE, fill=False, ec="#7ee787", lw=1.4))
    axP.set(xlim=(-400, 160), ylim=(-150, 150), xlabel="x, mm", ylabel="y, mm"); axP.set_aspect("equal"); axP.set_title("From above: where particles land", fontsize=12, loc="left")
    axP.text(-PLATE + 4, PLATE - 16, "plate", color=MUTE, fontsize=9); axP.text(SIDE / 2 + 4, -4, "part", color="#7ee787", fontsize=9)
    scP = axP.scatter([], [], c=[], cmap=HOT, vmin=300, vmax=3000, s=[], lw=0)
    laser, = axP.plot([], [], "o", color="#ff5a5a", ms=4)
    cb = fig.colorbar(scP, cax=cax); cb.set_label("particle temperature, K"); cb.outline.set_edgecolor(MUTE)
    scD = axD.scatter([], [], c=[], cmap=HOT, vmin=300, vmax=3000, s=7, lw=0)
    axD.axhline(TM, color="#ff7b72", ls="--", lw=1); axD.text(11, TM + 60, "melting point", color="#ff7b72", fontsize=9)
    axD.set(xscale="log", xlim=(10, 300), ylim=(250, 2300), xlabel="particle diameter, µm", ylabel="landing temperature, K"); axD.spines[["top", "right"]].set_visible(False)
    txt = [axT.text(0.0, 0.92 - 0.155 * i, "", fontsize=13, transform=axT.transAxes) for i in range(6)]
    xs_start = z["start"][:, 0] * 1e3; ys_start = z["start"][:, 1] * 1e3
    nfr = int(t_end * SLOW * FPS)
    def draw(i):
        now = i / (SLOW * FPS); age = now - launch
        air = (age >= 0) & (age < tland); k = np.clip(np.round(age / dt_rec).astype(int), 0, len(t) - 1)
        j = np.nonzero(air)[0]
        scS.set_offsets(np.c_[pos[k[j], j, 0], pos[k[j], j, 2]]); scS.set_array(T[k[j], j]); scS.set_sizes(np.clip(d[j] / 8, 2.5, 22))
        done = age >= tland
        scP.set_offsets(land[done]); scP.set_array(Tland[done]); scP.set_sizes(np.clip(d[done] / 14, 1.5, 12))
        scD.set_offsets(np.c_[d[done], Tland[done]]); scD.set_array(Tland[done])
        last = np.argmax(np.where(launch <= now, launch, -1.0)) if (launch <= now).any() else None
        laser.set_data([xs_start[last]], [ys_start[last]]) if last is not None and now < launch.max() + 0.02 else laser.set_data([], [])
        nd = int(done.sum()); ej = int((age >= 0).sum())
        rows = [f"time in the layer            {now:5.2f} s   (shown 5× slower)", f"ejected so far               {ej:,}", f"in flight                    {len(j):,}",
                f"landed on the plate          {int((done & on).sum()):,}  ({(done & on).sum() / max(nd, 1):.0%} of landed)",
                f"landed on the part           {int((done & part).sum()):,}",
                f"landed still partly liquid   {int((done & (fs < 1)).sum()):,}  ({(done & (fs < 1)).sum() / max(nd, 1):.1%})"]
        for a, r in zip(txt, rows): a.set_text(r); a.set_family("DejaVu Sans Mono")
    if still is not None:
        draw(int(still[0] * (nfr - 1))); fig.savefig(still[1], dpi=100); plt.close(fig); return
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1280x720", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", path + ".tmp.mp4"], stdin=subprocess.PIPE)
    for i in range(nfr):
        draw(i); fig.canvas.draw(); w.stdin.write(fig.canvas.buffer_rgba())
    for _ in range(2 * FPS): w.stdin.write(fig.canvas.buffer_rgba())
    w.stdin.close(); w.wait(); os.replace(path + ".tmp.mp4", path); plt.close(fig)

if __name__ == "__main__":
    if len(sys.argv) > 4:
        main(None, still=(float(sys.argv[3]), sys.argv[4])); sys.exit()
    base = os.path.dirname(os.path.abspath(out)); ok = z["ok"]
    card(f"{base}/sp_title.mp4", "Spatter: how much, where it lands, how hot", [
         "How much: the symbolic-regression spatter volume of Ajenifujah & Barati Farimani (arXiv:2501.08922),",
         "evaluated on the melt pool of 316L at 300 W and 1.0 m/s.",
         "Where: each particle flies through a solved argon flow across the chamber, with gravity and drag.",
         "How hot: each particle cools as a lumped capacitance, by convection to the argon and by radiation.",
         " Assumed, not measured: ejection efficiency 0.2, particle sizes, speeds, angles, ejection temperature 3,000 ± 300 K."], 7.0)
    main(f"{base}/sp_main.mp4")
    card(f"{base}/sp_end.mp4", "What this run gives", [
         f"{len(d):,} particles from 4 m of track; {on.mean():.0%} land on the plate and {part.mean():.1%} back on the part.",
         f"Landing temperature: median {np.median(Tland[ok]):.0f} K; 9 in 10 land below {np.percentile(Tland[ok], 90):.0f} K.",
         f"{np.mean(fs[ok] < 1):.1%} land still partly liquid, all of them large particles.",
         "Flights last about 0.3 s; a 20 µm particle is cold within about 40 ms, a 160 µm particle stays above 1,000 K for 0.3 s.",
         " Not modelled: the hot plume, powder picked up by the vapour jet, bouncing, chamber walls and ceiling.",
         " The numbers scale with the assumed efficiency and distributions; none has been compared with imaging."], 10.0)
    with open(f"{base}/sp_list.txt", "w") as f: f.write("file sp_title.mp4\nfile sp_main.mp4\nfile sp_end.mp4\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{base}/sp_list.txt", "-c", "copy", out + ".tmp.mp4"], check=True)
    os.replace(out + ".tmp.mp4", out)
