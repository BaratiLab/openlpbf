src = open("/tmp/movie/render.py").read()
exec(src[:src.index("# ---------------------------------------------------------------- 00 title")])

# ---------------------------------------------------------------- 03b ray-traced absorption
rays, curve = pickle.load(open("/tmp/movie/rays.pkl", "rb"))
fig = new_fig("3  Laser absorption by ray tracing",
              "Rays of a Gaussian beam reflecting inside a conical vapour cavity (3D paths projected on a plane); each hit absorbs 30 % of what is left. "
              "Exact for a flat surface and a 45° cone; not compared with measured absorptivity.")
panels = []
for k, ar in enumerate((0.5, 2.0, 4.0)):
    ax = fig.add_axes([0.05 + 0.19 * k, 0.15, 0.17, 0.68]); ax.set_aspect("equal")
    D = ar * 100.0
    ax.fill([-120, -50, 0, 50, 120, 120, -120], [0, 0, -D, 0, 0, -440, -440], color="#3b4657")
    ax.set(xlim=(-120, 120), ylim=(-440, 130), xticks=[], yticks=[])
    P, a, hits = rays[ar]
    segs, pw, cum = [], [], []
    for pts, power in P:
        q = pts[:, [0, 2]] * 1e6
        q[0, 1] = 130.0
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        segs.append(q); pw.append(power); cum.append(L)
    lc = LineCollection([], linewidths=1.0); ax.add_collection(lc)
    lab = ax.set_title(f"depth / mouth = {ar:g}", fontsize=12)
    val = ax.text(0.5, 0.03, "", transform=ax.transAxes, ha="center", fontsize=14, color=ACC)
    panels.append((segs, pw, cum, lc, val, a, hits))
axc = fig.add_axes([0.66, 0.20, 0.30, 0.58])
ca = np.array(curve); axc.plot(ca[:, 0], ca[:, 1], color="#5fb3ff", lw=2)
axc.axhline(0.3, color=MUTED, lw=0.8, ls=":"); axc.text(5.9, 0.315, "flat surface", ha="right", color=MUTED, fontsize=10)
axc.set(xlabel="cavity depth / mouth diameter", ylabel="absorbed fraction", ylim=(0, 1), xlim=(0, 6))
dots, = axc.plot([], [], "o", color=ACC, ms=9)
def up(f):
    g = min(f / 0.8, 1.0)
    shown = []
    for segs, pw, cum, lc, val, a, hits in panels:
        out, cols = [], []
        reach = g * max(c[-1] for c in cum)
        for q, power, L in zip(segs, pw, cum):
            n = int(np.searchsorted(L, reach, side="right"))
            for s in range(min(n, len(q)) - 1):
                out.append(q[s:s + 2]); cols.append((1.0, 0.78, 0.35, 0.15 + 0.85 * power[s]))
            if 0 < n < len(q):
                t = (reach - L[n - 1]) / max(L[n] - L[n - 1], 1e-9)
                out.append(np.array([q[n - 1], q[n - 1] + t * (q[n] - q[n - 1])])); cols.append((1.0, 0.78, 0.35, 0.15 + 0.85 * power[n - 1]))
        lc.set_segments(out); lc.set_color(cols)
        if f > 0.8:
            val.set_text(f"absorbs {a:.2f}\n{hits:.1f} hits on average")
    if f > 0.8:
        dots.set_data([0.5, 2.0, 4.0], [panels[0][5], panels[1][5], panels[2][5]])
run("03b_absorb", 9, fig, up)

# ---------------------------------------------------------------- 04b keyhole model
sweep = pickle.load(open("/tmp/movie/keyhole.pkl", "rb"))
import openlpbf as ol
steel = ol.get_material("316L"); Tm, Tb = steel.melting_point, steel.boiling_point
fig = new_fig("5  Melt pool with a vapour cavity",
              "316L at 0.8 m/s as power rises. Cells that reach boiling open a cavity (pale blue); the beam lands on its floor and reflections raise absorption. "
              "Energy-balance model: no fluid flow, and it over-predicts depth below the keyhole threshold.")
ax = fig.add_axes([0.07, 0.17, 0.52, 0.64]); axr = fig.add_axes([0.68, 0.17, 0.28, 0.64])
ax.set(xlim=(-520, 110), ylim=(260, 0), xlabel="x along the scan (µm); beam at 0, travelling right", ylabel="depth (µm)")
ax.set_facecolor("#05070c")
Ps = [s["P"] for s in sweep]
axr.set(xlim=(60, 380), ylim=(0, 260), xlabel="laser power (W)", ylabel="melt-pool depth (µm)")
l_model, = axr.plot([], [], "o-", color=ACC, lw=2, label="cavity model")
l_fast, = axr.plot([], [], "s--", color="#5fb3ff", lw=1.5, label="fast tier (keyhole scaling)")
l_cav, = axr.plot([], [], "^:", color="#bfe6ff", lw=1.2, label="cavity depth")
axr.legend(fontsize=9, loc="upper left", facecolor=BG, edgecolor="#3a4658")
stamp = ax.text(0.02, 0.06, "", transform=ax.transAxes, fontsize=15)
state = {"k": -1, "art": []}
def up(f):
    k = min(int(f / 0.94 * len(sweep)), len(sweep) - 1)
    if k != state["k"]:
        for a_ in state["art"]:
            try: a_.remove()
            except Exception: pass
        s = sweep[k]; nz = s["T"].shape[1]
        ext = [(s["x"][0] - 0.5 * s["dx"]) * 1e6, (s["x"][-1] + 0.5 * s["dx"]) * 1e6, nz * s["dx"] * 1e6, 0]
        im = ax.imshow(s["T"].T, extent=ext, cmap="inferno", vmin=300, vmax=Tb, aspect="auto", interpolation="bilinear")
        cv = ax.imshow(np.ma.masked_where(~s["cav"].T, np.ones(s["cav"].T.shape)), extent=ext, cmap=ListedColormap(["#cfeeff"]), aspect="auto", interpolation="nearest")
        zc = (np.arange(nz) + 0.5) * s["dx"] * 1e6
        cs = ax.contour(s["x"] * 1e6, zc, s["T"].T, [Tm], colors="w", linewidths=1.3)
        state["art"] = [im, cv, cs]; state["k"] = k
        stamp.set_text(f"{s['P']} W    depth {s['depth'] * 1e6:.0f} µm    absorbed fraction {s['A']:.2f}    {s['mode']}")
        l_model.set_data(Ps[:k + 1], [x["depth"] * 1e6 for x in sweep[:k + 1]])
        l_fast.set_data(Ps[:k + 1], [x["fast"] * 1e6 for x in sweep[:k + 1]])
        l_cav.set_data(Ps[:k + 1], [x["cavity"] * 1e6 for x in sweep[:k + 1]])
run("04b_keyhole", 10, fig, up)

# ---------------------------------------------------------------- 06b pore map
pz = pickle.load(open("/tmp/movie/pores.pkl", "rb"))
pores = pz["pores"]; rng = np.random.default_rng(0)
keep = np.concatenate([rng.choice(np.nonzero(pores[:, 4] == 0)[0], 5000, replace=False), np.nonzero(pores[:, 4] == 2)[0][:1500]])
pp = pores[keep]; xyz = pp[:, :3] * 1e3; xyz[:, 2] -= 0.0
sm = pz["summary"]
fig = new_fig("8  Part-level pore map",
              f"Expected lack-of-fusion pores (blue) and oversize spatter sites (yellow) in a base with a pin, 200 W, 1.0 m/s, 110 µm hatch "
              f"(lack-of-fusion index {pz['lof']:.2f}). Geometric model of Tang et al.; not validated against CT.")
ax = fig.add_axes([0.04, 0.12, 0.60, 0.74]); ax.set_aspect("equal"); ax.axis("off"); ax.set(xlim=(-19, 19), ylim=(-9, 30))
def boxes():
    e = []
    for (x0, x1, y0, y1, z0, z1) in ((-10, 10, -10, 10, 0, 5), (-2, 2, -2, 2, 5, 30)):
        c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        for a_ in range(8):
            for b_ in range(a_ + 1, 8):
                if np.sum(c[a_] != c[b_]) == 1: e.append((c[a_], c[b_]))
    return np.array(e)
edges = boxes()
def project(p, ang, tilt=math.radians(22)):
    ca, sa = math.cos(ang), math.sin(ang)
    x = p[..., 0] * ca - p[..., 1] * sa; y = p[..., 0] * sa + p[..., 1] * ca
    return np.stack([x, p[..., 2] * math.cos(tilt) + y * math.sin(tilt)], axis=-1), y
wire = LineCollection([], colors="#6f7f93", linewidths=0.9); ax.add_collection(wire)
cols = np.where(pp[:, 4:5] == 0, np.array([[0.37, 0.70, 1.0, 0.75]]), np.array([[1.0, 0.82, 0.3, 0.95]]))
sc = ax.scatter(xyz[:, 0], xyz[:, 2], s=np.where(pp[:, 4] == 0, 4.0, 9.0), c=cols, edgecolors="none")
lines = [f"expected relative density   {sm['relative_density'] * 100:.2f} %", f"lack-of-fusion porosity   {sm['lack_of_fusion_porosity'] * 100:.2f} %",
         f"keyhole porosity   {sm['keyhole_porosity'] * 100:.2f} %", f"pores drawn   {len(pores):,}", f"spatter sites   {sm['pores_drawn']['spatter']:,}",
         "shown: 5,000 pores and 1,500 sites"]
tx = [fig.text(0.66, 0.70 - 0.075 * k, t_, fontsize=15, color=INK if k < 3 else MUTED) for k, t_ in enumerate(lines)]
def up(f):
    ang = math.radians(25 + 220 * f)
    q, depth = project(xyz, ang); n = int(ease(f / 0.5) * len(xyz))
    order = np.argsort(-depth[:n]) if n else np.array([], int)
    sc.set_offsets(q[:n][order]); sc.set_facecolors(cols[:n][order]); sc.set_sizes(np.where(pp[:n][order][:, 4] == 0, 4.0, 9.0))
    e, _ = project(edges, ang); wire.set_segments(list(e))
    for k, t_ in enumerate(tx): t_.set_alpha(ease(f * 5 - 0.5 * k))
run("06b_pores", 9, fig, up)

# ---------------------------------------------------------------- 07b validation
v = pickle.load(open("/tmp/movie/val.pkl", "rb"))
fig = new_fig("10  Checked against measurements",
              "Left: melt-pool depth on 116 held-out literature rows (MeltpoolNet; 316L and Ti-6Al-4V). Right: median errors and benchmark values so far. "
              "Part-scale, spatter and pore models have no measurement comparison yet.")
ax = fig.add_axes([0.07, 0.17, 0.36, 0.64]); ax.plot([15, 1500], [15, 1500], color=MUTED, lw=0.8)
ax.set(xscale="log", yscale="log", xlim=(15, 1500), ylim=(15, 1500), xlabel="measured depth (µm)", ylabel="predicted depth (µm)", aspect="equal")
key = v["key"]
s_o = ax.scatter([], [], s=16, c="#6f7f93", label="not labelled keyhole: over-predicted")
s_k = ax.scatter([], [], s=22, c=ACC, label="labelled keyhole: 20 % median error")
ax.legend(fontsize=9, loc="upper left", facecolor=BG, edgecolor="#3a4658")
axb = fig.add_axes([0.62, 0.17, 0.34, 0.64]); axb.axis("off"); axb.set(xlim=(0, 1), ylim=(0, 1))
rows = [("Depth, conduction mode (analytical)", "12 % (316L), 20 % (Ti-6Al-4V)", 0.16, "#3fa36b"),
        ("Depth, keyhole mode (cavity model)", "20 %   (fast tier: 34 %)", 0.20, "#3fa36b"),
        ("Depth below keyhole threshold (cavity model)", "+155 %: open", 1.0, "#d9534f"),
        ("Powder packing vs Meier et al.", "0.63 against 0.60", 0.05, "#3fa36b"),
        ("Powder layer height vs Meier et al.", "0.71 against 0.90: open", 0.21, "#e0b84c")]
bars = []
for k, (a_, b_, frac, c) in enumerate(rows):
    y = 0.90 - 0.19 * k
    axb.text(0.0, y, a_, fontsize=12.5, va="bottom")
    r_ = Rectangle((0, y - 0.07), 0.0, 0.05, color=c); axb.add_patch(r_)
    t_ = axb.text(0.0, y - 0.045, "", fontsize=11.5, va="center", color=INK)
    bars.append((r_, t_, min(frac, 1.0) * 0.55 + 0.02, b_))
def up(f):
    n = int(ease(f / 0.5) * len(key))
    idx = np.arange(len(key))[:n]
    s_o.set_offsets(np.column_stack([v["meas"][idx][~key[idx]], v["pred"][idx][~key[idx]]]) * 1e6)
    s_k.set_offsets(np.column_stack([v["meas"][idx][key[idx]], v["pred"][idx][key[idx]]]) * 1e6)
    for k, (r_, t_, w, label) in enumerate(bars):
        g = ease(f * 4 - 0.45 * k - 0.6)
        r_.set_width(w * g); t_.set_x(w * g + 0.02); t_.set_text(label if g > 0.6 else "")
run("07b_validation", 9, fig, up)

# ---------------------------------------------------------------- 08 end card (updated)
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
fig.text(0.08, 0.84, "Where it stands", fontsize=30, weight="bold")
rows = [("Checked against data", "melt-pool depth in conduction and keyhole mode (literature tracks);\npowder packing against Meier et al. (2019)", "#3fa36b"),
        ("Checked against exact solutions only", "part-scale heat and distortion; spatter flight; gas flow;\nray-traced absorption; melt-pool flow; pore map against the Tang criterion", "#e0b84c"),
        ("Not yet modelled or calibrated", "recoil force balance and a deforming surface; spatter ejection statistics;\ninherent strain; pore map against CT; microstructure", "#d9534f")]
txt = []
for k, (a, b, c) in enumerate(rows):
    y = 0.66 - 0.19 * k
    txt.append((fig.text(0.08, y, "●", color=c, fontsize=26, va="center"), fig.text(0.12, y + 0.03, a, fontsize=19, weight="bold", va="center"),
                fig.text(0.12, y - 0.045, b, fontsize=14, color=MUTED, va="center")))
url = fig.text(0.08, 0.09, "github.com/BaratiLab/openlpbf      baratilab.github.io/openlpbf", fontsize=15, color=ACC)
def up(f):
    for k, group in enumerate(txt):
        for t_ in group: t_.set_alpha(ease(f * 4 - 0.6 * k))
    url.set_alpha(ease(f * 4 - 2.2))
run("08_end", 7, fig, up)
