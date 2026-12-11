"""Film: machine, melt pool and spatter in one scene.

Usage:  python examples/machine_meltpool_spatter.py DIR ;  python scripts/film/machine_meltpool_spatter.py DIR machine.glb out.mp4 [seconds still.png]
DIR holds chain.npz and pool.pkl. machine.glb is the package's generic machine model (boxes and cylinders, metres).
The chamber gas field is a 2D solution used at every position across the chamber, with a wall jet over the plate.
"""
import math, os, pickle, subprocess, sys
import numpy as np, cv2, trimesh
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SLOW, FOCAL = 1280, 720, 30, 6.0, 1500.0
T_INTRO, T_PUSH = 6.0, 4.0
src, glb, out = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(f"{src}/chain.npz"); pool = pickle.load(open(f"{src}/pool.pkl", "rb"))
t, pos, T, launch, d = z["t"], z["pos"] * 1e3, z["T"], z["launch"], z["d"] * 1e6
land, tland, Tland, on, part, fs, SAMPLE, BED = z["land"] * 1e3, z["tland"], z["Tland"], z["on"], z["part"], z["fs"], int(z["sample"]), float(z["bed_speed"])
gx, gz, gu, gw = (z["x"] - z["x"][-1] / 2) * 1e3, z["z"] * 1e3, z["u"], z["w"]
n = len(d); dt_rec = t[1] - t[0]; LAYER = float(launch.max()); SIDE = float(z["side"]) * 1e3
C = np.array([-460.0, -120.0, 1000.0])                          # plate centre in the machine model, mm
FONT = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
MONO = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 16)

def to_machine(P):
    """simulation coordinates (x along the gas flow, y across, z up, mm) -> machine model coordinates"""
    P = np.atleast_2d(P); return np.column_stack([C[0] + P[:, 1], C[1] + P[:, 0], C[2] + P[:, 2]])

def hot(Tk):
    stops = np.array([0.0, 0.26, 0.51, 0.8, 1.0]); cols = np.array([[143, 208, 255], [180, 139, 224], [255, 90, 60], [255, 193, 77], [255, 246, 200]], float)
    f = np.clip((np.asarray(Tk, float) - 300.0) / 2700.0, 0, 1)
    return np.stack([np.interp(f, stops, cols[:, k]) for k in range(3)], -1)[..., ::-1]

def smooth(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

def camera(now):
    a = smooth((now - T_INTRO) / T_PUSH)
    orbit_out = math.radians(-62.0 + 5.0 * now); orbit_in = math.radians(-72.0 + 1.5 * (now - T_INTRO))
    az = (1 - a) * orbit_out + a * orbit_in; el = math.radians((1 - a) * 17.0 + a * 29.0); dist = (1 - a) * 5600.0 + a * 1750.0
    tgt = (1 - a) * np.array([0.0, 0.0, 1050.0]) + a * (C + np.array([120.0, -60.0, 60.0]))
    eye = tgt + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return eye, r, u, f

def project(P, cam, cy=0.52):
    eye, r, u, f = cam; q = np.atleast_2d(P) - eye; zc = q @ f; s = FOCAL / np.maximum(zc, 1.0)
    return np.column_stack([W / 2 + (q @ r) * s, H * cy - (q @ u) * s]), zc

# ---- machine model: triangles, colours, part names ----
scene = trimesh.load(glb); TRI, COL, GROUP, PARTID, LOW = [], [], [], [], []
for pid, node in enumerate(scene.graph.nodes_geometry):
    M, gname = scene.graph[node]; g = scene.geometry[gname]; v = trimesh.transform_points(g.vertices, M) * 1e3
    c = np.asarray(g.visual.vertex_colors[0][:3], float)[::-1]
    grp = 1 if "Housing" in node else 2 if ("door" in node or "Process chamber" in node) else 3 if "cabinet" in node or "screen" in node else 0
    for f in g.faces: TRI.append(v[f]); COL.append(c); GROUP.append(grp); PARTID.append(pid); LOW.append(v[:, 2].max() <= 1001.0)
TRI, COL, GROUP, PARTID, LOW = np.array(TRI), np.array(COL), np.array(GROUP), np.array(PARTID), np.array(LOW)
NRM = np.cross(TRI[:, 1] - TRI[:, 0], TRI[:, 2] - TRI[:, 0]); NRM /= np.maximum(np.linalg.norm(NRM, axis=1, keepdims=True), 1e-9)
CEN = TRI.mean(1)
LIGHT = np.array([0.35, -0.6, 0.72]); SHADE = 0.42 + 0.58 * np.abs(NRM @ LIGHT)

def draw_tris(img, sel, cam, dim=1.0, cull=True):
    """parts far to near, front-facing triangles only; parts below the chamber floor first"""
    eye = cam[0]
    for low in (True, False):
        idx = np.nonzero(sel & (LOW == low))[0]
        if not idx.size: continue
        if cull: idx = idx[np.einsum("ij,ij->i", NRM[idx], eye - CEN[idx]) > 0]
        if not idx.size: continue
        p, zc = project(TRI[idx].reshape(-1, 3), cam); p = p.reshape(-1, 3, 2); zc = zc.reshape(-1, 3)
        part_depth = {pid: zc[PARTID[idx] == pid].mean() for pid in np.unique(PARTID[idx])}
        key = np.array([part_depth[q] for q in PARTID[idx]]) * 1e3 + zc.mean(1) * 1e-3
        for k in np.argsort(-key):
            if zc[k].min() < 5: continue
            col = COL[idx[k]] * SHADE[idx[k]] * dim
            cv2.fillConvexPoly(img, np.round(p[k] * 16).astype(np.int32), tuple(int(c) for c in col), cv2.LINE_AA, 4)

def blend_group(img, grp, alpha, cam):
    if alpha <= 0.004: return img
    layer = img.copy(); draw_tris(layer, GROUP == grp, cam, cull=False)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)

def gas_velocity(P):
    fz = np.clip(P[:, 2] / (gz[1] - gz[0]), 0, len(gz) - 1.001); k = fz.astype(int); b = fz - k
    fxs = np.clip((gx[-1] - P[:, 0]) / (gx[1] - gx[0]), 0, len(gx) - 1.001); i = fxs.astype(int); a = fxs - i
    itp = lambda F: (1 - a) * (1 - b) * F[i, k] + a * (1 - b) * F[i + 1, k] + (1 - a) * b * F[i, k + 1] + a * b * F[i + 1, k + 1]
    fade = np.clip((P[:, 2] - 30.0) / 30.0, 0, 1); jet = BED * np.clip(P[:, 2] / 3.0, 0, 1) ** (1 / 7) * (1 - fade * fade * (3 - 2 * fade))
    return np.column_stack([-np.maximum(itp(gu), jet), np.zeros(len(P)), itp(gw)]) * 1e3

rng = np.random.default_rng(1); NT = 260
def seed(k): return np.column_stack([np.full(k, 296.0), rng.uniform(-170, 170, k), rng.uniform(23.0, 67.0, k)])
tr = np.column_stack([rng.uniform(-300, 300, NT), rng.uniform(-170, 170, NT), rng.uniform(4.0, 60.0, NT)])

# ---- melt-pool inset ----
PW, PH = 470, 300
px_, pz_, pdx, frames_p, TM = pool["x"] * 1e6, pool["z"] * 1e6, pool["dx"] * 1e6, pool["frames"], pool["melting"]
ii = np.nonzero((px_ >= -430) & (px_ <= 130))[0]; NY = min(frames_p[0]["surface"].shape[1], int(150 / pdx))
TURBO = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0, :].astype(float)

def pool_view(k):
    fr = frames_p[k]; h = fr["surface"][ii][:, :NY] * 1e6; Ts = fr["surface_temperature"][ii][:, :NY]
    hf = np.concatenate([h[:, ::-1], h], 1); Tf = np.concatenate([Ts[:, ::-1], Ts], 1)
    X = px_[ii][:, None] * np.ones((1, 2 * NY)); Y = (np.arange(-NY, NY) + 0.5)[None, :] * pdx * np.ones((len(ii), 1)); Z = -hf
    az, el, dist = math.radians(-118.0), math.radians(34.0), 900.0; tgt = np.array([-150.0, 0.0, -30.0])
    eye = tgt + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    def proj(P):
        q = P - eye; zc = q @ f; s = 640.0 / zc
        return np.stack([PW / 2 + (q @ r) * s, PH * 0.5 - (q @ u) * s], -1), zc
    P = np.stack([X, Y, Z], -1); p2, zc = proj(P)
    gxh, gyh = np.gradient(hf, pdx); nz = 1.0 / np.sqrt(1 + gxh ** 2 + gyh ** 2)
    shade = 0.35 + 0.65 * np.clip((gxh * 0.45 + gyh * -0.35 + 0.82) * nz, 0, 1)
    img = np.zeros((PH, PW, 3), np.uint8); img[:] = (30, 24, 18)
    quad_T = 0.25 * (Tf[:-1, :-1] + Tf[1:, :-1] + Tf[:-1, 1:] + Tf[1:, 1:]); quad_s = shade[:-1, :-1]
    order = np.argsort(-(0.25 * (zc[:-1, :-1] + zc[1:, :-1] + zc[:-1, 1:] + zc[1:, 1:])).ravel())
    ni, nj = quad_T.shape
    for o in order:
        a, b = divmod(int(o), nj); Tq = quad_T[a, b]
        if Tq > TM: col = TURBO[int(np.clip((Tq - TM) / (3800.0 - TM), 0, 1) * 255)] * (0.55 + 0.45 * quad_s[a, b])
        else: col = np.array([1.0, 1.0, 1.0]) * (50 + 95 * np.clip((Tq - 300.0) / (TM - 300.0), 0, 1)) * quad_s[a, b]
        pts = np.array([p2[a, b], p2[a + 1, b], p2[a + 1, b + 1], p2[a, b + 1]])
        cv2.fillConvexPoly(img, np.round(pts * 16).astype(np.int32), tuple(int(c) for c in col), cv2.LINE_AA, 4)
    beam = img.copy()
    hot_i = np.unravel_index(np.argmax(Tf), Tf.shape)
    for dxb in (-50.0, 50.0):
        q, _ = proj(np.array([[dxb, 0.0, 30.0], [dxb, 0.0, 260.0]]))
    q, _ = proj(np.array([[-50.0, 0.0, -hf[np.argmin(np.abs(px_[ii] + 0)), NY]], [50.0, 0.0, 0.0], [50.0, 0.0, 300.0], [-50.0, 0.0, 300.0]]))
    cv2.fillConvexPoly(beam, np.round(q * 16).astype(np.int32), (80, 80, 255), cv2.LINE_AA, 4); img = cv2.addWeighted(beam, 0.28, img, 0.72, 0)
    q, _ = proj(np.array([[-400.0, -125.0, 0.0], [-300.0, -125.0, 0.0]])); cv2.line(img, tuple(np.round(q[0]).astype(int)), tuple(np.round(q[1]).astype(int)), (235, 235, 235), 2, cv2.LINE_AA)
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    dr.text((int(q[0, 0]) - 4, int(q[0, 1]) + 5), "100 µm", font=FONT(11), fill=(235, 235, 235))
    dr.text((10, 8), "Melt pool at the laser spot", font=FONT(15, True), fill=(232, 234, 237))
    dr.text((10, 29), "316L, 300 W, 1.0 m/s. Free-surface solver, slowed 4,000×", font=FONT(11), fill=(154, 164, 175))
    dr.text((10, PH - 22), f"depth {pool['depth'] * 1e6:.0f} µm (measured 79), width {pool['width'] * 1e6:.0f} µm (measured 161)", font=FONT(11), fill=(154, 164, 175))
    for i in range(120):
        c = TURBO[int(i / 119 * 255)][::-1]; dr.line([(PW - 135 + i, 12), (PW - 135 + i, 20)], fill=tuple(int(x) for x in c))
    dr.text((PW - 135, 23), f"{TM:.0f} K", font=FONT(10), fill=(154, 164, 175)); dr.text((PW - 44, 23), "3,800 K", font=FONT(10), fill=(154, 164, 175))
    dr.text((PW - 60, 58), "laser", font=FONT(11), fill=(255, 140, 140))
    return np.array(im)[..., ::-1]

def frame(i):
    global tr
    now = i / FPS; cam = camera(now); a_in = smooth((now - T_INTRO) / T_PUSH)
    clock = (now - (T_INTRO + T_PUSH - 1.0)) / SLOW                       # seconds into the layer
    img = np.zeros((H, W, 3), np.uint8); img[:] = (25, 20, 15)
    draw_tris(img, GROUP == 0, cam, dim=1.0 - 0.5 * a_in)
    if a_in < 0.999: img = blend_group(img, 3, 1.0 - 0.75 * a_in, cam)
    else: img = blend_group(img, 3, 0.25, cam)
    if a_in > 0.02:
        # part on the plate
        q, _ = project(to_machine(np.array([[-SIDE / 2, -SIDE / 2, 0.6], [SIDE / 2, -SIDE / 2, 0.6], [SIDE / 2, SIDE / 2, 0.6], [-SIDE / 2, SIDE / 2, 0.6]])), cam)
        cv2.fillConvexPoly(img, np.round(q * 16).astype(np.int32), (135, 231, 126), cv2.LINE_AA, 4)
        # argon tracers
        v = gas_velocity(tr); step = v / (SLOW * FPS)
        p0, _ = project(to_machine(tr), cam); p1, _ = project(to_machine(tr + 0.8 * step), cam)
        for a, b, s in zip(p0, p1, np.linalg.norm(v, axis=1) / 1e3):
            c = (70 + min(s / BED, 1.0) * 100) * a_in
            cv2.line(img, tuple(np.round(a * 16).astype(int)), tuple(np.round(b * 16).astype(int)), (int(c), int(c * 0.72), int(c * 0.35)), 1, cv2.LINE_AA, 4)
        tr = tr + step
        dead = (tr[:, 0] < -298) | (tr[:, 2] < 0.5) | (tr[:, 2] > 480) | (rng.random(NT) < 0.004); tr[dead] = seed(int(dead.sum()))
    age = clock - launch; done = age >= tland
    if done.any():
        L3 = to_machine(np.column_stack([np.clip(land[done, 0], -299, 299), np.clip(land[done, 1], -435, 555), np.full(int(done.sum()), 0.8)]))
        p, _ = project(L3, cam); col = hot(Tland[done]); big = d[done] > 63
        pi = np.round(p).astype(int); okp = (pi[:, 0] >= 1) & (pi[:, 0] < W - 2) & (pi[:, 1] >= 1) & (pi[:, 1] < H - 2)
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            img[pi[okp, 1] + oy, pi[okp, 0] + ox] = (0.3 * img[pi[okp, 1] + oy, pi[okp, 0] + ox] + 0.7 * col[okp]).astype(np.uint8)
        for q, c in zip(p[big & okp], col[big & okp]): cv2.circle(img, tuple(np.round(q * 16).astype(int)), 36, tuple(int(x) for x in c), -1, cv2.LINE_AA, 4)
    spot = None
    if 0 <= clock <= LAYER:
        j = int(np.argmax(np.where(launch <= clock, launch, -1.0)))
        S = to_machine(np.array([[z["start"][j, 0] * 1e3, z["start"][j, 1] * 1e3, 1.0]]))
        q, _ = project(S, cam); spot = q[0]
        q2, _ = project(np.array([[-460.0, -120.0, 1500.0]]), cam)
        cv2.line(img, tuple(np.round(q[0] * 16).astype(int)), tuple(np.round(q2[0] * 16).astype(int)), (90, 90, 255), 1, cv2.LINE_AA, 4)
        cv2.circle(img, tuple(np.round(q[0] * 16).astype(int)), 70, (255, 255, 255), -1, cv2.LINE_AA, 4)
    air = (age >= 0) & (age < tland); j = np.nonzero(air)[0]
    glow = np.zeros((H // 4, W // 4, 3), np.uint8)
    if j.size:
        k = np.clip(np.round(age[j] / dt_rec).astype(int), 0, len(t) - 1); inside = (pos[k, j, 0] > -299) & (np.abs(pos[k, j, 1]) < 430); j, k = j[inside], k[inside]
        p, zc = project(to_machine(pos[k, j]), cam); col = hot(T[k, j]); rad = np.clip(d[j] / 22.0, 1.2, 7.0) * FOCAL / zc
        for a in np.argsort(-zc):
            c = tuple(int(x) for x in col[a])
            cv2.circle(img, tuple(np.round(p[a] * 16).astype(int)), int(max(rad[a], 1.0) * 16), c, -1, cv2.LINE_AA, 4)
            if T[k[a], j[a]] > 900: cv2.circle(glow, tuple(np.round(p[a] / 4 * 16).astype(int)), int(max(rad[a], 1.5) * 9), c, -1, cv2.LINE_AA, 4)
    img = cv2.add(img, cv2.resize(cv2.GaussianBlur(glow, (0, 0), 2.2), (W, H), interpolation=cv2.INTER_LINEAR))
    img = blend_group(img, 2, 0.5 - 0.44 * a_in, cam)                       # door and chamber shell: glass
    img = blend_group(img, 1, 0.93 * (1 - smooth((now - 2.5) / (T_INTRO - 3.0))) + 0.05 * (1 - a_in), cam)     # housing
    # inset
    a_ins = smooth((now - (T_INTRO + T_PUSH - 2.0)) / 1.5)
    if a_ins > 0:
        nlate = len(frames_p) // 2; kk = i % (2 * nlate) if False else (len(frames_p) - nlate + (i // 1) % nlate)
        ins = pool_view(kk); x0, y0 = W - PW - 24, H - PH - 24
        roi = img[y0:y0 + PH, x0:x0 + PW]; img[y0:y0 + PH, x0:x0 + PW] = cv2.addWeighted(ins, a_ins, roi, 1 - a_ins, 0)
        cv2.rectangle(img, (x0, y0), (x0 + PW, y0 + PH), (120, 110, 100), 1, cv2.LINE_AA)
        if spot is not None:
            cv2.line(img, (int(spot[0]), int(spot[1])), (x0, y0), (120, 110, 100), 1, cv2.LINE_AA); cv2.line(img, (int(spot[0]), int(spot[1])), (x0, y0 + PH), (120, 110, 100), 1, cv2.LINE_AA)
    # text
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    dr.text((36, 24), "Machine, melt pool and spatter in one chain", font=FONT(27, True), fill=(232, 234, 237))
    sub = "EOS M290-size machine model (generic geometry)" if now < T_INTRO else "316L, 300 W, 1.0 m/s, one 20 × 20 mm layer. Argon flows from the back wall to the door."
    dr.text((36, 62), sub, font=FONT(14), fill=(154, 164, 175))
    if a_in > 0.5:
        nd = max(int(done.sum()), 1); ej = int((age >= 0).sum())
        rows = [f"pool {pool['length'] * 1e6:.0f} × {pool['width'] * 1e6:.0f} × {pool['depth'] * 1e6:.0f} µm  →  spatter volume {float(z['volume']) * 1e18:,.0f} µm³",
                f"→ {float(z['rate']):,.0f} particles per metre of track, ejected at {float(z['t_eject']):,.0f} K",
                "", f"time in the layer     {min(max(clock, 0), LAYER):5.2f} s  (shown {SLOW:g}× slower)", f"ejected so far        {ej * SAMPLE:>9,}",
                f"landed on the plate   {int((done & on).sum()) * SAMPLE:>9,}  ({(done & on).sum() / nd:.0%})", f"landed on the part    {int((done & part).sum()) * SAMPLE:>9,}",
                f"landed partly liquid  {int((done & (fs < 1)).sum()) * SAMPLE:>9,}"]
        for r_, s_ in enumerate(rows): dr.text((36, 100 + 23 * r_), s_, font=MONO, fill=(232, 234, 237) if r_ > 1 else (255, 180, 84))
        for q_ in range(200):
            c = hot(300 + 2700 * q_ / 199)[::-1]; dr.line([(36 + q_, 312), (36 + q_, 322)], fill=tuple(int(x) for x in c))
        dr.text((36, 294), f"particle temperature, 300 to 3,000 K; each dot is {SAMPLE} particles", font=FONT(12), fill=(154, 164, 175))
    return np.array(im)[..., ::-1]

def card(path, title, lines, seconds):
    im = Image.new("RGB", (W, H), (15, 20, 25)); dr = ImageDraw.Draw(im)
    dr.text((90, 130), title, font=FONT(38, True), fill=(232, 234, 237))
    for i, l in enumerate(lines): dr.text((90, 225 + 42 * i), l, font=FONT(18), fill=(154, 164, 175) if l.startswith(" ") else (232, 234, 237))
    im.save(path + ".png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", path + ".png", "-vf", f"format=yuv420p,loop=-1:1,trim=duration={seconds}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), path + ".tmp.mp4"], check=True)
    os.replace(path + ".tmp.mp4", path)

if __name__ == "__main__":
    total = T_INTRO + T_PUSH - 1.0 + (LAYER + 0.5) * SLOW
    if len(sys.argv) > 5:
        for s in sys.argv[4].split(","):
            fi = int(float(s) * FPS)
            for w_ in range(max(fi - 30, 0), fi): frame(w_) if float(s) > T_INTRO else None
            cv2.imwrite(sys.argv[5].replace(".png", f"_{s}.png"), frame(fi))
        sys.exit()
    base = os.path.dirname(os.path.abspath(out)); ok = z["ok"]; r = np.hypot(land[:, 0], land[:, 1])
    card(f"{base}/c_title.mp4", "Machine, melt pool and spatter", [
         "Three models of OpenLPBF linked in one chain, for 316L at 300 W and 1.0 m/s:",
         "1. Melt pool: the moving free-surface solver gives the pool's size and surface temperature.",
         "2. Spatter amount: the symbolic-regression equation turns the pool size into a spatter volume.",
         "3. Chamber: particles fly through the argon flow of an M290-size machine, cool, and land.",
         " The machine is a generic model at the real machine's size. The two views run at different slow-motion rates."], 8.0)
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", f"{base}/c_main.tmp.mp4"], stdin=subprocess.PIPE)
    for i in range(int(total * FPS)): last = frame(i); w.stdin.write(last.tobytes())
    for _ in range(2 * FPS): w.stdin.write(last.tobytes())
    w.stdin.close(); w.wait(); os.replace(f"{base}/c_main.tmp.mp4", f"{base}/c_main.mp4")
    card(f"{base}/c_end.mp4", "What is linked, and what is carried over", [
         f"Linked: pool {pool['length'] * 1e6:.0f} × {pool['width'] * 1e6:.0f} × {pool['depth'] * 1e6:.0f} µm → {float(z['rate']):,.0f} particles per metre → {n * SAMPLE:,} in the layer.",
         f"Linked: particles leave at the pool's liquid surface temperature, {float(z['t_eject']):,.0f} K.",
         f"Result: {on.mean():.0%} land on the plate, {part.mean():.1%} back on the part, median travel {np.median(r[ok]):.0f} mm.",
         f"Result: {np.mean(fs[ok] < 1):.1%} land at least partly liquid; {np.mean(fs[ok & (d > 100)] < 1):.0%} of those above 100 µm.",
         " Carried over from a nickel-alloy experiment, not validated for 316L: ejection efficiency, particle sizes,",
         " speeds and angles, the 3 m/s gas layer over the plate, and the drag on large particles.",
         " Not modelled: vapour plume, powder entrainment, a three-dimensional gas field, the recoater's wake."], 12.0)
    with open(f"{base}/c_list.txt", "w") as f: f.write("file c_title.mp4\nfile c_main.mp4\nfile c_end.mp4\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{base}/c_list.txt", "-c", "copy", out + ".tmp.mp4"], check=True)
    os.replace(out + ".tmp.mp4", out)
