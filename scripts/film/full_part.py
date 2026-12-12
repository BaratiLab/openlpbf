"""Film of a whole part build with every model: path-traced machine, three featured layers with spatter in the chamber,
windows for the melt pool, landing state, the part so far and flight height, then the part-scale results.

Usage:
  python examples/full_part.py DIR
  python scripts/film/full_part.py DIR backdrop.png camera.json intro.mp4 out.mp4 [seconds[,seconds] still.png]
DIR holds part.npz, featured.pkl, pool.pkl and record.json. backdrop.png, camera.json: scripts/render/chamber_backdrop.py;
intro.mp4: the first 5.5 s of the path-traced machine film. The gas field is a 2D solution used across the chamber.
"""
import json, math, os, pickle, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
T_ZOOM = 3.0
src, backdrop_path, cam_path, intro_path, out = sys.argv[1:6]
Z = np.load(f"{src}/part.npz"); pool = pickle.load(open(f"{src}/pool.pkl", "rb")); FEAT = pickle.load(open(f"{src}/featured.pkl", "rb"))
REC = json.load(open(f"{src}/record.json"))
BED, TM = float(Z["bed_speed"]), float(pool["melting"]); NL, LT = int(Z["n_layers"]), float(Z["layer"])
gx, gz, gu, gw = (Z["gx"] - Z["gx"][-1] / 2) * 1e3, Z["gz"] * 1e3, Z["gu"], Z["gw"]
z = {"volume": Z["volume"], "rate": Z["rate"], "t_eject": Z["t_eject"]}
GRID, PITCH = Z["grid"], float(Z["pitch"]) * 1e3; CXP, CYP = float(Z["cx"]) * 1e3, float(Z["cy"]) * 1e3
SITES = Z["sites"]
C = np.array([-460.0, -120.0, 1000.0])                          # plate centre in the machine model, mm
CAMJ = json.load(open(cam_path)); MW = np.array(CAMJ["matrix"])
EYE, RIGHT, UP, FWD = MW[:3, 3] * 1e3, MW[:3, 0], MW[:3, 1], -MW[:3, 2]
F0 = CAMJ["lens"] / CAMJ["sensor"] * W
BACK = cv2.imread(backdrop_path); BS = BACK.shape[1] / W
FONT = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
MONO = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
STATE_RGB = {"solid": (143, 208, 255), "partly": (255, 209, 102), "molten": (255, 90, 60)}
IW, IH, IX = 400, 212, W - 400 - 16
IY = (16, 16 + IH + 10, 16 + 2 * (IH + 10))

# ---- timeline: (kind, layer, shown seconds) ----
KEYS = sorted(FEAT); SEG = []
for n_, k_ in enumerate(KEYS):
    SEG += [("recoat", k_, 1.2), ("scan", k_, 7.0 if FEAT[k_]["duration"] > 1.0 else 5.0), ("forward", (k_, KEYS[n_ + 1] if n_ + 1 < len(KEYS) else NL), 1.6)]
SEG.append(("hold", NL, 1.2))
T0S = np.concatenate([[T_ZOOM - 1.2], T_ZOOM - 1.2 + np.cumsum([s_[2] for s_ in SEG])])
TOTAL = float(T0S[-1])

def stage(now):
    i = int(np.clip(np.searchsorted(T0S, now, side="right") - 1, 0, len(SEG) - 1)); kind, arg, dur = SEG[i]
    return kind, arg, min(max((now - T0S[i]) / dur, 0.0), 1.0), dur

def to_machine(P):
    P = np.atleast_2d(P); return np.column_stack([C[0] + P[:, 1], C[1] + P[:, 0], C[2] + P[:, 2]])

def hot(Tk):
    stops = np.array([0.0, 0.26, 0.51, 0.8, 1.0]); cols = np.array([[143, 208, 255], [180, 139, 224], [255, 90, 60], [255, 193, 77], [255, 246, 200]], float)
    f = np.clip((np.asarray(Tk, float) - 300.0) / 2700.0, 0, 1)
    return np.stack([np.interp(f, stops, cols[:, k]) for k in range(3)], -1)[..., ::-1]

def smooth(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

def base_px(P):
    q = np.atleast_2d(P) - EYE; zc = q @ FWD
    return np.column_stack([W / 2 + F0 * (q @ RIGHT) / zc, H / 2 - F0 * (q @ UP) / zc]), zc

FOCUS = base_px(to_machine(np.array([[-70.0, 0.0, 40.0]])))[0][0]      # a little downstream of the part, above the plate

def view(now):
    a = smooth(now / T_ZOOM); s = 1.0 + 1.15 * a
    c = (1 - a) * np.array([W / 2, H / 2]) + a * FOCUS; tgt = (1 - a) * np.array([W / 2, H / 2]) + a * np.array([430.0, 420.0])
    return s, c, tgt

def project(P, v):
    s, c, tgt = v; p, zc = base_px(P); return (p - c) * s + tgt, zc / s

def gas_velocity(P):
    fz = np.clip(P[:, 2] / (gz[1] - gz[0]), 0, len(gz) - 1.001); k = fz.astype(int); b = fz - k
    fxs = np.clip((gx[-1] - P[:, 0]) / (gx[1] - gx[0]), 0, len(gx) - 1.001); i = fxs.astype(int); a = fxs - i
    itp = lambda F: (1 - a) * (1 - b) * F[i, k] + a * (1 - b) * F[i + 1, k] + (1 - a) * b * F[i, k + 1] + a * b * F[i + 1, k + 1]
    fade = np.clip((P[:, 2] - 30.0) / 30.0, 0, 1); jet = BED * np.clip(P[:, 2] / 3.0, 0, 1) ** (1 / 7) * (1 - fade * fade * (3 - 2 * fade))
    return np.column_stack([-np.maximum(itp(gu), jet), np.zeros(len(P)), itp(gw)]) * 1e3

rng = np.random.default_rng(1); NT = 220
def seed(k): return np.column_stack([np.full(k, 296.0), rng.uniform(-170, 170, k), rng.uniform(23.0, 67.0, k)])
tr = np.column_stack([rng.uniform(-300, 300, NT), rng.uniform(-170, 170, NT), rng.uniform(4.0, 60.0, NT)])

# ---- inset 1: melt pool ----
px_, pdx, frames_p = pool["x"] * 1e6, pool["dx"] * 1e6, pool["frames"]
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
        q = P - eye; zc = q @ f; s = 520.0 / zc
        return np.stack([IW / 2 + (q @ r) * s, IH * 0.53 - (q @ u) * s], -1), zc
    p2, zc = proj(np.stack([X, Y, Z], -1))
    gxh, gyh = np.gradient(hf, pdx); nz = 1.0 / np.sqrt(1 + gxh ** 2 + gyh ** 2)
    shade = 0.35 + 0.65 * np.clip((gxh * 0.45 + gyh * -0.35 + 0.82) * nz, 0, 1)
    img = np.zeros((IH, IW, 3), np.uint8); img[:] = (30, 24, 18)
    quad_T = 0.25 * (Tf[:-1, :-1] + Tf[1:, :-1] + Tf[:-1, 1:] + Tf[1:, 1:]); nj = quad_T.shape[1]
    for o in np.argsort(-(0.25 * (zc[:-1, :-1] + zc[1:, :-1] + zc[:-1, 1:] + zc[1:, 1:])).ravel()):
        a, b = divmod(int(o), nj); Tq = quad_T[a, b]
        if Tq > TM: col = TURBO[int(np.clip((Tq - TM) / (3800.0 - TM), 0, 1) * 255)] * (0.55 + 0.45 * shade[a, b])
        else: col = np.ones(3) * (50 + 95 * np.clip((Tq - 300.0) / (TM - 300.0), 0, 1)) * shade[a, b]
        cv2.fillConvexPoly(img, np.round(np.array([p2[a, b], p2[a + 1, b], p2[a + 1, b + 1], p2[a, b + 1]]) * 16).astype(np.int32), tuple(int(c) for c in col), cv2.LINE_AA, 4)
    beam = img.copy(); q, _ = proj(np.array([[-50.0, 0.0, 0.0], [50.0, 0.0, 0.0], [50.0, 0.0, 300.0], [-50.0, 0.0, 300.0]]))
    cv2.fillConvexPoly(beam, np.round(q * 16).astype(np.int32), (80, 80, 255), cv2.LINE_AA, 4); img = cv2.addWeighted(beam, 0.28, img, 0.72, 0)
    q, _ = proj(np.array([[-400.0, -125.0, 0.0], [-300.0, -125.0, 0.0]])); cv2.line(img, tuple(np.round(q[0]).astype(int)), tuple(np.round(q[1]).astype(int)), (235, 235, 235), 2, cv2.LINE_AA)
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    dr.text((int(q[0, 0]) - 2, int(q[0, 1]) - 16), "100 µm", font=FONT(10), fill=(235, 235, 235))
    dr.text((10, 6), "1  Melt pool at the laser spot", font=FONT(13, True), fill=(232, 234, 237))
    dr.text((10, 24), "free-surface solver, slowed 4,000×", font=FONT(10), fill=(154, 164, 175))
    dr.text((10, IH - 17), f"depth {pool['depth'] * 1e6:.0f} µm (measured 79), width {pool['width'] * 1e6:.0f} µm (measured 161)", font=FONT(10), fill=(154, 164, 175))
    for i in range(110):
        c = TURBO[int(i / 109 * 255)][::-1]; dr.line([(IW - 122 + i, 10), (IW - 122 + i, 17)], fill=tuple(int(x) for x in c))
    dr.text((IW - 122, 20), f"{TM:.0f} K", font=FONT(9), fill=(154, 164, 175)); dr.text((IW - 46, 20), "3,800 K", font=FONT(9), fill=(154, 164, 175))
    return np.array(im)[..., ::-1]

# ---- voxel drawing (part so far, results) ----
NXg, NYg, NZg = GRID.shape
nid = lambda i, j, k: (i * (NYg + 1) + j) * (NZg + 1) + k
NODES0 = np.stack(np.meshgrid(np.arange(NXg + 1), np.arange(NYg + 1), np.arange(NZg + 1), indexing="ij"), -1).reshape(-1, 3) * PITCH   # mm
FACE_DEF = [((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]), ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
            ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]), ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
            ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]), ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)])]

def faces(grid):
    """outer faces of a voxel grid: node ids (m, 4), voxel index (m, 3), normal (m, 3)"""
    pad = np.pad(grid, 1); Q, V, N = [], [], []
    for nrm, corners in FACE_DEF:
        nb = pad[1 + nrm[0]:1 + nrm[0] + NXg, 1 + nrm[1]:1 + nrm[1] + NYg, 1 + nrm[2]:1 + nrm[2] + NZg]
        idx = np.argwhere(grid & ~nb)
        if not len(idx): continue
        Q.append(np.stack([nid(idx[:, 0] + c[0], idx[:, 1] + c[1], idx[:, 2] + c[2]) for c in corners], 1)); V.append(idx); N.append(np.tile(nrm, (len(idx), 1)))
    return (np.vstack(Q), np.vstack(V), np.vstack(N).astype(float)) if Q else (np.zeros((0, 4), int), np.zeros((0, 3), int), np.zeros((0, 3)))

def draw_part(img, grid, colour, az_deg, nodes=None, scale=None, centre=None, dots=None, el_deg=26.0, light=(0.4, -0.5, 0.75)):
    """flat-shaded voxel surface drawn into img (BGR); colour: (nx, ny, nz, 3) BGR per voxel or one BGR triple"""
    h, w = img.shape[:2]; nodes = NODES0 if nodes is None else nodes
    az, el = math.radians(az_deg), math.radians(el_deg); tgt = np.array([12.0, 5.0, 5.5]); dist = 80.0
    eye = tgt + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    sc = scale or 0.030 * w * dist; cx, cy = centre or (w / 2, h * 0.56)
    def proj(P):
        q = P - eye; zc = q @ f; return np.stack([cx + (q @ r) * sc / zc, cy - (q @ u) * sc / zc], -1), zc
    Q, V, N = faces(grid)
    if len(Q):
        p, zc = proj(nodes); vis = N @ (eye - tgt) > 0; Q, V, N = Q[vis], V[vis], N[vis]
        shade = 0.45 + 0.55 * np.clip(N @ np.array(light), 0, 1)
        col = (np.asarray(colour, float)[None, :] * np.ones((len(Q), 1))) if np.ndim(colour) == 1 else colour[V[:, 0], V[:, 1], V[:, 2]]
        for a in np.argsort(-zc[Q].mean(1)):
            cv2.fillConvexPoly(img, np.round(p[Q[a]] * 16).astype(np.int32), tuple(int(c) for c in col[a] * shade[a]), cv2.LINE_AA, 4)
    if dots is not None and len(dots[0]):
        p, _ = proj(dots[0])
        for q, c, rad in zip(p, dots[1], dots[2]): cv2.circle(img, (int(q[0]), int(q[1])), int(rad), tuple(int(x) for x in c), -1, cv2.LINE_AA)
    return proj

# ---- windows ----
PL, PWD, X_LO, X_HI = 36, 340, -300.0, 60.0
SX = PWD / (X_HI - X_LO)
xpix = lambda xs: PL + (np.asarray(xs) - X_LO) * SX
trail = np.zeros((IH, IW), np.float32)
state_of = lambda frac: np.where(frac >= 1.0, 0, np.where(frac <= 0.0, 2, 1))

def landing_view(F, done, layer, off_y=0.0, half_y=12.0):
    top, hp = 36, int(180 * SX); ypix = lambda ys: top + hp / 2 - np.asarray(ys) * SX
    im = Image.new("RGB", (IW, IH), (18, 24, 30)); dr = ImageDraw.Draw(im)
    dr.rectangle([PL, top, PL + PWD, top + hp], fill=(26, 33, 41), outline=(70, 80, 90))
    dr.rectangle([xpix(-125), ypix(90), xpix(60), ypix(-90)], fill=(40, 48, 58))
    dr.line([(xpix(-125), top), (xpix(-125), top + hp)], fill=(110, 120, 130)); dr.text((xpix(-125) + 3, top + 2), "plate", font=FONT(9), fill=(130, 140, 150))
    dr.rectangle([xpix(-5), ypix(off_y + half_y), xpix(5), ypix(off_y - half_y)], outline=(126, 231, 135)); dr.text((xpix(5) + 3, ypix(off_y + half_y) - 2), "part", font=FONT(9), fill=(126, 231, 135))
    arr = np.array(im); land, fs_ = F["land"] * 1e3, F["fs"]; st = state_of(fs_)
    for code, name, rad in ((0, "solid", 1), (1, "partly", 2), (2, "molten", 3)):
        sel = done & (st == code) & (land[:, 0] > X_LO) & (land[:, 0] < X_HI) & (np.abs(land[:, 1]) < 90)
        xs_, ys_ = np.round(xpix(land[sel, 0])).astype(int), np.round(ypix(land[sel, 1])).astype(int)
        if code == 0: arr[ys_, xs_] = STATE_RGB[name]
        else:
            for a, b in zip(xs_, ys_): cv2.circle(arr, (int(a), int(b)), rad, STATE_RGB[name], -1, cv2.LINE_AA)
    im = Image.fromarray(arr); dr = ImageDraw.Draw(im)
    dr.text((10, 6), f"2  Where layer {layer}'s spatter lands, and its state", font=FONT(13, True), fill=(232, 234, 237))
    dr.text((IW - 92, 22), "← argon flow", font=FONT(10), fill=(120, 170, 220)); dr.text((PL, 22), "door", font=FONT(9), fill=(130, 140, 150))
    xq = 10; S_ = F["sample"]
    for code, name, label in ((0, "solid", "solid"), (1, "partly", "partly solid"), (2, "molten", "molten")):
        txt = f"{label} {int((done & (st == code)).sum()) * S_:,}"; dr.ellipse([xq, IH - 15, xq + 7, IH - 8], fill=STATE_RGB[name])
        dr.text((xq + 11, IH - 18), txt, font=FONT(10), fill=(200, 205, 210)); xq += 20 + int(dr.textlength(txt, font=FONT(10)))
    dr.text((xq, IH - 18), f"on the part {int((done & F['on_part']).sum()) * S_:,}", font=FONT(10), fill=(126, 231, 135))
    return np.array(im)[..., ::-1]

_part_cache = {}
def part_view(layer, spin):
    k = min(int(layer * LT * 1e3 / PITCH + 1e-6), NZg); key = (k, int(spin) // 2)
    if key not in _part_cache:
        _part_cache.clear()
        img = np.zeros((IH, IW, 3), np.uint8); img[:] = (30, 24, 18)
        g = GRID.copy(); g[:, :, k:] = False
        s = SITES[SITES[:, 3] <= layer]; pts = np.column_stack([s[:, 0] * 1e3, s[:, 1] * 1e3, s[:, 3] * LT * 1e3])
        draw_part(img, g, np.array([150.0, 142.0, 135.0]), -58.0 + 2.0 * key[1], scale=0.030 * 215 * 80.0, centre=(IW * 0.5, IH * 0.50),
                  dots=(pts, np.tile([60, 90, 255], (len(pts), 1)), np.full(len(pts), 1)))
        _part_cache[key] = (img, len(s))
    img, ns = _part_cache[key]
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    dr.text((10, 6), f"3  The part so far: layer {layer} of {NL}", font=FONT(13, True), fill=(232, 234, 237))
    dr.text((10, 24), f"height {layer * LT * 1e3:.1f} of {NL * LT * 1e3:.0f} mm", font=FONT(10), fill=(154, 164, 175))
    dr.ellipse([10, IH - 15, 17, IH - 8], fill=(255, 90, 60)); dr.text((22, IH - 18), f"spatter too large to remelt, landed on the part: {ns:,}", font=FONT(10), fill=(200, 205, 210))
    return np.array(im)[..., ::-1]

def height_view(F, j, k, age, reset=False):
    global trail
    if reset: trail[:] = 0
    top, hp, zmax = 34, 142, 80.0; zpix = lambda zs: top + hp - np.asarray(zs) / zmax * hp; pos, T = F["pos"] * 1e3, F["T"]
    if j.size:
        xs_, zs_ = np.round(xpix(pos[k, j, 0])).astype(int), np.round(zpix(pos[k, j, 2])).astype(int)
        okp = (xs_ > PL) & (xs_ < PL + PWD) & (zs_ > top) & (zs_ < top + hp); np.add.at(trail, (zs_[okp], xs_[okp]), 0.10)
    im = Image.new("RGB", (IW, IH), (18, 24, 30)); dr = ImageDraw.Draw(im)
    dr.rectangle([PL, top, PL + PWD, top + hp], fill=(26, 33, 41), outline=(70, 80, 90)); dr.rectangle([PL + 1, zpix(30), PL + PWD - 1, top + hp - 1], fill=(30, 44, 60))
    for zt in (0, 25, 50, 75):
        dr.line([(PL - 3, zpix(zt)), (PL, zpix(zt))], fill=(110, 120, 130)); dr.text((PL - 22 if zt else PL - 12, zpix(zt) - 6), f"{zt}", font=FONT(9), fill=(130, 140, 150))
    dr.text((PL - 32, top - 12), "mm", font=FONT(9), fill=(130, 140, 150))
    arr = np.array(im).astype(np.float32); g = np.clip(trail, 0, 1)[..., None]
    arr = (arr * (1 - 0.75 * g) + np.array([120.0, 150.0, 190.0]) * 0.75 * g).astype(np.uint8)
    if j.size:
        st = np.where(T[k, j] > TM + 0.5, 2, np.where(T[k, j] < TM - 0.5, 0, 1))
        for code, name, rad in ((0, "solid", 1), (1, "partly", 2), (2, "molten", 2)):
            s_ = st == code
            for a, b in zip(xpix(pos[k[s_], j[s_], 0]), zpix(pos[k[s_], j[s_], 2])):
                if PL < a < PL + PWD and top < b < top + hp: cv2.circle(arr, (int(a), int(b)), rad, STATE_RGB[name], -1, cv2.LINE_AA)
    im = Image.fromarray(arr); dr = ImageDraw.Draw(im); zm = F["pos"][:, :, 2].max(0)[age >= 0] * 1e3
    if zm.size > 20:
        hist, edges = np.histogram(zm, bins=13, range=(0, zmax)); hist = hist / hist.max()
        for a in range(13): dr.rectangle([PL + PWD - 1 - 60 * hist[a], zpix(edges[a + 1]) + 1, PL + PWD - 1, zpix(edges[a]) - 1], fill=(255, 180, 84))
        dr.text((PL + PWD - 96, top + 3), "share by peak height", font=FONT(9), fill=(255, 180, 84))
        dr.text((10, IH - 18), f"peak height: half below {np.median(zm):.0f} mm, 95 % below {np.percentile(zm, 95):.0f} mm, highest {zm.max():.0f} mm", font=FONT(10), fill=(200, 205, 210))
    dr.text((10, 6), "4  How high they fly (side view)", font=FONT(13, True), fill=(232, 234, 237))
    dr.text((PL + 4, zpix(30) + 2), "fast gas layer (3 m/s)", font=FONT(9), fill=(120, 170, 220))
    return np.array(im)[..., ::-1]

def put(img, ins, x0, y0, alpha):
    roi = img[y0:y0 + IH, x0:x0 + IW]; img[y0:y0 + IH, x0:x0 + IW] = cv2.addWeighted(ins, alpha, roi, 1 - alpha, 0)
    if alpha > 0.6: cv2.rectangle(img, (x0, y0), (x0 + IW, y0 + IH), (120, 110, 100), 1, cv2.LINE_AA)

_last_scan = [None]
def frame(i):
    global tr
    now = i / FPS; v = view(now); s, c, tgt = v; a_in = smooth(now / T_ZOOM)
    kind, arg, u, dur = stage(now)
    M = np.array([[s / BS, 0, tgt[0] - c[0] * s], [0, s / BS, tgt[1] - c[1] * s]])
    img = cv2.warpAffine(BACK, M, (W, H), flags=cv2.INTER_AREA if s < 1.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = (img.astype(np.float32) * (1.0 - 0.6 * a_in)).astype(np.uint8)
    layer = arg if kind in ("recoat", "scan", "hold") else int(round(arg[0] + (arg[1] - arg[0]) * smooth(u)))
    fk = arg if kind in ("recoat", "scan") else (arg[0] if kind == "forward" else KEYS[-1]); F = FEAT[fk]
    slow = dur / (F["duration"] + 0.35) if kind == "scan" else 1.0
    clock = u * dur / slow if kind == "scan" else (-1.0 if kind == "recoat" else 1e9)
    upright = layer * LT * 1e3 > 4.0
    half_y = 2.0 if upright else 12.0; off_y = -10.0 if upright else 0.0                 # footprint across the flow, mm (chamber coordinates)
    foot = np.array([[-5.0, off_y - half_y, 0.6], [5.0, off_y - half_y, 0.6], [5.0, off_y + half_y, 0.6], [-5.0, off_y + half_y, 0.6]])
    q, _ = project(to_machine(foot), v); lay = img.copy()
    cv2.fillConvexPoly(lay, np.round(q * 16).astype(np.int32), (34, 34, 36), cv2.LINE_AA, 4); img = cv2.addWeighted(lay, 0.55 * a_in, img, 1 - 0.55 * a_in, 0)
    cv2.polylines(img, [np.round(q * 16).astype(np.int32)], True, (135, 231, 126), 1, cv2.LINE_AA, 4)
    if kind == "scan":                                                                    # tracks already scanned in this layer, the newest still glowing
        nv = int(np.searchsorted(F["vector_time"], clock, side="right"))
        for a in range(max(nv - 400, 0), nv, 2):
            p, _ = project(to_machine(np.array([[F["starts"][a, 0] * 1e3, F["starts"][a, 1] * 1e3, 0.9], [F["ends"][a, 0] * 1e3, F["ends"][a, 1] * 1e3, 0.9]])), v)
            g = max(1.0 - (nv - a) / 30.0, 0.0); colr = (int(70 + 30 * g), int(72 + 110 * g), int(78 + 177 * g))
            cv2.line(img, tuple(np.round(p[0] * 16).astype(int)), tuple(np.round(p[1] * 16).astype(int)), colr, 1, cv2.LINE_AA, 4)
    if kind == "recoat":                                                                  # the blade crosses the plate along the machine's x axis
        xb = 170.0 - 340.0 * smooth(u)
        blade = np.array([[-140.0, xb - 6, 0.5], [140.0, xb - 6, 0.5], [140.0, xb + 6, 0.5], [-140.0, xb + 6, 0.5], [-140.0, xb - 6, 28.0], [140.0, xb - 6, 28.0], [140.0, xb + 6, 28.0], [-140.0, xb + 6, 28.0]])
        p, _ = project(to_machine(blade), v)
        for quad, colr in (((0, 1, 5, 4), (70, 70, 74)), ((4, 5, 6, 7), (120, 120, 126)), ((0, 3, 7, 4), (90, 90, 96))):
            cv2.fillConvexPoly(img, np.round(p[list(quad)] * 16).astype(np.int32), colr, cv2.LINE_AA, 4)
    slowg = slow if kind == "scan" else 6.0
    vel = gas_velocity(tr); step = vel / (slowg * FPS)
    p0, _ = project(to_machine(tr), v); p1, _ = project(to_machine(tr + 0.8 * vel / (6.0 * FPS)), v)
    for a, b, sp_ in zip(p0, p1, np.linalg.norm(vel, axis=1) / 1e3):
        cc = (80 + min(sp_ / BED, 1.0) * 120) * a_in
        cv2.line(img, tuple(np.round(a * 16).astype(int)), tuple(np.round(b * 16).astype(int)), (int(cc), int(cc * 0.75), int(cc * 0.4)), 1, cv2.LINE_AA, 4)
    tr = tr + step
    dead = (tr[:, 0] < -298) | (tr[:, 2] < 0.5) | (tr[:, 2] > 480) | (rng.random(NT) < 0.004); tr[dead] = seed(int(dead.sum()))
    pos, T, launch, d, land, tland, Tland, fs_ = F["pos"] * 1e3, F["T"], F["launch"], F["d"] * 1e6, F["land"] * 1e3, F["tland"], F["Tland"], F["fs"]
    dt_rec = F["t"][1] - F["t"][0]; age = clock - launch; done = age >= tland
    if kind in ("scan",) and done.any():
        L3 = to_machine(np.column_stack([np.clip(land[done, 0], -299, 299), np.clip(land[done, 1], -435, 555), np.full(int(done.sum()), 0.8)]))
        p, _ = project(L3, v); col = hot(Tland[done]); hotl = fs_[done] < 1
        pi = np.round(p).astype(int); okp = (pi[:, 0] >= 1) & (pi[:, 0] < W - 2) & (pi[:, 1] >= 1) & (pi[:, 1] < H - 2)
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            img[pi[okp, 1] + oy, pi[okp, 0] + ox] = (0.25 * img[pi[okp, 1] + oy, pi[okp, 0] + ox] + 0.75 * col[okp]).astype(np.uint8)
        for q_, c_ in zip(p[hotl & okp], col[hotl & okp]): cv2.circle(img, tuple(np.round(q_ * 16).astype(int)), 40, tuple(int(x) for x in c_), -1, cv2.LINE_AA, 4)
    spot = None
    if kind == "scan" and 0 <= clock <= F["duration"]:
        a = min(int(np.searchsorted(F["vector_time"], clock, side="right")) - 1, len(F["starts"]) - 1); nxt = F["vector_time"][a + 1] if a + 1 < len(F["starts"]) else F["duration"]
        w_ = (clock - F["vector_time"][a]) / max(nxt - F["vector_time"][a], 1e-9); P = (F["starts"][a] + w_ * (F["ends"][a] - F["starts"][a])) * 1e3
        q, _ = project(to_machine(np.array([[P[0], P[1], 1.0]])), v); spot = q[0]; q2, _ = project(np.array([[C[0], C[1], 1500.0]]), v)
        cv2.line(img, tuple(np.round(q[0] * 16).astype(int)), tuple(np.round(q2[0] * 16).astype(int)), (90, 90, 255), 1, cv2.LINE_AA, 4)
        cv2.circle(img, tuple(np.round(q[0] * 16).astype(int)), 70, (255, 255, 255), -1, cv2.LINE_AA, 4)
    air = (age >= 0) & (age < tland) if kind == "scan" else np.zeros(len(d), bool)
    j = np.nonzero(air)[0]; k = np.clip(np.round(age[j] / dt_rec).astype(int), 0, len(F["t"]) - 1)
    glow = np.zeros((H // 4, W // 4, 3), np.uint8)
    if j.size:
        inside = (pos[k, j, 0] > -299) & (np.abs(pos[k, j, 1]) < 430); jj, kk = j[inside], k[inside]
        p, zc = project(to_machine(pos[kk, jj]), v); col = hot(T[kk, jj]); rad = np.clip(d[jj] / 22.0, 1.2, 7.0) * F0 / zc
        for a in np.argsort(-zc):
            c_ = tuple(int(x) for x in col[a])
            cv2.circle(img, tuple(np.round(p[a] * 16).astype(int)), int(max(rad[a], 1.0) * 16), c_, -1, cv2.LINE_AA, 4)
            if T[kk[a], jj[a]] > 900: cv2.circle(glow, tuple(np.round(p[a] / 4 * 16).astype(int)), int(max(rad[a], 1.5) * 9), c_, -1, cv2.LINE_AA, 4)
    img = cv2.add(img, cv2.resize(cv2.GaussianBlur(glow, (0, 0), 2.2), (W, H), interpolation=cv2.INTER_LINEAR))
    a_ins = smooth((now - 1.0) / 1.5)
    reset = kind == "scan" and _last_scan[0] != fk
    if kind == "scan": _last_scan[0] = fk
    shown_done = done if kind in ("scan", "forward", "hold") else np.zeros(len(d), bool)
    hv = height_view(F, j, k, age if kind != "recoat" else np.full(len(d), -1.0), reset)
    if a_ins > 0:
        nlate = len(frames_p) // 2
        put(img, pool_view(len(frames_p) - nlate + i % nlate), IX, IY[0], a_ins); put(img, landing_view(F, shown_done, fk, off_y, half_y), IX, IY[1], a_ins)
        put(img, part_view(layer, i), IX, IY[2], a_ins); put(img, hv, 16, H - IH - 16, a_ins)
        if spot is not None and a_ins > 0.99:
            cv2.line(img, (int(spot[0]), int(spot[1])), (IX, IY[0]), (150, 140, 130), 1, cv2.LINE_AA); cv2.line(img, (int(spot[0]), int(spot[1])), (IX, IY[0] + IH), (150, 140, 130), 1, cv2.LINE_AA)
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, 0, IX - 20, 96 + 92 * a_in], fill=(12, 16, 20, int(150 * a_in)))
    dr.text((30, 18), "A whole part, every model", font=FONT(25, True), fill=(232, 234, 237))
    dr.text((30, 54), "316L bracket, 300 W, 1.0 m/s, 300 layers of 40 µm. Argon flows from the back wall toward the door.", font=FONT(13), fill=(200, 205, 210))
    if a_in > 0.5:
        what = {"recoat": f"layer {layer}: the blade spreads powder", "scan": f"layer {layer}: laser scanning, shown {slow:.0f}× slower",
                "forward": f"fast-forward: layer {layer}", "hold": f"layer {NL}: build complete"}[kind]
        rows = [f"pool {pool['length'] * 1e6:.0f} × {pool['width'] * 1e6:.0f} × {pool['depth'] * 1e6:.0f} µm → {float(z['rate']):,.0f} particles per metre, ejected at {float(z['t_eject']):,.0f} K",
                what, f"track this layer {float(Z['layer_track'][min(layer, NL - 1)]):.2f} m   particle temperature 300 to 3,000 K:"]
        for r_, s_ in enumerate(rows): dr.text((30, 84 + 22 * r_), s_, font=MONO, fill=(255, 180, 84) if r_ == 0 else (232, 234, 237))
        for q_ in range(150):
            c_ = hot(300 + 2700 * q_ / 149)[::-1]; dr.line([(30 + q_, 156), (30 + q_, 164)], fill=tuple(int(x) for x in c_))
    return np.array(im)[..., ::-1]

# ---- results scene: the finished part three ways ----
TURBO_ = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)[:, 0, :].astype(float)
INTER = np.nan_to_num(Z["interlayer"], nan=353.0); REL = Z["released"] * 1e3; UMAG = np.linalg.norm(REL, axis=1) * 1e3       # um
NODE_U = np.zeros((NXg + 1, NYg + 1, NZg + 1)); NODE_U.reshape(-1)[:] = UMAG
VOX_U = NODE_U[:-1, :-1, :-1]
PORES = Z["pores"]; KEYP = PORES[PORES[:, 4] == 1]; KEYP = KEYP[np.random.default_rng(0).choice(len(KEYP), min(len(KEYP), 1500), replace=False)]

FLAW_NOTE = "keyhole term is an assumed rate; lack of fusion: none"

def results_frame(i, n):
    img = np.zeros((H, W, 3), np.uint8); img[:] = (25, 20, 15); az = -62.0 + 50.0 * i / n; PW_ = 400
    def panel(x0, colour, **kw):
        sub = np.zeros((380, PW_, 3), np.uint8); sub[:] = (30, 24, 18); draw_part(sub, GRID, colour, az, scale=0.030 * 330 * 80.0, centre=(PW_ * 0.47, 215), **kw); img[150:530, x0:x0 + PW_] = sub
    tcol = TURBO_[np.clip((INTER - 352.5) / 4.0 * 255, 0, 255).astype(int)]; panel(20, tcol)
    ucol = TURBO_[np.clip(VOX_U / max(UMAG.max(), 1e-9) * 255, 0, 255).astype(int)]; panel(440, ucol, nodes=NODES0 + 40.0 * REL)
    pts = np.vstack([np.column_stack([KEYP[:, 0], KEYP[:, 1], KEYP[:, 2]]) * 1e3, np.column_stack([SITES[:, 0] * 1e3, SITES[:, 1] * 1e3, SITES[:, 3] * LT * 1e3])])
    cols = np.vstack([np.tile([220, 170, 110], (len(KEYP), 1)), np.tile([60, 90, 255], (len(SITES), 1))])
    sub = np.zeros((380, PW_, 3), np.uint8); sub[:] = (30, 24, 18); ghost = sub.copy()
    draw_part(ghost, GRID, np.array([120.0, 114.0, 108.0]), az, scale=0.030 * 330 * 80.0, centre=(PW_ * 0.47, 215)); sub = cv2.addWeighted(ghost, 0.35, sub, 0.65, 0)
    draw_part(sub, np.zeros_like(GRID), np.zeros(3), az, scale=0.030 * 330 * 80.0, centre=(PW_ * 0.47, 215), dots=(pts, cols, np.r_[np.full(len(KEYP), 1), np.full(len(SITES), 1)]))
    img[150:530, 860:860 + PW_] = sub
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    dr.text((30, 24), "The finished part: heat, distortion and flaws", font=FONT(27, True), fill=(232, 234, 237))
    dr.text((30, 64), f"{NL} layers, {REC['scan_length']:.0f} m of track, {REC['build_time'] / 3600:.1f} h of machine time, {float(Z['rate']) * REC['scan_length'] / 1e6:.1f} million spatter particles.", font=FONT(14), fill=(154, 164, 175))
    P = REC["pores"]; D = REC["distortion"]; S_ = REC["spatter"]
    for x0, title, lines in ((20, "Heat build-up", [f"temperature of each layer when the next one starts", f"352.8 to {np.nanmax(Z['interlayer']):.1f} K: almost no build-up (plate at 353 K)", "tier: layer-lumped conduction"]),
                             (440, "Distortion after release", [f"largest movement {D['max_after_release'] * 1e6:.0f} µm, drawn 40× larger", f"{D['max_on_plate'] * 1e6:.0f} µm while on the plate; no recoater contact predicted", "tier: inherent strain, strain value assumed"]),
                             (860, "Flaws", [f"red: {len(SITES):,} spatter particles too large to remelt", f"blue: keyhole pores, relative density {P['relative_density']:.2%}", FLAW_NOTE])):
        dr.text((x0 + 8, 122), title, font=FONT(16, True), fill=(232, 234, 237))
        for r_, l in enumerate(lines): dr.text((x0 + 8, 540 + 24 * r_), l, font=FONT(13), fill=(200, 205, 210) if r_ < 2 else (154, 164, 175))
    for x0, lo, hi in ((20, "352.5 K", "356.5 K"), (440, "0", f"{UMAG.max():.0f} µm")):
        for q_ in range(140):
            c_ = TURBO_[int(q_ / 139 * 255)][::-1]; dr.line([(x0 + 250 + q_, 128), (x0 + 250 + q_, 136)], fill=tuple(int(x) for x in c_))
        dr.text((x0 + 250, 138), lo, font=FONT(10), fill=(154, 164, 175)); dr.text((x0 + 350, 138), hi, font=FONT(10), fill=(154, 164, 175))
    dr.text((30, 640), f"Powder layer (DEM): packing {REC['powder']['packing_fraction']:.2f}, coverage {REC['powder']['coverage']:.2f}.   Melt pool: {pool['depth'] * 1e6:.0f} µm deep, {pool['width'] * 1e6:.0f} µm wide, "
            f"{pool['depth'] * 1e6 / 40:.1f} layers deep and {pool['width'] * 1e6 / 100:.1f} hatches wide: no gaps between tracks.", font=FONT(13), fill=(200, 205, 210))
    dr.text((30, 664), f"Spatter: {S_['fraction_on_plate']:.0%} lands on the plate, {S_['fraction_on_next_layer']:.1%} on the next layer; {S_['state_at_landing']['solid']:.0%} solid at landing.", font=FONT(13), fill=(200, 205, 210))
    return np.array(im)[..., ::-1]

def intro_frames():
    cap = cv2.VideoCapture(intro_path)
    while True:
        ok, fr = cap.read()
        if not ok: break
        im = Image.fromarray(cv2.resize(fr, (W, H))[..., ::-1]); dr = ImageDraw.Draw(im, "RGBA"); dr.rectangle([0, 0, W, 84], fill=(12, 16, 20, 150))
        dr.text((30, 18), "A whole part, every model", font=FONT(25, True), fill=(232, 234, 237))
        dr.text((30, 54), "Generic machine model at EOS M290 size, path-traced. The housing lifts away to show the process chamber.", font=FONT(13), fill=(200, 205, 210))
        yield np.array(im)[..., ::-1]

def card(path, title, lines, seconds):
    im = Image.new("RGB", (W, H), (15, 20, 25)); dr = ImageDraw.Draw(im); dr.text((90, 110), title, font=FONT(38, True), fill=(232, 234, 237))
    for i, l in enumerate(lines): dr.text((90, 200 + 40 * i), l, font=FONT(18), fill=(154, 164, 175) if l.startswith(" ") else (232, 234, 237))
    im.save(path + ".png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", path + ".png", "-vf", f"format=yuv420p,loop=-1:1,trim=duration={seconds}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), path + ".tmp.mp4"], check=True)
    os.replace(path + ".tmp.mp4", path)

if __name__ == "__main__":
    NRES = 14 * FPS
    if len(sys.argv) > 7:
        want = sorted(int(float(s_) * FPS) for s_ in sys.argv[6].split(",") if float(s_) >= 0)
        for i in range(want[-1] + 1 if want else 0):
            fr = frame(i)
            if i in want: cv2.imwrite(sys.argv[7].replace(".png", f"_{i / FPS:.1f}.png"), fr)
        cv2.imwrite(sys.argv[7].replace(".png", "_results.png"), results_frame(NRES // 2, NRES)); sys.exit()
    base = os.path.dirname(os.path.abspath(out)); S_ = REC["spatter"]
    card(f"{base}/p_title.mp4", "A whole part, every model", [
         "One 316L bracket built layer by layer in an EOS M290-size machine, with every OpenLPBF model in the loop:",
         "slicing and scan paths · powder spreading · melt pool · spatter amount, flight, cooling and landing ·",
         "heat build-up · distortion · pores.",
         "The melt-pool solver sets the spatter amount and its temperature; spatter that lands on the part",
         "and is too large to remelt becomes a flaw site in the pore map.",
         " Three layers are shown in slow motion; the rest is fast-forwarded. All 300 layers are in the numbers."], 9.0)
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", f"{base}/p_main.tmp.mp4"], stdin=subprocess.PIPE)
    for fr in intro_frames(): w.stdin.write(fr.tobytes())
    for i in range(int(TOTAL * FPS)): w.stdin.write(frame(i).tobytes())
    for i in range(NRES): last = results_frame(i, NRES); w.stdin.write(last.tobytes())
    w.stdin.close(); w.wait(); os.replace(f"{base}/p_main.tmp.mp4", f"{base}/p_main.mp4")
    card(f"{base}/p_end.mp4", "What stands behind each number", [
         "Melt pool: fitted to measured 316L tracks at this power and speed (one numerical parameter).",
         "Spatter amount, sizes and travel: calibrated to one nickel-alloy experiment, carried over to 316L.",
         f"Spatter on the part: {S_['particles_on_part']:,.0f} particles in the build, {S_['flaw_sites']:,} of them too large to remelt.",
         "Powder layer: discrete-element model; its packing is lower than measured beds at this blade speed.",
         " Assumed, not measured: the inherent strain behind the distortion, and the keyhole-pore rate.",
         " Not modelled: vapour plume, powder entrainment, a three-dimensional gas field, residual stress relief.",
         " Nothing at part scale has been compared with a built part, CT scan or distortion measurement."], 12.0)
    with open(f"{base}/p_list.txt", "w") as f: f.write("file p_title.mp4\nfile p_main.mp4\nfile p_end.mp4\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{base}/p_list.txt", "-c", "copy", out + ".tmp.mp4"], check=True)
    os.replace(out + ".tmp.mp4", out)
