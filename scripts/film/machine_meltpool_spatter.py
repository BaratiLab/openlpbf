"""Film: path-traced machine, melt pool and spatter in one scene, with three inset windows.

Usage:
  python examples/machine_meltpool_spatter.py DIR
  python scripts/film/machine_meltpool_spatter.py DIR backdrop.png camera.json intro.mp4 out.mp4 [seconds[,seconds] still.png]
DIR holds chain.npz and pool.pkl. backdrop.png (2560 x 1440) and camera.json come from one Cycles frame of
scripts/render/blender_film.py at the end of its fly-in; intro.mp4 is that film's first 5.5 s. The spatter is drawn over the
backdrop with the same camera. The gas field is a 2D solution used across the chamber, with a wall jet over the plate.
"""
import json, math, os, pickle, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SLOW = 1280, 720, 30, 6.0
T_ZOOM, T_START = 3.0, 2.0
src, backdrop_path, cam_path, intro_path, out = sys.argv[1:6]
z = np.load(f"{src}/chain.npz"); pool = pickle.load(open(f"{src}/pool.pkl", "rb"))
t, pos, T, launch, d = z["t"], z["pos"] * 1e3, z["T"], z["launch"], z["d"] * 1e6
land, tland, Tland, on, part, fs, SAMPLE, BED = z["land"] * 1e3, z["tland"], z["Tland"], z["on"], z["part"], z["fs"], int(z["sample"]), float(z["bed_speed"])
gx, gz, gu, gw = (z["x"] - z["x"][-1] / 2) * 1e3, z["z"] * 1e3, z["u"], z["w"]
n = len(d); dt_rec = t[1] - t[0]; LAYER = float(launch.max()); SIDE = float(z["side"]) * 1e3; TM = float(pool["melting"])
ZMAX = pos[:, :, 2].max(0)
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

# ---- insets 2 and 3 share the horizontal axis: distance along the gas flow, door on the left ----
PL, PWD, X_LO, X_HI = 36, 340, -300.0, 60.0
SX = PWD / (X_HI - X_LO)
xpix = lambda xs: PL + (np.asarray(xs) - X_LO) * SX
trail = np.zeros((IH, IW), np.float32)

def state_of(frac):
    return np.where(frac >= 1.0, 0, np.where(frac <= 0.0, 2, 1))          # 0 solid, 1 partly solid, 2 molten

def landing_view(done):
    top, hp = 36, int(180 * SX); ypix = lambda ys: top + hp / 2 - np.asarray(ys) * SX
    im = Image.new("RGB", (IW, IH), (18, 24, 30)); dr = ImageDraw.Draw(im)
    dr.rectangle([PL, top, PL + PWD, top + hp], fill=(26, 33, 41), outline=(70, 80, 90))
    dr.rectangle([xpix(-125), ypix(90), xpix(60), ypix(-90)], fill=(40, 48, 58))
    dr.line([(xpix(-125), top), (xpix(-125), top + hp)], fill=(110, 120, 130)); dr.text((xpix(-125) + 3, top + 2), "plate", font=FONT(9), fill=(130, 140, 150))
    dr.rectangle([xpix(-SIDE / 2), ypix(SIDE / 2), xpix(SIDE / 2), ypix(-SIDE / 2)], outline=(126, 231, 135))
    dr.text((xpix(-SIDE / 2) - 2, ypix(SIDE / 2) - 12), "part", font=FONT(9), fill=(126, 231, 135))
    arr = np.array(im); st = state_of(fs)
    for code, name, rad in ((0, "solid", 1), (1, "partly", 2), (2, "molten", 3)):
        sel = done & (st == code) & (land[:, 0] > X_LO) & (land[:, 0] < X_HI) & (np.abs(land[:, 1]) < 90)
        xs_, ys_ = np.round(xpix(land[sel, 0])).astype(int), np.round(ypix(land[sel, 1])).astype(int)
        if code == 0: arr[ys_, xs_] = STATE_RGB[name]
        else:
            for a, b in zip(xs_, ys_): cv2.circle(arr, (int(a), int(b)), rad, STATE_RGB[name], -1, cv2.LINE_AA)
    im = Image.fromarray(arr); dr = ImageDraw.Draw(im)
    dr.text((10, 6), "2  Where they land, and in what state", font=FONT(13, True), fill=(232, 234, 237))
    dr.text((IW - 92, 22), "← argon flow", font=FONT(10), fill=(120, 170, 220))
    xq = 10
    for code, name, label in ((0, "solid", "solid"), (1, "partly", "partly solid"), (2, "molten", "molten")):
        cnt = int((done & (st == code)).sum()) * SAMPLE
        dr.ellipse([xq, IH - 15, xq + 7, IH - 8], fill=STATE_RGB[name]); txt = f"{label} {cnt:,}"
        dr.text((xq + 11, IH - 18), txt, font=FONT(10), fill=(200, 205, 210)); xq += 22 + int(dr.textlength(txt, font=FONT(10)))
    dr.text((PL, 22), "door", font=FONT(9), fill=(130, 140, 150)); dr.text((PL + PWD - 46, 22 + 0 * 1), "", font=FONT(9), fill=(130, 140, 150))
    return np.array(im)[..., ::-1]

def height_view(j, k, age):
    global trail
    top, hp, zmax = 34, 142, 80.0; zpix = lambda zs: top + hp - np.asarray(zs) / zmax * hp
    if j.size:
        xs_, zs_ = np.round(xpix(pos[k, j, 0])).astype(int), np.round(zpix(pos[k, j, 2])).astype(int)
        okp = (xs_ > PL) & (xs_ < PL + PWD) & (zs_ > top) & (zs_ < top + hp); np.add.at(trail, (zs_[okp], xs_[okp]), 0.10)
    im = Image.new("RGB", (IW, IH), (18, 24, 30)); dr = ImageDraw.Draw(im)
    dr.rectangle([PL, top, PL + PWD, top + hp], fill=(26, 33, 41), outline=(70, 80, 90))
    dr.rectangle([PL + 1, zpix(30), PL + PWD - 1, top + hp - 1], fill=(30, 44, 60))
    for zt in (0, 25, 50, 75):
        dr.line([(PL - 3, zpix(zt)), (PL, zpix(zt))], fill=(110, 120, 130)); dr.text((PL - 22 if zt else PL - 12, zpix(zt) - 6), f"{zt}", font=FONT(9), fill=(130, 140, 150))
    dr.text((4, top + hp // 2 - 30), "mm", font=FONT(9), fill=(130, 140, 150))
    arr = np.array(im).astype(np.float32); g = np.clip(trail, 0, 1)[..., None]
    arr = arr * (1 - 0.75 * g) + np.array([120.0, 150.0, 190.0]) * 0.75 * g; arr = arr.astype(np.uint8)
    if j.size:
        st = np.where(T[k, j] > TM + 0.5, 2, np.where(T[k, j] < TM - 0.5, 0, 1))
        for code, name, rad in ((0, "solid", 1), (1, "partly", 2), (2, "molten", 2)):
            s_ = st == code
            for a, b in zip(xpix(pos[k[s_], j[s_], 0]), zpix(pos[k[s_], j[s_], 2])):
                if PL < a < PL + PWD and top < b < top + hp: cv2.circle(arr, (int(a), int(b)), rad, STATE_RGB[name], -1, cv2.LINE_AA)
    out_ = age >= 0
    im = Image.fromarray(arr); dr = ImageDraw.Draw(im)
    if out_.sum() > 20:
        zm = ZMAX[out_]; hist, edges = np.histogram(zm, bins=13, range=(0, zmax)); hist = hist / hist.max()
        for a in range(13):
            dr.rectangle([PL + PWD - 1 - 60 * hist[a], zpix(edges[a + 1]) + 1, PL + PWD - 1, zpix(edges[a]) - 1], fill=(255, 180, 84))
        dr.text((PL + PWD - 96, top + 3), "share by peak height", font=FONT(9), fill=(255, 180, 84))
        dr.text((10, IH - 18), f"peak height: half below {np.median(zm):.0f} mm, 95 % below {np.percentile(zm, 95):.0f} mm, highest {zm.max():.0f} mm", font=FONT(10), fill=(200, 205, 210))
    dr.text((10, 6), "3  How high they fly (side view)", font=FONT(13, True), fill=(232, 234, 237))
    dr.text((PL + 4, zpix(30) + 2), "fast gas layer (3 m/s)", font=FONT(9), fill=(120, 170, 220))
    return np.array(im)[..., ::-1]

def put(img, ins, y0, alpha):
    roi = img[y0:y0 + IH, IX:IX + IW]; img[y0:y0 + IH, IX:IX + IW] = cv2.addWeighted(ins, alpha, roi, 1 - alpha, 0)
    if alpha > 0.6: cv2.rectangle(img, (IX, y0), (IX + IW, y0 + IH), (120, 110, 100), 1, cv2.LINE_AA)

def frame(i):
    global tr
    now = i / FPS; v = view(now); s, c, tgt = v; a_in = smooth(now / T_ZOOM)
    clock = (now - T_START) / SLOW
    M = np.array([[s / BS, 0, tgt[0] - c[0] * s], [0, s / BS, tgt[1] - c[1] * s]])
    img = cv2.warpAffine(BACK, M, (W, H), flags=cv2.INTER_AREA if s < 1.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = (img.astype(np.float32) * (1.0 - 0.6 * a_in)).astype(np.uint8)              # dim the lights so cold particles show
    q, _ = project(to_machine(np.array([[-SIDE / 2, -SIDE / 2, 0.6], [SIDE / 2, -SIDE / 2, 0.6], [SIDE / 2, SIDE / 2, 0.6], [-SIDE / 2, SIDE / 2, 0.6]])), v)
    lay = img.copy(); cv2.fillConvexPoly(lay, np.round(q * 16).astype(np.int32), (30, 30, 30), cv2.LINE_AA, 4); img = cv2.addWeighted(lay, 0.5 * a_in, img, 1 - 0.5 * a_in, 0)
    cv2.polylines(img, [np.round(q * 16).astype(np.int32)], True, (135, 231, 126), 1, cv2.LINE_AA, 4)
    vel = gas_velocity(tr); step = vel / (SLOW * FPS)
    p0, _ = project(to_machine(tr), v); p1, _ = project(to_machine(tr + 0.8 * step), v)
    for a, b, sp_ in zip(p0, p1, np.linalg.norm(vel, axis=1) / 1e3):
        cc = (80 + min(sp_ / BED, 1.0) * 120) * a_in
        cv2.line(img, tuple(np.round(a * 16).astype(int)), tuple(np.round(b * 16).astype(int)), (int(cc), int(cc * 0.75), int(cc * 0.4)), 1, cv2.LINE_AA, 4)
    tr = tr + step
    dead = (tr[:, 0] < -298) | (tr[:, 2] < 0.5) | (tr[:, 2] > 480) | (rng.random(NT) < 0.004); tr[dead] = seed(int(dead.sum()))
    age = clock - launch; done = age >= tland
    if done.any():
        L3 = to_machine(np.column_stack([np.clip(land[done, 0], -299, 299), np.clip(land[done, 1], -435, 555), np.full(int(done.sum()), 0.8)]))
        p, _ = project(L3, v); col = hot(Tland[done]); hotl = fs[done] < 1
        pi = np.round(p).astype(int); okp = (pi[:, 0] >= 1) & (pi[:, 0] < W - 2) & (pi[:, 1] >= 1) & (pi[:, 1] < H - 2)
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            img[pi[okp, 1] + oy, pi[okp, 0] + ox] = (0.25 * img[pi[okp, 1] + oy, pi[okp, 0] + ox] + 0.75 * col[okp]).astype(np.uint8)
        for q_, c_ in zip(p[hotl & okp], col[hotl & okp]): cv2.circle(img, tuple(np.round(q_ * 16).astype(int)), 40, tuple(int(x) for x in c_), -1, cv2.LINE_AA, 4)
    spot = None
    if 0 <= clock <= LAYER:
        j0 = int(np.argmax(np.where(launch <= clock, launch, -1.0)))
        q, _ = project(to_machine(np.array([[z["start"][j0, 0] * 1e3, z["start"][j0, 1] * 1e3, 1.0]])), v); spot = q[0]
        q2, _ = project(np.array([[C[0], C[1], 1500.0]]), v)
        cv2.line(img, tuple(np.round(q[0] * 16).astype(int)), tuple(np.round(q2[0] * 16).astype(int)), (90, 90, 255), 1, cv2.LINE_AA, 4)
        cv2.circle(img, tuple(np.round(q[0] * 16).astype(int)), 70, (255, 255, 255), -1, cv2.LINE_AA, 4)
    air = (age >= 0) & (age < tland); j = np.nonzero(air)[0]; k = np.clip(np.round(age[j] / dt_rec).astype(int), 0, len(t) - 1)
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
    hv = height_view(j, k, age)
    if a_ins > 0:
        nlate = len(frames_p) // 2
        put(img, pool_view(len(frames_p) - nlate + i % nlate), IY[0], a_ins); put(img, landing_view(done), IY[1], a_ins); put(img, hv, IY[2], a_ins)
        if spot is not None and a_ins > 0.99:
            cv2.line(img, (int(spot[0]), int(spot[1])), (IX, IY[0]), (150, 140, 130), 1, cv2.LINE_AA); cv2.line(img, (int(spot[0]), int(spot[1])), (IX, IY[0] + IH), (150, 140, 130), 1, cv2.LINE_AA)
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im, "RGBA")
    dr.rectangle([0, 0, IX - 20, 96 + 110 * a_in], fill=(12, 16, 20, int(150 * a_in)))
    dr.text((30, 18), "Machine, melt pool and spatter in one chain", font=FONT(25, True), fill=(232, 234, 237))
    dr.text((30, 54), "316L, 300 W, 1.0 m/s, one 20 × 20 mm layer. Argon flows from the back wall toward the door.", font=FONT(13), fill=(200, 205, 210))
    if a_in > 0.5:
        ej = int((age >= 0).sum())
        rows = [f"pool {pool['length'] * 1e6:.0f} × {pool['width'] * 1e6:.0f} × {pool['depth'] * 1e6:.0f} µm → spatter volume {float(z['volume']) * 1e18:,.0f} µm³",
                f"→ {float(z['rate']):,.0f} particles per metre of track, ejected at {float(z['t_eject']):,.0f} K",
                f"time in the layer {min(max(clock, 0), LAYER):5.2f} s (shown {SLOW:g}× slower)   ejected {ej * SAMPLE:,}"]
        for r_, s_ in enumerate(rows): dr.text((30, 84 + 22 * r_), s_, font=MONO, fill=(255, 180, 84) if r_ < 2 else (232, 234, 237))
        for q_ in range(160):
            c_ = hot(300 + 2700 * q_ / 159)[::-1]; dr.line([(30 + q_, 172), (30 + q_, 180)], fill=tuple(int(x) for x in c_))
        dr.text((198, 168), f"particle temperature, 300 to 3,000 K. One dot is {SAMPLE} particles.", font=FONT(11), fill=(200, 205, 210))
    return np.array(im)[..., ::-1]

def intro_frames():
    cap = cv2.VideoCapture(intro_path)
    while True:
        ok, fr = cap.read()
        if not ok: break
        im = Image.fromarray(cv2.resize(fr, (W, H))[..., ::-1]); dr = ImageDraw.Draw(im, "RGBA")
        dr.rectangle([0, 0, W, 84], fill=(12, 16, 20, 150))
        dr.text((30, 18), "Machine, melt pool and spatter in one chain", font=FONT(25, True), fill=(232, 234, 237))
        dr.text((30, 54), "Generic machine model at EOS M290 size, path-traced. The housing lifts away to show the process chamber.", font=FONT(13), fill=(200, 205, 210))
        yield np.array(im)[..., ::-1]

def card(path, title, lines, seconds):
    im = Image.new("RGB", (W, H), (15, 20, 25)); dr = ImageDraw.Draw(im)
    dr.text((90, 130), title, font=FONT(38, True), fill=(232, 234, 237))
    for i, l in enumerate(lines): dr.text((90, 225 + 42 * i), l, font=FONT(18), fill=(154, 164, 175) if l.startswith(" ") else (232, 234, 237))
    im.save(path + ".png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", path + ".png", "-vf", f"format=yuv420p,loop=-1:1,trim=duration={seconds}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), path + ".tmp.mp4"], check=True)
    os.replace(path + ".tmp.mp4", path)

if __name__ == "__main__":
    total = T_START + (LAYER + 0.5) * SLOW
    if len(sys.argv) > 7:
        want = sorted(int(float(s) * FPS) for s in sys.argv[6].split(","))
        for i in range(want[-1] + 1):
            fr = frame(i)
            if i in want: cv2.imwrite(sys.argv[7].replace(".png", f"_{i / FPS:.1f}.png"), fr)
        sys.exit()
    base = os.path.dirname(os.path.abspath(out)); ok = z["ok"]; r = np.hypot(land[:, 0], land[:, 1]); st = state_of(fs)
    card(f"{base}/c_title.mp4", "Machine, melt pool and spatter", [
         "Three models of OpenLPBF linked in one chain, for 316L at 300 W and 1.0 m/s:",
         "1. Melt pool: the moving free-surface solver gives the pool's size and surface temperature.",
         "2. Spatter amount: the symbolic-regression equation turns the pool size into a spatter volume.",
         "3. Chamber: particles fly through the argon flow of an M290-size machine, cool, and land.",
         " Three windows follow the pool, the landing sites with each particle's state, and how high the particles fly.",
         " The machine is a generic model at the real machine's size. The views run at different slow-motion rates."], 8.0)
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", f"{base}/c_main.tmp.mp4"], stdin=subprocess.PIPE)
    for fr in intro_frames(): w.stdin.write(fr.tobytes())
    for i in range(int(total * FPS)): last = frame(i); w.stdin.write(last.tobytes())
    for _ in range(3 * FPS): w.stdin.write(last.tobytes())
    w.stdin.close(); w.wait(); os.replace(f"{base}/c_main.tmp.mp4", f"{base}/c_main.mp4")
    card(f"{base}/c_end.mp4", "What the three windows show", [
         f"Landing: {on.mean():.0%} on the plate, {part.mean():.1%} back on the part, median travel {np.median(r[ok]):.0f} mm toward the door.",
         f"State at landing: {np.mean(st[ok] == 0):.1%} solid, {np.mean(st[ok] == 1):.1%} partly solid, {np.mean(st[ok] == 2):.1%} molten.",
         f"Of particles above 100 µm, {np.mean(st[ok & (d > 100)] > 0):.0%} land at least partly liquid.",
         f"Height: half peak below {np.median(ZMAX):.0f} mm, 95 % below {np.percentile(ZMAX, 95):.0f} mm, highest {ZMAX.max():.0f} mm; the chamber is 500 mm tall.",
         " Carried over from a nickel-alloy experiment, not validated for 316L: ejection efficiency, particle sizes,",
         " speeds and angles, the 3 m/s gas layer over the plate, and the drag on large particles.",
         " Not modelled: vapour plume, powder entrainment, a three-dimensional gas field, the recoater's wake."], 12.0)
    with open(f"{base}/c_list.txt", "w") as f: f.write("file c_title.mp4\nfile c_main.mp4\nfile c_end.mp4\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{base}/c_list.txt", "-c", "copy", out + ".tmp.mp4"], check=True)
    os.replace(out + ".tmp.mp4", out)
