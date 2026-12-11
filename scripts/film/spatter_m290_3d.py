"""3D film of one layer of spatter in an EOS M290-size chamber (calibrated model).

Usage:  python examples/spatter_m290_3d.py fig.png run.npz ;  python scripts/film/spatter_m290_3d.py run.npz out.mp4 [frame_fraction still.png]
The gas field is a 2D solution (along the flow and up) used at every position across the chamber, with a wall jet over the plate.
"""
import math, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SLOW, FOCAL = 1280, 720, 30, 2.5, 1500.0
z = np.load(sys.argv[1]); out = sys.argv[2]
t, pos, T, launch, d = z["t"], z["pos"] * 1e3, z["T"], z["launch"], z["d"] * 1e6
land, tland, Tland, on, part, fs, SAMPLE, PART_X = z["land"] * 1e3, z["tland"], z["Tland"], z["on"], z["part"], z["fs"], int(z["sample"]), float(z["part_x"]) * 1e3
gx, gz, gu, gw, BED = (z["x"] - z["x"][-1] / 2) * 1e3, z["z"] * 1e3, z["u"], z["w"], float(z["bed_speed"])
n = len(d); dt_rec = t[1] - t[0]; t_end = float(launch.max()) + 0.45
LX, LY, LZ, PLATE = 250.0, 175.0, 400.0, 125.0
LTOP = 240.0            # the walls are drawn cut away at this height; the chamber is 400 mm tall
FONT = lambda s, b=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
MONO = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 17)

def hot(Tk):
    """temperature -> BGR, 300 K pale blue to 3000 K pale yellow"""
    stops = np.array([0.0, 0.26, 0.51, 0.8, 1.0]); cols = np.array([[143, 208, 255], [180, 139, 224], [255, 90, 60], [255, 193, 77], [255, 246, 200]], float)
    f = np.clip((np.asarray(Tk, float) - 300.0) / 2700.0, 0, 1)
    rgb = np.stack([np.interp(f, stops, cols[:, k]) for k in range(3)], -1)
    return rgb[..., ::-1]

def camera(frac):
    az = math.radians(205.0 + 50.0 * frac); el = math.radians(27.0); dist = 1050.0; tgt = np.array([-40.0, 0.0, 55.0])
    eye = tgt + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return eye, r, u, f

def project(P, cam):
    eye, r, u, f = cam; q = np.atleast_2d(P) - eye
    zc = q @ f; s = FOCAL / np.maximum(zc, 1.0)
    return np.column_stack([W / 2 + (q @ r) * s, H * 0.55 - (q @ u) * s]), zc

def line(img, a, b, cam, col, th=1):
    p, _ = project(np.array([a, b], float), cam)
    cv2.line(img, tuple(np.round(p[0] * 16).astype(int)), tuple(np.round(p[1] * 16).astype(int)), col, th, cv2.LINE_AA, 4)

def poly(img, pts, cam, col):
    p, _ = project(np.array(pts, float), cam); cv2.fillPoly(img, [np.round(p * 16).astype(np.int32)], col, cv2.LINE_AA, 4)

def gas_velocity(P):
    """mm/s at points in mm: solved 2D field plus the wall jet over the plate, flow toward -x"""
    fx = np.clip((P[:, 0] - gx[0]) / (gx[1] - gx[0]), 0, len(gx) - 1.001); fz = np.clip(P[:, 2] / (gz[1] - gz[0]), 0, len(gz) - 1.001)
    i, k = fx.astype(int), fz.astype(int); a, b = fx - i, fz - k
    def itp(F): return (1 - a) * (1 - b) * F[i, k] + a * (1 - b) * F[i + 1, k] + (1 - a) * b * F[i, k + 1] + a * b * F[i + 1, k + 1]
    # the stored field is along the stream coordinate, which runs from the inlet (+x here) to the outlet
    fxs = np.clip((gx[-1] - P[:, 0]) / (gx[1] - gx[0]), 0, len(gx) - 1.001); i = fxs.astype(int); a = fxs - i
    us, ws = itp(gu), itp(gw)
    fade = np.clip((P[:, 2] - 30.0) / 30.0, 0, 1); jet = BED * np.clip(P[:, 2] / 3.0, 0, 1) ** (1 / 7) * (1 - fade * fade * (3 - 2 * fade))
    return np.column_stack([-np.maximum(us, jet), np.zeros(len(P)), ws]) * 1e3

rng = np.random.default_rng(1)
NT = 320
def seed(k): return np.column_stack([np.full(k, LX - 2.0), rng.uniform(-LY, LY, k), rng.uniform(5.0, 35.0, k)])
tr = np.column_stack([rng.uniform(-LX, LX, NT), rng.uniform(-LY, LY, NT), rng.uniform(3.0, 60.0, NT)])

def hud(now, cam_frac):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    dr.text((36, 26), "One layer of spatter in an EOS M290-size chamber", font=FONT(27, True), fill=(232, 234, 237, 255))
    dr.text((36, 64), "Nickel alloy coupon 25 × 10 mm, 300 W, 250 mm/s. Amount from symbolic regression, sizes and travel calibrated to capture-plate data.",
            font=FONT(14), fill=(154, 164, 175, 255))
    age = now - launch; done = age >= tland; ej = int((age >= 0).sum()); nd = max(int(done.sum()), 1)
    rows = [f"time in the layer     {min(now, launch.max()):5.2f} s  (shown {SLOW:g}× slower)", f"ejected so far        {ej * SAMPLE:>9,}",
            f"landed on the plate   {int((done & on).sum()) * SAMPLE:>9,}  ({(done & on).sum() / nd:.0%})",
            f"landed on the part    {int((done & part).sum()) * SAMPLE:>9,}",
            f"landed partly liquid  {int((done & (fs < 1)).sum()) * SAMPLE:>9,}  (upper bound)"]
    for i, r in enumerate(rows): dr.text((36, 104 + 25 * i), r, font=MONO, fill=(232, 234, 237, 255))
    for i in range(200):
        c = hot(300 + 2700 * i / 199)[::-1]; dr.line([(1010 + i, 668), (1010 + i, 680)], fill=(int(c[0]), int(c[1]), int(c[2]), 255))
    dr.text((1010, 646), "particle temperature, K", font=FONT(13), fill=(154, 164, 175, 255))
    for x, s in ((1010, "300"), (1196, "3,000")): dr.text((x - (18 if s != "300" else 0), 684), s, font=FONT(12), fill=(154, 164, 175, 255))
    dr.text((1010, 596), "each dot stands for\n" + f"{SAMPLE} particles", font=FONT(13), fill=(154, 164, 175, 255))
    return np.array(im)

def frame(i, nfr):
    global tr
    now = i / (SLOW * FPS); cam = camera(i / max(nfr - 1, 1))
    img = np.zeros((H, W, 3), np.uint8); img[:] = (25, 20, 15)
    # floor, plate, part
    poly(img, [[-LX, -LY, 0], [LX, -LY, 0], [LX, LY, 0], [-LX, LY, 0]], cam, (36, 30, 24))
    poly(img, [[-PLATE, -PLATE, 0], [PLATE, -PLATE, 0], [PLATE, PLATE, 0], [-PLATE, PLATE, 0]], cam, (62, 54, 46))
    for g in np.arange(-PLATE, PLATE + 1, 25.0):
        line(img, [g, -PLATE, 0], [g, PLATE, 0], cam, (74, 66, 58)); line(img, [-PLATE, g, 0], [PLATE, g, 0], cam, (74, 66, 58))
    poly(img, [[PART_X - 5, -12.5, 0.3], [PART_X + 5, -12.5, 0.3], [PART_X + 5, 12.5, 0.3], [PART_X - 5, 12.5, 0.3]], cam, (135, 231, 126))
    # inlet nozzle (at +x) and outlet slot (at -x)
    poly(img, [[LX, -LY, 5], [LX, LY, 5], [LX, LY, 35], [LX, -LY, 35]], cam, (150, 110, 60))
    poly(img, [[-LX, -LY, 5], [-LX, LY, 5], [-LX, LY, 60], [-LX, -LY, 60]], cam, (70, 60, 110))
    for a, b in (([-LX, -LY, 0], [-LX, -LY, LTOP]), ([LX, -LY, 0], [LX, -LY, LTOP]), ([LX, LY, 0], [LX, LY, LTOP]), ([-LX, LY, 0], [-LX, LY, LTOP]),
                 ([-LX, -LY, 0], [LX, -LY, 0]), ([LX, -LY, 0], [LX, LY, 0]), ([LX, LY, 0], [-LX, LY, 0]), ([-LX, LY, 0], [-LX, -LY, 0])):
        line(img, a, b, cam, (96, 88, 80))
    # argon tracers: short streaks along the local gas velocity
    v = gas_velocity(tr); step = v / (SLOW * FPS)
    p0, _ = project(tr, cam); p1, _ = project(tr + 0.6 * step, cam)
    sp_ = np.linalg.norm(v, axis=1) / 1e3
    for a, b, s in zip(p0, p1, sp_):
        c = 45 + min(s / BED, 1.0) * 60
        cv2.line(img, tuple(np.round(a * 16).astype(int)), tuple(np.round(b * 16).astype(int)), (int(c), int(c * 0.72), int(c * 0.35)), 1, cv2.LINE_AA, 4)
    tr = tr + step
    dead = (tr[:, 0] < -LX) | (tr[:, 2] < 0.5) | (tr[:, 2] > LZ) | (rng.random(NT) < 0.004)
    tr[dead] = seed(int(dead.sum()))
    # landed particles
    age = now - launch; done = age >= tland
    if done.any():
        L3 = np.column_stack([np.clip(land[done, 0], -LX, LX), np.clip(land[done, 1], -LY, LY), np.full(int(done.sum()), 0.5)])
        p, _ = project(L3, cam); col = hot(Tland[done]); big = d[done] > 63
        pi = np.round(p).astype(int); okp = (pi[:, 0] >= 1) & (pi[:, 0] < W - 2) & (pi[:, 1] >= 1) & (pi[:, 1] < H - 2)
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            img[pi[okp, 1] + oy, pi[okp, 0] + ox] = (0.3 * img[pi[okp, 1] + oy, pi[okp, 0] + ox] + 0.7 * col[okp]).astype(np.uint8)
        for q, c in zip(p[big & okp], col[big & okp]): cv2.circle(img, tuple(np.round(q * 16).astype(int)), 36, tuple(int(x) for x in c), -1, cv2.LINE_AA, 4)
    # laser spot
    if now <= launch.max():
        j = int(np.argmax(np.where(launch <= now, launch, -1.0)))
        q, _ = project(np.array([[z["start"][j, 0] * 1e3, z["start"][j, 1] * 1e3, 1.0]]), cam)
        cv2.circle(img, tuple(np.round(q[0] * 16).astype(int)), 80, (255, 255, 255), -1, cv2.LINE_AA, 4)
        line(img, [z["start"][j, 0] * 1e3, z["start"][j, 1] * 1e3, 1.0], [0.0, 0.0, LZ], cam, (90, 90, 255), 1)
    # particles in flight, far to near, with a glow
    air = (age >= 0) & (age < tland); j = np.nonzero(air)[0]
    if j.size:
        kk = np.clip(np.round(age[j] / dt_rec).astype(int), 0, len(t) - 1); inside = (pos[kk, j, 0] > -LX) & (np.abs(pos[kk, j, 1]) < LY); j = j[inside]
    glow = np.zeros((H // 4, W // 4, 3), np.uint8)
    if j.size:
        k = np.clip(np.round(age[j] / dt_rec).astype(int), 0, len(t) - 1)
        P = pos[k, j]; p, zc = project(P, cam); col = hot(T[k, j]); o = np.argsort(-zc)
        rad = np.clip(d[j] / 22.0, 1.2, 7.0) * FOCAL / zc
        for a in o:
            c = tuple(int(x) for x in col[a])
            cv2.circle(img, tuple(np.round(p[a] * 16).astype(int)), int(max(rad[a], 1.0) * 16), c, -1, cv2.LINE_AA, 4)
            if T[k[a], j[a]] > 900: cv2.circle(glow, tuple(np.round(p[a] / 4 * 16).astype(int)), int(max(rad[a], 1.5) * 9), c, -1, cv2.LINE_AA, 4)
    img = cv2.add(img, cv2.resize(cv2.GaussianBlur(glow, (0, 0), 2.2), (W, H), interpolation=cv2.INTER_LINEAR))
    # labels in the scene
    h = hud(now, 0)
    lab = Image.fromarray(h); dr = ImageDraw.Draw(lab)
    for text, P3, colr in (("argon in", [LX, LY, 60], (120, 170, 220, 255)), ("argon out", [-LX, LY, 85], (190, 160, 200, 255)), ("build plate", [-PLATE, -PLATE, 0], (170, 170, 170, 255)),
                           ("part", [PART_X + 8, 14, 0], (126, 231, 135, 255))):
        q, _ = project(np.array([P3], float), cam); dr.text((float(q[0, 0]) + 6, float(q[0, 1]) - 18), text, font=FONT(13), fill=colr)
    h = np.array(lab); a = h[..., 3:4].astype(np.float32) / 255.0
    return (img * (1 - a) + h[..., 2::-1] * a).astype(np.uint8)

def card(path, title, lines, seconds):
    im = Image.new("RGB", (W, H), (15, 20, 25)); dr = ImageDraw.Draw(im)
    dr.text((90, 150), title, font=FONT(40, True), fill=(232, 234, 237))
    for i, l in enumerate(lines): dr.text((90, 250 + 44 * i), l, font=FONT(19), fill=(154, 164, 175) if l.startswith(" ") else (232, 234, 237))
    im.save(path + ".png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", path + ".png", "-vf", f"format=yuv420p,loop=-1:1,trim=duration={seconds}",
                    "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS), path + ".tmp.mp4"], check=True)
    os.replace(path + ".tmp.mp4", path)

if __name__ == "__main__":
    nfr = int(t_end * SLOW * FPS)
    if len(sys.argv) > 4:
        fi = int(float(sys.argv[3]) * (nfr - 1))
        for _ in range(40): frame(0, nfr)                      # let the tracers settle
        cv2.imwrite(sys.argv[4], frame(fi, nfr)); sys.exit()
    base = os.path.dirname(os.path.abspath(out)); ok = z["ok"]
    r = np.hypot(land[:, 0] - PART_X, land[:, 1])
    card(f"{base}/m3_title.mp4", "Spatter in the chamber, calibrated", [
         "How much: symbolic-regression spatter volume (Ajenifujah & Barati Farimani), with the ejection efficiency",
         "fitted so the ejected volume equals what a capture plate collected (O'Brien, Weaver, Singh, Beuth 2026).",
         "Sizes: log-normal fitted to the 292,167 captured particles. Speeds and angles: O'Brien, Singh, Beuth 2025.",
         "Gas: solved argon flow plus a wall jet over the plate; jet speed and agglomerate drag fitted to travel distance.",
         "Temperature: lumped-capacitance cooling in flight.",
         " The gas field is two-dimensional, used at every position across the chamber. Particle motion is three-dimensional."], 8.0)
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", f"{base}/m3_main.tmp.mp4"], stdin=subprocess.PIPE)
    for _ in range(40): frame(0, nfr)
    for i in range(nfr): last = frame(i, nfr); w.stdin.write(last.tobytes())
    for _ in range(2 * FPS): w.stdin.write(last.tobytes())
    w.stdin.close(); w.wait(); os.replace(f"{base}/m3_main.tmp.mp4", f"{base}/m3_main.mp4")
    card(f"{base}/m3_end.mp4", "What this run gives", [
         f"{n * SAMPLE:,} particles in the layer; {on.mean():.0%} land on the plate, {part.mean():.1%} back on the part.",
         f"{np.mean(ok & (land[:, 0] - PART_X < -5)):.0%} land downstream; the rest are carried past the plate toward the outlet.",
         f"Median travel {np.median(r[ok]):.0f} mm. Measured: most land downstream, up to 150 mm away.",
         f"If every particle left molten: {np.mean(fs[ok] < 1):.1%} land partly liquid, {np.mean(fs[ok & (d > 100)] < 1):.0%} of those above 100 µm.",
         " The fit ended at the top of both published ranges (3 m/s jet, 10× drag), which points to missing physics.",
         " Travel-distance mismatch after fitting: 12 % for all sizes, 26 % for particles above 200 µm.",
         " Not modelled: vapour plume, powder entrainment, walls and ceiling, a three-dimensional gas field."], 12.0)
    with open(f"{base}/m3_list.txt", "w") as f: f.write("file m3_title.mp4\nfile m3_main.mp4\nfile m3_end.mp4\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{base}/m3_list.txt", "-c", "copy", out + ".tmp.mp4"], check=True)
    os.replace(out + ".tmp.mp4", out)
