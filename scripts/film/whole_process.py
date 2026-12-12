"""OpenLPBF film in the layout of the OpenWAAM "whole process" film: numbered steps with a caption bar.

Usage: python scripts/film/whole_process.py DIR backdrop.png camera.json intro.mp4 shown.pkl out.mp4 [seconds,... still.png]
DIR, backdrop, camera and intro are those of scripts/film/full_part.py, whose build scene is reused here.
shown.pkl: pore draws for nine (alloy, power, speed) sets, {(alloy, W, m/s): {xyz (mm), kind, porosity (%), regime}}.
Reads docs/demo/defect_maps.json and the figures in docs/validation.
"""
import importlib.util, json, os, pickle, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
argv = sys.argv[:]; shown_path, out = argv[5], argv[6]
sys.argv = [argv[0]] + argv[1:5] + [out]
spec = importlib.util.spec_from_file_location("full_part_film", os.path.join(HERE, "full_part.py")); fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
W, H, FPS, FONT = fp.W, fp.H, fp.FPS, fp.FONT
CH = 640; BG = (30, 24, 18)                                           # content height; background (BGR)
CAL_JSON = os.path.join(ROOT, "docs/demo/defect_maps_calibrated.json"); CALIBRATED = os.path.exists(CAL_JSON)
SHOWN = pickle.load(open(shown_path, "rb")); DM = json.load(open(CAL_JSON if CALIBRATED else os.path.join(ROOT, "docs/demo/defect_maps.json")))
NAME = {"lack_of_fusion": "lack of fusion", "desirable": "dense (below 0.2 %)" if CALIBRATED else "desirable", "keyhole": "keyhole"}
if CALIBRATED:                                                        # the finished part's flaws from the CT-fitted pore model
    import trimesh, openlpbf as ol
    from openlpbf.pores import TI64_LUO2023
    _f = trimesh.creation.box(extents=(24, 10, 4)); _f.apply_translation((12, 5, 2)); _u = trimesh.creation.box(extents=(4, 10, 8)); _u.apply_translation((2, 5, 8))
    _b = ol.Build("eos_m290", "316L", ol.ProcessParams(power=300.0, speed=1.0, hatch_spacing=100e-6, layer_thickness=40e-6)).from_mesh(trimesh.util.concatenate([_f, _u]))
    _pm = _b.pore_map(pitch=1e-3, seed=1, calibration=TI64_LUO2023); _k = _pm.pores[_pm.pores[:, 4] == 1]
    fp.KEYP = _k[np.random.default_rng(0).choice(len(_k), min(len(_k), 1500), replace=False)]; fp.KEYP[:, :3] -= np.asarray(_pm.origin)
    fp.REC["pores"]["relative_density"] = float(_pm.relative_density); fp.FLAW_NOTE = "pore model fitted to Ti-6Al-4V CT data, applied to 316L"
REC, GRID = fp.REC, fp.GRID
WHITE, GREY, ORANGE = (232, 234, 237), (154, 164, 175), (255, 140, 66)
REG_RGB = {"lack_of_fusion": (76, 120, 168), "desirable": (89, 161, 79), "keyhole": (225, 87, 89)}
KIND_BGR = {0: (230, 150, 80), 1: (70, 80, 240), 2: (60, 200, 255)}

def compose(content, title, sub, note=None, fit=False):
    """content (BGR) above the caption bar; ``fit`` scales a full 1280 x 720 frame into the content area"""
    img = np.zeros((H, W, 3), np.uint8); img[:] = BG
    if fit:
        cw = int(round(CH * content.shape[1] / content.shape[0])); x0 = (W - cw) // 2
        img[:CH, x0:x0 + cw] = cv2.resize(content, (cw, CH), interpolation=cv2.INTER_AREA)
    else:
        img[:CH] = content
    img[CH:] = (22, 17, 13)
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    dr.text((24, CH + 12), title, font=FONT(20, True), fill=WHITE); dr.text((24, CH + 44), sub, font=FONT(13), fill=GREY)
    if note: dr.text((W - 24 - dr.textlength(note, font=FONT(12)), CH + 45), note, font=FONT(12), fill=ORANGE)
    return np.array(im)[..., ::-1]

def blank(): a = np.zeros((CH, W, 3), np.uint8); a[:] = BG; return a

def text(img, items):
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    for xy, s, size, bold, col in items: dr.text(xy, s, font=FONT(size, bold), fill=col)
    return np.array(im)[..., ::-1]

def part_with_dots(w, h, az, entry=None, colour=(150.0, 142.0, 135.0), ghost=0.38, grid=None, scale=0.030 * 330 * 80.0):
    sub = np.zeros((h, w, 3), np.uint8); sub[:] = BG; g = sub.copy(); grid = GRID if grid is None else grid
    fp.draw_part(g, grid, np.array(colour), az, scale=scale, centre=(w * 0.47, h * 0.56))
    if entry is None: return g
    sub = cv2.addWeighted(g, ghost, sub, 1 - ghost, 0)
    if len(entry["xyz"]):
        cols = np.array([KIND_BGR[int(k)] for k in entry["kind"]])
        fp.draw_part(sub, np.zeros_like(GRID), np.zeros(3), az, scale=scale, centre=(w * 0.47, h * 0.56), dots=(entry["xyz"].astype(float), cols, np.full(len(cols), 1)))
    return sub

LOGO = Image.open(os.path.join(ROOT, "docs/logo/openlpbf_logo_dark.png")).convert("RGBA")

def s_title(seconds=3.5):
    im = Image.new("RGBA", (W, H), tuple(BG[::-1]) + (255,)); lg = LOGO.resize((760, int(760 * LOGO.size[1] / LOGO.size[0])), Image.LANCZOS)
    im.alpha_composite(lg, ((W - 760) // 2, 210)); dr = ImageDraw.Draw(im)
    t = "Laser powder bed fusion, simulated from the machine to the pores"; dr.text(((W - dr.textlength(t, font=FONT(20))) / 2, 450), t, font=FONT(20), fill=GREY)
    fr = np.array(im.convert("RGB"))[..., ::-1]; n = int(seconds * FPS)
    for i in range(n): yield (fr * min(1.0, (i + 1) / 12, (n - i) / 10)).astype(np.uint8)

# ---- step 1: the machine ----
def s_machine():
    cap = cv2.VideoCapture(argv[4])
    while True:
        ok, fr = cap.read()
        if not ok: break
        yield compose(cv2.resize(fr, (W, H)), "Step 1. The machine", "A generic machine at EOS M290 size, path-traced. The housing lifts away to show the process chamber, recoater and gas inlet.", fit=True)

# ---- step 2: the part, sliced ----
def s_slice(n=7 * FPS):
    keys = fp.KEYS
    for i in range(n):
        u = i / n; img = blank(); layer = int(1 + (fp.NL - 1) * fp.smooth(min(u / 0.8, 1.0)))
        g = GRID.copy(); g[:, :, min(int(layer * fp.LT * 1e3 / fp.PITCH) + 1, GRID.shape[2]):] = False
        img[40:600, 40:600] = part_with_dots(560, 560, -62 + 30 * u, grid=g, scale=0.030 * 430 * 80.0)
        k = keys[min(int(u * len(keys)), len(keys) - 1)]; F = fp.FEAT[k]; uk = (u * len(keys)) % 1.0
        x0, y0, sc = 950, 340, 24.0; nv = int(len(F["starts"]) * min(uk / 0.75, 1.0))
        S, E = F["starts"][:nv] * 1e3, F["ends"][:nv] * 1e3
        for a in range(0, nv):
            cv2.line(img, (int((x0 + S[a, 1] * sc) * 16), int((y0 - S[a, 0] * sc) * 16)), (int((x0 + E[a, 1] * sc) * 16), int((y0 - E[a, 0] * sc) * 16)), (200, 190, 60), 1, cv2.LINE_AA, 4)
        yield compose(text(img, [((660, 60), f"layer {k} of {fp.NL}: scan vectors", 15, True, WHITE), ((660, 84), "hatch 100 µm, rotated 67° every layer, one contour", 12, False, GREY),
                                 ((660, 104), f"{REC['scan_length']:.0f} m of track in {fp.NL} layers of 40 µm", 12, False, ORANGE), ((60, 60), f"slicing: layer {layer} of {fp.NL}", 15, True, WHITE)]),
                      "Step 2. The part, sliced into layers and scan vectors", "A 24 × 10 × 12 mm bracket. Every layer becomes a contour and a set of hatch vectors the laser follows.")

# ---- step 3: the build ----
def s_build():
    for i in range(int(fp.TOTAL * FPS)):
        yield compose(fp.frame(i), "Step 3. The build, layer by layer, in 316L", "Recoater, laser, melt-pool flow, and spatter flying and cooling in the argon stream. 300 W, 1.0 m/s.", "three layers in slow motion", fit=True)

# ---- step 4: the finished part ----
def s_results(n=9 * FPS):
    for i in range(n):
        yield compose(fp.results_frame(i, n), "Step 4. The finished part: heat build-up, distortion, flaws", "Part-scale models on the voxel grid. Distortion uses an assumed inherent strain; pores come from the CT-fitted model." if CALIBRATED else "Part-scale models on the voxel grid.", fit=True)

# ---- step 5: laser parameters against defects ----
PW = sorted({r["power_W"] for r in DM["316L"]["grid"]}); SP = sorted({r["speed_m_s"] for r in DM["316L"]["grid"]})
MAGMA = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_MAGMA)[:, 0, :]
def process_map(img, alloy, x0, y0, cw, chh, reveal=1.0, marks=(), xlabel=True):
    rows = DM[alloy]["grid"]; im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    for n_, r in enumerate(sorted(rows, key=lambda r: (r["speed_m_s"] / r["power_W"]))):
        if n_ > reveal * len(rows): break
        i, j = PW.index(r["power_W"]), SP.index(r["speed_m_s"]); f = np.clip((np.log10(max(r["porosity_pct"], 1e-3)) + 3) / (np.log10(50) + 3), 0, 1)
        c = MAGMA[int(255 * (1 - f))][::-1]; x, y = x0 + j * cw, y0 + (len(PW) - 1 - i) * chh
        dr.rectangle([x, y, x + cw - 2, y + chh - 2], fill=tuple(int(v) for v in c))
        dr.rectangle([x + cw / 2 - 6, y + chh / 2 - 6, x + cw / 2 + 4, y + chh / 2 + 4], fill=REG_RGB[r["regime"]], outline=(255, 255, 255))
    for (P, v) in marks:
        x, y = x0 + SP.index(v) * cw + cw / 2 - 1, y0 + (len(PW) - 1 - PW.index(P)) * chh + chh / 2 - 1
        dr.ellipse([x - 17, y - 17, x + 17, y + 17], outline=(255, 255, 255), width=2)
    for i, P in enumerate(PW): dr.text((x0 - 34, y0 + (len(PW) - 1 - i) * chh + chh / 2 - 8), f"{P:.0f}", font=FONT(11), fill=GREY)
    for j, v in enumerate(SP): dr.text((x0 + j * cw + cw / 2 - 10, y0 + len(PW) * chh + 4), f"{v}", font=FONT(11), fill=GREY)
    if xlabel: dr.text((x0 + 2.2 * cw, y0 + len(PW) * chh + 22), "scan speed (m/s)", font=FONT(12), fill=GREY)
    dr.text((x0 - 40, y0 - 22), "laser power (W)", font=FONT(12), fill=GREY)
    return np.array(im)[..., ::-1]

def legend(img, x, y):
    im = Image.fromarray(img[..., ::-1]); dr = ImageDraw.Draw(im)
    for k, lab in NAME.items():
        dr.rectangle([x, y + 2, x + 10, y + 12], fill=REG_RGB[k], outline=(255, 255, 255)); dr.text((x + 16, y), lab, font=FONT(12), fill=WHITE); x += 30 + int(dr.textlength(lab, font=FONT(12)))
    for q in range(160): dr.line([(x + 20 + q, y + 2), (x + 20 + q, y + 12)], fill=tuple(int(v) for v in MAGMA[int(255 * (1 - q / 159))][::-1]))
    dr.text((x + 20, y + 16), "0.001 %", font=FONT(10), fill=GREY); dr.text((x + 150, y + 16), "50 %", font=FONT(10), fill=GREY); dr.text((x + 20, y - 17), "part porosity (model)", font=FONT(12), fill=WHITE)
    return np.array(im)[..., ::-1]

SETS = (("low energy", 150.0, 1.6), ("middle", 250.0, 1.0), ("high energy", 350.0, 0.4))
def s_params(n=10 * FPS):
    for i in range(n):
        u = i / n; img = process_map(blank(), "316L", 80, 110, 62, 62, reveal=u / 0.3, marks=[(P, v) for _, P, v in SETS] if u > 0.3 else ())
        img = legend(img, 60, 40); items = []
        for j, (name, P, v) in enumerate(SETS):
            e = SHOWN[("316L", P, v)]; y = 20 + 205 * j
            if u > 0.3 + 0.08 * j:
                img[y:y + 200, 590:1010] = part_with_dots(420, 200, -62 + 40 * u, e, ghost=0.5, scale=0.030 * 235 * 80.0)
                items += [((1020, y + 50), f"{name}: {P:.0f} W, {v} m/s", 15, True, WHITE), ((1020, y + 76), NAME[e["regime"]], 13, False, tuple(REG_RGB[e["regime"]])),
                          ((1020, y + 98), f"model porosity {e['porosity']:.2g} %", 12, False, GREY)]
        yield compose(text(img, items), "Step 5. Laser parameters against porosity", "The same part at 42 combinations of power and speed, with the pore model refitted on CT data. Dots in proportion to porosity.", "blue: lack of fusion   red: keyhole")

# ---- step 6: other alloys ----
def s_alloys(n=10 * FPS):
    for i in range(n):
        u = i / n; img = blank(); items = []
        for j, alloy in enumerate(("Ti-6Al-4V", "IN718", "316L")):
            x = 30 + 415 * j; e = SHOWN[(alloy, 250.0, 1.0)]
            img = process_map(img, alloy, x + 60, 60, 46, 36, marks=[(250.0, 1.0)], xlabel=False)
            img[345:625, x:x + 400] = part_with_dots(400, 280, -62 + 40 * u, e, ghost=0.5, scale=0.030 * 290 * 80.0)
            cnt = {k: sum(r["regime"] == k for r in DM[alloy]["grid"]) for k in REG_RGB}
            items += [((x + 60, 12), alloy, 17, True, WHITE), ((x + 172, 17), f"{cnt['lack_of_fusion']} lack of fusion", 11, False, REG_RGB["lack_of_fusion"]),
                      ((x + 268, 17), f"{cnt['desirable']} dense", 11, False, REG_RGB["desirable"]), ((x + 338, 17), f"{cnt['keyhole']} keyhole", 11, False, REG_RGB["keyhole"]),
                      ((x + 40, 352), f"250 W, 1.0 m/s: {NAME[e['regime']].split(' (')[0]}, {e['porosity']:.2g} %", 13, True, tuple(REG_RGB[e["regime"]]))]
        yield compose(text(img, items), "Step 6. Same part, same settings, another alloy", "Power (W) against scan speed (m/s); same beam, 100 µm hatch, 40 µm layers. The pore model was fitted on Ti-6Al-4V only; the other two are a transfer.", "IN718 least reliable")

# ---- step 7: against measurements ----
CHECKS = (("docs/validation/porosity_validation.png", "Porosity against X-ray CT, first attempt: Ti-6Al-4V (35 values) and 316L (13 values). Rank correlation 0.09 and 0.65; dense window too narrow.", "did not pass"),
          ("docs/validation/porosity_calibration.png", "Three fixes, fitted on 18 CT values and tested on the other 17: error 0.83 to 0.57 in log10 porosity, rank correlation -0.13 to 0.47. A constant gives 0.51.", "improved, not yet validated"),
          ("docs/validation/ambench_bridge.png", "AM-Bench IN625 bridge: inherent strain fitted to the measured 1.276 mm deflection; stress near the top 259 MPa against 250 (neutron) and 600 (contour).", "one number fitted"),
          ("docs/validation/microstructure_validation.png", "AM-Bench IN625 tracks: melt pool half the measured length, solid cooling 2.4 to 2.7 times too fast. IN718 cell size inside the published range.", "does not pass"))
def s_checks(seconds=4.2):
    for path, sub, note in CHECKS:
        pic = cv2.imread(os.path.join(ROOT, path)); s = min((W - 80) / pic.shape[1], (CH - 80) / pic.shape[0]); pic = cv2.resize(pic, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        img = blank(); y0, x0 = (CH - pic.shape[0]) // 2, (W - pic.shape[1]) // 2
        cv2.rectangle(img, (x0 - 10, y0 - 10), (x0 + pic.shape[1] + 10, y0 + pic.shape[0] + 10), (255, 255, 255), -1); img[y0:y0 + pic.shape[0], x0:x0 + pic.shape[1]] = pic
        fr = compose(img, "Step 7. Check against published measurements", sub, note)
        for _ in range(int(seconds * FPS)): yield fr

def s_end(seconds=10.0):
    S_ = REC["spatter"]; D = REC["distortion"]; im = Image.new("RGB", (W, H), BG[::-1]); dr = ImageDraw.Draw(im)
    dr.text((90, 50), "What came out", font=FONT(30, True), fill=WHITE); y = 112
    for lab, val in (("part and scan paths", f"{fp.NL} layers, {REC['scan_length']:.0f} m of track, {REC['build_time'] / 3600:.2f} h on the machine"),
                     ("melt pool, 316L at 300 W and 1.0 m/s", f"{fp.pool['length'] * 1e6:.0f} × {fp.pool['width'] * 1e6:.0f} × {fp.pool['depth'] * 1e6:.0f} µm (measured depth 79, width 161 µm)"),
                     ("spatter", f"{S_['particles_in_build'] / 1e6:.1f} million particles, {S_['fraction_on_plate']:.0%} land on the plate, {S_['flaw_sites']:,} large ones on the part"),
                     ("part scale", f"hottest layer start {REC['thermal']['max_interlayer_temperature']:.0f} K, distortion {D['max_after_release'] * 1e6:.0f} µm after release"),
                     ("three alloys, 42 parameter sets each", ("dense points: " if CALIBRATED else "desirable points: ") + ", ".join(f"{a} {sum(r['regime'] == 'desirable' for r in DM[a]['grid'])}" for a in ("Ti-6Al-4V", "IN718", "316L")))):
        dr.text((92, y), lab, font=FONT(13), fill=GREY); dr.text((92, y + 19), val, font=FONT(18, True), fill=WHITE); y += 62
    dr.rectangle([90, y + 14, W - 90, y + 132], outline=ORANGE, width=2)
    for k, l in enumerate(("Pore model refitted on CT data: held-out error down from 0.83 to 0.57 (log10), but a constant gives 0.51. Not yet validated.",
                           "Melt-pool length and cooling rate are off by a factor of two or more against thermography.",
                           "Distortion matches one benchmark after fitting one number. Spatter is calibrated on a nickel alloy only.",
                           "Nothing here has been compared with a part built in this lab.")):
        dr.text((108, y + 26 + 25 * k), l, font=FONT(14), fill=WHITE)
    dr.text((90, y + 160), "github.com/BaratiLab/openlpbf", font=FONT(18, True), fill=ORANGE)
    lg = LOGO.resize((330, int(330 * LOGO.size[1] / LOGO.size[0])), Image.LANCZOS); im = im.convert("RGBA"); im.alpha_composite(lg, (W - 330 - 80, 24)); im = im.convert("RGB")
    fr = np.array(im)[..., ::-1]
    for _ in range(int(seconds * FPS)): yield fr

SCENES = (s_title, s_machine, s_slice, s_build, s_results, s_params, s_alloys, s_checks, s_end)
if __name__ == "__main__":
    if len(argv) > 8:
        want = sorted(float(s_) for s_ in argv[7].split(",")); n = 0; grabbed = 0
        for sc in SCENES:
            if sc is s_build:                                             # stepping every frame of the build is slow: take one still
                cv2.imwrite(argv[8].replace(".png", "_build.png"), compose(fp.frame(int(8.0 * FPS)), "Step 3. The build, layer by layer, in 316L", "…", "three layers in slow motion", fit=True)); n += int(fp.TOTAL * FPS); continue
            for fr in sc():
                if grabbed < len(want) and n == int(want[grabbed] * FPS): cv2.imwrite(argv[8].replace(".png", f"_{want[grabbed]:.0f}.png"), fr); grabbed += 1
                n += 1
        print("frames", n, "seconds", n / FPS); sys.exit()
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                          "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], stdin=subprocess.PIPE)
    for sc in SCENES:
        for fr in sc(): w.stdin.write(np.ascontiguousarray(fr).tobytes())
    w.stdin.close()
    if w.wait() == 0: os.replace(out + ".tmp.mp4", out)
