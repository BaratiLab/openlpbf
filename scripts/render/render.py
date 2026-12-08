"""Render the realistic machine animation with headless Chrome and three.js.

Usage: python scripts/render/render.py OUT_DIR [--stills t1,t2,...]
Needs: playwright, a Chrome binary, ffmpeg, and three@0.128.0 unpacked (npm pack three@0.128.0);\nset THREE_PACKAGE to the unpacked package folder (default /tmp/three/package).
"""
import asyncio, base64, json, shutil, subprocess, sys
from pathlib import Path
from shapely.geometry import Point, box
import openlpbf as ol
from openlpbf import machine3d
from openlpbf.preprocess.slicer import layer_from_polygon

HERE = Path(__file__).resolve().parent
import os
THREE = Path(os.environ.get("THREE_PACKAGE", "/tmp/three/package"))
FPS = 30


def prepare(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    lib = work / "lib"; lib.mkdir(exist_ok=True)
    for rel in ("build/three.min.js", "examples/js/environments/RoomEnvironment.js", "examples/js/geometries/RoundedBoxGeometry.js"):
        shutil.copy(THREE / rel, lib / Path(rel).name)
    part = box(-0.055, -0.035, 0.055, 0.035).difference(Point(0.022, 0.0).buffer(0.018, 48)).difference(box(-0.044, -0.020, -0.020, 0.020))
    shown = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=1e-3, layer_thickness=40e-6)   # 1 hatch line in 10
    layers = [[[round(c, 5) for c in (*v.start, *v.end)] for v in layer_from_polygon(i, 0.0, part, shown, 100e-6).vectors] for i in range(3)]
    demo = dict(outline=[[round(x, 5), round(y, 5)] for x, y in part.exterior.coords],
                holes=[[[round(x, 5), round(y, 5)] for x, y in r.coords] for r in part.interiors], layers=layers)
    model = machine3d.model_dict("eos_m290"); model["collector_w"] = machine3d.COLLECTOR_W
    (work / "model.js").write_text(f"window.MODEL={json.dumps(model)};window.DEMO={json.dumps(demo)};")
    shutil.copy(HERE / "scene.html", work / "scene.html")


async def main():
    out = Path(sys.argv[1]).resolve(); work = out / "work"; prepare(work)
    stills = None
    for a in sys.argv:
        if a.startswith("--stills"):
            stills = [float(x) for x in sys.argv[sys.argv.index(a) + 1].split(",")]
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome",
                                    args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-sandbox", "--allow-file-access-from-files"])
        pg = await b.new_page(viewport={"width": 1280, "height": 720})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        await pg.goto(f"file://{work}/scene.html")
        try:
            await pg.wait_for_function("window.READY===true", timeout=60000)
        except Exception:
            print("page errors:", errs); raise
        grab = "t=>{window.renderAt(t);return document.getElementById('c').toDataURL('image/jpeg',0.92).split(',')[1];}"
        if stills is not None:
            for t in stills:
                (out / f"still_{t:05.2f}.jpg").write_bytes(base64.b64decode(await pg.evaluate(grab, t)))
            print("errors:", errs[:3]); await b.close(); return
        shots = await pg.evaluate("window.SHOTS")
        files = []
        for i, (t0, t1) in enumerate(shots):
            tmp, final = out / f"shot{i + 1}.part.mp4", out / f"shot{i + 1}.mp4"
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
                                   "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
            n = int(round((t1 - t0) * FPS))
            for k in range(n):
                ff.stdin.write(base64.b64decode(await pg.evaluate(grab, t0 + k / FPS)))
            ff.stdin.close()
            if ff.wait() != 0:
                raise RuntimeError("ffmpeg failed")
            tmp.rename(final); files.append(final); print("shot", i + 1, n, "frames", flush=True)
        await b.close()
    lst = out / "shots.txt"; lst.write_text("".join(f"file '{f.name}'\n" for f in files))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out / "machine.part.mp4")], check=True)
    (out / "machine.part.mp4").rename(out / "openlpbf_machine_3d.mp4")

asyncio.run(main())
