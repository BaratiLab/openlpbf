"""One path-traced frame of the open process chamber at the end of blender_film.py's fly-in, with its camera.

Usage:  python scripts/render/chamber_backdrop.py OUT_DIR 2560 1440 40      (width, height, samples per pixel)
Writes OUT_DIR/backdrop.png and camera.json, used by scripts/film/machine_meltpool_spatter.py.
"""
import sys, os, json, time
from pathlib import Path
src = open(Path(__file__).with_name("blender_film.py")).read().rsplit("\nmain()", 1)[0]
out = Path(sys.argv[1]); W, H, SPP = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.environ["SPP"] = SPP; sys.argv = ["x", str(out)]
ns = {"__name__": "film"}; exec(compile(src, "blender_film.py", "exec"), ns)
import bpy
t0 = time.time(); ns["build"](out); sc = bpy.context.scene
ns["state"](ns["S3"] - 1e-3)
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
cam = ns["objs"]["cam"]
sc.render.image_settings.file_format = "PNG"; sc.render.filepath = str(out / "backdrop.png"); bpy.ops.render.render(write_still=True)
json.dump(dict(location=list(cam.location), matrix=[list(r) for r in cam.matrix_world], lens=cam.data.lens, sensor=cam.data.sensor_width, fit=cam.data.sensor_fit, seconds=time.time() - t0), open(out / "camera.json", "w"))
print("done", time.time() - t0)
