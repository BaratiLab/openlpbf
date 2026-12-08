"""Path-traced film of the machine model (Blender Cycles, via the ``bpy`` module).

A generic LPBF machine at the published EOS M 290 envelope, built from
``openlpbf.machine3d`` constants. No vendor branding or styling is reproduced;
the interior layout is estimated (see machine3d).

Usage:
  python scripts/render/blender_film.py OUT_DIR --stills 1.0,4.5,8.0
  python scripts/render/blender_film.py OUT_DIR --frames 0 300      # frame range, 24 fps
  python scripts/render/blender_film.py OUT_DIR --encode             # join rendered frames
"""
import math, os, subprocess, sys
from pathlib import Path
import bpy, bmesh
from mathutils import Vector
from shapely.geometry import Point, box as sbox
import openlpbf as ol
from openlpbf import machine3d as M3
from openlpbf.preprocess.slicer import layer_from_polygon

FPS = 24
OW, OD, OH = M3.M290_OUTER
ZP = M3.WORK_PLANE
BX, BY, DX, CX = M3.BUILD_X, M3.WELL_Y, M3.DISPENSER_X, M3.COLLECTOR_X
bx, by, bz = ol.get_machine("eos_m290").build_volume
CX0, CX1 = M3.CHAMBER_X; CY0, CY1 = M3.CHAMBER_Y; CH = M3.CHAMBER_H
CW = M3.COLLECTOR_W
PX, EX = M3.RECOATER_PARK_X, M3.RECOATER_END_X
STEP = 0.005
hw, hd = OW / 2, OD / 2
wy0, wy1 = BY - by / 2, BY + by / 2
T1, T2, TD, TS, TB, TL, T4 = 3.0, 2.5, 0.5, 1.8, 0.5, 2.7, 2.0
S3 = T1 + T2
S4 = S3 + TD + TS + TB + TL
TOTAL = S4 + T4
NCY = 24

PART = sbox(-0.055, -0.035, 0.055, 0.035).difference(Point(0.022, 0.0).buffer(0.018, 48)).difference(sbox(-0.044, -0.020, -0.020, 0.020))
_shown = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=1e-3, layer_thickness=40e-6)
LAYERS = [[(v.start, v.end) for v in layer_from_polygon(i, 0.0, PART, _shown, 100e-6).vectors] for i in range(3)]

fade_nodes, objs = [], {}


def material(name, colour, rough=0.5, metal=0.0, coat=0.0, emission=None, strength=0.0, transmission=0.0, fade=False, bump=None, aniso=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = 0.08
    if aniso: b.inputs["Anisotropic"].default_value = aniso
    if transmission: b.inputs["Transmission Weight"].default_value = transmission; b.inputs["IOR"].default_value = 1.45
    if emission: b.inputs["Emission Color"].default_value = (*emission, 1); b.inputs["Emission Strength"].default_value = strength
    if bump:
        n = nt.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = bump[0]; n.inputs["Detail"].default_value = 6
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump[1]; bp.inputs["Distance"].default_value = 0.0005
        nt.links.new(n.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        ramp = nt.nodes.new("ShaderNodeMixRGB"); ramp.inputs[1].default_value = (*[c * 0.8 for c in colour], 1); ramp.inputs[2].default_value = (*[min(c * 1.25, 1) for c in colour], 1)
        nt.links.new(n.outputs["Fac"], ramp.inputs[0]); nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    if fade:
        out = nt.nodes["Material Output"]; mix = nt.nodes.new("ShaderNodeMixShader"); tr = nt.nodes.new("ShaderNodeBsdfTransparent"); val = nt.nodes.new("ShaderNodeValue")
        val.outputs[0].default_value = 1.0
        nt.links.new(val.outputs[0], mix.inputs[0]); nt.links.new(tr.outputs[0], mix.inputs[1]); nt.links.new(b.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs["Surface"])
        fade_nodes.append(val)
    return m


def box(name, x0, x1, y0, y1, z0, z1, mat, bevel=0.003, group=None):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector(((v.co.x) * (x1 - x0), (v.co.y) * (y1 - y0), (v.co.z) * (z1 - z0)))
    bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); ob.location = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    bpy.context.scene.collection.objects.link(ob); me.materials.append(mat)
    if bevel and min(x1 - x0, y1 - y0, z1 - z0) > 2.5 * bevel:
        md = ob.modifiers.new("bevel", "BEVEL"); md.width = bevel; md.segments = 3
    if group is not None:
        objs.setdefault(group, []).append(ob)
    return ob


def cyl(name, x, y, z0, z1, r, mat, group=None, verts=48):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=z1 - z0, location=(x, y, (z0 + z1) / 2))
    ob = bpy.context.object; ob.name = name; ob.data.materials.append(mat)
    for p in ob.data.polygons: p.use_smooth = len(p.vertices) == 4
    if group is not None: objs.setdefault(group, []).append(ob)
    return ob


def build(out: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = int(os.environ.get("SPP", "20")); sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6; sc.cycles.transparent_max_bounces = 10; sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    sc.cycles.sample_clamp_indirect = 6.0; sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = 1280, 720
    sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 93
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    w = bpy.data.worlds.new("world"); sc.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.66, 0.72, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.22
    # studio: floor with a curved backdrop, three area lights
    floor = material("floor", (0.42, 0.44, 0.47), 0.45)
    box("floor", -14, 14, -14, 14, -0.05, 0.0, floor, 0)
    for name, loc, size, power, col in (("key", (-3.2, -4.6, 5.2), 3.0, 1150, (1, 0.97, 0.93)), ("fill", (4.5, -3.5, 3.0), 4.0, 420, (0.9, 0.95, 1)), ("rim", (1.5, 4.5, 4.0), 3.0, 700, (1, 1, 1))):
        ld = bpy.data.lights.new(name, "AREA"); ld.size = size; ld.energy = power; ld.color = col
        lo = bpy.data.objects.new(name, ld); lo.location = loc; sc.collection.objects.link(lo)
        lo.rotation_euler = (Vector((0, 0, 1.0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    paint = material("paint", (0.86, 0.87, 0.88), 0.32, 0.0, coat=0.6, fade=True)
    anth = material("anthracite", (0.045, 0.05, 0.058), 0.38, 0.2, coat=0.4, fade=True)
    trim = material("trim", (0.16, 0.18, 0.21), 0.35, 0.5, fade=True)
    rubber = material("rubber", (0.012, 0.012, 0.014), 0.8, fade=True)
    glass = material("glass", (0.85, 0.93, 0.97), 0.02, transmission=1.0, fade=True)
    handle = material("handle", (0.75, 0.76, 0.78), 0.22, 1.0, fade=True)
    steel = material("steel", (0.55, 0.57, 0.60), 0.34, 1.0, aniso=0.5)
    steel_d = material("steel dark", (0.20, 0.22, 0.25), 0.42, 1.0)
    sleeve = material("sleeve", (0.55, 0.57, 0.60), 0.34, 1.0, fade=True); objs["sleeve_fade"] = fade_nodes[-1]
    black = material("black", (0.01, 0.01, 0.012), 0.6)
    powder = material("powder", (0.17, 0.18, 0.195), 0.92, 0.3, bump=(9000.0, 0.35))
    bedmat = material("bed powder", (0.17, 0.18, 0.195), 0.92, 0.3, bump=(9000.0, 0.35), fade=True); objs["bed_fade"] = fade_nodes[-1]
    partm = material("part", (0.33, 0.36, 0.40), 0.28, 1.0)
    led = material("led", (1, 1, 1), emission=(1.0, 0.95, 0.86), strength=4.0)
    objs["housing_fades"] = fade_nodes[:6]
    H = "housing"
    # plinth, feet
    box("plinth", -hw + .03, hw - .03, -hd + .03, hd - .03, 0.03, 0.11, anth, 0.004, H)
    for x in (-1.1, 0, 1.1):
        for y in (-0.5, 0.5):
            cyl("foot", x, y, 0.0, 0.035, 0.045, black)
    # panels (a 4 mm reveal between panels reads as real sheet-metal seams)
    g, T, SPLIT = 0.004, 0.03, 0.30
    DZ0, DZ1, DX0, DX1 = ZP - 0.07, ZP + CH + 0.07, CX0 - 0.10, CX1 + 0.10
    box("back", -hw, hw, hd - T, hd, 0.11, OH, paint, 0.006, H); box("left", -hw, -hw + T, -hd, hd - T - g, 0.11, OH, paint, 0.006, H)
    box("right", hw - T, hw, -hd, hd - T - g, 0.11, OH, paint, 0.006, H); box("top", -hw + T + g, hw - T - g, -hd + T + g, hd - T - g, OH - T, OH, paint, 0.006, H)
    box("front low", -hw + T + g, SPLIT - g, -hd, -hd + T, 0.11, DZ0 - g, paint, 0.006, H); box("front high", -hw + T + g, SPLIT - g, -hd, -hd + T, DZ1 + g, OH, paint, 0.006, H)
    box("front l", -hw + T + g, DX0 - g, -hd, -hd + T, DZ0, DZ1, paint, 0.006, H); box("front r", DX1 + g, SPLIT - g, -hd, -hd + T, DZ0, DZ1, paint, 0.006, H)
    box("cabinet front", SPLIT + g, hw - T - g, -hd, -hd + T, 0.11, OH, anth, 0.006, H)
    box("accent band", -hw + 0.12, SPLIT - 0.12, -hd - 0.006, -hd + 0.002, 1.80, 1.90, trim, 0.003, H)
    # louvred vent: recess with slats
    box("vent recess", 0.55, 1.05, -hd - 0.002, -hd + 0.004, 0.28, 0.62, black, 0, H)
    for i in range(9):
        s = box("slat", 0.555, 1.045, -hd - 0.012, -hd - 0.001, 0.295 + i * 0.036, 0.305 + i * 0.036, trim, 0.002, H); s.rotation_euler = (0.5, 0, 0)
    # door: frame, seal, glass, hinges, handle
    fr = 0.05
    for nm, a in (("door top", (DX0, DX1, DZ1 - fr, DZ1)), ("door bottom", (DX0, DX1, DZ0, DZ0 + fr)), ("door l", (DX0, DX0 + fr, DZ0 + fr, DZ1 - fr)), ("door r", (DX1 - fr, DX1, DZ0 + fr, DZ1 - fr))):
        box(nm, a[0], a[1], -hd - 0.014, -hd + 0.012, a[2], a[3], anth, 0.005, H)
    gl = box("glass", DX0 + fr, DX1 - fr, -hd - 0.006, -hd + 0.006, DZ0 + fr, DZ1 - fr, glass, 0, H); gl.visible_shadow = False
    for z in (DZ0 + 0.12, DZ1 - 0.12):
        cyl("hinge", DX0 - 0.012, -hd - 0.016, z - 0.04, z + 0.04, 0.012, handle, H)
    cyl("handle", DX1 - 0.025, -hd - 0.055, ZP + 0.12, ZP + 0.40, 0.011, handle, H)
    for z in (ZP + 0.14, ZP + 0.38):
        s = cyl("standoff", DX1 - 0.025, -hd - 0.035, z - 0.008, z + 0.008, 0.008, handle, H); s.rotation_euler = (math.pi / 2, 0, 0); s.scale = (1, 1, 2.6)
    # operator screen
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (640, 480), (10, 20, 28)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 640, 56), fill=(18, 44, 62)); d.text((24, 18), "BUILD RUNNING", fill=(150, 215, 255))
    for i, s_ in enumerate(("316L    200 W    800 mm/s", "layer 0126 / 1500", "O2  0.08 %", "platform  80 C")):
        d.text((24, 96 + i * 54), s_, fill=(205, 216, 224))
    d.rectangle((24, 400, 616, 430), fill=(30, 46, 58)); d.rectangle((24, 400, 24 + int(592 * 0.084), 430), fill=(80, 182, 240))
    im = im.resize((1280, 960), Image.NEAREST); im.save(out / "screen.png")
    scr = bpy.data.materials.new("screen"); scr.use_nodes = True; nt = scr.node_tree; b = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = bpy.data.images.load(str(out / "screen.png"))
    nt.links.new(tex.outputs["Color"], b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = 2.2; b.inputs["Base Color"].default_value = (0, 0, 0, 1); b.inputs["Roughness"].default_value = 0.1
    box("screen body", 0.56, 0.92, -hd - 0.035, -hd - 0.002, 1.33, 1.61, anth, 0.008, H)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0.74, -hd - 0.0355, 1.47), rotation=(math.pi / 2, 0, 0)); p = bpy.context.object; p.scale = (0.32, 0.24, 1); p.data.materials.append(scr); objs.setdefault(H, []).append(p)
    cyl("estop base", 1.04, -hd - 0.01, 1.14, 1.16, 0.04, material("yellow", (0.8, 0.6, 0.05), 0.5), H).rotation_euler = (math.pi / 2, 0, 0)
    cyl("estop", 1.04, -hd - 0.03, 1.14, 1.165, 0.026, material("red", (0.6, 0.02, 0.02), 0.35, coat=0.5), H).rotation_euler = (math.pi / 2, 0, 0)
    cyl("mast", 0.95, 0.35, OH, OH + 0.10, 0.018, trim, H)
    for i, (c, e) in enumerate((((0.05, 0.6, 0.15), 6.0), ((0.7, 0.5, 0.02), 0.0), ((0.6, 0.03, 0.03), 0.0))):
        cyl("lamp", 0.95, 0.35, OH + 0.10 + i * 0.06, OH + 0.158 + i * 0.06, 0.03, material("lamp", c, 0.3, emission=c if e else None, strength=e, transmission=0.3), H)
    # process chamber
    box("ch back", CX0 - .012, CX1 + .012, CY1, CY1 + .012, ZP - 0.012, ZP + CH, steel, 0.002); box("ch left", CX0 - .012, CX0, CY0, CY1, ZP - 0.012, ZP + CH, steel, 0.002)
    box("ch right", CX1, CX1 + .012, CY0, CY1, ZP - 0.012, ZP + CH, steel, 0.002); box("ch roof", CX0 - .012, CX1 + .012, CY0, CY1 + .012, ZP + CH, ZP + CH + .012, steel, 0.002)
    wells = [(CX - CW / 2, CX + CW / 2, 0.50), (BX - bx / 2, BX + bx / 2, bz), (DX - bx / 2, DX + bx / 2, 0.50)]
    xs = [CX0] + [v for w_ in wells for v in w_[:2]] + [CX1]
    for i in range(0, len(xs), 2):
        box("floor strip", xs[i], xs[i + 1], wy0, wy1, ZP - 0.012, ZP, steel_d, 0.0008)
    box("floor front", CX0, CX1, CY0, wy0, ZP - 0.012, ZP, steel_d, 0.0008); box("floor back", CX0, CX1, wy1, CY1, ZP - 0.012, ZP, steel_d, 0.0008)
    for k, (a, b_, dep) in enumerate(wells):
        t, z0, mm = 0.006, ZP - dep, sleeve if k == 1 else steel
        box("sl", a - t, a, wy0 - t, wy1 + t, z0, ZP - 0.012, mm, 0); box("sl", b_, b_ + t, wy0 - t, wy1 + t, z0, ZP - 0.012, mm, 0)
        box("sl", a, b_, wy0 - t, wy0, z0, ZP - 0.012, mm, 0); box("sl", a, b_, wy1, wy1 + t, z0, ZP - 0.012, steel, 0)
    for x in (CX0 + 0.02, CX1 - 0.02):
        for y in (CY0 + 0.02, CY1 - 0.02):
            cyl("bolt", x, y, ZP, ZP + 0.004, 0.006, steel, verts=6)
    box("led strip", CX0 + 0.12, CX1 - 0.12, CY0 + 0.03, CY0 + 0.05, ZP + CH - 0.012, ZP + CH - 0.004, led, 0)
    ld = bpy.data.lights.new("chamber", "AREA"); ld.shape = "RECTANGLE"; ld.size = 0.7; ld.size_y = 0.05; ld.energy = 3.2; ld.color = (1, 0.96, 0.9)
    lo = bpy.data.objects.new("chamber", ld); lo.location = ((CX0 + CX1) / 2, CY0 + 0.06, ZP + CH - 0.02); sc.collection.objects.link(lo)
    # gas nozzles with slots, and a duct to the filter
    noz = material("nozzle", (0.10, 0.11, 0.13), 0.35, 1.0)
    box("inlet low", BX - 0.17, BX + 0.17, CY1 - 0.04, CY1, ZP + 0.018, ZP + 0.072, noz, 0.004); box("inlet high", BX - 0.17, BX + 0.17, CY1 - 0.032, CY1, ZP + 0.32, ZP + 0.36, noz, 0.004)
    box("outlet", BX - 0.17, BX + 0.17, CY0, CY0 + 0.04, ZP + 0.012, ZP + 0.056, noz, 0.004)
    for i in range(11):
        box("slot", BX - 0.155 + i * 0.029, BX - 0.139 + i * 0.029, CY1 - 0.0415, CY1 - 0.039, ZP + 0.026, ZP + 0.064, black, 0)
        box("slot", BX - 0.155 + i * 0.029, BX - 0.139 + i * 0.029, CY0 + 0.039, CY0 + 0.0415, ZP + 0.02, ZP + 0.048, black, 0)
    box("duct", BX - 0.05, BX + 0.05, CY1 + 0.012, CY1 + 0.20, ZP + 0.02, ZP + 0.10, steel_d, 0.004); box("duct2", BX - 0.05, 0.62, CY1 + 0.12, CY1 + 0.20, ZP + 0.02, ZP + 0.10, steel_d, 0.004)
    box("filter", 0.62, 1.08, 0.06, 0.54, 0.14, 1.10, steel_d, 0.01)
    # optics
    box("scanner", BX - 0.13, BX + 0.13, BY - 0.13, BY + 0.13, ZP + CH + 0.08, ZP + CH + 0.31, anth, 0.01)
    cyl("lens barrel", BX, BY, ZP + CH + 0.012, ZP + CH + 0.08, 0.085, steel_d); cyl("lens", BX, BY, ZP + CH - 0.004, ZP + CH + 0.012, 0.06, material("lensglass", (0.5, 0.7, 0.9), 0.02, transmission=1.0))
    cond = cyl("fibre", (BX + 0.13 + 0.55) / 2, BY, 0, BX * 0 + (0.55 - BX - 0.13), 0.012, material("fibre", (0.75, 0.42, 0.05), 0.5)); cond.rotation_euler = (0, math.pi / 2, 0); cond.location.z = ZP + CH + 0.22
    box("laser source", 0.55, 1.05, -0.45, -0.05, 1.62, 1.84, anth, 0.01)
    # moving parts
    objs["plate"] = box("build plate", BX - bx / 2, BX + bx / 2, wy0, wy1, ZP - 0.036, ZP, steel_d, 0.002)
    objs["rod"] = cyl("build rod", BX, BY, ZP - 0.60, ZP - 0.036, 0.028, steel)
    objs["dplate"] = box("disp plate", DX - bx / 2, DX + bx / 2, wy0, wy1, ZP - 0.45, ZP - 0.42, steel_d, 0.002)
    objs["drod"] = cyl("disp rod", DX, BY, ZP - 0.85, ZP - 0.45, 0.028, steel)
    rc = [box("carriage", -0.035, 0.035, wy0 - 0.06, wy1 + 0.06, ZP + 0.022, ZP + 0.072, anth, 0.006), box("blade holder", -0.012, 0.012, wy0 - 0.02, wy1 + 0.02, ZP + 0.012, ZP + 0.024, steel_d, 0.001),
          box("blade", -0.0025, 0.0025, wy0 - 0.01, wy1 + 0.01, ZP + 0.0002, ZP + 0.013, steel, 0), box("truck", -0.03, 0.03, CY1 - 0.085, CY1 - 0.03, ZP + 0.05, ZP + 0.13, trim, 0.004)]
    objs["recoater"] = rc
    box("rail", CX0 + 0.02, CX1 - 0.02, CY1 - 0.065, CY1 - 0.045, ZP + 0.085, ZP + 0.105, steel, 0.002)
    for nm, mm in (("bed", bedmat), ("fresh", powder), ("heap", powder), ("proud", powder), ("supply", powder), ("collected", powder)):
        objs[nm] = box(nm, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, mm, 0)
    # part: extruded outline of unit height
    me = bpy.data.meshes.new("part"); bm = bmesh.new()
    outer = [bm.verts.new((x, y, 0)) for x, y in list(PART.exterior.coords)[:-1]]
    edges = [bm.edges.new((outer[i], outer[(i + 1) % len(outer)])) for i in range(len(outer))]
    for ring in PART.interiors:
        vs = [bm.verts.new((x, y, 0)) for x, y in list(ring.coords)[:-1]]
        edges += [bm.edges.new((vs[i], vs[(i + 1) % len(vs)])) for i in range(len(vs))]
    bmesh.ops.triangle_fill(bm, edges=edges, use_beauty=True)
    ext = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:]); bmesh.ops.translate(bm, vec=(0, 0, 1), verts=[v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:]); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("part", me); sc.collection.objects.link(ob); me.materials.append(partm); objs["part"] = ob
    # dynamic meshes: melted tracks (cool, hot), sparks; laser spot and light
    hot = material("hot", (1, 0.35, 0.05), emission=(1.0, 0.33, 0.06), strength=14.0)
    cool = material("cool", (0.30, 0.33, 0.37), 0.3, 1.0)
    for nm, mm in (("tracks_cool", cool), ("tracks_hot", hot), ("sparks", material("spark", (1, 0.7, 0.3), emission=(1.0, 0.62, 0.22), strength=45.0))):
        me = bpy.data.meshes.new(nm); ob = bpy.data.objects.new(nm, me); sc.collection.objects.link(ob); me.materials.append(mm); objs[nm] = ob; ob.visible_shadow = False
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0022, segments=16, ring_count=8); sp = bpy.context.object; sp.data.materials.append(material("spot", (1, 1, 1), emission=(1.0, 0.86, 0.62), strength=220.0)); objs["spot"] = sp
    pl = bpy.data.lights.new("spotlight", "POINT"); pl.energy = 1.2; pl.color = (1.0, 0.72, 0.42); pl.shadow_soft_size = 0.004
    plo = bpy.data.objects.new("spotlight", pl); sc.collection.objects.link(plo); objs["spotlight"] = plo
    cam = bpy.data.cameras.new("cam"); cam.lens = 40; cam.dof.use_dof = False
    co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co; objs["cam"] = co


ease = lambda u: (lambda v: v * v * (3 - 2 * v))(min(max(u, 0.0), 1.0))
lerp = lambda a, b, u: a + (b - a) * u
L3 = lambda a, b, u: tuple(lerp(a[i], b[i], u) for i in range(3))
rnd = lambda i: (math.sin(i * 127.1 + 311.7) * 43758.5453) % 1.0


def setbox(ob, x0, x1, y0, y1, z0, z1):
    vis = (x1 - x0) > 1e-6 and (z1 - z0) > 1e-6
    ob.hide_render = not vis
    if vis:
        ob.scale = (x1 - x0, y1 - y0, z1 - z0); ob.location = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)


def quads(ob, strips):
    """Replace a mesh with flat quads given as lists of four points."""
    bm = bmesh.new()
    for q in strips:
        bm.faces.new([bm.verts.new(p) for p in q])
    bm.to_mesh(ob.data); bm.free(); ob.data.update()


def state(t):
    cyc, ph, uD, uS, uB, uL = 0, -1, 0.0, 0.0, 0.0, 0.0
    p = t - S3
    if p >= 0:
        if p < TD: ph, uD = 0, ease(p / TD)
        elif p < TD + TS: ph, uD, uS = 1, 1, ease((p - TD) / TS)
        elif p < TD + TS + TB: ph, uD, uS, uB = 2, 1, 1, ease((p - TD - TS) / TB)
        elif p < TD + TS + TB + TL: ph, uD, uS, uB, uL = 3, 1, 1, 1, (p - TD - TS - TB) / TL
        else:
            q = t - S4; cl = T4 * 0.75 / NCY; k = min(int(q / cl), NCY); cyc = 1 + k; f = (q - k * cl) / cl
            if k < NCY:
                ph = 0 if f < .15 else 1 if f < .5 else 2 if f < .62 else 3
                uD = ease(f / .15) if ph == 0 else 1; uS = ease((f - .15) / .35) if ph == 1 else (1 if ph > 1 else 0)
                uB = ease((f - .5) / .12) if ph == 2 else (1 if ph > 2 else 0); uL = (f - .62) / .38 if ph == 3 else 0
            else:
                ph, cyc = 4, NCY + 1
    cycD = cyc if ph == 4 else cyc + uD
    drop, rise = STEP * cycD, 1.5 * STEP * cycD
    objs["plate"].location.z = ZP - 0.018 - drop; objs["rod"].location.z = ZP - 0.318 - drop
    objs["dplate"].location.z = ZP - 0.435 + rise; objs["drod"].location.z = ZP - 0.65 + rise
    rx = PX + (EX - PX) * (uS - uB)
    for o in objs["recoater"]:
        o.location.x = rx
    x0, x1, top = BX - bx / 2, BX + bx / 2, ZP - drop
    laid = 1 if ph >= 2 else (min(max((x1 - rx) / bx, 0), 1) if ph == 1 else 0)
    opening = STEP * (uD if ph == 0 else 1) if ph in (0, 1) else 0
    setbox(objs["bed"], x0, x1, wy0, wy1, top, ZP - opening + 1e-5)
    setbox(objs["fresh"], x1 - bx * laid, x1, wy0, wy1, ZP - STEP, ZP + 2e-5)
    if ph != 1: objs["fresh"].hide_render = True
    setbox(objs["supply"], DX - bx / 2, DX + bx / 2, wy0, wy1, objs["dplate"].location.z + 0.015, ZP)
    pr = 1.5 * STEP * (uD if ph == 0 else 1) if ph in (0, 1) else 0
    dx0, dx1 = DX - bx / 2, DX + bx / 2
    setbox(objs["proud"], dx0, min(max(rx, dx0), dx1) if ph == 1 else dx1, wy0, wy1, ZP, ZP + pr)
    hs = 0.014 * math.sqrt(max(min((dx1 - rx) / bx, 1) - 0.6 * laid, 0.04)) if (ph == 1 and CX + CW / 2 < rx < dx1) else 0
    setbox(objs["heap"], rx - 0.003 - 2.4 * hs, rx - 0.003, wy0, wy1, ZP, ZP + hs)
    setbox(objs["collected"], CX - CW / 2, CX + CW / 2, wy0, wy1, ZP - 0.50, ZP - 0.50 + 0.02 + 0.012 * (cyc + (uS if ph >= 1 else 0)))
    part = objs["part"]; hgt = STEP * cyc + (STEP * uL if ph == 3 else 0)
    part.location = (BX, BY, top); part.scale = (1, 1, max(hgt, 1e-5)); part.hide_render = hgt < 1e-4
    layer = LAYERS[cyc % len(LAYERS)]
    on = ph == 3
    for k in ("spot", "spotlight", "sparks", "tracks_cool", "tracks_hot"):
        objs[k].hide_render = not on
    if on:
        lens = [math.dist(a, b) for a, b in layer]; tot = sum(lens); s = uL * tot; acc = 0.0; idx = 0
        for i, L in enumerate(lens):
            if acc + L >= s: idx = i; break
            acc += L
        f = (s - acc) / max(lens[idx], 1e-9); a, b = layer[idx]
        sx, sy = BX + a[0] + f * (b[0] - a[0]), BY + a[1] + f * (b[1] - a[1])
        objs["spot"].location = (sx, sy, ZP + 0.0012); objs["spotlight"].location = (sx, sy, ZP + 0.012)
        dur = TL if cyc == 0 else 0.1; now = uL * dur; cooled, hotq = [], []; acc2 = 0.0
        for i in range(idx + 1):
            (ax, ay), (bx_, by_) = layer[i]
            if i == idx: bx_, by_ = sx - BX, sy - BY
            dxv, dyv = bx_ - ax, by_ - ay; L = math.hypot(dxv, dyv) or 1e-9; nx, ny = -dyv / L * 0.0005, dxv / L * 0.0005; z = ZP + 0.00035
            q = [(BX + ax + nx, BY + ay + ny, z), (BX + ax - nx, BY + ay - ny, z), (BX + bx_ - nx, BY + by_ - ny, z), (BX + bx_ + nx, BY + by_ + ny, z)]
            acc2 += lens[i]; age = now - (acc2 / tot) * dur
            (hotq if age < 0.06 else cooled).append(q)
        quads(objs["tracks_cool"], cooled); quads(objs["tracks_hot"], hotq)
        life, sq = 0.14, []
        for i in range(70):
            off = rnd(i) * life; n = math.floor((t + off) / life); age = (t + off) - n * life; idn = i * 57 + n * 13
            ang, el, v = rnd(idn) * 6.283, 0.35 + rnd(idn + 1) * 1.0, 0.5 + rnd(idn + 2) * 1.4
            vx, vy, vz = math.cos(ang) * math.cos(el) * v, math.sin(ang) * math.cos(el) * v - 0.35, math.sin(el) * v
            p0 = Vector((sx + vx * age, sy + vy * age, max(ZP + 0.002 + vz * age - 4.9 * age * age, ZP + 0.0005)))
            d = Vector((vx, vy, vz - 9.8 * age)).normalized(); side = d.cross(Vector((0, 0, 1))).normalized() * 0.00035; tail = p0 - d * (0.006 + 0.01 * rnd(idn + 3))
            sq.append([tuple(p0 + side), tuple(p0 - side), tuple(tail - side), tuple(tail + side)])
        quads(objs["sparks"], sq)
    # housing fade and camera
    A = (-0.15, 0.0, 1.05); a0, r = -2.05, 5.9; op = 1.0
    if t < T1:
        u = t / T1; a = a0 + 0.55 * ease(u); pos = (A[0] + r * math.cos(a), r * math.sin(a), 1.7 + 0.2 * u); tgt = A
    elif t < S3:
        u = ease((t - T1) / T2); a = a0 + 0.55; pos = L3((A[0] + r * math.cos(a), r * math.sin(a), 1.9), (-1.30, -1.60, 1.70), u); tgt = L3(A, (BX + 0.12, BY, ZP + 0.02), u); op = 1 - ease((t - T1) / (T2 * 0.7))
    elif t < S4:
        op = 0.0; u = (t - S3) / (S4 - S3); w = min(ease(u) * 1.7, 1.0)
        pos = L3((-1.30, -1.60, 1.70), (-0.98, -0.86, 1.30), w); tgt = L3((BX + 0.12, BY, ZP + 0.02), (BX, BY, ZP), w)
        if ph == 3: pos = L3((-0.98, -0.86, 1.30), (-0.74, -0.52, 1.21), ease(uL))
    else:
        op = 0.0; u = ease((t - S4) / T4); pos = L3((-0.74, -0.52, 1.21), (BX - 0.55, -1.75, 0.97), u); tgt = L3((BX, BY, ZP), (BX + 0.03, BY, ZP - 0.085), u)
    for n in objs["housing_fades"]:
        n.outputs[0].default_value = op
    for o in objs["housing"]:
        o.hide_render = op < 0.02; o.visible_shadow = op > 0.5 and o.name != "glass"
    cut = ease((t - S4) / 1.2) if t >= S4 else 0.0
    objs["bed_fade"].outputs[0].default_value = lerp(1.0, 0.22, cut); objs["sleeve_fade"].outputs[0].default_value = lerp(1.0, 0.08, cut)
    cam = objs["cam"]; cam.location = pos; cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()


def main():
    out = Path(sys.argv[1]).resolve(); out.mkdir(parents=True, exist_ok=True); frames = out / "frames"; frames.mkdir(exist_ok=True)
    if "--encode" in sys.argv:
        bounds = [0, T1, S3, S4, TOTAL]; files = []
        for i in range(4):
            a, b = int(round(bounds[i] * FPS)), int(round(bounds[i + 1] * FPS)); tmp, fin = out / f"cy{i + 1}.part.mp4", out / f"cy{i + 1}.mp4"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-start_number", str(a), "-i", str(frames / "f%04d.jpg"), "-frames:v", str(b - a),
                            "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(tmp)], check=True)
            tmp.rename(fin); files.append(fin)
        (out / "list.txt").write_text("".join(f"file '{f.name}'\n" for f in files))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(out / "list.txt"), "-c", "copy", str(out / "film.part.mp4")], check=True)
        (out / "film.part.mp4").rename(out / "openlpbf_machine_pathtraced.mp4"); return
    build(out)
    sc = bpy.context.scene
    if "--stills" in sys.argv:
        for t in [float(x) for x in sys.argv[sys.argv.index("--stills") + 1].split(",")]:
            state(t); sc.render.filepath = str(out / f"still_{t:05.2f}.jpg"); bpy.ops.render.render(write_still=True)
        return
    a, b = int(sys.argv[sys.argv.index("--frames") + 1]), int(sys.argv[sys.argv.index("--frames") + 2])
    step = int(os.environ.get("STRIDE", "1")); off = int(os.environ.get("OFFSET", "0"))
    for k in range(a + off, b, step):
        fp = frames / f"f{k:04d}.jpg"
        if fp.exists(): continue
        state(k / FPS); sc.render.filepath = str(fp); bpy.ops.render.render(write_still=True)
        print("frame", k, flush=True)


main()
