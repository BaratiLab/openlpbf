"""Build 3D models of results (GLB) and the web viewer page that shows them: docs/models/.

Usage: python scripts/build_models.py     (about 3 minutes)
"""
import json
from pathlib import Path
import numpy as np
import trimesh

import openlpbf as ol
from openlpbf import viz3d
from openlpbf.detailed import keyhole_track, melt_pool_flow

out = Path(__file__).resolve().parents[1] / "docs" / "models"
out.mkdir(parents=True, exist_ok=True)
info = {}
steel = ol.get_material("316L")


def save(name, parts, title, note):
    scene = trimesh.Scene()
    for key, mesh in parts.items():
        if mesh is not None:
            scene.add_geometry(mesh, geom_name=key, node_name=key)
    scene.export(out / f"{name}.glb")
    info[name] = dict(title=title, note=note)
    print(name, {k: len(m.faces) for k, m in parts.items() if m is not None}, flush=True)


def block(lo, hi, color):
    b = trimesh.creation.box(bounds=[lo, hi]); b.visual.face_colors = np.tile(np.array(color, np.uint8), (len(b.faces), 1)); return b


# 1. melt pool with a vapour cavity
kh = keyhole_track(steel, 200.0, 0.8, 100e-6, max_cells=150_000)
nx, ny, nz = kh.T.shape
flip = lambda a: a[:, :, ::-1]                                   # z index 0 is the surface: put it on top
org = (kh.x[0] - 0.5 * kh.dx, 0.0, -nz * kh.dx)
melt = viz3d.isosurface(flip(kh.T), steel.melting_point, kh.dx, org, (255, 150, 40, 255), mirror_axis=1)
hot = viz3d.isosurface(flip(kh.T), 0.5 * (steel.melting_point + steel.boiling_point), kh.dx, org, (255, 220, 120, 255), mirror_axis=1)
cav = viz3d.isosurface(flip(kh.T), steel.boiling_point - 2.0, kh.dx, org, (120, 200, 255, 255), mirror_axis=1)
save("meltpool_keyhole", {"shell_melt": melt, "shell_hot": hot, "cavity": cav},
     "Melt pool with a vapour cavity",
     f"316L, 200 W, 0.8 m/s. Orange: melting isotherm (depth {kh.pool.depth * 1e6:.0f} um, width {kh.pool.width * 1e6:.0f} um). "
     f"Blue: vapour cavity ({kh.cavity_depth * 1e6:.0f} um deep). Boiling-front energy-balance model; no fluid flow.")

# 2. melt pool with Marangoni flow (flat surface)
fl = melt_pool_flow(steel, 120.0, 0.6, 100e-6, 0.40, max_cells=150_000)
nz = fl.T.shape[2]
org = (fl.x[0] - 0.5 * fl.dx, 0.0, -nz * fl.dx)
save("meltpool_flow", {"shell_melt": viz3d.isosurface(flip(fl.T), steel.melting_point, fl.dx, org, (255, 150, 40, 255), mirror_axis=1),
                        "core": viz3d.isosurface(flip(fl.T), 2600.0, fl.dx, org, (255, 240, 170, 255), mirror_axis=1)},
     "Melt pool with Marangoni flow",
     f"316L, 120 W, 0.6 m/s, flat surface. Melting isotherm {fl.pool.depth * 1e6:.0f} um deep and {fl.pool.width * 1e6:.0f} um wide; "
     f"inner surface 2600 K. Peak liquid speed {fl.max_speed:.1f} m/s.")

# 3. part scale: heat build-up in a base with a thin pin
params = ol.ProcessParams(power=200.0, speed=1.0, hatch_spacing=110e-6, layer_thickness=40e-6)
base = trimesh.creation.box(extents=(20, 20, 5)); base.apply_translation((0, 0, 2.5))
pin = trimesh.creation.box(extents=(4, 4, 25)); pin.apply_translation((0, 0, 17.5))
build = ol.Build("eos_m290", "316L", params).from_mesh(trimesh.util.concatenate([base, pin]))
th = build.thermal(pitch=1e-3)
grid, origin = build._voxels(1e-3)
save("part_thermal", {"part": viz3d.voxel_mesh(grid, th.cell_interlayer, 1e-3, origin, "inferno")},
     "Part scale: interlayer temperature",
     f"Base with a 4 mm pin, 1 mm voxels. Colour: temperature before the next layer, {np.nanmin(th.cell_interlayer):.0f} to "
     f"{np.nanmax(th.cell_interlayer):.0f} K. Layer-lumped conduction.")

# 4. pore map of the same part
spat = build.spatter(flow=ol.GasProfile(speed=0.5), seed=1, max_layers=150)
pm = build.pore_map(pitch=1e-3, thermal=th, spatter=spat, seed=1)
s = pm.summary()
shell = viz3d.voxel_mesh(grid, None, 1e-3, origin); shell.visual.face_colors = np.tile(np.array([170, 180, 195, 255], np.uint8), (len(shell.faces), 1))
save("part_pores", {"shell_part": shell, "pores": viz3d.pore_spheres(pm.pores, magnify=3.0, max_count=5000, seed=1)},
     "Part scale: pore map",
     f"200 W, 1.0 m/s, 110 um hatch (lack-of-fusion index {build.defect_report().lof_index:.2f}). Expected relative density "
     f"{s['relative_density'] * 100:.2f} %. Shown: 5,000 of {len(pm.pores):,} drawn pores, 3x size; blue lack of fusion, "
     f"yellow spatter sites ({s['pores_drawn']['spatter']}, first 150 layers, weak 0.5 m/s gas). Not validated against CT.")
(out / "pore_map_summary.json").write_text(json.dumps(s, indent=2))

# 5. distortion of a cantilever, x20
beam = ol.Build("eos_m290", "316L", params).from_mesh(trimesh.creation.box(extents=(60, 6, 6)))
keep = np.zeros((61, 7), bool); keep[:11] = True
d = beam.distortion(pitch=1e-3, release="partial", keep_fixed=keep)
g2, o2 = beam._voxels(1e-3)
mag = np.linalg.norm(d.released, axis=1).reshape(61, 7, 7)
cell_mag = sum(mag[i:60 + i, j:6 + j, k:6 + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)) / 8.0
save("part_distortion", {"part": viz3d.voxel_mesh(g2, cell_mag, 1e-3, o2, "viridis", displacement=d.released, scale=20.0),
                          "plate": block((o2[0] - 0.004, o2[1] - 0.004, o2[2] - 0.003), (o2[0] + 0.064, o2[1] + 0.010, o2[2] - 0.0004), (90, 100, 112, 255))},
     "Part scale: distortion after release",
     f"60 x 6 x 6 mm cantilever cut free with the left 10 mm held; displacement x20, largest {mag.max() * 1e3:.2f} mm. "
     "Inherent-strain method with an assumed, uncalibrated strain.")
(out / "models.json").write_text(json.dumps(info, indent=2))

html = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>OpenLPBF 3D results</title><style>
html,body{margin:0;height:100%;background:#0e1420;color:#eef2f6;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
#bar{position:fixed;top:0;left:0;right:0;padding:12px 16px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;background:rgba(14,20,32,.85);z-index:2}
#bar b{margin-right:10px;font-size:17px}button{background:#1c2636;color:#eef2f6;border:1px solid #33435a;border-radius:6px;padding:7px 12px;font:inherit;cursor:pointer}
button.on{background:#b5451b;border-color:#b5451b}#note{position:fixed;left:0;right:0;bottom:0;padding:12px 16px;background:rgba(14,20,32,.85);color:#c5cfda;z-index:2}
#note strong{color:#eef2f6;display:block}canvas{display:block}a{color:#ff8a4c}</style></head><body>
<div id="bar"><b>OpenLPBF 3D results</b></div><div id="note"></div>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js"></script>
<script>
const MODELS = /*MODELS*/null;
const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setPixelRatio(Math.min(devicePixelRatio,2)); document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0e1420);
const camera = new THREE.PerspectiveCamera(35, 1, 1e-6, 10); camera.up.set(0,0,1);
const controls = new THREE.OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x303844, 0.95)); const sun = new THREE.DirectionalLight(0xffffff, 0.7); sun.position.set(1,-1.5,2); scene.add(sun);
let current = null; const loader = new THREE.GLTFLoader(); const bar = document.getElementById('bar'), note = document.getElementById('note');
function show(name){
  for (const b of bar.querySelectorAll('button')) b.classList.toggle('on', b.dataset.name === name);
  note.innerHTML = '<strong>' + MODELS[name].title + '</strong>' + MODELS[name].note + ' &nbsp; Drag to rotate, scroll to zoom.';
  loader.load(name + '.glb', g => {
    if (current) scene.remove(current); current = g.scene; scene.add(current);
    current.traverse(o => { if (o.isMesh) { o.geometry.computeVertexNormals(); o.material = new THREE.MeshStandardMaterial({vertexColors: !!o.geometry.attributes.color, roughness:0.75, metalness:0.05, side:THREE.DoubleSide, flatShading:true});
      if ((o.name + (o.parent ? o.parent.name : '')).includes('shell')) { o.material.transparent = true; o.material.opacity = 0.28; o.material.depthWrite = false; o.renderOrder = 2; } } });
    const box = new THREE.Box3().setFromObject(current), c = box.getCenter(new THREE.Vector3()), r = box.getSize(new THREE.Vector3()).length() / 2;
    controls.target.copy(c); camera.position.set(c.x + 1.7 * r, c.y - 2.6 * r, c.z + 1.6 * r); camera.near = r / 200; camera.far = r * 50; camera.updateProjectionMatrix();
  });
}
for (const name of Object.keys(MODELS)) { const b = document.createElement('button'); b.textContent = MODELS[name].title; b.dataset.name = name; b.onclick = () => show(name); bar.appendChild(b); }
function size(){ renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); } addEventListener('resize', size); size();
(function loop(){ requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
show(Object.keys(MODELS)[0]);
</script></body></html>"""
(out / "index.html").write_text(html.replace("/*MODELS*/null", json.dumps(info)))
print("wrote", out)
