"""Slice a 10 mm cube, predict the melt pool and write a build record."""
import trimesh
import openlpbf as ol

params = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=40e-6)
build = ol.Build("eos_m290", "316L", params).from_mesh(trimesh.creation.box(extents=(10, 10, 10)))
record = build.run()
pool = build.melt_pool()
print(f"layers           {record.n_layers}")
print(f"scan length      {record.scan_length:.1f} m")
print(f"build time       {record.build_time / 3600:.2f} h")
print(f"melt pool        depth {pool.depth * 1e6:.0f} um, width {pool.width * 1e6:.0f} um, "
      f"length {pool.length * 1e6:.0f} um  [{pool.tier}]")
print(f"defect regime    {record.defects['regime']} (lack-of-fusion index {record.defects['lof_index']:.2f})")
record.to_json("cube_record.json")
