"""Run the simulations the overview film is drawn from (about 10 minutes). Writes pickles to /tmp/movie; then run render.py."""
import os; os.makedirs("/tmp/movie", exist_ok=True)
import pickle, openlpbf as ol
r=ol.spread_patch_3d(gap=120e-6,length=0.4e-3,width=0.2e-3,recoater=ol.Recoater(speed=0.03),seed=4,frame_interval=4e-4,max_steps=2_000_000)
pickle.dump(r,open("/tmp/movie/dem.pkl","wb")); print("dem",len(r.frames),r.packing_fraction,r.coverage)
import pickle, numpy as np, trimesh, openlpbf as ol
from openlpbf.detailed import melt_pool_flow, solve_chamber
m=ol.get_material("316L")
f=melt_pool_flow(m,120,0.6,100e-6,0.4,max_cells=150_000); still=melt_pool_flow(m,120,0.6,100e-6,0.4,marangoni=False,evaporation=False,max_cells=150_000)
pickle.dump((f,still),open("/tmp/movie/flow.pkl","wb")); print("flow done",flush=True)
params=ol.ProcessParams(power=200.0,speed=0.8,hatch_spacing=100e-6,layer_thickness=40e-6)
base=trimesh.creation.box(extents=(20,20,5)); base.apply_translation((0,0,2.5)); pin=trimesh.creation.box(extents=(4,4,25)); pin.apply_translation((0,0,17.5))
b=ol.Build("eos_m290","316L",params).from_mesh(trimesh.util.concatenate([base,pin])); th=b.thermal(pitch=1e-3)
bb=ol.Build("eos_m290","316L",params).from_mesh(trimesh.creation.box(extents=(60,6,6)))
keep=np.zeros((61,7),bool); keep[:11]=True; d=bb.distortion(pitch=1e-3,release="partial",keep_fixed=keep)
pickle.dump((th,d,d.nodes()),open("/tmp/movie/part.pkl","wb")); print("part done",flush=True)
flow=solve_chamber(); rng=np.random.default_rng(3)
ej=ol.eject(ol.SpatterModel(rate_keyhole=40000,rate_conduction=40000),[[-0.01,0.0]],[[0.01,0.0]],5.5,rng)
rec=[]; land=ol.transport(ej,flow,8000.0,record=rec,record_every=20,t_max=1.2)
pickle.dump((flow,ej,rec,land),open("/tmp/movie/spatter.pkl","wb")); print("spatter",len(ej),len(rec),flush=True)
pm={n:ol.process_map(n,np.linspace(60,380,17),np.linspace(0.2,2.4,23),100e-6,100e-6,40e-6,absorptivity=a) for n,a in (("316L",0.44),)}
layers={s:ol.Build("eos_m290","316L",ol.ProcessParams(power=200.0,speed=0.8,hatch_spacing=250e-6,layer_thickness=40e-6,strategy=s,stripe_width=3e-3,island_size=3e-3)).from_mesh(trimesh.creation.cylinder(radius=6,height=0.2,sections=64)).layers for s in ("meander","stripes","islands")}
pickle.dump((pm,layers),open("/tmp/movie/pre.pkl","wb")); print("pre done",flush=True)
