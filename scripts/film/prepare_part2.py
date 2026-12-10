"""Run the extra simulations for the second set of film scenes (about 20 minutes). Needs MeltpoolNet at /tmp/mpn and the held-out results of scripts/validate_keyhole.py in /tmp/val_kh; writes pickles to /tmp/movie."""
import pickle, numpy as np, trimesh, pandas as pd, openlpbf as ol
from openlpbf.detailed import keyhole_track, absorb_in_cavity
from openlpbf.meltpool.calibrate import load_meltpoolnet
m=ol.get_material("316L")
# ray paths
rays={}
for ar in (0.5,2.0,4.0):
    P=[]; r=absorb_in_cavity(ar*100e-6,50e-6,100e-6,0.3,n_rays=20000,paths=P,n_paths=36,seed=2); rays[ar]=(P,r.absorptivity,r.mean_hits)
curve=[(a,absorb_in_cavity(a*100e-6,50e-6,100e-6,0.3,n_rays=8000).absorptivity) for a in np.linspace(0,6,25)]
pickle.dump((rays,curve),open("/tmp/movie/rays.pkl","wb")); print("rays",flush=True)
# pore map
params=ol.ProcessParams(power=200.0,speed=1.0,hatch_spacing=110e-6,layer_thickness=40e-6)
base=trimesh.creation.box(extents=(20,20,5)); base.apply_translation((0,0,2.5)); pin=trimesh.creation.box(extents=(4,4,25)); pin.apply_translation((0,0,17.5))
b=ol.Build("eos_m290","316L",params).from_mesh(trimesh.util.concatenate([base,pin]))
sp=b.spatter(flow=ol.GasProfile(speed=0.5),seed=1,max_layers=150); pm=b.pore_map(pitch=1e-3,spatter=sp,seed=1)
pickle.dump(dict(pores=pm.pores,summary=pm.summary(),lof=b.defect_report().lof_index),open("/tmp/movie/pores.pkl","wb")); print("pores",len(pm.pores),flush=True)
# validation arrays
df=load_meltpoolnet("/tmp/mpn/MeltpoolNet/Data/meltpoolnet_regression.csv")
df=df[(df["depth"]>0)&df["material"].isin(["316L","Ti-6Al-4V"])&df["mode"].notna()]
df=pd.concat([g.sample(min(len(g),35),random_state=0) for mat in ("316L","Ti-6Al-4V") for g in (df[(df["material"]==mat)&(df["mode"]=="keyhole")],df[(df["material"]==mat)&(df["mode"]!="keyhole")])]).reset_index(drop=True)
cal=np.zeros(len(df),bool); cal[::6]=True; df=df[~cal].reset_index(drop=True)
z=np.load("/tmp/val_kh/keyhole_heldout.npz")
pickle.dump(dict(meas=df["depth"].to_numpy(),pred=z["pred"],fast=z["fast"],key=(df["mode"]=="keyhole").to_numpy()),open("/tmp/movie/val.pkl","wb")); print("val",flush=True)
# keyhole sweep
sweep=[]
for P in (80,120,160,200,240,280,320,360):
    r=keyhole_track(m,float(P),0.8,100e-6,max_cells=60_000)
    sweep.append(dict(P=P,T=r.T[:,0,:].copy(),cav=r.cavity[:,0,:].copy(),x=r.x,dx=r.dx,depth=r.pool.depth,cavity=r.cavity_depth,A=r.absorptivity,mode=r.mode,fast=ol.melt_pool(m,float(P),0.8,100e-6).depth))
    print("kh",P,r.mode,round(r.pool.depth*1e6),round(r.cavity_depth*1e6),round(r.absorptivity,2),flush=True)
pickle.dump(sweep,open("/tmp/movie/keyhole.pkl","wb"))
