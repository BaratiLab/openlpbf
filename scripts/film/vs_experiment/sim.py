# Part of the model-against-experiment film (docs: README, 'Melt pool with a moving free surface'). Works in /tmp/film3;
# exp.py needs the paper's supplementary video mmc4 (not in this repository). Order: sim.py per speed, exp.py, render.py.
import sys, time, pickle, numpy as np, openlpbf as ol
from openlpbf.detailed import melt_pool_free_flow
P,v=float(sys.argv[1]),float(sys.argv[2]); t=time.time()
r=melt_pool_free_flow(ol.get_material("316L"),P,v,100e-6,preheat=299.0,dx=8e-6,frame_interval=8e-6)
d=dict(P=P,v=v,dx=r.dx,x=r.x,z=r.z,frames=r.frames,hist=r.history,depth=r.pool.depth,width=r.pool.width,area=r.section_area,depression=r.depression_depth,A=r.absorptivity,peak=r.peak_temperature,ever=r.ever_molten,sec=time.time()-t)
pickle.dump(d,open(f"/tmp/film3/sim_{P:.0f}_{v}.pkl","wb")); print("done",P,v,len(r.frames),round(r.pool.depth*1e6),round(r.pool.width*1e6),round(time.time()-t),flush=True)
