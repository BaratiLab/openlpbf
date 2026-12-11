"""Digitise the 6.67 us two-colour temperature video of Myers et al. (2023, supplementary video mmc4; 316L, 300 W, four speeds).

Usage:  python scripts/digitize_myers2023_video.py video.mp4 out_dir      (needs opencv-python; the video is not in this repository)

Each frame's temperature panel is read back through its own colour bar (2000-4000 K) and its axis ticks
(0.9125 px/um). The scan speed is taken from the row the melt pool is on in the colour panel. Per frame: the size of the
region at or above 2800 K (blank, saturated pixels inside it counted as hot), and of the blank region. Lengths and
widths are the 90th percentile of row and column extents, so thin plume wisps do not set them.
"""
import cv2, numpy as np, json, sys
from scipy import ndimage as ndi
f, OUT = sys.argv[1], sys.argv[2]
S=0.9125; X0,Y0=778.5-100*S, 461.5+50*S          # pixel of (0 um, 0 um)
x0,x1,y0,y1=697,1168,200,497                       # inside the axes box
cap=cv2.VideoCapture(f); rows=[]; lut=None; n=0; keep={}
LABEL={0.4:300,0.7:254,1.0:212,1.6:172}             # label rows in the left panel (sheet px), /0.703 for frame px
while True:
    ok,fr=cap.read()
    if not ok: break
    n+=1
    if lut is None:
        bar=fr[198:500,1184:1192].astype(np.float32).mean(1)        # 4000 K at the top, 2000 K at the bottom
        lutT=np.linspace(4000,2000,len(bar)); lut=bar
    # speed: orange spot in the left panel
    L=fr[170:525,105:590].astype(int); orange=(L[...,2]>150)&(L[...,2]-L[...,0]>70)
    if orange.sum()<15: continue
    sy=np.where(orange)[0].mean()+170; sx=np.where(orange)[1].mean()+105
    speed=min(LABEL,key=lambda k:abs(LABEL[k]/0.703125-sy))
    P=fr[y0:y1,x0:x1]; hsv=cv2.cvtColor(P,cv2.COLOR_BGR2HSV)
    col=(hsv[...,1]>110)&(hsv[...,2]>90)
    lab,k=ndi.label(col)
    if k==0: continue
    sizes=ndi.sum(col,lab,range(1,k+1)); main=lab==(1+int(np.argmax(sizes)))
    if main.sum()<300: continue
    filled=ndi.binary_fill_holes(ndi.binary_closing(main,iterations=2))
    hole=filled&~col
    hole=ndi.binary_opening(hole,iterations=1)
    px=P[main].astype(np.float32)
    T=np.full(P.shape[:2],np.nan,np.float32)
    d=((px[:,None,:]-lut[None,:,:])**2).sum(2); T[main]=lutT[d.argmin(1)]
    def ext(m):
        if not m.any(): return 0.0,0.0,(np.nan,np.nan,np.nan,np.nan)
        yy,xx=np.where(m); return (xx.max()-xx.min()+1)/S,(yy.max()-yy.min()+1)/S,(xx.min(),xx.max(),yy.min(),yy.max())
    hotm=(np.nan_to_num(T)>=2800)|hole
    hl,hk=ndi.label(hotm)
    if hk: hotm=hl==(1+int(np.argmax(ndi.sum(hotm,hl,range(1,hk+1)))))
    Lf,Wf,_=ext(filled); Lh,Wh,eh=ext(hole); L28,W28,_=ext(hotm)
    rw=lambda m: (float(np.percentile(m.sum(0)[m.sum(0)>0],90))/S if m.any() else 0.0)
    rl=lambda m: (float(np.percentile(m.sum(1)[m.sum(1)>0],90))/S if m.any() else 0.0)
    RW28,RL28,RWf,RWh,RLh=rw(hotm),rl(hotm),rw(filled),rw(hole),rl(hole)
    tail=np.nan
    if hole.any():
        yy,xx=np.where(hole); cy=int(round(yy.mean())); band=filled[max(cy-9,0):cy+10]
        cols=np.where(band.any(0))[0]; tail=(xx.min()-cols.min())/S       # mapped length behind the blank region, on the centre line
        rim=np.nan_to_num(T)[ndi.binary_dilation(hole,iterations=3)&main]
    rows.append(dict(frame=n,speed=speed,spot_x=float(sx),length=Lf,width=Wf,blank_length=Lh,blank_width=Wh,blank_area=float(hole.sum()/S**2),
                     len2800=L28,wid2800=W28,rw2800=RW28,rl2800=RL28,rw_all=RWf,rw_blank=RWh,rl_blank=RLh,tail=float(tail),p99=float(np.nanpercentile(T,99)),frac4000=float((np.nan_to_num(T)>=3950).sum()/main.sum()),
                     median_T=float(np.nanmedian(T))))
    if speed not in keep and 0.35<(sx-105)/485<0.65: keep[speed]=fr.copy()
json.dump(rows,open(OUT + "/frames.json","w"))
import pandas as pd
d=pd.DataFrame(rows); print(n,len(d)); print(d.groupby("speed").size())
q0=d.groupby("speed")[["length","width","len2800","wid2800","blank_length","blank_width","tail","p99","frac4000","median_T"]]

for k,v in keep.items(): pass
