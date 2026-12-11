# Part of the model-against-experiment film (docs: README, 'Melt pool with a moving free surface'). Works in /tmp/film3;
# exp.py needs the paper's supplementary video mmc4 (not in this repository). Order: sim.py per speed, exp.py, render.py.
import cv2, numpy as np, pickle
from scipy import ndimage as ndi
f="/mnt/user-data/uploads/ead69d53-1-s2.0-S2214860423002762-mmc4.mp4"
S=0.9125; x0,x1,y0,y1=697,1168,200,497
LABEL={0.4:300,0.7:254,1.0:212,1.6:172}
cap=cv2.VideoCapture(f); lut=None; out={k:[] for k in LABEL}
W,Hh=380,260                                   # crop in um: x from -330 to +50 around the front edge, y +-130
while True:
    ok,fr=cap.read()
    if not ok: break
    if lut is None:
        lut=fr[198:500,1184:1192].astype(np.float32).mean(1); lutT=np.linspace(4000,2000,len(lut))
    L=fr[170:525,105:590].astype(int); orange=(L[...,2]>150)&(L[...,2]-L[...,0]>70)
    if orange.sum()<15: continue
    sy=np.where(orange)[0].mean()+170
    speed=min(LABEL,key=lambda k:abs(LABEL[k]/0.703125-sy))
    P=fr[y0:y1,x0:x1]; hsv=cv2.cvtColor(P,cv2.COLOR_BGR2HSV)
    col=(hsv[...,1]>110)&(hsv[...,2]>90)
    lab,k=ndi.label(col)
    if k==0: continue
    sizes=ndi.sum(col,lab,range(1,k+1)); main=lab==(1+int(np.argmax(sizes)))
    if main.sum()<300: continue
    filled=ndi.binary_fill_holes(ndi.binary_closing(main,iterations=2)); hole=ndi.binary_opening(filled&~col,iterations=1)
    T=np.zeros(P.shape[:2],np.float32)
    px=P[main].astype(np.float32); d=((px[:,None,:]-lut[None,:,:])**2).sum(2); T[main]=lutT[d.argmin(1)]
    T[hole]=-1.0                                # saturated
    yy,xx=np.where(filled); rows=filled.sum(1); cy=int(np.round((np.arange(len(rows))*rows).sum()/rows.sum()))
    colsum=filled.sum(0); xs=np.where(colsum>=3)[0]; front=xs.max()
    # crop in pixels, pad as needed, then resample to 1 px per um
    pw0,pw1=int(round(330*S)),int(round(50*S)); ph=int(round(130*S))
    pad=np.zeros((T.shape[0]+2*ph+2,T.shape[1]+pw0+pw1+2),np.float32); pad[ph:ph+T.shape[0],pw0:pw0+T.shape[1]]=T
    crop=pad[cy:cy+2*ph,front:front+pw0+pw1]
    out[speed].append(cv2.resize(crop,(W,Hh),interpolation=cv2.INTER_NEAREST).astype(np.int16))
for k,v in out.items(): print(k,len(v))
pickle.dump({k:np.array(v) for k,v in out.items()},open("/tmp/film3/exp.pkl","wb"))
