#!/usr/bin/env python3
import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src')
from v2lib import *
from PIL import Image, ImageDraw
O=f'{V}/v2'; COL={10:(46,160,60),11:(139,90,43),20:(255,40,40),30:(240,200,0),40:(245,245,245),255:(90,90,90)}
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im); d.rectangle([0,0,len(txt)*7+8,16],fill=(0,0,0)); d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)
g=lambda p:gdal.Open(p).ReadAsArray(); step=3
for t in ['09','11','13']:
    s,src,h,F,ok=load(t); st=lambda a,lo,hi: np.clip((a-lo)/(hi-lo),0,1)
    tc=(np.dstack([st(F['r65'],0,.4),st(F['r54'],0,.4),st(F['r46'],0,.4)])*255).astype(np.uint8)
    v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'); v2=g(f'{O}/tracks/{s}/{s}.class4_v2.tif'); sw=step if t!='13' else 2
    pn=[lab(x[::sw,::sw],n) for x,n in [(tc,f'track {t} true colour ({"HELD-OUT" if t in HELD else "train/seed track"})'),(paint(v0),'v0'),(paint(v2),'v2 (gray = uncertain cluster)')]]
    Image.fromarray(np.concatenate(pn,0)).save(f'{O}/figures/v0_vs_v2_track{t}.png')
# overview: v0 | v2 strips for all tracks
rows=[]
for t,s in ST.items():
    v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'); v2=g(f'{O}/tracks/{s}/{s}.class4_v2.tif'); w=v0.shape[1]; f=-(-w//590)
    a=lab(paint(v0)[::f,::f],f'{t} v0'); b=lab(paint(v2)[::f,::f],f'{t} v2'+(' HELD-OUT' if t in HELD else '')); H=max(a.shape[0],b.shape[0])
    pad=lambda x: np.pad(x,((0,H-x.shape[0]),(0,600-x.shape[1]),(0,0)),constant_values=0)
    rows.append(np.concatenate([pad(a),pad(b)],1))
Image.fromarray(np.concatenate(rows,0)).save(f'{O}/figures/overview_v0_vs_v2.png')
