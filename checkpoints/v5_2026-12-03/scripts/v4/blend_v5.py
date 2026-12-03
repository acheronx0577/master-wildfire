#!/usr/bin/env python3
"""v5 = v0 smoke kept inside the plume; v4 head used elsewhere and to clean clear land at plume edges. FIRE = v0 (asserted).
plume = connected components of closed(v0 smoke|fire) that come within R px of a v0 fire pixel.
 in plume & v0 SMOKE: out=SMOKE, except (a) v4 CLOUD stays CLOUD (pyroCu), (b) within E px of the plume boundary, if v4 says LAND/BURN/WATER with conf>=C -> v4 class (edge clean-up).
 outside plume: v4. BURN kept only where v4 BURN and v3_filled BURN agree and conf>=CB (else LAND).
Params R,E,C,CB tuned on the 15 TRAINING tracks only against the GOES/HMS referee points (objective: balanced LAND/SMOKE recall). Hades's 52 labels and held-out tracks NOT used."""
import sys, json, itertools, numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src')
from v2lib import ST, V, HELD
from osgeo import gdal; gdal.UseExceptions(); from scipy import ndimage as ndi
O=f'{V}/v4'; g=lambda p:gdal.Open(p).ReadAsArray()
def load(t):
    s=ST[t]; return dict(s=s,v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'),v4=g(f'{O}/tracks/{s}/{s}.class5_v4.tif'),conf=g(f'{O}/tracks/{s}/{s}.v4_conf.tif')/100.,v3=g(f'{V}/v3/tracks/{s}/{s}.class5_v3_filled.tif'))
_pc={}
def plume(d,R,key):
    if (key,R) in _pc: return _pc[(key,R)]
    fire=d['v0']==20; sm=(d['v0']==30)|fire; cl=ndi.binary_closing(sm,iterations=3); lab,n=ndi.label(cl)
    near=ndi.distance_transform_edt(~fire)<=R; ids=np.unique(lab[near&(lab>0)]); P=np.isin(lab,ids)&sm; _pc.clear(); _pc[(key,R)]=P; return P
def blend(d,R,E,C,CB,key):
    v0,v4,conf,v3=d['v0'],d['v4'],d['conf'],d['v3']; P=plume(d,R,key); out=v4.copy()
    ins=P&(v0==30)&(v4!=40)&(v4!=20)&(v4!=255); out[ins]=30
    if E>0:
        dist=ndi.distance_transform_edt(ndi.binary_closing(P,iterations=1)); edge=ins&(dist<=E)&np.isin(v4,[10,11,15])&(conf>=C); out[edge]=v4[edge]
    bad=(out==11)&~((v3==11)&(conf>=CB)); out[bad]=10
    out[v0==20]=20; out[v0==255]=255; return out
def refpred(t,out):
    ref=np.load(f'/workspace/master-fire/v4_plan/referee/ref_{t}.npz'); a=out[ref['rows'],ref['cols']]; return ref['ref'],a
if __name__=='__main__':
    TR=[t for t in ST if t not in HELD]; grid=list(itertools.product([30,80],[10,30,60,120],[0.5,0.7],[0.8])); acc={k:np.zeros(4) for k in grid}  # LANDok,Ln,SMOKEok,Sn
    for t in TR:
        d=load(t)
        for k in grid:
            out=blend(d,*k,key=t); R_,a=refpred(t,out); m=R_==1; n=R_==2
            acc[k]+=[((a[m]==10)|(a[m]==11)).sum(),m.sum(),(a[n]==30).sum(),n.sum()]
    rows=[]
    for k,v in acc.items(): lr=v[0]/v[1]; sr=v[2]/v[3]; rows.append((round((lr+sr)/2,4),round(lr,4),round(sr,4),k))
    rows.sort(reverse=True); print('top train-referee configs (bal,land,smoke,(R,E,C,CB)):'); [print(r) for r in rows[:6]]; print('worst',rows[-1])
    best=rows[0][3]; json.dump({'params':dict(zip(['R','E','C','CB'],best)),'train_grid':[{'bal':r[0],'land':r[1],'smoke':r[2],'cfg':r[3]} for r in rows]},open(f'{O}/v5/v5_params.json','w'),indent=1)
    cnts={}
    for t in ST:
        d=load(t); out=blend(d,*best,key=t); s=d['s']; assert int((out==20).sum())==int((d['v0']==20).sum())
        ref=gdal.Open(f'{V}/v3/tracks/{s}/{s}.class5_v3.tif'); import os; os.makedirs(f'{O}/v5/tracks/{s}',exist_ok=True)
        dr=gdal.GetDriverByName('GTiff').Create(f'{O}/v5/tracks/{s}/{s}.class5_v5.tif',ref.RasterXSize,ref.RasterYSize,1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES']); dr.SetGeoTransform(ref.GetGeoTransform()); dr.SetProjection(ref.GetProjection()); b=dr.GetRasterBand(1); b.WriteArray(out); b.SetNoDataValue(255); dr=None
        v=d['v0']!=255; cnts[t]={'fire_v0':int((d['v0']==20).sum()),'fire_v5':int((out==20).sum()),**{n:round(100*float((out[v]==c).sum())/v.sum(),2) for n,c in [('LAND',10),('BURN',11),('WATER',15),('SMOKE',30),('CLOUD',40)]}}
    json.dump(cnts,open(f'{O}/v5/class5_v5_shares.json','w'),indent=1); print('FIRE identical on',len(cnts),'tracks'); print({t:cnts[t] for t in HELD})
