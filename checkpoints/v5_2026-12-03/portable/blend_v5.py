#!/usr/bin/env python3
"""v5 blend: v0 smoke kept inside the plume, v4 head elsewhere / edge clean-up (params from v5_params.json, tuned on train tracks only). Needs numpy, scipy, rasterio.
python blend_v5.py --v0 class4.tif --v4 out_class.npy --conf out_conf.npy [--v3 class5_v3_filled.tif] --out v5.tif   (--v3 optional: burn must agree with v3 if given)"""
import argparse, numpy as np, rasterio
from scipy import ndimage as ndi
def blend(v0,v4,conf,v3=None,R=80,E=30,C=0.7,CB=0.8):
    fire=v0==20; sm=(v0==30)|fire; cl=ndi.binary_closing(sm,iterations=3); lab,_=ndi.label(cl); near=ndi.distance_transform_edt(~fire)<=R; ids=np.unique(lab[near&(lab>0)]); P=np.isin(lab,ids)&sm
    out=v4.copy(); ins=P&(v0==30)&(v4!=40)&(v4!=20)&(v4!=255); out[ins]=30
    dist=ndi.distance_transform_edt(ndi.binary_closing(P,iterations=1)); edge=ins&(dist<=E)&np.isin(v4,[10,11,15])&(conf>=C); out[edge]=v4[edge]
    ok=(conf>=CB) if v3 is None else ((v3==11)&(conf>=CB)); out[(out==11)&~ok]=10
    out[fire]=20; out[v0==255]=255; return out
if __name__=='__main__':
    ap=argparse.ArgumentParser(); [ap.add_argument('--'+k) for k in ['v0','v4','conf','v3','out']]; a=ap.parse_args()
    r=rasterio.open(a.v0); v0=r.read(1); o=blend(v0,np.load(a.v4),np.load(a.conf),rasterio.open(a.v3).read(1) if a.v3 else None); p=r.profile; p.update(dtype='uint8',nodata=255,compress='deflate')
    with rasterio.open(a.out,'w',**p) as d: d.write(o,1)
