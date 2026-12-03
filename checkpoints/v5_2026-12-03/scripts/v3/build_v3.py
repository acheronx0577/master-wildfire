#!/usr/bin/env python3
"""v3: no model training. Pixel physics tests (VIS/NIR/SWIR + 11um dT vs local clear land + 1.88um + NDWI) -> cluster voting on TRAIN tracks only
-> final map = pixel test where confident, else cluster class, else UNCERTAIN; LAND/SMOKE smoothing; FIRE frozen = v0 FIRE pixels.
Codes class5_v3.tif: 10 LAND, 11 burn scar, 15 WATER, 20 FIRE, 30 SMOKE, 40 CLOUD, 255 NoData, 0 = UNCERTAIN (unresolved, strict map).
class5_v3_filled.tif: uncertain pixels filled with nearest confident non-fire class (flag in .uncertain.tif). pyrocu.tif: 1 = CLOUD pixels within 3 km-ish
(60 px) of FIRE (pyrocumulus candidate)."""
import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v3/src')
from v3lib import *
PUR=0.70; MINC=50; COV=0.05; BURNSH=0.35
O=V3; os.makedirs(f'{O}/tracks',exist_ok=True); log=open(f'{O}/build_v3.log','w')
def pr(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); log.write(s+'\n'); log.flush()
train=[t for t in ST if t not in HELD]; pr('HELD-OUT (not used for tuning, voting):',HELD); pr('TRAIN (votes):',train)
N=100000; cnt=np.zeros((N,7),np.int64)   # land,water,smoke,cloud,burn,total ok, fire(unused)
IDX={10:0,15:1,30:2,40:3}
for t in train:
    s,src,h,F,ok=load3(t); D=ctx(F,ok); cls,brn,info=pixel_classes(F,D,ok,h); pr(t,{k:int(((cls==k)&ok).sum()) for k in IDX},'burn',int(brn.sum()),info)
    cnt[:,5]+=np.bincount(h[ok],minlength=N)
    for c,i in IDX.items(): cnt[:,i]+=np.bincount(h[(cls==c)&ok],minlength=N)
    cnt[:,4]+=np.bincount(h[brn&ok&(cls!=40)&(cls!=15)],minlength=N)
fire=set(fire_clusters().tolist()); lut={}; info={}
for k in sorted(int(x) for x in json.load(open(f'{V}/layers4/cluster_to_class4_v0.json'))['clusters']):
    if k in fire: lut[k]=20; info[k]=dict(cls=20,why='FIRE frozen'); continue
    land,wat,smk,cld,brn,n,_=cnt[k]; ns=int(land+wat+smk+cld); d=dict(n_train_px=int(n),votes=dict(LAND=int(land),WATER=int(wat),SMOKE=int(smk),CLOUD=int(cld)),burn_px=int(brn),n_confident=ns)
    if ns<MINC: d.update(cls=0,why=f'low support (<{MINC})')
    elif ns/max(n,1)<COV: d.update(cls=0,why=f'low coverage ({ns/max(n,1):.3f})')
    else:
        v={10:land,15:wat,30:smk,40:cld}; top=max(v,key=v.get); pur=v[top]/ns; d['purity']=round(float(pur),3)
        if pur<PUR: d.update(cls=0,why=f'mixed (purity {pur:.2f})')
        else: d.update(cls=top,why='assigned',burn_cluster=bool(top==10 and brn/max(land,1)>=BURNSH))
    lut[k]=d['cls']; info[k]=d
json.dump({'held_out':HELD,'train':train,'P3':P3,'purity':PUR,'min_conf':MINC,'min_cov':COV,'burn_share':BURNSH,'clusters':{str(k):v for k,v in info.items()}},open(f'{O}/cluster_assignment_v3.json','w'),indent=1)
from collections import Counter; pr('cluster outcomes (0=uncertain):',dict(Counter(v['cls'] for v in info.values())))
keys=np.array(sorted(lut)); vals=np.array([lut[k] for k in keys],np.uint8); bclu=np.array([bool(info[k].get('burn_cluster',False)) for k in keys]); upb=None
J0=json.load(open(f'{V}/layers4/cluster_to_class4_v0.json'))['clusters']; upb=np.array([J0[str(k)]['class']==11 for k in keys])
cnt_out={}
def wr(od,name,a,src,md):
    o=gdal.GetDriverByName('GTiff').Create(f'{od}/{name}',a.shape[1],a.shape[0],1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES'])
    o.SetGeoTransform(src.GetGeoTransform()); o.SetProjection(src.GetProjection()); o.SetMetadata(md); b=o.GetRasterBand(1); b.WriteArray(a); b.SetNoDataValue(255); o=None
for t,s in ST.items():
    s,src,h,F,ok=load3(t); D=ctx(F,ok); cls,brn,info_t=pixel_classes(F,D,ok,h)
    v0=gdal.Open(f'{V}/layers4/tracks/{s}/{s}.class4.tif').ReadAsArray(); fire=(v0==20); valid=h>=0
    ix=np.minimum(np.searchsorted(keys,np.where(valid,h,keys[0])),len(keys)-1); cl=np.where(valid&(keys[ix]==h),vals[ix],0)
    c=cls.copy(); un=(c==0)&valid; c[un]=np.where(np.isin(cl[un],[10,15,30,40]),cl[un],0)
    # smoothing: LAND<->SMOKE only, 7x7 window majority >=0.6 (cloud/water/fire untouched)
    L=(c==10).astype(np.float32); S=(c==30).astype(np.float32); den=np.maximum(ndi.uniform_filter(L+S,7),1e-6); fL=ndi.uniform_filter(L,7)/den; fS=ndi.uniform_filter(S,7)/den
    sw1=(c==30)&(fL>=0.6); sw2=(c==10)&(fS>=0.6); c[sw1]=10; c[sw2]=30; nsm=int(sw1.sum()+sw2.sum())
    # burn sub-code on LAND: pixel test OR train-vote burn cluster; (physics only; upstream list NOT used here)
    bpx=(c==10)&(brn|np.where(valid&(keys[ix]==h),bclu[ix],False))
    cb=c.copy(); cb[bpx]=11
    cub=cb.copy(); cub[(~valid)|(~ok&(cub==0))]=255
    cub[fire]=20; cub[~valid]=255
    unc=(cub==0)&valid
    # filled: nearest confident non-fire class
    conf=(cub!=0)&(cub!=255)&(cub!=20); idxs=ndi.distance_transform_edt(~conf,return_distances=False,return_indices=True)
    filled=cub.copy(); filled[unc]=cub[idxs[0][unc],idxs[1][unc]]
    # pyroCu: cloud within 60px of fire
    dfire=ndi.distance_transform_edt(~fire); pyro=((cub==40)&(dfire<=60)).astype(np.uint8); pyro[~valid]=255
    od=f'{O}/tracks/{s}'; os.makedirs(od,exist_ok=True); md={'version':'class5 v3 (no training)','codes':'10 LAND,11 burn scar,15 WATER,20 FIRE,30 SMOKE,40 CLOUD,0 UNCERTAIN(strict),255 NoData'}
    wr(od,f'{s}.class5_v3.tif',cub,src,md); wr(od,f'{s}.class5_v3_filled.tif',filled,src,{**md,'note':'UNCERTAIN filled by nearest confident class'})
    wr(od,f'{s}.uncertain.tif',np.where(valid,unc.astype(np.uint8),255).astype(np.uint8),src,{'encoding':'1 uncertain,0 not,255 NoData'}); wr(od,f'{s}.pyrocu.tif',pyro,src,{'encoding':'1 = CLOUD within 60px of FIRE'})
    cnt_out[t]={'valid':int(valid.sum()),'v0_fire':int(fire.sum()),'v3_fire':int((cub==20).sum()),'v3_filled_fire':int((filled==20).sum()),'smoothed_px':nsm,
        **{f'v3_{n}':int((cub==k).sum()) for n,k in [('land',10),('burn',11),('water',15),('smoke',30),('cloud',40)]},'v3_uncertain':int(unc.sum()),'pyrocu_px':int((pyro==1).sum())}
    pr(t,'HELD' if t in HELD else 'train',cnt_out[t])
json.dump(cnt_out,open(f'{O}/class5_v3_pixel_counts.json','w'),indent=1)
