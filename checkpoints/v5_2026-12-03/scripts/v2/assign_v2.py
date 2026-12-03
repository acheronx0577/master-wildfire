#!/usr/bin/env python3
"""Steps 1-4 of Option A. Seeds + cluster assignment use ONLY the non-held-out tracks (HELD in v2lib). Held-out tracks are only
looked up through the finished LUT afterwards (inference). Purity/support thresholds fixed a priori (before any held-out score)."""
import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src')
from v2lib import *
PURITY=0.80; MIN_SEEDS=50; MIN_COV=0.05; BURN_SHARE=0.50
O=f'{V}/v2'; os.makedirs(f'{O}/seeds',exist_ok=True); os.makedirs(f'{O}/tracks',exist_ok=True)
log=open(f'{O}/assign_v2.log','w')
def pr(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); log.write(s+'\n'); log.flush()
assert all('2669100' not in s for s in ST.values())
train=[t for t in ST if t not in HELD]
pr('HELD-OUT (never seeded, never assigned):',HELD); pr('TRAIN tracks used for seeds+assignment:',train)
N=100000; cnt=np.zeros((N,5),np.int64)  # cols: 10,11,30,40 seeds, total valid px
cmap={10:0,11:1,30:2,40:3}; per_track={}
for t in train:                                   # <-- the only loop that reads pixels for seeding/assignment
    s,src,h,F,ok=load(t); S,fl=seeds(F,ok,h)
    hv=h[ok]; cnt[:,4]+=np.bincount(hv,minlength=N)
    ps={}
    for c,i in cmap.items():
        m=(S==c)&ok; cnt[:,i]+=np.bincount(h[m],minlength=N); ps[c]=int(m.sum())
    per_track[t]={'valid':int(ok.sum()),'floor_r46':fl,**{str(k):v for k,v in ps.items()}}
    pr(t,per_track[t])
    o=gdal.GetDriverByName('GTiff').Create(f'{O}/seeds/{s}.seeds_TRAIN.tif',h.shape[1],h.shape[0],1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES'])
    o.SetGeoTransform(src.GetGeoTransform()); o.SetProjection(src.GetProjection()); o.GetRasterBand(1).WriteArray(S); o.GetRasterBand(1).SetNoDataValue(0); o=None
tot={str(c):int(cnt[:,i].sum()) for c,i in cmap.items()}; pr('seed totals (train):',tot)
fire=set(fire_clusters().tolist())
J0=json.load(open(f'{V}/layers4/cluster_to_class4_v0.json'))['clusters']
lut={}; info={}
for k in sorted(int(x) for x in J0):
    land,burn,smk,cld,n=cnt[k]; ns=int(land+burn+smk+cld)
    if k in fire: lut[k]=20; info[k]=dict(cls=20,why='FIRE frozen (upstream list)'); continue
    d=dict(n_train_px=int(n),seeds=dict(LAND=int(land),BURN=int(burn),SMOKE=int(smk),CLOUD=int(cld)),n_seeds=ns)
    if ns<MIN_SEEDS: d.update(cls=0,why=f'low support (<{MIN_SEEDS} seeds)')
    elif ns/max(n,1)<MIN_COV: d.update(cls=0,why=f'low seed coverage ({ns/max(n,1):.3f}<{MIN_COV} of cluster px)')
    else:
        lay={10:land+burn,30:smk,40:cld}; top=max(lay,key=lay.get); pur=lay[top]/ns; d['purity']=round(float(pur),3)
        if pur<PURITY: d.update(cls=0,why=f'mixed (purity {pur:.2f}<{PURITY})')
        else:
            c=top
            if top==10 and burn/max(land+burn,1)>=BURN_SHARE: c=11
            d.update(cls=c,why='assigned')
    lut[k]=d['cls']; info[k]=d
json.dump({'held_out':HELD,'train':train,'seed_params':P,'purity':PURITY,'min_seed_coverage':MIN_COV,'min_seeds':MIN_SEEDS,'burn_share':BURN_SHARE,'per_track_seeds':per_track,
           'seed_totals_train':tot,'clusters':{str(k):v for k,v in info.items()}},open(f'{O}/cluster_assignment_v2.json','w'),indent=1)
from collections import Counter
pr('cluster outcome counts:',dict(Counter(v['cls'] for v in info.values())),'of',len(info),'(0 = UNCERTAIN)')
# step 4: v2 maps for all 19 tracks (LUT lookup only). 255 = NoData; UNCERTAIN also 255 in class4_v2, flagged in .uncertain.tif; _filled uses v0 class
keys=np.array(sorted(lut)); vals=np.array([lut[k] for k in keys],np.uint8)
cnt_out={}
for t,s in ST.items():
    src=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'); h=src.ReadAsArray(); v=h>=0
    idx=np.searchsorted(keys,np.where(v,h,keys[0])); known=v&(keys[np.minimum(idx,len(keys)-1)]==h)
    c=np.full(h.shape,255,np.uint8); c[known]=vals[idx[known]]; unc=v&(c==0); c[c==0]=255   # unknown cluster ids (none expected) -> uncertain
    unc=v&(c==255); v0=gdal.Open(f'{V}/layers4/tracks/{s}/{s}.class4.tif').ReadAsArray(); filled=c.copy(); filled[unc]=v0[unc]
    od=f'{O}/tracks/{s}'; os.makedirs(od,exist_ok=True)
    def wr(name,a,md):
        o=gdal.GetDriverByName('GTiff').Create(f'{od}/{s}.{name}.tif',a.shape[1],a.shape[0],1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES'])
        o.SetGeoTransform(src.GetGeoTransform()); o.SetProjection(src.GetProjection()); o.SetMetadata(md); b=o.GetRasterBand(1); b.WriteArray(a); b.SetNoDataValue(255); o=None
    wr('class4_v2',c,{'codes':'10 LAND,11 burn scar,20 FIRE,30 SMOKE,40 CLOUD,255 NoData OR UNCERTAIN cluster (see .uncertain.tif)','version':'v2 physics-seeded cluster assignment'})
    wr('uncertain',np.where(v,unc.astype(np.uint8),255).astype(np.uint8),{'encoding':'1 uncertain cluster,0 assigned,255 NoData'})
    wr('class4_v2_filled',filled,{'codes':'as class4_v2 but UNCERTAIN clusters take the v0 class'})
    cnt_out[t]={'valid':int(v.sum()),'v0_fire':int((v0==20).sum()),'v2_fire':int((c==20).sum()),'v2_filled_fire':int((filled==20).sum()),
                **{f'v2_{n}':int((c==k).sum()) for n,k in [('land',10),('burn',11),('smoke',30),('cloud',40)]},'v2_uncertain':int(unc.sum()),
                **{f'v0_{n}':int((v0==k).sum()) for n,k in [('land',10),('burn',11),('smoke',30),('cloud',40)]}}
    pr(t,'HELD' if t in HELD else 'train',cnt_out[t])
json.dump(cnt_out,open(f'{O}/class4_v2_pixel_counts.json','w'),indent=1)
