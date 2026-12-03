#!/usr/bin/env python3
"""v9c: grow v9b detached CLOUD and UNSURE so the mask covers the visible
puff / haze halo. Clean training labels for a later fine-detail model.

Hades 10:55 AM PT 3 Dec 2026: the cyan CLOUD outline around the lower-right
track-09 puff was too tight (wispy halo, left lobe, lower edge, notches);
the magenta UNSURE veil (bottom-left of the same crop) had the same problem.

Grow is scoped to existing v9b CLOUD / UNSURE components (plus a local
neighbourhood). It must not connect into the fire-connected smoke column.
Fire stays v0. The dense column and turret tops stay SMOKE.
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g
from osgeo import gdal; gdal.UseExceptions()
from scipy import ndimage as ndi
from scipy.ndimage import generate_binary_structure
from PIL import Image, ImageDraw

O=f'{V}/v9c'
os.makedirs(f'{O}/tracks',exist_ok=True)
os.makedirs(f'{O}/figures',exist_ok=True)
os.makedirs(f'{O}/diffs',exist_ok=True)

# grow cuts (read off the two track-09 crop patches; applied to every
# detached v9b CLOUD / UNSURE component, not fit on the 52)
CLOUD_GROW=dict(ring_inner=25, ring_outer=80, margin=0.030, thresh_min=0.175, thresh_max=0.190,
                close_r=3, gap_px=6, area_min=50, bbox_pad=40, max_dist=18)
UNSURE_GROW=dict(ring_inner=20, ring_outer=80, margin=0.025, thresh_min=0.105, thresh_max=0.125,
                 close_r=5, gap_px=6, area_min=200, bbox_pad=50, max_dist=48,
                 land_extra=0.012)  # land must exceed thresh+land_extra; unlabeled uses thresh
print('CLOUD_GROW', CLOUD_GROW, 'UNSURE_GROW', UNSURE_GROW, flush=True)

S8=generate_binary_structure(2,2)

def feats(t): return np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r')
def v0_of(t): return g(f'{V}/layers4/tracks/{ST[t]}/{ST[t]}.class4.tif')
def v9b_of(t): return g(f'{V}/v9b/tracks/{ST[t]}.class5_v9b.tif')

def write_tif(path, arr, ref_path, nodata=255):
    ref=gdal.Open(ref_path)
    drv=gdal.GetDriverByName('GTiff')
    d=drv.Create(path, ref.RasterXSize, ref.RasterYSize, 1, gdal.GDT_Byte,
                 ['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection())
    d.GetRasterBand(1).WriteArray(arr); d.GetRasterBand(1).SetNoDataValue(nodata); d=None

def disk(r):
    y,x=np.ogrid[-r:r+1,-r:r+1]
    return (x*x+y*y)<=r*r

def main_column(v9b, v0, r65):
    """Fire-connected v9b SMOKE (touches dense core or v0 fire)."""
    smoke=v9b==30
    core=smoke & (r65>=0.40) & np.isfinite(r65)
    fire=v0==20
    if not smoke.any():
        return np.zeros(v9b.shape, bool)
    lab,n=ndi.label(smoke, S8)
    touch=np.zeros(n+1, dtype=bool)
    if core.any():
        touch[np.unique(lab[core])]=True
    if fire.any():
        # smoke adjacent to fire
        touch[np.unique(lab[ndi.binary_dilation(fire, S8) & smoke])]=True
    touch[0]=False
    return touch[lab]

def local_bg(r65, land, seed, p, valid):
    ring=ndi.binary_dilation(seed, iterations=p['ring_outer']) & ~ndi.binary_dilation(seed, iterations=p['ring_inner'])
    m=ring & land & valid & np.isfinite(r65)
    if int(m.sum())<80:
        m=ndi.binary_dilation(seed, iterations=p['ring_outer']+40) & ~ndi.binary_dilation(seed, iterations=p['ring_inner'])
        m=m & land & valid & np.isfinite(r65)
    if int(m.sum())<40:
        return 0.10
    return float(np.percentile(r65[m], 25))

def grow_components(seed_mask, r65, forbidden, land, valid, p):
    """Region-grow each component of seed_mask into r65>=local_thresh, then close+fill.
    Never enter `forbidden` (main column gap / fire / dense core)."""
    if not seed_mask.any():
        return np.zeros(seed_mask.shape, bool), []
    lab,n=ndi.label(seed_mask, S8)
    out=np.zeros(seed_mask.shape, bool)
    info=[]
    H,W=seed_mask.shape
    for i in range(1,n+1):
        area0=int((lab==i).sum())
        if area0<p['area_min']:
            # keep tiny seeds as-is (may merge via a neighbour's close)
            out[lab==i]=True
            continue
        rows=np.where((lab==i).any(1))[0]; cols=np.where((lab==i).any(0))[0]
        r0=max(0,int(rows[0])-p['bbox_pad']); r1=min(H,int(rows[-1])+1+p['bbox_pad'])
        c0=max(0,int(cols[0])-p['bbox_pad']); c1=min(W,int(cols[-1])+1+p['bbox_pad'])
        sl=(slice(r0,r1), slice(c0,c1))
        seed=lab[sl]==i
        rloc=r65[sl]; floc=forbidden[sl]; vloc=valid[sl]; lloc=land[sl]
        bg=local_bg(rloc, lloc, seed, p, vloc)
        thr=min(p['thresh_max'], max(p['thresh_min'], bg+p['margin']))
        dseed=ndi.distance_transform_edt(~seed)
        near=dseed<=p.get('max_dist', 80)
        r_ok=np.isfinite(rloc) & (rloc>=thr)
        # land is held to a slightly higher cut so we don't swallow terrain
        if p.get('land_extra', 0)>0:
            r_ok=r_ok & ((~lloc) | (rloc>=(thr+p['land_extra'])))
        cand=vloc & r_ok & near & ~floc
        # connected to this seed in the candidate field
        grow=seed | (cand & ~floc)
        glab,gn=ndi.label(grow, S8)
        keep=np.zeros(gn+1, bool)
        keep[np.unique(glab[seed])]=True
        keep[0]=False
        grown=keep[glab]
        # close + fill, then clip forbidden
        if p['close_r']>0 and grown.any():
            grown=ndi.binary_closing(grown, structure=disk(p['close_r']))
        grown=ndi.binary_fill_holes(grown)
        grown=grown & ~floc & vloc
        # closing may extend a few px past max_dist; keep holes (already filled)
        # but drop a thin exterior spill beyond max_dist + close_r
        cap=p.get('max_dist', 80)+p.get('close_r', 0)+2
        exterior=grown & (dseed>cap)
        grown=grown & ~exterior
        grown=ndi.binary_fill_holes(grown) & ~floc & vloc
        # keep only parts still connected to the original seed (closing must
        # not jump the gap and attach a remote blob)
        if grown.any() and not (grown & seed).any():
            grown=seed.copy()
        else:
            glab,gn=ndi.label(grown, S8)
            keep=np.zeros(gn+1, bool)
            keep[np.unique(glab[seed])]=True
            keep[0]=False
            grown=keep[glab]
        out[sl][grown]=True
        info.append(dict(area0=area0, area1=int(grown.sum()), bg=round(bg,4), thr=round(thr,4),
                         bbox=[int(rows[0]),int(rows[-1]),int(cols[0]),int(cols[-1])]))
    return out, info

def apply(t):
    v9b=v9b_of(t); v0=v0_of(t)
    r65=np.asarray(feats(t)[...,2])
    valid=(v0!=255) & np.isfinite(r65)
    land=v9b==10
    core=(v9b==30) & (r65>=0.40) & valid
    main=main_column(v9b, v0, r65)
    # forbidden: fire, dense core, and a gap around the main column
    fire=v0==20
    gap=ndi.binary_dilation(main, iterations=CLOUD_GROW['gap_px']) if main.any() else np.zeros(v9b.shape,bool)
    forbidden=fire | core | gap | (v0==255)

    cloud0=v9b==40
    uns0=v9b==45
    cloud1,cinfo=grow_components(cloud0, r65, forbidden, land, valid, CLOUD_GROW)
    # after cloud grow, those pixels are no longer available as unsure
    forbidden_u=forbidden | cloud1
    uns1,uinfo=grow_components(uns0, r65, forbidden_u, land, valid, UNSURE_GROW)
    # if grown cloud overlaps original or grown unsure, cloud wins (same puff)
    uns1=uns1 & ~cloud1
    # never drop an original unsure pixel unless cloud took it
    uns1=uns1 | (uns0 & ~cloud1)
    # never drop original cloud
    cloud1=cloud1 | cloud0

    out=v9b.copy()
    # write grown unsure first (only onto land/unlab/unsure — not smoke/fire/cloud)
    can_u=(out==0) | (out==10) | (out==45)
    out[uns1 & can_u]=45
    # cloud onto land/unlab/unsure (and any leftover detached crumbs already 40)
    can_c=(out==0) | (out==10) | (out==45) | (out==40)
    out[cloud1 & can_c]=40
    # safety stamps
    out[fire]=20
    out[core]=30
    assert ((out==20)==(v0==20)).all(), t
    assert (out[core]==30).all(), t
    assert not (out[main]==40).any(), (t,'cloud ate main column')
    assert not (out[main]==45).any(), (t,'unsure ate main column')
    return out, cloud1, uns1, main, dict(n_cloud_comp=len(cinfo), n_unsure_comp=len(uinfo),
                                         cloud_info=cinfo, unsure_info=uinfo)

# ---------------- run all tracks ----------------
DIFFS={}; MAPS={}
t0=time.time()
for t,s in ST.items():
    tt=time.time()
    out,c1,u1,main,info=apply(t)
    v9b=v9b_of(t); v0=v0_of(t)
    MAPS[t]=out
    # transitions
    codes=[0,10,11,15,20,30,40,45]
    trans={}
    ch=(v9b!=out)
    trans['any_change']=int(ch.sum())
    for a in codes:
        for b in codes:
            if a==b: continue
            n=int(((v9b==a)&(out==b)).sum())
            if n: trans[f'{a}->{b}']=n
    trans['fire_identical']=bool(((out==20)==(v0==20)).all())
    trans['main_col_changed']=int(((v9b!=out)&main).sum())
    DIFFS[t]=dict(n_cloud_comp=info['n_cloud_comp'], n_unsure_comp=info['n_unsure_comp'],
                  transitions=trans,
                  # compact: don't dump every component into the printed log
                  cloud_grew=int((c1&(v9b!=40)).sum()),
                  unsure_grew=int((u1&(v9b!=45)&(out==45)).sum()),
                  unsure_to_cloud=int(((v9b==45)&(out==40)).sum()))
    ref=f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'
    write_tif(f'{O}/tracks/{s}.class5_v9c.tif', out, ref)
    flag=np.zeros(out.shape,np.uint8)
    flag[(v9b!=40)&(out==40)]=1
    flag[(v9b!=45)&(out==45)]=2
    flag[(v9b==45)&(out==40)]=3
    write_tif(f'{O}/diffs/{s}.v9c_change.tif', flag, ref, nodata=0)
    write_tif(f'{O}/tracks/{s}.v9c_unsure_flag.tif', (out==45).astype(np.uint8), ref, nodata=0)
    print('v9c',t,'dt',round(time.time()-tt,1),'grew_c',DIFFS[t]['cloud_grew'],
          'grew_u',DIFFS[t]['unsure_grew'],'u->c',DIFFS[t]['unsure_to_cloud'],
          'any',trans['any_change'],'main_changed',trans['main_col_changed'], flush=True)

assert all(DIFFS[t]['transitions']['fire_identical'] for t in ST)
assert all(DIFFS[t]['transitions']['main_col_changed']==0 for t in ST)

# ---------------- scores & crop counts ----------------
J=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json'))
CLICKS=J['labels']
def truth_of(c):
    k=str(c['label']).upper().replace('BURN_SCAR','BURN')
    return {'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40}[k]
def score_arr(arr):
    y=np.array([truth_of(c) for c in CLICKS]); p=np.array([int(arr[int(c['row']),int(c['col'])]) for c in CLICKS])
    sm=y==30; cl=y==40
    return dict(n=52, accuracy=float((p==y).mean()),
                smoke_recall=float((p[sm]==30).mean()), smoke_hit=int(((p==30)&sm).sum()),
                cloud_acc_on_8=float((p[cl]==40).mean()), cloud_hit=int(((p==40)&cl).sum()),
                pred_counts={str(k):int((p==k).sum()) for k in [10,11,15,20,30,40,45,0,255]},
                clicks_now_unsure=int((p==45).sum()))

s09=ST['09']; v009=v0_of('09'); v9b09=v9b_of('09'); v9c=MAPS['09']
X09=np.asarray(feats('09')); sl=(slice(None),slice(2500,3900))
ok09=(v009[sl]!=255)&np.isfinite(X09[sl][...,2]); bright09=ok09&(X09[sl][...,2]>=0.40)
def cshare(arr):
    def sh(m):
        return {k:round(100*float((arr[sl][m]==c).mean()),1) for k,c in
                [('LAND',10),('SMOKE',30),('CLOUD',40),('UNSURE',45),('FIRE',20),('unlab',0)]}
    return dict(crop=sh(ok09), bright=sh(bright09))

scb=score_arr(v9b09); scc=score_arr(v9c)
print('SCORE v9b', scb, 'bright', cshare(v9b09), flush=True)
print('SCORE v9c', scc, 'bright', cshare(v9c), flush=True)
print('T09 CROP bright-column pixels changed', int(((v9b09!=v9c)[sl]&bright09).sum()), flush=True)
print('T09 CROP changes', {k:int(((v9b09==int(k.split('->')[0]))&(v9c==int(k.split('->')[1]))&np.zeros(v9c.shape,bool).__or__(False)).sum()) for k in []})

# crop transition table
crop=np.zeros(v9c.shape,bool); crop[sl]=True
crop_trans={}
for a in [0,10,11,15,20,30,40,45]:
    for b in [0,10,11,15,20,30,40,45]:
        if a==b: continue
        n=int(((v9b09==a)&(v9c==b)&crop).sum())
        if n: crop_trans[f'{a}->{b}']=n
all_trans={}
for t in ST:
    for k,v in DIFFS[t]['transitions'].items():
        if k in ('any_change','fire_identical','main_col_changed'): continue
        all_trans[k]=all_trans.get(k,0)+v
print('T09 CROP trans', crop_trans, 'any', int(((v9b09!=v9c)&crop).sum()), flush=True)
print('ALL trans', all_trans, flush=True)
print('52 clicks changed:')
for c in CLICKS:
    r,col=int(c['row']),int(c['col'])
    if v9b09[r,col]!=v9c[r,col]:
        print('  ', c['label'], r, col, 'v9b', int(v9b09[r,col]), 'v9c', int(v9c[r,col]))

RESULTS=dict(
    rules=dict(cloud_grow=CLOUD_GROW, unsure_grow=UNSURE_GROW),
    note=('v9c grows existing v9b CLOUD and UNSURE components into a local '
          'neighbourhood where r65 >= min(max(bg+margin, thresh_min), thresh_max), '
          'bg = p25 of land in a ring around the component. Then morphological '
          'close + hole fill. A gap of gap_px around the fire-connected smoke '
          'column is forbidden. Grown cloud wins over unsure where they overlap. '
          'These are clean training labels; the held-out model must not use this grow.'),
    per_track={t:{k:v for k,v in DIFFS[t].items()} for t in ST},
    totals=all_trans,
    track09_crop_transitions=crop_trans,
    track09_crop_any=int(((v9b09!=v9c)&crop).sum()),
    track09_bright_changed=int(((v9b09!=v9c)[sl]&bright09).sum()),
    hades52_v9b=scb, hades52_v9c=scc,
    track09_bright_v9b=cshare(v9b09), track09_bright_v9c=cshare(v9c),
    elapsed_s=round(time.time()-t0,1),
)
json.dump(RESULTS, open(f'{O}/v9c_metrics.json','w'), indent=1)

# ---------------- figures ----------------
COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),30:(225,205,120),
     40:(250,250,250),45:(180,80,220),0:(120,120,120),255:(0,0,0)}
CYAN=(0,255,255); MAG=(255,0,255)
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im)
    d.rectangle([0,0,min(img.shape[1],len(txt)*7+16),16],fill=(0,0,0))
    d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)
def thick_outline(mask, w=3):
    if not mask.any(): return mask
    dil=ndi.binary_dilation(mask, iterations=w)
    ero=ndi.binary_erosion(mask, iterations=1) if mask.sum()>10 else np.zeros_like(mask)
    return dil & ~ero

st=lambda a,lo,hi: np.clip(np.nan_to_num((a-lo)/(hi-lo)),0,1)
tc=(np.dstack([st(X09[...,2],0,.4),st(X09[...,1],0,.4),st(X09[...,0],0,.4)])*255).astype(np.uint8)

# 1) full crop true colour | v9b | v9c
q=2
tc_c=tc[sl].copy(); v9bp=paint(v9b09)[sl].copy(); v9cp=paint(v9c)[sl].copy()
ol_c=thick_outline((v9c==40)[sl], 3); ol_u=thick_outline((v9c==45)[sl], 3)
# also show v9b outlines in the v9b panel only
ol_c_b=thick_outline((v9b09==40)[sl], 3); ol_u_b=thick_outline((v9b09==45)[sl], 3)
tc_c[ol_c]=CYAN; tc_c[ol_u]=MAG
v9bp[ol_c_b]=CYAN; v9bp[ol_u_b]=MAG
v9cp[ol_c]=CYAN; v9cp[ol_u]=MAG
panels=[lab(tc_c[::q,::q],'true colour (track 09 cols 2500-3900) + v9c outlines'),
        lab(v9bp[::q,::q],'v9b (its own outlines)'),
        lab(v9cp[::q,::q],'v9c')]
w=panels[0].shape[1]
lg=Image.new('RGB',(w,36),(15,15,15)); d=ImageDraw.Draw(lg); x=6
for n,c in [('LAND',COL[10]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40]),
            ('UNSURE',COL[45]),('CLOUD outline',CYAN),('UNSURE outline',MAG)]:
    d.rectangle([x,8,x+12,20],fill=c,outline=(255,255,255)); d.text((x+16,8),n,fill=(255,255,255)); x+=16+len(n)*7+16
fig=np.concatenate(panels+[np.asarray(lg)],0)
p1=f'{O}/figures/v9c_track09_plume.png'
Image.fromarray(fig).save(p1)
print('wrote', p1, fig.shape, flush=True)

# 2) zoomed crop matching Hades's puff screenshot (true colour + new cyan, and magenta under it)
# puff ~ rows 652-827, cols 3489-3751; his frame includes plume top and right haze
pr,pc=slice(580,900), slice(3320,3900)
def zoom_tc_outline(rsl,csl, cloud=True, uns=True, title='', path=''):
    im=tc[rsl,csl].copy()
    if cloud:
        im[thick_outline((v9c==40)[rsl,csl], 2)]=CYAN
    if uns:
        im[thick_outline((v9c==45)[rsl,csl], 2)]=MAG
    # 2x upsample for readability (50 m pixels)
    im=np.repeat(np.repeat(im,2,0),2,1)
    Image.fromarray(lab(im, title)).save(path)
    print('wrote', path, im.shape, flush=True)

zoom_tc_outline(pr,pc, True, True, 'v9c  track 09 puff  (cyan=CLOUD, magenta=UNSURE)',
                f'{O}/figures/v9c_track09_puff_zoom.png')

# 3) zoomed veil like his second screenshot (wide, haze to the right)
# veil bbox 707-898, 2739-2963; haze extends right
vr,vc=slice(640,900), slice(2580,3500)
zoom_tc_outline(vr,vc, False, True, 'v9c  track 09 bottom-left veil  (magenta=UNSURE)',
                f'{O}/figures/v9c_track09_veil_zoom.png')

# also a side-by-side puff zoom: v9b outline vs v9c outline on true colour
def outline_on_tc(rsl,csl, mask, color):
    im=tc[rsl,csl].copy(); im[thick_outline(mask[rsl,csl],2)]=color; return np.repeat(np.repeat(im,2,0),2,1)
puff_v9b=outline_on_tc(pr,pc, v9b09==40, CYAN)
# also show v9b unsure in magenta on left panel
tmp=tc[pr,pc].copy(); tmp[thick_outline((v9b09==40)[pr,pc],2)]=CYAN; tmp[thick_outline((v9b09==45)[pr,pc],2)]=MAG
puff_v9b=np.repeat(np.repeat(tmp,2,0),2,1)
tmp=tc[pr,pc].copy(); tmp[thick_outline((v9c==40)[pr,pc],2)]=CYAN; tmp[thick_outline((v9c==45)[pr,pc],2)]=MAG
puff_v9c=np.repeat(np.repeat(tmp,2,0),2,1)
side=np.concatenate([lab(puff_v9b,'v9b outline'), lab(puff_v9c,'v9c outline')], 1)
Image.fromarray(side).save(f'{O}/figures/v9c_track09_puff_v9b_vs_v9c.png')
print('wrote puff compare', side.shape, flush=True)
tmp=tc[vr,vc].copy(); tmp[thick_outline((v9b09==45)[vr,vc],2)]=MAG
veil_b=np.repeat(np.repeat(tmp,2,0),2,1)
tmp=tc[vr,vc].copy(); tmp[thick_outline((v9c==45)[vr,vc],2)]=MAG
veil_c=np.repeat(np.repeat(tmp,2,0),2,1)
sideu=np.concatenate([lab(veil_b,'v9b outline'), lab(veil_c,'v9c outline')], 1)
Image.fromarray(sideu).save(f'{O}/figures/v9c_track09_veil_v9b_vs_v9c.png')
print('wrote veil compare', sideu.shape, flush=True)
print('DONE in', round(time.time()-t0,1),'s', flush=True)
