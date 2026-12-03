#!/usr/bin/env python3
"""v9b: relabel the faint detached bottom-right puff as CLOUD, and flag the
faint bottom-left veil as UNSURE (probable cloud). Hades 10:43 AM PT, 3 Dec 2026.

Applied consistently to all 19 tracks of 26-681-00. The fire-connected dense
column and turret tops stay SMOKE. Fire stays v0. CPU only. No commit.
"""
import sys, os, json, numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g
from osgeo import gdal; gdal.UseExceptions()
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

O=f'{V}/v9b'
os.makedirs(f'{O}/tracks',exist_ok=True)
os.makedirs(f'{O}/figures',exist_ok=True)
os.makedirs(f'{O}/diffs',exist_ok=True)

# --- principled cuts (set from the two track-09 crop patches Hades pointed at;
#     applied to every track; not fit on the 52 clicks) ---
# CLOUD: faint v9-smoke components that do not touch the dense (r65>=0.40) core
# and are far from fire. The bottom-right puff is r65 med=0.23, d_core=225 px,
# d_fire=942 px. The main column's faint fringe has d_core=1 px (touches the core).
CLOUD=dict(r65_lo=0.18, r65_hi=0.35, r65_med_max=0.32, d_core_min=80, d_fire_min=200, area_min=200)
# UNSURE / probable-cloud (class 45): slightly-bright v9-unlabeled pixels
# (below the r65=0.20 smoke floor) in a coherent patch, separated from the
# dense core and from fire. The bottom-left veil is r65 med=0.14, mostly
# unlabeled, d_core=139 px, d_fire=331 px.
UNSURE=dict(r65_lo=0.12, r65_hi=0.20, d_core_min=50, d_fire_min=150, area_min=500)
UNSURE_CODE=45
print('CLOUD_RULE', CLOUD, 'UNSURE_RULE', UNSURE, 'UNSURE_CODE', UNSURE_CODE, flush=True)

def feats(t): return np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r')
def v0_of(t): return g(f'{V}/layers4/tracks/{ST[t]}/{ST[t]}.class4.tif')
def v9_of(t): return g(f'{V}/v9/tracks/{ST[t]}.class5_v9.tif')

def write_tif(path, arr, ref_path, nodata=255):
    ref=gdal.Open(ref_path)
    drv=gdal.GetDriverByName('GTiff')
    dt=gdal.GDT_Byte
    d=drv.Create(path, ref.RasterXSize, ref.RasterYSize, 1, dt, ['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection())
    d.GetRasterBand(1).WriteArray(arr); d.GetRasterBand(1).SetNoDataValue(nodata); d=None

def apply_v9b(t):
    v9=v9_of(t); v0=v0_of(t)
    X=np.asarray(feats(t)); r65=X[...,2]
    ok=(v0!=255)&np.isfinite(r65)
    out=v9.copy()
    core=(v9==30)&(r65>=0.40)&ok
    d_fire=ndi.distance_transform_edt(~(v0==20)) if (v0==20).any() else np.full(v9.shape, 9999.0)
    d_core=ndi.distance_transform_edt(~core) if core.any() else np.full(v9.shape, 9999.0)

    # faint detached smoke -> CLOUD
    faint=(v9==30)&(r65>=CLOUD['r65_lo'])&(r65<CLOUD['r65_hi'])&ok&(v0!=20)
    lab,n=ndi.label(faint, structure=np.ones((3,3)))
    cloud_m=np.zeros(v9.shape,bool)
    n_cloud_comp=0
    for i in range(1,n+1):
        m=lab==i
        if int(m.sum())<CLOUD['area_min']: continue
        if float(d_core[m].min())<CLOUD['d_core_min']: continue
        if float(d_fire[m].min())<CLOUD['d_fire_min']: continue
        if float(np.median(r65[m]))>CLOUD['r65_med_max']: continue
        cloud_m[m]=True; n_cloud_comp+=1
    # never overwrite fire, never overwrite dense-core smoke
    cloud_m[v0==20]=False
    cloud_m[core]=False
    # fill SMOKE holes inside a new-cloud component (e.g. the slightly
    # brighter core of the track-09 bottom-right puff, r65~0.37, enclosed
    # by the faint body). Land/fire/core are left alone.
    if cloud_m.any():
        labc,nc=ndi.label(cloud_m, structure=np.ones((3,3)))
        hole_m=np.zeros(v9.shape,bool)
        for i in range(1,nc+1):
            fh=ndi.binary_fill_holes(labc==i)
            h=fh & ~(labc==i) & (v9==30) & (v0!=20) & (~core)
            hole_m[h]=True
        cloud_m[hole_m]=True
    out[cloud_m]=40

    # unlabeled faint veil -> UNSURE (45)
    veil=(v9==0)&(r65>=UNSURE['r65_lo'])&(r65<UNSURE['r65_hi'])&ok&(v0!=20)
    lab2,n2=ndi.label(veil, structure=np.ones((3,3)))
    uns_m=np.zeros(v9.shape,bool)
    n_uns_comp=0
    for i in range(1,n2+1):
        m=lab2==i
        if int(m.sum())<UNSURE['area_min']: continue
        if float(d_core[m].min())<UNSURE['d_core_min']: continue
        if float(d_fire[m].min())<UNSURE['d_fire_min']: continue
        uns_m[m]=True; n_uns_comp+=1
    uns_m[v0==20]=False
    uns_m[core]=False
    uns_m[cloud_m]=False
    out[uns_m]=UNSURE_CODE

    # fire identity
    assert ((out==20)==(v0==20)).all(), t
    # dense core smoke unchanged
    assert (out[core]==30).all(), t
    return out, cloud_m, uns_m, dict(n_cloud_comp=n_cloud_comp, n_unsure_comp=n_uns_comp,
                                     n_smoke_to_cloud=int(cloud_m.sum()), n_unlab_to_unsure=int(uns_m.sum()))

# apply all tracks
DIFFS={}; MAPS={}; CLOUD_M={}; UNS_M={}
trans_all={}  # (from,to) -> count
for t,s in ST.items():
    out,cm,um,info=apply_v9b(t)
    v9=v9_of(t); v0=v0_of(t)
    MAPS[t]=out; CLOUD_M[t]=cm; UNS_M[t]=um
    # transition counts
    tr={}
    for a,b,name in [(v9==30, out==40, '30->40'),
                     (v9==0, out==45, '0->45'),
                     (v9==10, out==45, '10->45'),
                     (v9==30, out==45, '30->45'),
                     (v9!=out, np.ones(v9.shape,bool), 'any_change')]:
        tr[name]=int((a&b).sum()) if name!='any_change' else int((v9!=out).sum())
    # residual unexpected changes
    expected=(cm)|(um)
    unexpected=int(((v9!=out)&~expected).sum())
    tr['unexpected']=unexpected
    # fire / core
    tr['fire_identical']=bool(((out==20)==(v0==20)).all())
    DIFFS[t]=dict(info=info, transitions=tr)
    trans_all[t]=tr
    ref=f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'
    write_tif(f'{O}/tracks/{s}.class5_v9b.tif', out, ref)
    # flag layer: 1=CLOUD-from-v9-smoke, 2=UNSURE
    flag=np.zeros(out.shape,np.uint8)
    flag[cm]=1; flag[um]=2
    write_tif(f'{O}/diffs/{s}.v9b_change.tif', flag, ref, nodata=0)
    write_tif(f'{O}/tracks/{s}.v9b_unsure_flag.tif', (um.astype(np.uint8)), ref, nodata=0)
    print('v9b',t,info,tr, flush=True)

# prove only expected changes
assert all(DIFFS[t]['transitions']['unexpected']==0 for t in ST)
assert all(DIFFS[t]['transitions']['fire_identical'] for t in ST)

# ---- scores ----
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

s09=ST['09']; v009=v0_of('09'); v9_09=v9_of('09'); v9b=MAPS['09']
X09=np.asarray(feats('09')); sl=(slice(None),slice(2500,3900))
ok09=(v009[sl]!=255)&np.isfinite(X09[sl][...,2]); bright09=ok09&(X09[sl][...,2]>=0.40)
def cshare(arr):
    def sh(m):
        return {k:round(100*float((arr[sl][m]==c).mean()),1) for k,c in
                [('LAND',10),('SMOKE',30),('CLOUD',40),('UNSURE',45),('FIRE',20),('unlab',0)]}
    return dict(crop=sh(ok09), bright=sh(bright09))

sc9=score_arr(v9_09); scb=score_arr(v9b)
print('SCORE v9 ', sc9, 'bright', cshare(v9_09), flush=True)
print('SCORE v9b', scb, 'bright', cshare(v9b), flush=True)

# crop-only diff counts
cm09=CLOUD_M['09']; um09=UNS_M['09']
crop=np.zeros(v9_09.shape,bool); crop[sl]=True
print('T09 CROP smoke->cloud', int((cm09&crop).sum()), 'unlab->unsure', int((um09&crop).sum()),
      'any change in crop', int(((v9_09!=v9b)&crop).sum()),
      'change outside crop', int(((v9_09!=v9b)&~crop&(v009!=255)).sum()), flush=True)
print('T09 CROP bright-column pixels changed', int(((v9_09!=v9b)[sl]&bright09).sum()), flush=True)

# clicks in changed pixels
print('52 clicks in changed pixels:')
for c in CLICKS:
    r,col=int(c['row']),int(c['col'])
    if v9_09[r,col]!=v9b[r,col]:
        print('  CHANGED', c['label'], r, col, 'v9', int(v9_09[r,col]), 'v9b', int(v9b[r,col]))

RESULTS=dict(
    rules=dict(cloud=CLOUD, unsure=UNSURE, unsure_code=UNSURE_CODE),
    unsure_meaning=('Class 45 = UNSURE / probable-cloud. A slightly-bright veil below the r65=0.20 '
                    'smoke floor that is not fire-connected dense plume. Not a definite CLOUD (40) and not SMOKE (30). '
                    'A binary flag raster is also written: tracks/*v9b_unsure_flag.tif (1=unsure).'),
    per_track=DIFFS,
    totals=dict(smoke_to_cloud=int(sum(DIFFS[t]['transitions']['30->40'] for t in ST)),
                unlab_to_unsure=int(sum(DIFFS[t]['transitions']['0->45'] for t in ST)),
                unexpected=int(sum(DIFFS[t]['transitions']['unexpected'] for t in ST))),
    track09_crop=dict(smoke_to_cloud=int((cm09&crop).sum()),
                      unlab_to_unsure=int((um09&crop).sum()),
                      bright_column_changed=int(((v9_09!=v9b)[sl]&bright09).sum())),
    hades52_v9=sc9, hades52_v9b=scb,
    track09_bright_v9=cshare(v9_09), track09_bright_v9b=cshare(v9b),
    fire_identical_all=True,
)
json.dump(RESULTS, open(f'{O}/v9b_metrics.json','w'), indent=1)

# ---- figure: true colour | v9 | v9b with both areas outlined ----
COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),30:(225,205,120),
     40:(250,250,250),45:(180,80,220),0:(120,120,120),255:(0,0,0)}
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im)
    d.rectangle([0,0,min(img.shape[1],len(txt)*7+12),16],fill=(0,0,0))
    d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)

def thick_outline(mask, w=3):
    """Boolean outline of width w."""
    if not mask.any(): return mask
    dil=ndi.binary_dilation(mask, iterations=w)
    ero=ndi.binary_erosion(mask, iterations=1) if mask.sum()>10 else np.zeros_like(mask)
    return dil & ~ero

st=lambda a,lo,hi: np.clip(np.nan_to_num((a-lo)/(hi-lo)),0,1)
tc=(np.dstack([st(X09[...,2],0,.4),st(X09[...,1],0,.4),st(X09[...,0],0,.4)])*255).astype(np.uint8)
q=2
tc_c=tc[sl].copy()
v9p=paint(v9_09)[sl].copy()
v9bp=paint(v9b)[sl].copy()
# outlines in crop space
ol_cloud=thick_outline(cm09[sl], 3)
ol_uns=thick_outline(um09[sl], 3)
CYAN=(0,255,255); MAG=(255,0,255)
for panel in (tc_c, v9p, v9bp):
    panel[ol_cloud]=CYAN
    panel[ol_uns]=MAG

panels=[lab(tc_c[::q,::q], 'true colour (track 09 cols 2500-3900)'),
        lab(v9p[::q,::q], 'v9'),
        lab(v9bp[::q,::q], 'v9b')]
# legend
w=panels[0].shape[1]
lg=Image.new('RGB',(w,40),(15,15,15)); d=ImageDraw.Draw(lg); x=6
for n,c in [('LAND',COL[10]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40]),
            ('UNSURE',COL[45]),('new CLOUD outline',CYAN),('UNSURE outline',MAG)]:
    d.rectangle([x,8,x+12,20],fill=c,outline=(255,255,255)); d.text((x+16,8),n,fill=(255,255,255)); x+=16+len(n)*7+16
out=np.concatenate(panels+[np.asarray(lg)],0)
path=f'{O}/figures/v9b_track09_plume.png'
Image.fromarray(out).save(path)
print('wrote', path, out.shape, flush=True)
print('DONE', RESULTS['totals'], RESULTS['track09_crop'], flush=True)
