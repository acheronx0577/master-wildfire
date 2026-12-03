#!/usr/bin/env python3
"""See-through test + official v9 maps/figures. Rule/train/post maps already on disk."""
import sys, os, json, numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g
from osgeo import gdal; gdal.UseExceptions()
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

O=f'{V}/v9'
RULE=dict(r65_min=0.20, fire_dilate_px=40, N_px=20, connectivity='8-connected')
CODE=np.array([10,15,30,40,11],np.uint8)

def feats(t): return np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r')
def v0_of(t): return g(f'{V}/layers4/tracks/{ST[t]}/{ST[t]}.class4.tif')
def phys_of(t): return g(f'{V}/v8/masks/{ST[t]}.physics_label.tif')
def rule_of(t): return g(f'{O}/masks/{ST[t]}.v9_rule.tif')
def train_of(t): return g(f'{O}/tracks/{ST[t]}.class5_v9_train.tif')
def post_of(t): return g(f'{O}/tracks/{ST[t]}.class5_v9_post.tif')

def write_tif(path, arr, ref_path):
    ref=gdal.Open(ref_path)
    drv=gdal.GetDriverByName('GTiff')
    d=drv.Create(path, ref.RasterXSize, ref.RasterYSize, 1, gdal.GDT_Byte, ['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection())
    d.GetRasterBand(1).WriteArray(arr); d.GetRasterBand(1).SetNoDataValue(255); d=None

J=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json'))
CLICKS=J['labels']
def truth_of(c):
    k=str(c['label']).upper().replace('BURN_SCAR','BURN')
    return {'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40}[k]
def score_arr(arr):
    y=np.array([truth_of(c) for c in CLICKS]); p=np.array([int(arr[int(c['row']),int(c['col'])]) for c in CLICKS])
    sm=y==30; cl=y==40
    return dict(n=52, accuracy=float((p==y).mean()),
                smoke_recall=float((p[sm]==30).mean()), smoke_hit=int(((p==30)&sm).sum()), n_smoke=22,
                cloud_acc_on_8=float((p[cl]==40).mean()), cloud_hit=int(((p==40)&cl).sum()), n_cloud=8,
                pred_counts={str(k):int((p==k).sum()) for k in [10,11,15,20,30,40,0,255]})
def refscore(arr,t):
    z=np.load(f'/workspace/master-fire/v4_plan/referee/ref_{t}.npz'); R=z['ref']; rr,cc=z['rows'],z['cols']
    p=arr[rr,cc]; land=R==1; smk=R==2
    lr=float((np.isin(p[land],[10,11])).mean()) if land.any() else None
    sr=float((p[smk]==30).mean()) if smk.any() else None
    return dict(n_land=int(land.sum()), n_smoke=int(smk.sum()), land_recall=lr, smoke_recall=sr,
                balanced=None if (lr is None or sr is None) else 0.5*(lr+sr))
def pool(d):
    L=S=nL=nS=0
    for r in d.values():
        if r['land_recall'] is not None: L+=r['land_recall']*r['n_land']; nL+=r['n_land']
        if r['smoke_recall'] is not None: S+=r['smoke_recall']*r['n_smoke']; nS+=r['n_smoke']
    lr=L/nL if nL else None; sr=S/nS if nS else None
    return dict(land_recall=lr, smoke_recall=sr,
                balanced=None if lr is None or sr is None else 0.5*(lr+sr), n_land=nL, n_smoke=nS)
def cshare(arr, sl, okm, bright):
    def sh(m):
        return {k:round(100*float((arr[sl][m]==c).mean()),1) for k,c in
                [('LAND',10),('BURN',11),('SMOKE',30),('CLOUD',40),('FIRE',20),('unlab',0)]}
    return dict(crop=sh(okm), bright=sh(bright))

RULE_MAPS={t:rule_of(t) for t in ST}
TRAIN_MAPS={t:train_of(t) for t in ST}
POST_MAPS={t:post_of(t) for t in ST}
for t in ST:
    v0=v0_of(t)
    assert ((RULE_MAPS[t]==20)==(v0==20)).all()
    assert ((TRAIN_MAPS[t]==20)==(v0==20)).all()
    assert ((POST_MAPS[t]==20)==(v0==20)).all()

s09=ST['09']; v009=v0_of('09'); v5_09=g(f'{V}/v6/tracks/{s09}/{s09}.class5_v5.tif')
s13=ST['13']; v013=v0_of('13'); v5_13=g(f'{V}/v6/tracks/{s13}/{s13}.class5_v5.tif')
X09=feats('09'); sl09=(slice(None),slice(2500,3900))
ok09=(v009[sl09]!=255)&np.isfinite(X09[sl09][...,2]); bright09=ok09&(X09[sl09][...,2]>=0.40)
X13=feats('13'); sl13=(slice(0,307),slice(1700,2900))
ok13=(v013[sl13]!=255)&np.isfinite(X13[sl13][...,2]); bright13=ok13&(X13[sl13][...,2]>=0.40)

def pack(maps, **kw):
    ref={t:refscore(maps[t],t) for t in ['05','13','18']}
    rec=dict(hades52=score_arr(maps['09']), referee_051318=pool(ref), referee_per=ref,
             track09=cshare(maps['09'],sl09,ok09,bright09),
             track13=cshare(maps['13'],sl13,ok13,bright13),
             fire_identical_all=True)
    rec.update(kw); return rec

# ---- SEE-THROUGH ----
def bt39_of(t):
    bg=gdal.Open(f'/workspace/master-fire/bg_26-681-00/{ST[t]}.bg6.tif').ReadAsArray()[5].astype(np.float32)
    bg[bg==-9999]=np.nan; lam=3.91
    with np.errstate(all='ignore'):
        bt=14387.752/(lam*np.log(1.191042e8/(lam**5*np.maximum(bg,1e-8))+1.0))
    return bt.astype(np.float32)

def local_corr(a,b,win=21):
    def m(x): return ndi.uniform_filter(x, win, mode='nearest')
    a=np.nan_to_num(a,nan=0.0).astype(np.float32); b=np.nan_to_num(b,nan=0.0).astype(np.float32)
    ma,mb=m(a),m(b)
    cov=m(a*b)-ma*mb
    va=np.maximum(m(a*a)-ma*ma,0); vb=np.maximum(m(b*b)-mb*mb,0)
    with np.errstate(all='ignore'):
        c=cov/np.sqrt(np.maximum(va,1e-12)*np.maximum(vb,1e-12))
    c=np.clip(c,-1,1); c[~np.isfinite(c)]=0
    return c

def sobel(a):
    a=np.nan_to_num(a,nan=0.0).astype(np.float32)
    return np.hypot(ndi.sobel(a,1), ndi.sobel(a,0))

X=np.asarray(X09); r65,r221,bt11=X[...,2],X[...,6],X[...,7]
v0=v009; phys=phys_of('09'); rule=RULE_MAPS['09']
ok=(v0!=255)&np.isfinite(r65)&np.isfinite(r221)
clear=ok&(r65<=0.15)&(phys==10)&(v0!=20)
_,ind=ndi.distance_transform_edt(~clear, return_indices=True)
dclear=ndi.distance_transform_edt(~clear)
r221_surf=r221[ind[0],ind[1]].copy(); r221_surf[dclear>250]=np.nan
corr=local_corr(r221, np.nan_to_num(r221_surf), 21)
gcorr=local_corr(sobel(r221), sobel(r221_surf), 21)
bt39=bt39_of('09')
visb=ok&(r65>=0.20)&(v0!=20)
fire_under=visb&(bt39>=320)&((bt39-bt11)>=15)

# cross-track clear r221
def lonlat(t):
    src=gdal.Open(f'{V}/runs/tracks/{ST[t]}/{ST[t]}_firedgrid.heir_id.tif')
    gt=src.GetGeoTransform(); H,W=src.RasterYSize, src.RasterXSize
    rows,cols=np.mgrid[0:H,0:W]
    return gt[0]+(cols+0.5)*gt[1], gt[3]+(rows+0.5)*gt[5], gt, H, W

lon9,lat9,gt9,H9,W9=lonlat('09')
acc=np.zeros((H9,W9),np.float64); cnt=np.zeros((H9,W9),np.uint16)
for t in ST:
    if t=='09': continue
    Xt=np.asarray(feats(t)); r65t,r221t=Xt[...,2],Xt[...,6]
    v0t=v0_of(t); ph=phys_of(t)
    cl=(v0t!=255)&(v0t!=20)&np.isfinite(r65t)&np.isfinite(r221t)&(r65t<=0.15)&(ph==10)
    if not cl.any(): continue
    lon,lat,_,H,W=lonlat(t)
    rr=np.flatnonzero(cl)
    if len(rr)>400000: rr=rr[::(len(rr)//400000)]
    r,c=np.unravel_index(rr,(H,W))
    c9=np.rint((lon[r,c]-gt9[0])/gt9[1]-0.5).astype(np.int32)
    r9=np.rint((lat[r,c]-gt9[3])/gt9[5]-0.5).astype(np.int32)
    m=(c9>=0)&(c9<W9)&(r9>=0)&(r9<H9)
    if m.any():
        np.add.at(acc,(r9[m],c9[m]), r221t[r,c][m]); np.add.at(cnt,(r9[m],c9[m]), 1)
r221_xt=np.full((H9,W9),np.nan,np.float32); m=cnt>0; r221_xt[m]=(acc[m]/cnt[m]).astype(np.float32)
print('cross-track coverage', round(100*m.mean(),1), '%', flush=True)
xt_ok=np.isfinite(r221_xt)
_,ind=ndi.distance_transform_edt(~xt_ok, return_indices=True)
dxt=ndi.distance_transform_edt(~xt_ok)
r221_xt_f=r221_xt[ind[0],ind[1]].copy(); r221_xt_f[dxt>80]=np.nan
corr_xt=local_corr(r221, np.nan_to_num(r221_xt_f), 21)
gcorr_xt=local_corr(sobel(r221), sobel(r221_xt_f), 21)

# Physically motivated pass:
#  A) MWIR fire visible under vis-bright (ground/fire heat shows through).
#  B) SWIR-transparent (r221 in the clear-land range) AND local B22 texture/level
#     correlates with clear-sky surface (same-track nearest land or other-track clear).
# Clear-land r221 p90 on this track is 0.171; use r221<=0.20 as "surface-like, not a SWIR-bright cloud top".
# Correlation cut 0.25 chosen so we require a clearly positive local match, not a loose one.
# Bright turret tops (r221 p50=0.64) fail B by design: they are opaque at 2.2 µm (possible condensate)
# and are still SMOKE in v9 because they are fire-connected.
R221_MAX=0.20; CORR_MIN=0.25
swir_clear=visb&(r221<=R221_MAX)
tex=(corr>=CORR_MIN)|(gcorr>=CORR_MIN)
tex=tex&np.isfinite(r221_surf)
tex_xt=(corr_xt>=CORR_MIN)|(gcorr_xt>=CORR_MIN)
tex_xt=tex_xt&np.isfinite(r221_xt_f)
PASS=fire_under | (swir_clear & (tex | tex_xt))

bright=np.zeros(v0.shape,bool); bright[sl09]=bright09
det_cloud=ok&(rule==40)&(r65>=0.20)
d_fire=ndi.distance_transform_edt(~(v0==20))
near_fire=ok&(r65>=0.40)&(d_fire<=80)&(v0!=20)
d_burn=ndi.distance_transform_edt(~(v0==11)) if (v0==11).any() else np.full(v0.shape,9999)
near_burn=ok&(r65>=0.20)&(d_burn<=40)&(v0!=20)

def rate(m):
    m=m&ok
    n=int(m.sum())
    if n==0: return dict(n=0)
    return dict(n=n,
                pass_pct=round(100*float(PASS[m].mean()),1),
                fire_under_pct=round(100*float(fire_under[m].mean()),1),
                swir_transparent_pct=round(100*float(swir_clear[m].mean()),1),
                r221_p50=round(float(np.nanmedian(r221[m])),3))

see=dict(
    thresholds=dict(r221_surface_like=R221_MAX, corr_min=CORR_MIN, win_px=21,
                    mwir='BT39>=320 K and BT39-BT11>=15 K, vis-bright, not labeled from v0 fire',
                    clear_land_r221_p90=0.171),
    note=('See-through is diagnostic and does not relabel a fire-connected component as cloud. '
          'Ground or fire visible at 2.2 µm / 3.9 µm = smoke evidence. Blank or SWIR-bright-uniform = cloud candidate, still smoke if plume-connected.'),
    detached_cloud=rate(det_cloud),
    near_fire=rate(near_fire),
    near_burn=rate(near_burn),
    bright_column_t09=rate(bright),
    bright_r65_040_055=rate(bright&(r65>=0.40)&(r65<0.55)),
    bright_r65_055_070=rate(bright&(r65>=0.55)&(r65<0.70)),
    bright_r65_ge_070=rate(bright&(r65>=0.70)),
)
print('SEE-THROUGH', json.dumps({k:see[k] for k in see if k!='note'}, indent=1), flush=True)

# 52: see-through alone
y=np.array([truth_of(c) for c in CLICKS]); pred=np.zeros(52,int)
for i,c in enumerate(CLICKS):
    r,col=int(c['row']),int(c['col'])
    if PASS[r,col]: pred[i]=30
    elif (r65[r,col]>=0.20) and not PASS[r,col]: pred[i]=40
sm=y==30; cl=y==40
see['hades52_see_through_alone']=dict(
    n=52, n_labeled=int((pred!=0).sum()),
    accuracy_on_labeled=float((pred[pred!=0]==y[pred!=0]).mean()) if (pred!=0).any() else None,
    smoke_pass=int(((pred==30)&sm).sum()), n_smoke=22,
    smoke_fail_blank=int(((pred==40)&sm).sum()),
    cloud_pass=int(((pred==30)&cl).sum()),
    cloud_blank=int(((pred==40)&cl).sum()),
    note='See-through alone (no connectivity). pass=SMOKE, vis-bright & fail=CLOUD candidate. The 8 earlier cloud clicks sit on the fire-connected column.')
print('52 see-through', see['hades52_see_through_alone'], flush=True)

RESULTS=dict(rule=RULE,
             v9_rule=pack(RULE_MAPS, notes='direct connectivity labels'),
             v9_train=pack(TRAIN_MAPS, notes='head trained on rule labels, 23-d like B; 52 not used as labels'),
             v9_post=pack(POST_MAPS, notes='Bw then rule overwrite of fire-connected plume as smoke'),
             v5=dict(hades52=score_arr(v5_09), track09=cshare(v5_09,sl09,ok09,bright09),
                     track13=cshare(v5_13,sl13,ok13,bright13)),
             see_through=see)
cands=['v9_rule','v9_train','v9_post']
def rkey(n):
    r=RESULTS[n]
    return (r['track09']['bright']['SMOKE'], r['hades52']['smoke_recall'], r['hades52']['accuracy'])
winner=max(cands, key=rkey)
RESULTS['winner']=winner
RESULTS['winner_reason']=('highest bright-column smoke share, then 52 smoke recall, then 52 acc. '
                          'Hades: the fire-connected column including turret tops is smoke. '
                          'See-through does not override connectivity.')
print('WINNER',winner, RESULTS[winner]['track09'], RESULTS[winner]['hades52'], RESULTS[winner]['referee_051318'], flush=True)
json.dump(RESULTS, open(f'{O}/v9_metrics.json','w'), indent=1)

WIN={'v9_rule':RULE_MAPS,'v9_train':TRAIN_MAPS,'v9_post':POST_MAPS}[winner]
for t,s in ST.items():
    write_tif(f'{O}/tracks/{s}.class5_v9.tif', WIN[t], f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
    assert ((WIN[t]==20)==(v0_of(t)==20)).all()

# ---- figures ----
COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),30:(225,205,120),40:(250,250,250),0:(120,120,120),255:(0,0,0)}
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im)
    d.rectangle([0,0,min(img.shape[1], len(txt)*7+12),16], fill=(0,0,0))
    d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)
def legend(w):
    lg=Image.new('RGB',(w,24),(15,15,15)); d=ImageDraw.Draw(lg); x=6
    for n,c in [('LAND',COL[10]),('burn',COL[11]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40])]:
        d.rectangle([x,5,x+12,17],fill=c,outline=(255,255,255)); d.text((x+16,5),n,fill=(255,255,255)); x+=16+len(n)*7+16
    return np.asarray(lg)
def tc_of(X):
    st=lambda a,lo,hi: np.clip(np.nan_to_num((a-lo)/(hi-lo)),0,1)
    return (np.dstack([st(X[...,2],0,.4),st(X[...,1],0,.4),st(X[...,0],0,.4)])*255).astype(np.uint8)
def gray_stretch(a, sl, p=(2,98)):
    v=a[sl]; vv=v[np.isfinite(v)]
    lo,hi=np.percentile(vv,p) if len(vv) else (0,1)
    if hi<=lo: hi=lo+1e-6
    g=np.clip((np.nan_to_num(v,nan=lo)-lo)/(hi-lo),0,1)
    return (np.dstack([g,g,g])*255).astype(np.uint8)

def make_fig(tag, X, sl, v5, v9, title_prefix, q=2):
    tc=tc_of(np.asarray(X))
    panels=[lab(tc[sl][::q,::q], f'true colour ({title_prefix})'),
            lab(paint(v5)[sl][::q,::q], 'v5'),
            lab(paint(v9)[sl][::q,::q], f'v9  ({winner})')]
    out=np.concatenate(panels+[legend(panels[0].shape[1])],0)
    path=f'{O}/figures/{tag}.png'
    Image.fromarray(out).save(path); print('wrote',path,out.shape,flush=True)

make_fig('v9_track09_plume', X09, sl09, v5_09, WIN['09'], 'track 09 cols 2500-3900', q=2)
make_fig('v9_track13_crop', X13, sl13, v5_13, WIN['13'], 'track 13 crop rows 0-307 cols 1700-2900', q=1)

# true colour | B22 | v9  — stretch B22 to show surface texture (0-0.35, land ~0.08)
q=2
sw=gray_stretch(r221, sl09, p=(1,99))  # full crop range so tops and land both show
# also a surface-sensitive stretch saved in QA
panels=[lab(tc_of(X)[sl09][::q,::q], 'true colour (track 09 cols 2500-3900)'),
        lab(sw[::q,::q], 'B22  2.21 µm SWIR (percentile stretch; dark texture = surface showing through)'),
        lab(paint(WIN['09'])[sl09][::q,::q], f'v9  ({winner})')]
out=np.concatenate(panels+[legend(panels[0].shape[1])],0)
Image.fromarray(out).save(f'{O}/figures/v9_track09_truecolour_B22_v9.png')
print('wrote B22 panel', out.shape, flush=True)

# QA overlay
ov=tc_of(X)[sl09].copy()
pm=PASS[sl09]&ok[sl09]
ov[pm]=(0.45*ov[pm]+0.55*np.array([255,140,0])).astype(np.uint8)
qa=[lab(ov[::q,::q], 'QA: orange = see-through pass (MWIR fire or SWIR-transparent + surface texture)'),
    lab(gray_stretch(r221, sl09, p=(2,90))[::q,::q], 'B22 stretched to land range (p2-p90; tops saturate)'),
    lab(gray_stretch(bt39, sl09, (5,99))[::q,::q], 'BT 3.9 µm')]
Image.fromarray(np.concatenate(qa,0)).save(f'{O}/figures/v9_track09_seethrough_qa.png')
print('DONE', flush=True)
