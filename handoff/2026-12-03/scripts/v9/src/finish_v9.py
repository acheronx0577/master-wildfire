#!/usr/bin/env python3
"""Finish v9 (rule masks already on disk): train head like B, post-process Bw,
see-through test, figures. CPU only. Fire = v0. No 26-691-00. No commit.
"""
import sys, os, json, time, math, numpy as np, torch
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g, SZA
from osgeo import gdal; gdal.UseExceptions()
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

O=f'{V}/v9'
RULE=dict(r65_min=0.20, fire_dilate_px=40, N_px=20, connectivity='8-connected')
CLS=['LAND','WATER','SMOKE','CLOUD','BURN']; CODE=[10,15,30,40,11]; C2I={c:i for i,c in enumerate(CODE)}

def feats(t): return np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r')
def v0_of(t): s=ST[t]; return g(f'{V}/layers4/tracks/{s}/{s}.class4.tif')
def phys_of(t): s=ST[t]; return g(f'{V}/v8/masks/{s}.physics_label.tif')
def rule_of(t): s=ST[t]; return g(f'{O}/masks/{s}.v9_rule.tif')

def write_tif(path, arr, ref_path):
    ref=gdal.Open(ref_path)
    drv=gdal.GetDriverByName('GTiff')
    d=drv.Create(path, ref.RasterXSize, ref.RasterYSize, 1, gdal.GDT_Byte, ['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection())
    d.GetRasterBand(1).WriteArray(arr); d.GetRasterBand(1).SetNoDataValue(255); d=None

J=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json'))
CLICKS=J['labels']
def truth_of(c):
    k=str(c.get('label') or c.get('class')).upper().replace('BURN_SCAR','BURN')
    return {'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40}[k]
def score_arr(arr, clicks=CLICKS):
    y=np.array([truth_of(c) for c in clicks]); p=np.array([int(arr[int(c['row']),int(c['col'])]) for c in clicks])
    acc=float((p==y).mean()); sm=y==30; cl=y==40
    return dict(n=52, accuracy=acc,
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

# load rule maps
RULE_MAPS={t: rule_of(t) for t in ST}
for t in ST:
    v0=v0_of(t)
    assert ((RULE_MAPS[t]==20)==(v0==20)).all(), t
print('loaded 19 rule masks, fire ok', flush=True)

s09=ST['09']; v009=v0_of('09')
v5_09=g(f'{V}/v6/tracks/{s09}/{s09}.class5_v5.tif')
s13=ST['13']; v013=v0_of('13')
v5_13=g(f'{V}/v6/tracks/{s13}/{s13}.class5_v5.tif')
X09=feats('09'); sl09=(slice(None),slice(2500,3900))
ok09=(v009[sl09]!=255)&np.isfinite(X09[sl09][...,2]); bright09=ok09&(X09[sl09][...,2]>=0.40)
X13=feats('13'); sl13=(slice(0,307),slice(1700,2900))
ok13=(v013[sl13]!=255)&np.isfinite(X13[sl13][...,2]); bright13=ok13&(X13[sl13][...,2]>=0.40)
print('RULE vs 52', score_arr(RULE_MAPS['09']), flush=True)
print('RULE t09 bright', cshare(RULE_MAPS['09'],sl09,ok09,bright09), flush=True)
print('RULE t13', cshare(RULE_MAPS['13'],sl13,ok13,bright13), flush=True)

# ---- train head like B ----
base=torch.load(f'{V}/v4/portable/head_state.pt',weights_only=True)
MU,SD=base['mu'].numpy(), base['sd'].numpy()
def mk(): return torch.nn.Sequential(torch.nn.Linear(23,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5))
SIG=np.array([0.02]*7+[1.0]*3+[0.0]*13,np.float32); SIG_T=torch.tensor(SIG/SD,dtype=torch.float32)
CAP=3000; EPOCHS=15; BS=8192
rng=np.random.default_rng(0)

def gather(maps):
    Xs,ys=[],[]
    for t in ST:
        X=feats(t); lab=maps[t]; v0=v0_of(t)
        ok=np.isfinite(X[...,0])&(v0!=20)&(v0!=255)&np.isin(lab,[10,11,15,30,40])
        for code in (10,11,15,30,40):
            ii=np.flatnonzero((ok&(lab==code)).ravel())
            if len(ii)==0: continue
            if len(ii)>CAP: ii=rng.choice(ii,CAP,replace=False)
            r,c=np.unravel_index(ii,lab.shape)
            Xs.append(np.nan_to_num(np.asarray(X[r,c]),nan=0.0))
            ys.append(np.full(len(ii),C2I[code],np.int64))
    return np.concatenate(Xs).astype(np.float32), np.concatenate(ys)

def train_xy(X,y,epochs=EPOCHS,seed=0):
    t0=time.time(); torch.manual_seed(seed); n=mk()
    Xt=torch.tensor((X-MU)/SD,dtype=torch.float32); yt=torch.tensor(y)
    present=[c for c in range(5) if (y==c).any()]
    cw=torch.zeros(5)
    for c in present: cw[c]=1.0/max(float((yt==c).sum()),1e-3)
    cw[present]=cw[present]/cw[present].mean(); cw=cw.clamp(max=4)
    opt=torch.optim.Adam(n.parameters(),1e-3,weight_decay=1e-3)
    for ep in range(epochs):
        n.train(); perm=torch.randperm(len(Xt))
        for i in range(0,len(perm),BS):
            b=perm[i:i+BS]; xb=Xt[b]+torch.randn_like(Xt[b])*SIG_T
            l=torch.nn.functional.cross_entropy(n(xb),yt[b],reduction='none')
            l=(l*cw[yt[b]]).mean()
            opt.zero_grad(); l.backward(); opt.step()
    return n.eval(), time.time()-t0

def pred_net(n,X,mu,sd):
    with torch.no_grad():
        x=torch.tensor((np.nan_to_num(X,nan=0.0)-mu)/sd,dtype=torch.float32)
        return torch.softmax(n(x),-1).argmax(1).numpy()

def infer23(n,t):
    X=np.asarray(feats(t)); v0=v0_of(t)
    p=pred_net(n,X.reshape(-1,23),MU,SD).reshape(v0.shape)
    out=np.array(CODE,np.uint8)[p]; out[v0==20]=20; out[v0==255]=255; out[~np.isfinite(X[...,0])]=255
    assert ((out==20)==(v0==20)).all()
    return out

print('TRAIN v9_train',flush=True)
Xtr,ytr=gather(RULE_MAPS)
net,sec=train_xy(Xtr,ytr)
print('trained n',len(ytr),'sec',round(sec,1),flush=True)
TRAIN_MAPS={}
for t,s in ST.items():
    TRAIN_MAPS[t]=infer23(net,t)
    write_tif(f'{O}/tracks/{s}.class5_v9_train.tif', TRAIN_MAPS[t], f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
    print('infer train',t,flush=True)
torch.save({'state':net.state_dict(),'mu':torch.tensor(MU),'sd':torch.tensor(SD),'n_in':23}, f'{O}/head_state_v9_train.pt')
print('TRAIN vs 52', score_arr(TRAIN_MAPS['09']), 'bright', cshare(TRAIN_MAPS['09'],sl09,ok09,bright09), flush=True)

# ---- Bw post-process ----
def extras(t): return np.load(f'/tmp/v8w/t{t}_extra.npy',mmap_mode='r')
def feats29(t):
    X=np.asarray(feats(t)); E=np.nan_to_num(np.asarray(extras(t)), nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([X,E],-1)
bw=torch.load(f'{V}/v8/head_state_Bw.pt',weights_only=True)
MUw,SDw=bw['mu'].numpy(), bw['sd'].numpy()
netw=torch.nn.Sequential(torch.nn.Linear(29,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(29 and False,5) if False else torch.nn.Linear(29,64))
# rebuild properly
netw=torch.nn.Sequential(torch.nn.Linear(29,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5))
netw.load_state_dict(bw['state']); netw.eval()

def infer29(n,t,mu,sd):
    X=feats29(t); v0=v0_of(t)
    p=pred_net(n,X.reshape(-1,29),mu,sd).reshape(v0.shape)
    out=np.array(CODE,np.uint8)[p]; out[v0==20]=20; out[v0==255]=255; out[~np.isfinite(X[...,0])]=255
    assert ((out==20)==(v0==20)).all()
    return out

print('INFER Bw + post',flush=True)
POST_MAPS={}
for t,s in ST.items():
    bw_map=infer29(netw,t,MUw,SDw)
    v0=v0_of(t); rule=RULE_MAPS[t]; out=bw_map.copy()
    out[rule==30]=30; out[rule==40]=40
    out[v0==20]=20; out[v0==255]=255
    assert ((out==20)==(v0==20)).all()
    POST_MAPS[t]=out
    write_tif(f'{O}/tracks/{s}.class5_v9_post.tif', out, f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
    print('post',t,flush=True)
print('POST vs 52', score_arr(POST_MAPS['09']), 'bright', cshare(POST_MAPS['09'],sl09,ok09,bright09), flush=True)

# ---- SEE-THROUGH TEST (diagnostic; does not relabel the fire-connected plume) ----
print('SEE-THROUGH',flush=True)

def bt39_of(t):
    s=ST[t]
    bg=gdal.Open(f'/workspace/master-fire/bg_26-681-00/{s}.bg6.tif').ReadAsArray()[5].astype(np.float32)
    bg[bg==-9999]=np.nan
    lam=3.91
    with np.errstate(all='ignore'):
        bt=14387.752/(lam*np.log(1.191042e8/(lam**5*np.maximum(bg,1e-8))+1.0))
    return bt.astype(np.float32)

def local_corr(a,b,win=21):
    k=win
    def m(x): return ndi.uniform_filter(x, k, mode='nearest')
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
    sx=ndi.sobel(a, axis=1); sy=ndi.sobel(a, axis=0)
    return np.hypot(sx,sy)

def see_through(t):
    """Return dict of arrays + a boolean pass mask.
    Surface reference: r221 of clear land on THIS track, nearest-filled, plus
    a cross-track clear-sky r221 mosaic where another track is dark in the visible.
    MWIR: fire-hot 3.9 µm under vis-bright pixels.
    """
    X=np.asarray(feats(t)); r65,r221,bt11=X[...,2],X[...,6],X[...,7]
    v0=v0_of(t); phys=phys_of(t); rule=RULE_MAPS[t]
    ok=(v0!=255)&np.isfinite(r65)&np.isfinite(r221)
    clear=ok&(r65<=0.15)&(phys==10)&(v0!=20)  # clear-ish land on this track
    # nearest-clear surface fill
    if clear.any():
        _,ind=ndi.distance_transform_edt(~clear, return_indices=True)
        dclear=ndi.distance_transform_edt(~clear)
        r221_surf=r221[ind[0],ind[1]]
        r221_surf[dclear>250]=np.nan  # too far from any clear pixel, unreliable
    else:
        r221_surf=np.full(r221.shape,np.nan,np.float32); dclear=np.full(r221.shape,np.inf)
    # local correlation and gradient correlation (window 21 ~ 1 km)
    corr=local_corr(np.nan_to_num(r221), np.nan_to_num(r221_surf), 21)
    gcorr=local_corr(sobel(r221), sobel(r221_surf), 21)
    # vis-smooth / swir-textured: SWIR gradient high relative to vis gradient
    gvis=sobel(r65); gsw=sobel(r221)
    with np.errstate(all='ignore'):
        ratio=gsw/(gvis+0.02)
    # MWIR fire shine-through
    bt39=bt39_of(t)
    mwir_hot=ok&(bt39>=320)&((bt39-bt11)>=15)
    # v0 fire itself is already known; shine-through is hot MWIR under vis-bright non-fire
    visb=ok&(r65>=0.20)&(v0!=20)
    fire_under=visb&mwir_hot
    return dict(r221=r221, r65=r65, r221_surf=r221_surf, dclear=dclear, corr=corr, gcorr=gcorr,
                ratio=ratio, bt39=bt39, fire_under=fire_under, clear=clear, ok=ok, visb=visb,
                v0=v0, rule=rule, gsw=gsw)

# cross-track clear r221 onto track 09
def lonlat(t):
    s=ST[t]
    src=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
    gt=src.GetGeoTransform(); H,W=src.RasterYSize, src.RasterXSize
    rows,cols=np.mgrid[0:H,0:W]
    lon=gt[0]+(cols+0.5)*gt[1]; lat=gt[3]+(rows+0.5)*gt[5]
    return lon,lat,gt,H,W

def sample_clear_onto_09():
    """Mean r221 from other tracks where that track is clear land, sampled onto t09 grid."""
    lon9,lat9,gt9,H9,W9=lonlat('09')
    acc=np.zeros((H9,W9),np.float64); cnt=np.zeros((H9,W9),np.uint16)
    for t in ST:
        if t=='09': continue
        X=np.asarray(feats(t)); r65,r221=X[...,2],X[...,6]
        v0=v0_of(t); phys=phys_of(t)
        clear=(v0!=255)&(v0!=20)&np.isfinite(r65)&np.isfinite(r221)&(r65<=0.15)&(phys==10)
        if not clear.any(): continue
        lon,lat,_,H,W=lonlat(t)
        # map those clear pixels into t09 col/row
        # t09: col = (lon - gt9[0])/gt9[1] - 0.5; row = (lat - gt9[3])/gt9[5] - 0.5
        rr=np.flatnonzero(clear)
        # subsample for speed if huge
        if len(rr)>400000:
            rr=rr[::(len(rr)//400000)]
        r,c=np.unravel_index(rr,(H,W))
        c9=np.rint((lon[r,c]-gt9[0])/gt9[1]-0.5).astype(np.int32)
        r9=np.rint((lat[r,c]-gt9[3])/gt9[5]-0.5).astype(np.int32)
        m=(c9>=0)&(c9<W9)&(r9>=0)&(r9<H9)&np.isfinite(r221[r,c])
        if not m.any(): continue
        # add
        np.add.at(acc, (r9[m],c9[m]), r221[r,c][m])
        np.add.at(cnt, (r9[m],c9[m]), 1)
        print('  xtack',t,'hits',int(m.sum()),flush=True)
    out=np.full((H9,W9),np.nan,np.float32)
    m=cnt>0; out[m]=(acc[m]/cnt[m]).astype(np.float32)
    print('cross-track clear coverage',round(100*m.mean(),1),'% of t09, n',int(m.sum()),flush=True)
    return out, cnt

ST09=see_through('09')
print('building cross-track clear r221',flush=True)
r221_xt, xt_cnt=sample_clear_onto_09()
# fill small holes in xt with nearest, for correlation
xt_ok=np.isfinite(r221_xt)
if xt_ok.any():
    _,ind=ndi.distance_transform_edt(~xt_ok, return_indices=True)
    dxt=ndi.distance_transform_edt(~xt_ok)
    r221_xt_f=r221_xt[ind[0],ind[1]]; r221_xt_f[dxt>80]=np.nan
else:
    r221_xt_f=r221_xt; dxt=np.full(r221_xt.shape,np.inf)
corr_xt=local_corr(np.nan_to_num(ST09['r221']), np.nan_to_num(r221_xt_f), 21)
gcorr_xt=local_corr(sobel(ST09['r221']), sobel(r221_xt_f), 21)
ST09['corr_xt']=corr_xt; ST09['gcorr_xt']=gcorr_xt; ST09['r221_xt']=r221_xt; ST09['xt_cnt']=xt_cnt

# calibrate thresholds from detached v9 cloud vs fire-adjacent / burn-edge smoke, NOT the 52
rule=ST09['rule']; r65=ST09['r65']; v0=ST09['v0']; ok=ST09['ok']
det_cloud=ok&(rule==40)&(r65>=0.20)
# fire-adjacent vis-bright (over/near fire, definitely smoke per Hades)
d_fire=ndi.distance_transform_edt(~(v0==20))
near_fire=ok&(r65>=0.40)&(d_fire<=80)&(v0!=20)
# burn-edge: vis-bright near v0 burn
d_burn=ndi.distance_transform_edt(~(v0==11)) if (v0==11).any() else np.full(v0.shape,9999)
near_burn=ok&(r65>=0.20)&(d_burn<=40)&(v0!=20)
sl=sl09; bright=np.zeros(v0.shape,bool); bright[sl]=bright09

def pct(a,m):
    m=m&np.isfinite(a)
    if m.sum()<20: return None
    return np.nanpercentile(a[m],[10,50,90]).round(3).tolist()

print('calibrate (not 52):')
for name,m in [('detached_cloud',det_cloud),('near_fire_r65>=0.4',near_fire),
               ('near_burn',near_burn),('bright_column',bright)]:
    print(f'  {name:22s} n={int(m.sum()):7d}  corr {pct(ST09["corr"],m)}  gcorr {pct(ST09["gcorr"],m)}  '
          f'corr_xt {pct(corr_xt,m)}  gcorr_xt {pct(gcorr_xt,m)}  ratio {pct(ST09["ratio"],m)}  '
          f'fire_under% {100*ST09["fire_under"][m].mean() if m.any() else 0:.1f}', flush=True)

# Thresholds from this split: pick so most detached cloud FAILS and near-fire / column can pass.
# We'll set after seeing the numbers — script prints then applies conservative defaults,
# and we also dump raw so we can adjust in a tiny follow-up if needed.
# Use: pass if fire_under OR corr_xt/gcorr_xt high OR (same-track corr/gcorr high and not far-filled).
# I'll compute a range of cuts and pick based on detached-cloud fail rate ~>=80% if possible.

def pass_mask(cut_corr=0.25, cut_gcorr=0.20):
    same=(ST09['corr']>=cut_corr)|(ST09['gcorr']>=cut_gcorr)
    xt=(corr_xt>=cut_corr)|(gcorr_xt>=cut_gcorr)
    # same-track surface fill only trusted if a clear pixel is within 250 (already nan beyond)
    same=same&np.isfinite(ST09['r221_surf'])
    xt=xt&np.isfinite(r221_xt_f)
    return ST09['fire_under'] | same | xt

# search a simple cut on det cloud vs near-fire
best=None
for cc in (0.15,0.20,0.25,0.30,0.35,0.40):
    for gg in (0.15,0.20,0.25,0.30):
        p=pass_mask(cc,gg)
        if det_cloud.sum() and near_fire.sum() and bright.sum():
            fail_cl=1-p[det_cloud].mean(); hit_fi=p[near_fire].mean(); hit_col=p[bright].mean()
            # want fail_cl high, hit_fi high
            score=fail_cl+hit_fi
            rec=(score,cc,gg,float(fail_cl),float(hit_fi),float(hit_col))
            if best is None or rec[0]>best[0]:
                best=rec
print('best cut by det-cloud fail + near-fire hit', best, flush=True)
CUT_CORR, CUT_GCORR=best[1], best[2]
PASS=pass_mask(CUT_CORR, CUT_GCORR)
# report rates
def rate(m):
    m=m&ok
    return dict(n=int(m.sum()), pass_pct=round(100*float(PASS[m].mean()),1) if m.any() else None,
                fire_under_pct=round(100*float(ST09['fire_under'][m].mean()),1) if m.any() else None)
see=dict(thresholds=dict(corr=CUT_CORR, gcorr=CUT_GCORR, win=21,
                         same_track='nearest clear-land r221 fill, d<=250 px',
                         cross_track='other 26-681-00 tracks with r65<=0.15 and physics land, nearest fill d<=80',
                         mwir='BT39>=320 K and BT39-BT11>=15 K under vis-bright (not a v0 fire pixel in the label; shine-through)'),
         note=('Ground structure visible at 2.2 µm or hot 3.9 µm under vis-bright = see-through = smoke evidence. '
               'Blank/uniform SWIR = cloud *candidate*, but v9 still labels it SMOKE if the pixel is in a fire-connected plume component (Hades 10:26). '
               'Thresholds set from detached v9-rule cloud vs fire-adjacent bright pixels, not from the 52 clicks.'),
         detached_cloud=rate(det_cloud),
         near_fire=rate(near_fire),
         near_burn=rate(near_burn),
         bright_column_t09=rate(bright),
         crop_t09=rate(np.zeros(v0.shape,bool).__ior__(False) or (lambda z: (z.__setitem__(sl09, ok09), z)[1])(np.zeros(v0.shape,bool))))
# fix crop mask cleanly
cropm=np.zeros(v0.shape,bool); cropm[sl09]=ok09
see['crop_t09']=rate(cropm)
print('SEE-THROUGH rates', json.dumps({k:see[k] for k in see if k!='note' and k!='thresholds'}, indent=1), flush=True)

# 52 clicks see-through (diagnostic, not a v9 relabel)
rows=[]
for c in CLICKS:
    r,col=int(c['row']),int(c['col']); lab=str(c['label']).upper()
    rows.append(dict(label=lab, row=r, col=col, passed=bool(PASS[r,col]),
                     fire_under=bool(ST09['fire_under'][r,col]),
                     corr=round(float(ST09['corr'][r,col]),3),
                     gcorr=round(float(ST09['gcorr'][r,col]),3),
                     corr_xt=round(float(corr_xt[r,col]),3) if np.isfinite(corr_xt[r,col]) else None,
                     r65=round(float(r65[r,col]),3), r221=round(float(ST09['r221'][r,col]),3),
                     v9=int(rule[r,col])))
# if we used see-through alone: pass->SMOKE, fail on vis-bright->CLOUD cand, else unlabeled
y=np.array([truth_of(c) for c in CLICKS])
pred=np.zeros(52,int)
for i,c in enumerate(CLICKS):
    r,col=int(c['row']),int(c['col'])
    if PASS[r,col]: pred[i]=30
    elif (r65[r,col]>=0.20) and not PASS[r,col]: pred[i]=40
    else: pred[i]=0
sm=y==30; cl=y==40
see['hades52_see_through_alone']=dict(
    n=52,
    accuracy_labeled=float((pred[pred!=0]==y[pred!=0]).mean()) if (pred!=0).any() else None,
    n_labeled=int((pred!=0).sum()),
    smoke_pass=int(((pred==30)&sm).sum()), n_smoke=22,
    cloud_fail_as_blank=int(((pred==40)&cl).sum()),  # expected if they were true detached cloud
    cloud_pass_see_through=int(((pred==30)&cl).sum()),
    smoke_fail=int(((pred==40)&sm).sum()),
    note='See-through alone, no connectivity. pass=SMOKE, vis-bright & fail=CLOUD candidate, else unlabeled. The 8 cloud clicks sit on the fire-connected column.')
print('52 see-through alone', see['hades52_see_through_alone'], flush=True)

# ---- pack results, pick winner ----
def pack(maps, **kw):
    ref={t:refscore(maps[t],t) for t in ['05','13','18']}
    rec=dict(hades52=score_arr(maps['09']), referee_051318=pool(ref), referee_per=ref,
             track09=cshare(maps['09'],sl09,ok09,bright09),
             track13=cshare(maps['13'],sl13,ok13,bright13),
             fire_identical_all=bool(all(((maps[t]==20)==(v0_of(t)==20)).all() for t in ST)))
    rec.update(kw); return rec

RESULTS=dict(rule=RULE,
             v9_rule=pack(RULE_MAPS, notes='direct connectivity labels'),
             v9_train=pack(TRAIN_MAPS, train_sec=round(sec,1), notes='head trained on rule labels, 23-d like B; 52 not used as labels'),
             v9_post=pack(POST_MAPS, notes='Bw then rule overwrite of fire-connected plume as smoke'),
             v5=dict(hades52=score_arr(v5_09), track09=cshare(v5_09,sl09,ok09,bright09), track13=cshare(v5_13,sl13,ok13,bright13)),
             see_through=see)
cands=['v9_rule','v9_train','v9_post']
def rkey(n):
    r=RESULTS[n]
    return (r['track09']['bright']['SMOKE'], r['hades52']['smoke_recall'], r['hades52']['accuracy'])
winner=max(cands, key=rkey)
RESULTS['winner']=winner
RESULTS['winner_reason']=('highest bright-column smoke share, then 52 smoke recall, then 52 acc. '
                          'Hades target is about all smoke on the fire-connected column including turret tops. '
                          'See-through is diagnostic and does not relabel a fire-connected component as cloud.')
print('WINNER',winner, RESULTS[winner]['track09']['bright'], RESULTS[winner]['hades52'], flush=True)
json.dump(RESULTS, open(f'{O}/v9_metrics.json','w'), indent=1)

WIN={'v9_rule':RULE_MAPS,'v9_train':TRAIN_MAPS,'v9_post':POST_MAPS}[winner]
for t,s in ST.items():
    write_tif(f'{O}/tracks/{s}.class5_v9.tif', WIN[t], f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')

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
def legend(w, extra=()):
    items=[('LAND',COL[10]),('burn',COL[11]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40])]+list(extra)
    lg=Image.new('RGB',(w,24),(15,15,15)); d=ImageDraw.Draw(lg); x=6
    for n,c in items:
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
    panels=[
        lab(tc[sl][::q,::q], f'true colour ({title_prefix})'),
        lab(paint(v5)[sl][::q,::q], 'v5'),
        lab(paint(v9)[sl][::q,::q], f'v9  ({winner})'),
    ]
    out=np.concatenate(panels+[legend(panels[0].shape[1])],0)
    path=f'{O}/figures/{tag}.png'
    Image.fromarray(out).save(path)
    print('wrote',path,out.shape,flush=True)

make_fig('v9_track09_plume', X09, sl09, v5_09, WIN['09'], 'track 09 cols 2500-3900', q=2)
make_fig('v9_track13_crop', X13, sl13, v5_13, WIN['13'], 'track 13 crop rows 0-307 cols 1700-2900', q=1)

# requested see-through / SWIR panel: true colour | B22 SWIR | v9
q=2
sw=gray_stretch(ST09['r221'], sl09, (2,98))
# lightly tint fire and see-through pass? Keep clean: just B22 stretch, label it clearly.
panels=[
    lab(tc_of(np.asarray(X09))[sl09][::q,::q], 'true colour (track 09 cols 2500-3900)'),
    lab(sw[::q,::q], 'B22  2.21 µm SWIR (percentile stretch; surface texture = see-through)'),
    lab(paint(WIN['09'])[sl09][::q,::q], f'v9  ({winner})'),
]
# optional thin QA strip: see-through pass in orange over SWIR? keep the three panels as requested.
out=np.concatenate(panels+[legend(panels[0].shape[1])],0)
Image.fromarray(out).save(f'{O}/figures/v9_track09_truecolour_B22_v9.png')
print('wrote B22 panel', out.shape, flush=True)

# small QA: see-through pass overlay on the crop (not the official pair)
ov=tc_of(np.asarray(X09))[sl09].copy()
pm=PASS[sl09]&bright09
ov[pm]=(0.5*ov[pm]+0.5*np.array([255,140,0])).astype(np.uint8)
# detached cloud in cyan
cm=(rule==40)[sl09]
ov[cm]=(0.5*ov[cm]+0.5*np.array([0,200,255])).astype(np.uint8)
qa=[lab(ov[::q,::q], 'QA: orange=see-through pass on r65>=0.4; cyan=v9 detached cloud'),
    lab(gray_stretch(ST09['corr_xt'], sl09, (5,95))[::q,::q], 'local corr(B22, cross-track clear B22)'),
    lab(gray_stretch(ST09['bt39'], sl09, (5,99))[::q,::q], 'BT 3.9 µm')]
Image.fromarray(np.concatenate(qa,0)).save(f'{O}/figures/v9_track09_seethrough_qa.png')
print('DONE', flush=True)
