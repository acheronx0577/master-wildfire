#!/usr/bin/env python3
"""Bake-off of five label sources on the 23-d v4-style head (pca8 from the 50-band SIT-FUSE embedding + 15 band/derived features).
CPU only. Fire frozen to v0. Never loads 26-691-00. The 52 Hades clicks are never used as training labels for A/B/D.
C and E use 13-fold CV (4 points/fold) over the 52; their table scores are CV, maps are trained on all 52 and are flagged as such.
"""
import sys, os, json, time, datetime as dt, numpy as np, torch
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g
from osgeo import gdal; gdal.UseExceptions()
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
O=f'{V}/v8'; CLS=['LAND','WATER','SMOKE','CLOUD','BURN']; CODE=[10,15,30,40,11]; C2I={c:i for i,c in enumerate(CODE)}
# --- physics thresholds (set from tracks 03/10/16 histograms + Sorenson et al. ACP 2024; not from track 09 clicks) ---
# v0 land on those tracks: r65 p50~0.11, p90~0.18. vis-bright r65>=0.25 sits above that land body.
# SWIR split: r221<=0.12 (smoke-like, dark/transparent) vs r221>=0.15 (cloud-like, bright). Gap 0.12-0.15 left unlabeled.
# Cloud requires SWIR-bright AND a >=25 K 11 µm drop (dT). Sorenson et al. ACP 2024: dense smoke itself can cool 11 µm by 20-25 K, so cold alone is not cloud.
PHYS=dict(r65_bright=0.25, r221_dark=0.12, r221_bright=0.15, dT_cold=25.0, r65_land=0.15, dT_land=15.0, fire_dilate_px=60)
print('PHYSICS_THRESHOLDS',PHYS,flush=True)

def feats(t): return np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r')
def v0_of(t): s=ST[t]; return g(f'{V}/layers4/tracks/{s}/{s}.class4.tif')
def goes_of(t): s=ST[t]; return g(f'{O}/masks/{s}.dense_label.tif')

def physics_mask(t):
    X=feats(t); v0=v0_of(t); r65,r160,r221,bt,dT=[np.asarray(X[...,i]) for i in (2,4,6,7,10)]
    ok=np.isfinite(r65)&np.isfinite(r221)&np.isfinite(dT)&(v0!=255)
    vis=ok&(r65>=PHYS['r65_bright']); dark=r221<=PHYS['r221_dark']; brt=r221>=PHYS['r221_bright']
    # 3.9 µm fire-like spatial prior (does NOT relabel fire). L39 = bg6 band 6 (index 5), radiance.
    s=ST[t]; bg=gdal.Open(f'/workspace/master-fire/bg_26-681-00/{s}.bg6.tif').ReadAsArray()[5].astype(np.float32)
    bg[bg==-9999]=np.nan; lam=3.91
    with np.errstate(all='ignore'):
        bt39=14387.752/(lam*np.log(1.191042e8/(lam**5*np.maximum(bg,1e-8))+1.0))
    hot=(bt39>=320)&((bt39-bt)>=15)&ok   # MWIR hot vs 11 µm; daytime solar can false-alarm, so also require it near v0 fire after dilation
    fire=v0==20
    prior=ndi.binary_dilation(fire|hot,iterations=PHYS['fire_dilate_px'])
    cloud=vis&brt&(dT>=PHYS['dT_cold'])          # SWIR-bright + cold 11 µm
    smoke=vis&dark&~cloud                        # SWIR-dark bright-visible, even if somewhat cold (dense smoke)
    # plume-anchor: vis-bright components that touch the fire/MWIR prior, not already confident cloud, lean smoke
    lab,n=ndi.label(vis&ok&~cloud)
    if n:
        touch=np.unique(lab[prior&(lab>0)])
        smoke=smoke|np.isin(lab,touch)
    land=ok&(r65<=PHYS['r65_land'])&(dT<PHYS['dT_land'])&~smoke&~cloud&~fire
    out=np.zeros(v0.shape,np.uint8)
    out[land]=10; out[smoke]=30; out[cloud]=40
    out[fire]=20; out[v0==255]=255
    # never emit fire except v0
    out[(out==20)&~fire]=0
    info=dict(n_ok=int(ok.sum()),
              pct={k:round(100*float(((out==c)&ok).sum())/ok.sum(),2) for k,c in [('LAND',10),('SMOKE',30),('CLOUD',40),('FIRE',20),('unlabeled',0)]},
              n_hot39=int(hot.sum()), n_prior=int((prior&ok).sum()),
              n_vis_swir_dark=int((vis&dark).sum()), n_vis_swir_bright=int((vis&brt).sum()), n_cold_swir_bright=int((vis&brt&(dT>=PHYS['dT_cold'])).sum()))
    return out,info

# --- temporal: GOES-18 ACM/ADP ~1 h earlier vs overpass (2 km, no parallax). No other MASTER L1B over this fire is on the box. ---
# We only add a temporal flag into the physics mask when it agrees with an already-unlabeled or same-class pixel.
def temporal_goes(t, phys):
    # Lightweight: compare this track's GOES dense land/cloud/smoke vs a neighbour track's mid-time is not co-registered.
    # Instead reuse the already-resampled? We don't have a previous-scan 50 m cube. Build from refs like the mask script, optional.
    # If files exist for ~1h earlier, nearest-resample ADP/ACM and flag change. Failure -> empty.
    return phys, dict(used=False, reason='applied in combine if earlier scan is loaded')

# We'll implement a simple earlier-scan hook using refs_manifest + existing GOES files
import netCDF4 as nc
from pyproj import Proj
man=json.load(open('/workspace/master-fire/v4_plan/refs/refs_manifest.json'))
RF='/workspace/master-fire/v4_plan/refs'

def earlier_acm_adp(t):
    """Return (acm0, adp0, dt_min, file) for a scan 30-90 min before track mid, else None."""
    mid=dt.datetime.fromisoformat(man[t]['mid_utc'].rstrip('Z'))
    cands=[]
    for fn in os.listdir(RF):
        if not fn.startswith('OR_ABI-L2-ACMC-') or not fn.endswith('.nc'): continue
        # sYYYYDDDHHMMSSS
        s=fn.split('_s')[1][:13]  # 20262232041184
        ts=dt.datetime.strptime(s[:7]+s[7:11],'%Y%j%H%M')
        dtm=(mid-ts).total_seconds()/60.0
        if 30<=dtm<=90: cands.append((abs(dtm-60),dtm,fn,ts))
    if not cands: return None
    _,dtm,fn,ts=min(cands)
    adp=None
    for fn2 in os.listdir(RF):
        if fn2.startswith('OR_ABI-L2-ADPC-') and fn2.endswith('.nc') and fn2.split('_s')[1][:11]==fn.split('_s')[1][:11]:
            adp=fn2; break
    return dict(acm=fn,adp=adp,dt_min=round(dtm,1),ts=ts.isoformat())

def sample_goes_full(path, varname, lon, lat, fill=255):
    d=nc.Dataset(f'{RF}/{path}'); gpr=d['goes_imager_projection']; h=float(gpr.perspective_point_height)
    P=Proj(proj='geos',h=h,lon_0=float(gpr.longitude_of_projection_origin),sweep='x',a=float(gpr.semi_major_axis),b=float(gpr.semi_minor_axis))
    X,Y=P(lon,lat); x=np.asarray(d['x'][:])*h; y=np.asarray(d['y'][:])*h
    ci=np.round((X-x[0])/(x[1]-x[0])).astype(np.int32); ri=np.round((Y-y[0])/(y[1]-y[0])).astype(np.int32)
    arr=np.asarray(d[varname][:].filled(fill))
    ok=(ri>=0)&(ri<arr.shape[0])&(ci>=0)&(ci<arr.shape[1])
    out=np.full(lon.shape, fill, arr.dtype); out[ok]=arr[np.clip(ri[ok],0,arr.shape[0]-1), np.clip(ci[ok],0,arr.shape[1]-1)]
    return out,ok

def apply_temporal(t, phys, v0):
    ev=earlier_acm_adp(t)
    if ev is None or ev['adp'] is None:
        return phys, dict(used=False, reason='no ACM/ADP 30-90 min before mid', **({} if ev is None else ev))
    s=ST[t]; src=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'); gt=src.GetGeoTransform(); H,W=v0.shape
    rows,cols=np.mgrid[0:H,0:W]; lon=gt[0]+(cols+0.5)*gt[1]; lat=gt[3]+(rows+0.5)*gt[5]
    acm0,ok0=sample_goes_full(ev['acm'],'ACM',lon,lat,255)
    sm0,ok1=sample_goes_full(ev['adp'],'Smoke',lon,lat,-1)
    now=goes_of(t)
    # current ADP smoke is encoded in goes mask as 30 only at HMS∩ADP; also read current ACM from... skip, use goes mask classes
    # Temporal reinforcement (low confidence, 2 km): stable-clear -> land if physics unlabeled; new ADP smoke -> smoke if not physics cloud
    out=phys.copy(); n_land=n_smk=0
    stab=((acm0<=1)&ok0&(out==0)&(v0!=20)&(v0!=255)); out[stab]=10; n_land=int(stab.sum())
    newsm=((sm0!=1)&ok1&(now==30)&(out!=40)&(v0!=20)&(v0!=255)&(out==0)); out[newsm]=30; n_smk=int(newsm.sum())
    # if physics already set, do not overwrite
    return out, dict(used=True, earlier_acm=ev['acm'], earlier_adp=ev['adp'], dt_min=ev['dt_min'], n_reinforced_land=n_land, n_reinforced_smoke=n_smk)

# ---- build physics+temporal masks ----
phys_stats={}; PHYS_MAPS={}
for t,s in ST.items():
    t0=time.time(); p,info=physics_mask(t); p2,tinfo=apply_temporal(t,p,v0_of(t)); PHYS_MAPS[t]=p2
    os.makedirs(f'{O}/masks',exist_ok=True)
    ref=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
    drv=gdal.GetDriverByName('GTiff'); d=drv.Create(f'{O}/masks/{s}.physics_label.tif',ref.RasterXSize,ref.RasterYSize,1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection()); d.GetRasterBand(1).WriteArray(p2); d.GetRasterBand(1).SetNoDataValue(255); d=None
    phys_stats[t]=dict(physics=info,temporal=tinfo,sec=round(time.time()-t0,1))
    print(t,'PHYS',info['pct'],'TEMP',tinfo,flush=True)
json.dump({'thresholds':PHYS,'tracks':phys_stats},open(f'{O}/physics_stats.json','w'),indent=1)

# ---- 52 clicks ----
J=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json')); CLICKS=J['labels'] if isinstance(J,dict) and 'labels' in J else J
assert all(c['track']=='09' for c in CLICKS) and len(CLICKS)==52
def truth_of(c):
    k=str(c.get('label') or c.get('class')).upper().replace('BURN_SCAR','BURN'); return {'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40}[k]

# agreement of masks with 52 (no training)
def score_arr(arr, clicks=CLICKS):
    y=np.array([truth_of(c) for c in clicks]); p=np.array([int(arr[int(c['row']),int(c['col'])]) for c in clicks])
    acc=float((p==y).mean()); sm=y==30; rec=float((p[sm]==30).mean()) if sm.any() else None
    return dict(n=len(clicks),accuracy=acc,smoke_recall=rec,smoke_hit=int(((p==30)&sm).sum()),n_smoke=int(sm.sum()),
                pred_counts={str(k):int((p==k).sum()) for k in [10,11,15,20,30,40,0,255]})

s09=ST['09']; v5=g(f'{V}/v6/tracks/{s09}/{s09}.class5_v5.tif'); v6=g(f'{V}/v6/tracks/{s09}/{s09}.class5_v6.tif'); v7=g(f'{V}/v7/tracks/{s09}/{s09}.class5_v7.tif')
maskA=goes_of('09'); maskB=PHYS_MAPS['09']
# D combine: agree or fill; conflict -> unlabeled
def combine(a,b,v0):
    out=np.zeros(a.shape,np.uint8); 
    for src in (a,b):
        m=(out==0)&np.isin(src,[10,11,15,30,40]); out[m]=src[m]
    conf=((np.isin(a,[10,11,15,30,40]))&(np.isin(b,[10,11,15,30,40]))&(a!=b)); out[conf]=0
    out[v0==20]=20; out[v0==255]=255; return out,int(conf.sum())
maskD,nconf=combine(maskA,maskB,v0_of('09'))
print('MASK vs 52: GOES/HMS',score_arr(maskA),'PHYSICS',score_arr(maskB),'COMBINED',score_arr(maskD),'conflicts',nconf,'v5',score_arr(v5),'v7',score_arr(v7),flush=True)

# crop / column
sl=(slice(None),slice(2500,3900)); X09=feats('09'); v009=v0_of('09'); okc=(v009[sl]!=255)&np.isfinite(X09[sl][...,2]); bright=okc&(X09[sl][...,2]>=0.40)
def cshare(arr,m):
    return {k:round(100*float((arr[sl][m]==c).mean()),1) for k,c in [('LAND',10),('SMOKE',30),('CLOUD',40)]}
print('crop09 A',cshare(maskA,okc),'bright',cshare(maskA,bright))
print('crop09 B',cshare(maskB,okc),'bright',cshare(maskB,bright))
print('crop09 D',cshare(maskD,okc),'bright',cshare(maskD,bright))
print('crop09 v5',cshare(v5,okc),'v7',cshare(v7,okc))

# ---- training ----
base=torch.load(f'{V}/v4/portable/head_state.pt',weights_only=True)
MU,SD=base['mu'].numpy(),base['sd'].numpy()
def mk(): return torch.nn.Sequential(torch.nn.Linear(23,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5))
SIG=np.array([0.02]*7+[1.0]*3+[0.0]*13,np.float32); SIG_T=torch.tensor(SIG/SD,dtype=torch.float32)
CAP=3000; EPOCHS=15; BS=8192; SEED0=0
rng=np.random.default_rng(0)

def gather(mask_fn, tracks, cap=CAP):
    Xs,ys,ws=[],[],[]
    counts={}
    for t in tracks:
        X=feats(t); lab=mask_fn(t); v0=v0_of(t)
        ok=np.isfinite(X[...,0])&(v0!=20)&(v0!=255)&np.isin(lab,[10,11,15,30,40])
        counts[t]={}
        for code in (10,11,15,30,40):
            ii=np.flatnonzero((ok&(lab==code)).ravel()); counts[t][code]=int(len(ii))
            if len(ii)==0: continue
            if len(ii)>cap: ii=rng.choice(ii,cap,replace=False)
            r,c=np.unravel_index(ii,lab.shape)
            Xs.append(np.nan_to_num(np.asarray(X[r,c]),nan=0.0)); ys.append(np.full(len(ii),C2I[code],np.int64)); ws.append(np.ones(len(ii),np.float32))
    if not Xs: return None
    return np.concatenate(Xs).astype(np.float32), np.concatenate(ys), np.concatenate(ws), counts

def train_xy(X,y,w,epochs=EPOCHS,seed=SEED0):
    t0=time.time(); torch.manual_seed(seed); n=mk()
    Xt=torch.tensor((X-MU)/SD,dtype=torch.float32); yt=torch.tensor(y); wt=torch.tensor(w,dtype=torch.float32)
    present=[c for c in range(5) if (y==c).any()]
    cw=torch.zeros(5); 
    for c in present: cw[c]=1.0/max(float((wt*(yt==c)).sum()),1e-3)
    cw[present]=cw[present]/cw[present].mean(); cw=cw.clamp(max=4)
    opt=torch.optim.Adam(n.parameters(),1e-3,weight_decay=1e-3)
    for ep in range(epochs):
        n.train(); perm=torch.randperm(len(Xt))
        for i in range(0,len(perm),BS):
            b=perm[i:i+BS]; xb=Xt[b]+torch.randn_like(Xt[b])*SIG_T
            l=((torch.nn.functional.cross_entropy(n(xb),yt[b],reduction='none')*wt[b]*cw[yt[b]]).sum())/wt[b].sum()
            opt.zero_grad(); l.backward(); opt.step()
    return n.eval(), time.time()-t0

def pred_net(n,X):
    with torch.no_grad():
        x=torch.tensor((np.nan_to_num(X,nan=0.0)-MU)/SD,dtype=torch.float32)
        return torch.softmax(n(x),-1).argmax(1).numpy()

def infer_track(n,t):
    X=np.asarray(feats(t)); v0=v0_of(t); p=pred_net(n,X.reshape(-1,23)).reshape(v0.shape)
    out=np.array(CODE,np.uint8)[p]; out[v0==20]=20; out[v0==255]=255; out[~np.isfinite(X[...,0])]=255
    assert ((out==20)==(v0==20)).all(), 'FIRE leaked'
    return out

def refscore(arr,t):
    z=np.load(f'/workspace/master-fire/v4_plan/referee/ref_{t}.npz'); R=z['ref']; rr,cc=z['rows'],z['cols']
    p=arr[rr,cc]; land=R==1; sm=R==2
    lr=float((np.isin(p[land],[10,11])).mean()) if land.any() else None
    sr=float((p[sm]==30).mean()) if sm.any() else None
    return dict(n_land=int(land.sum()),n_smoke=int(sm.sum()),land_recall=lr,smoke_recall=sr,
                balanced=None if (lr is None or sr is None) else 0.5*(lr+sr))

ALLT=list(ST)
def maskA_fn(t): return goes_of(t)
def maskB_fn(t): return PHYS_MAPS[t]
def maskD_fn(t):
    a,b,v0=goes_of(t),PHYS_MAPS[t],v0_of(t); out,n=combine(a,b,v0); return out

# clicks as arrays
def click_xy(idxs):
    X=feats('09'); v0=v0_of('09')
    xs,ys,keep=[],[],[]
    for i in idxs:
        c=CLICKS[i]; r,col=int(c['row']),int(c['col'])
        if v0[r,col] in (20,255) or not np.isfinite(X[r,col,0]): continue
        code=truth_of(c)
        if code not in C2I: continue
        xs.append(np.nan_to_num(X[r,col],nan=0.0)); ys.append(C2I[code]); keep.append(i)
    if not xs: return None
    return np.stack(xs).astype(np.float32), np.array(ys), np.ones(len(ys),np.float32), keep

RESULTS={}; MAPS={'v5':v5,'v6':v6,'v7':v7}
# A, B, D — never see clicks; may use track 09 *masks*
for name,fn in [('A',maskA_fn),('B',maskB_fn),('D',maskD_fn)]:
    print('TRAIN',name,flush=True)
    pack=gather(fn,ALLT)
    if pack is None: print('NO SAMPLES',name); continue
    X,y,w,counts=pack
    net,sec=train_xy(X,y,w)
    m09=infer_track(net, '09')
    MAPS[name]=m09
    # referee 05/13/18
    ref={}
    for t in ['05','13','18']:
        arr=infer_track(net,t); ref[t]=refscore(arr,t)
    # pooled
    def pool(d):
        L=S=nL=nS=0
        for t,r in d.items():
            if r['land_recall'] is not None: L+=r['land_recall']*r['n_land']; nL+=r['n_land']
            if r['smoke_recall'] is not None: S+=r['smoke_recall']*r['n_smoke']; nS+=r['n_smoke']
        lr=L/nL if nL else None; sr=S/nS if nS else None
        return dict(land_recall=lr,smoke_recall=sr,balanced=None if lr is None or sr is None else 0.5*(lr+sr),n_land=nL,n_smoke=nS)
    RESULTS[name]=dict(n_train=int(len(y)), class_counts={CLS[i]:int((y==i).sum()) for i in range(5)},
                       train_sec=round(sec,1), hades52=score_arr(m09), referee_051318=pool(ref), referee_per=ref,
                       crop=cshare(m09,okc), crop_bright=cshare(m09,bright),
                       fire_identical=bool(((m09==20)==(v009==20)).all()), sees_clicks=False)
    print(name,'n',len(y),'sec',round(sec,1),'H52',RESULTS[name]['hades52'],'ref',RESULTS[name]['referee_051318'],'crop',RESULTS[name]['crop'],'bright',RESULTS[name]['crop_bright'],flush=True)
    torch.save({'state':net.state_dict(),'mu':torch.tensor(MU),'sd':torch.tensor(SD)},f'{O}/head_state_{name}.pt')

# C and E: 13-fold CV over 52 clicks
folds=[list(range(i,52,13)) for i in range(13)]  # 13 folds, 4 points each
assert sum(len(f) for f in folds)==52

def cv_run(kind):
    """kind C: clicks only; E: D-masks + clicks (w=10). Returns oof preds and a full-52 display net."""
    oof=np.full(52,-1,int); secs=0.0
    # pre-gather D once for E
    packD=gather(maskD_fn,ALLT) if kind=='E' else None
    for fi,hold in enumerate(folds):
        tr=[i for i in range(52) if i not in hold]
        ck=click_xy(tr)
        if kind=='C':
            if ck is None: continue
            X,y,w,_=ck
        else:
            Xd,yd,wd,_=packD
            if ck is None: X,y,w=Xd,yd,wd
            else:
                Xc,yc,wc,_=ck; X=np.concatenate([Xd,Xc]); y=np.concatenate([yd,yc]); w=np.concatenate([wd,wc*10.0])
        net,sec=train_xy(X,y,w); secs+=sec
        # score holdout clicks
        Xh=feats('09')
        for i in hold:
            c=CLICKS[i]; r,col=int(c['row']),int(c['col'])
            pred=CODE[int(pred_net(net, Xh[r,col][None])[0])]
            oof[i]=pred
        print(kind,'fold',fi,'held',hold,'sec',round(sec,1),flush=True)
    # display net on all 52 (+ D for E)
    ck=click_xy(list(range(52)))
    if kind=='C':
        X,y,w,_=ck; net,_=train_xy(X,y,w)
    else:
        Xd,yd,wd,_=packD; Xc,yc,wc,_=ck
        net,_=train_xy(np.concatenate([Xd,Xc]),np.concatenate([yd,yc]),np.concatenate([wd,wc*10.0]))
    return oof, net, secs

for kind in ('C','E'):
    print('CV',kind,flush=True)
    oof,net,secs=cv_run(kind)
    # score oof
    y=np.array([truth_of(c) for c in CLICKS])
    acc=float((oof==y).mean()); sm=y==30; rec=float((oof[sm]==30).mean())
    m09=infer_track(net,'09')  # display map (trained on all 52)
    MAPS[kind]=m09
    ref={}
    for t in ['05','13','18']:
        arr=infer_track(net,t); ref[t]=refscore(arr,t)
    def pool(d):
        L=S=nL=nS=0
        for t,r in d.items():
            if r['land_recall'] is not None: L+=r['land_recall']*r['n_land']; nL+=r['n_land']
            if r['smoke_recall'] is not None: S+=r['smoke_recall']*r['n_smoke']; nS+=r['n_smoke']
        lr=L/nL if nL else None; sr=S/nS if nS else None
        return dict(land_recall=lr,smoke_recall=sr,balanced=None if lr is None or sr is None else 0.5*(lr+sr),n_land=nL,n_smoke=nS)
    RESULTS[kind]=dict(n_train=('52 clicks CV' if kind=='C' else 'D-masks + 52 clicks CV'),
                       train_sec=round(secs,1),
                       hades52=dict(n=52,accuracy=acc,smoke_recall=rec,smoke_hit=int(((oof==30)&sm).sum()),n_smoke=int(sm.sum()),note='13-fold CV over the same 52 track-09 clicks; not a fully independent test'),
                       hades52_display_map_is_trained_on_all_52=True,
                       referee_051318=pool(ref), referee_per=ref,
                       crop=cshare(m09,okc), crop_bright=cshare(m09,bright),
                       fire_identical=bool(((m09==20)==(v009==20)).all()), sees_clicks=True)
    print(kind,'CV H52',RESULTS[kind]['hades52'],'ref',RESULTS[kind]['referee_051318'],'crop',RESULTS[kind]['crop'],flush=True)
    torch.save({'state':net.state_dict(),'mu':torch.tensor(MU),'sd':torch.tensor(SD)},f'{O}/head_state_{kind}.pt')

# baselines on 52 and referee
for name,arr in [('v5',v5),('v6',v6),('v7',v7)]:
    ref={t:refscore(g(f'{V}/{"v6" if name!="v7" else "v7"}/tracks/{ST[t]}/{ST[t]}.class5_{name}.tif' if name!='v5' else f'{V}/v6/tracks/{ST[t]}/{ST[t]}.class5_v5.tif'), t) for t in ['05','13','18']}
    def pool(d):
        L=S=nL=nS=0
        for t,r in d.items():
            if r['land_recall'] is not None: L+=r['land_recall']*r['n_land']; nL+=r['n_land']
            if r['smoke_recall'] is not None: S+=r['smoke_recall']*r['n_smoke']; nS+=r['n_smoke']
        lr=L/nL if nL else None; sr=S/nS if nS else None
        return dict(land_recall=lr,smoke_recall=sr,balanced=None if lr is None or sr is None else 0.5*(lr+sr),n_land=nL,n_smoke=nS)
    RESULTS[name]=dict(hades52=score_arr(arr), referee_051318=pool(ref), crop=cshare(arr,okc), crop_bright=cshare(arr,bright),
                       fire_identical=bool(((arr==20)==(v009==20)).all()), train_sec=0)
    print(name,'H52',RESULTS[name]['hades52'],'ref',RESULTS[name]['referee_051318'],flush=True)

# mask-level (not a head) agreement, for the report
RESULTS['masks_vs_52']=dict(A_goes_hms=score_arr(maskA),B_physics=score_arr(maskB),D_combined=score_arr(maskD),
                            crop09_bright=dict(A=cshare(maskA,bright),B=cshare(maskB,bright),D=cshare(maskD,bright),v5=cshare(v5,bright),v7=cshare(v7,bright)))
RESULTS['budget']=dict(epochs=EPOCHS,batch=BS,seeds=1,cap_per_class_per_track=CAP,arch='MLP 23-64-64-5',aug='Gaussian noise 0.02 refl / 1 K BT each step')
RESULTS['physics_thresholds']=PHYS
RESULTS['track09_physics_coverage']=phys_stats['09']
json.dump(RESULTS,open(f'{O}/bakeoff_metrics.json','w'),indent=1)

# ---- figure: true colour | v5 | v7 | A | B | C | D | E  (track 09 cols 2500-3900) ----
COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),30:(225,205,120),40:(250,250,250),0:(120,120,120),255:(0,0,0)}
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im); d.rectangle([0,0,min(img.shape[1],len(txt)*7+12),16],fill=(0,0,0)); d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)
X=np.asarray(feats('09')); st=lambda a,lo,hi: np.clip(np.nan_to_num((a-lo)/(hi-lo)),0,1)
tc=(np.dstack([st(X[...,2],0,.4),st(X[...,1],0,.4),st(X[...,0],0,.4)])*255).astype(np.uint8)
q=2; panels=[]
order=[('true colour (track 09 cols 2500-3900)',tc),('v5',paint(v5)),('v7',paint(v7)),
       ('A  GOES+HMS masks only',paint(MAPS['A'])),('B  physics+temporal masks only',paint(MAPS['B'])),
       ('C  52 clicks only (map trained on all 52; scores are CV)',paint(MAPS['C'])),
       ('D  A+B combined, no clicks',paint(MAPS['D'])),
       ('E  A+B+clicks (map trained on all 52; scores are CV)',paint(MAPS['E']))]
for title,im in order:
    panels.append(lab(im[sl][::q,::q],title))
# legend
w=panels[0].shape[1]; lg=Image.new('RGB',(w,24),(15,15,15)); d=ImageDraw.Draw(lg); x=6
for n,c in [('LAND',COL[10]),('burn',COL[11]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40])]:
    d.rectangle([x,5,x+12,17],fill=c,outline=(255,255,255)); d.text((x+16,5),n,fill=(255,255,255)); x+=16+len(n)*7+16
out=np.concatenate(panels+[np.asarray(lg)],0)
os.makedirs(f'{O}/figures',exist_ok=True)
Image.fromarray(out).save(f'{O}/figures/bakeoff_track09_plume.png')
print('wrote figure',out.shape)
print('DONE')
