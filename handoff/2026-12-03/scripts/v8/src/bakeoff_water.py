#!/usr/bin/env python3
"""Water-content signal + candidate F (and cheap A-E retrains with water features including the 1.9 µm index).
Thresholds for the water-rich/poor channel were calibrated on detached cloud vs thin downwind smoke
on tracks 01/03/08/10/14/16 — NOT the 52 clicks, not tuned on track 09.
The 1.9 µm index (B17 1.876 + B18 1.928 vs B12 1.602 / B22 2.210) is a FEATURE, not a threshold:
it is dominated by column water vapour (Hook et al. 2001); high tops look bright at 1.9 whether smoke or cloud.
CPU only. Fire frozen to v0. No 26-691-00.
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g, SZA
from osgeo import gdal; gdal.UseExceptions()
from PIL import Image, ImageDraw

O=f'{V}/v8'
CLS=['LAND','WATER','SMOKE','CLOUD','BURN']; CODE=[10,15,30,40,11]; C2I={c:i for i,c in enumerate(CODE)}
E0_94=782.8704223632812; E0_18=126.12945556640625
# Extra channels in /tmp/v8w/tXX_extra.npy:
# 0 nd16=(R0.866-R1.602)/(R0.866+R1.602)
# 1 rat=R2.210/R1.602
# 2 wvp=(R0.866-R0.946)/(R0.866+R0.946)   column vapour, B11 vs B9
# 3 nd19_16=(R1.602-mean(R1.876,R1.928))/(R1.602+mean(...))
# 4 nd19_22=(R2.210-mean(R1.876,R1.928))/(R2.210+mean(...))
# 5 r193 = reflectance of B18 1.928 µm
N_IN=29  # 23 + 6
WATER=dict(r65_bright=0.25, nd16_rich=0.20, rat_rich=0.72, nd16_poor=0.26, rat_poor=0.66)
print('WATER_THRESHOLDS',WATER,'N_IN',N_IN,flush=True)

def feats23(t): return np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r')
def extras(t): return np.load(f'/tmp/v8w/t{t}_extra.npy',mmap_mode='r')
def v0_of(t): s=ST[t]; return g(f'{V}/layers4/tracks/{s}/{s}.class4.tif')
def goes_of(t): s=ST[t]; return g(f'{O}/masks/{s}.dense_label.tif')
def phys_of(t): s=ST[t]; return g(f'{O}/masks/{s}.physics_label.tif')
def water_of(t): s=ST[t]; return g(f'{O}/masks/{s}.water_label.tif')

def feats29(t):
    X=np.asarray(feats23(t)); E=np.asarray(extras(t))
    assert X.shape[:2]==E.shape[:2], (t,X.shape,E.shape)
    return np.concatenate([X, np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)],-1)

def combine(a,b,v0):
    out=np.zeros(a.shape,np.uint8)
    for src in (a,b):
        m=(out==0)&np.isin(src,[10,11,15,30,40]); out[m]=src[m]
    conf=((np.isin(a,[10,11,15,30,40]))&(np.isin(b,[10,11,15,30,40]))&(a!=b)); out[conf]=0
    out[v0==20]=20; out[v0==255]=255
    return out,int(conf.sum())

def maskF_fn_arr(dmask, wmask, v0):
    """F labels = D (GOES+HMS ∪ physics) plus the 1.6/2.2 water channel.
    Water fills D-unlabeled vis-bright pixels. On vis-bright smoke↔cloud disagreements, water wins.
    Fire = v0. The 1.9 µm index is not used to write these labels (vapour/height confound)."""
    out=dmask.copy()
    fill=(out==0)&np.isin(wmask,[30,40])&(v0!=20)&(v0!=255)
    out[fill]=wmask[fill]
    ov=((np.isin(out,[30,40]))&(np.isin(wmask,[30,40]))&(out!=wmask))
    out[ov]=wmask[ov]
    out[v0==20]=20; out[v0==255]=255
    return out

J=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json'))
CLICKS=J['labels'] if isinstance(J,dict) and 'labels' in J else J
assert all(c['track']=='09' for c in CLICKS) and len(CLICKS)==52
def truth_of(c):
    k=str(c.get('label') or c.get('class')).upper().replace('BURN_SCAR','BURN')
    return {'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40}[k]

def score_arr(arr, clicks=CLICKS):
    y=np.array([truth_of(c) for c in clicks]); p=np.array([int(arr[int(c['row']),int(c['col'])]) for c in clicks])
    acc=float((p==y).mean()); sm=y==30; rec=float((p[sm]==30).mean()) if sm.any() else None
    return dict(n=len(clicks),accuracy=acc,smoke_recall=rec,smoke_hit=int(((p==30)&sm).sum()),n_smoke=int(sm.sum()),
                pred_counts={str(k):int((p==k).sum()) for k in [10,11,15,20,30,40,0,255]})

s09=ST['09']; v5=g(f'{V}/v6/tracks/{s09}/{s09}.class5_v5.tif'); v6=g(f'{V}/v6/tracks/{s09}/{s09}.class5_v6.tif'); v7=g(f'{V}/v7/tracks/{s09}/{s09}.class5_v7.tif')
v009=v0_of('09')
maskA=goes_of('09'); maskB=phys_of('09')
maskD,_=combine(maskA,maskB,v009)
maskW=water_of('09')
maskF=maskF_fn_arr(maskD,maskW,v009)

sl=(slice(None),slice(2500,3900)); X09=feats23('09')
okc=(v009[sl]!=255)&np.isfinite(X09[sl][...,2]); bright=okc&(X09[sl][...,2]>=0.40)
def cshare(arr,m):
    return {k:round(100*float((arr[sl][m]==c).mean()),1) for k,c in [('LAND',10),('SMOKE',30),('CLOUD',40),('unlab',0)]}

print('MASK vs 52: water',score_arr(maskW),'F-labels',score_arr(maskF),'D',score_arr(maskD),flush=True)
print('crop09 water',cshare(maskW,okc),'bright',cshare(maskW,bright))
print('crop09 F-labels',cshare(maskF,okc),'bright',cshare(maskF,bright))

# 26-d? 29-d scaler: keep original 23 mu/sd, fit the 6 new channels on a stride sample
base=torch.load(f'{V}/v4/portable/head_state.pt',weights_only=True)
MU23,SD23=base['mu'].numpy().astype(np.float64), base['sd'].numpy().astype(np.float64)
acc=[]
for t in ST:
    E=np.asarray(extras(t)); v0=v0_of(t); X=feats23(t)
    ok=np.isfinite(X[...,0])&np.isfinite(E).all(-1)&(v0!=255)&(v0!=20)
    acc.append(E[ok][::80])
XS=np.concatenate(acc,0)
assert np.isfinite(XS).all(), 'scaler sample still has NaN'
MU=np.concatenate([MU23, XS.mean(0)])
SD=np.concatenate([SD23, np.maximum(XS.std(0),1e-6)])
assert np.isfinite(MU).all() and np.isfinite(SD).all()
print('MU29',np.round(MU,4).tolist(),'SD29',np.round(SD,4).tolist(),'n_scaler',len(XS),flush=True)

def mk(): return torch.nn.Sequential(torch.nn.Linear(N_IN,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5))
SIG=np.array([0.02]*7+[1.0]*3+[0.0]*13+[0.02]*6,np.float32); SIG_T=torch.tensor(SIG/SD,dtype=torch.float32)
CAP=3000; EPOCHS=15; BS=8192; SEED0=0
rng=np.random.default_rng(0)

def maskA_fn(t): return goes_of(t)
def maskB_fn(t): return phys_of(t)
def maskD_fn(t):
    a,b,v0=goes_of(t),phys_of(t),v0_of(t); out,_=combine(a,b,v0); return out
def maskF_fn(t):
    return maskF_fn_arr(maskD_fn(t), water_of(t), v0_of(t))

def gather(mask_fn, tracks, cap=CAP):
    Xs,ys,ws=[],[],[]; counts={}
    for t in tracks:
        X=feats29(t); lab=mask_fn(t); v0=v0_of(t)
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
    cw=torch.zeros(5)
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
    X=feats29(t); v0=v0_of(t); p=pred_net(n,X.reshape(-1,N_IN)).reshape(v0.shape)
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

def pool(d):
    L=S=nL=nS=0
    for t,r in d.items():
        if r['land_recall'] is not None: L+=r['land_recall']*r['n_land']; nL+=r['n_land']
        if r['smoke_recall'] is not None: S+=r['smoke_recall']*r['n_smoke']; nS+=r['n_smoke']
    lr=L/nL if nL else None; sr=S/nS if nS else None
    return dict(land_recall=lr,smoke_recall=sr,balanced=None if lr is None or sr is None else 0.5*(lr+sr),n_land=nL,n_smoke=nS)

ALLT=list(ST)
RESULTS={}; MAPS={'v5':v5,'v6':v6,'v7':v7,'Wmask':maskW,'Flabels':maskF}

for name,fn in [('Aw',maskA_fn),('Bw',maskB_fn),('Dw',maskD_fn),('F',maskF_fn)]:
    print('TRAIN',name,flush=True)
    pack=gather(fn,ALLT)
    if pack is None: print('NO SAMPLES',name); continue
    X,y,w,counts=pack
    net,sec=train_xy(X,y,w)
    m09=infer_track(net,'09')
    MAPS[name]=m09
    ref={t:refscore(infer_track(net,t),t) for t in ['05','13','18']}
    RESULTS[name]=dict(n_train=int(len(y)), class_counts={CLS[i]:int((y==i).sum()) for i in range(5)},
                       train_sec=round(sec,1), hades52=score_arr(m09), referee_051318=pool(ref), referee_per=ref,
                       crop=cshare(m09,okc), crop_bright=cshare(m09,bright),
                       fire_identical=bool(((m09==20)==(v009==20)).all()), sees_clicks=False, features=N_IN, water_features=True)
    print(name,'n',len(y),'sec',round(sec,1),'H52',RESULTS[name]['hades52'],'ref',RESULTS[name]['referee_051318'],
          'crop',RESULTS[name]['crop'],'bright',RESULTS[name]['crop_bright'],'fire',RESULTS[name]['fire_identical'],flush=True)
    torch.save({'state':net.state_dict(),'mu':torch.tensor(MU),'sd':torch.tensor(SD),'n_in':N_IN,
                'extra_names':['nd16','rat22_16','wvp94','nd19_16','nd19_22','r193']},
               f'{O}/head_state_{name}.pt')

folds=[list(range(i,52,13)) for i in range(13)]
assert sum(len(f) for f in folds)==52

def click_xy(idxs):
    X=feats29('09'); v0=v0_of('09')
    xs,ys,keep=[],[],[]
    for i in idxs:
        c=CLICKS[i]; r,col=int(c['row']),int(c['col'])
        if v0[r,col] in (20,255) or not np.isfinite(X[r,col,0]): continue
        xs.append(np.nan_to_num(X[r,col],nan=0.0)); ys.append(C2I[truth_of(c)]); keep.append(i)
    if not xs: return None
    return np.stack(xs).astype(np.float32), np.array(ys), np.ones(len(ys),np.float32), keep

def cv_run(kind):
    oof=np.full(52,-1,int); secs=0.0
    packD=gather(maskD_fn,ALLT) if kind=='Ew' else None
    for fi,hold in enumerate(folds):
        tr=[i for i in range(52) if i not in hold]
        ck=click_xy(tr)
        if kind=='Cw':
            if ck is None: continue
            X,y,w,_=ck
        else:
            Xd,yd,wd,_=packD
            if ck is None: X,y,w=Xd,yd,wd
            else:
                Xc,yc,wc,_=ck; X=np.concatenate([Xd,Xc]); y=np.concatenate([yd,yc]); w=np.concatenate([wd,wc*10.0])
        net,sec=train_xy(X,y,w); secs+=sec
        Xh=feats29('09')
        for i in hold:
            c=CLICKS[i]; r,col=int(c['row']),int(c['col'])
            oof[i]=CODE[int(pred_net(net, Xh[r,col][None])[0])]
        print(kind,'fold',fi,'sec',round(sec,1),flush=True)
    ck=click_xy(list(range(52)))
    if kind=='Cw':
        X,y,w,_=ck; net,_=train_xy(X,y,w)
    else:
        Xd,yd,wd,_=packD; Xc,yc,wc,_=ck
        X=np.concatenate([Xd,Xc]); y=np.concatenate([yd,yc]); w=np.concatenate([wd,wc*10.0])
        net,_=train_xy(X,y,w)
    return oof, net, secs

for kind in ('Cw','Ew'):
    print('CV',kind,flush=True)
    oof,net,secs=cv_run(kind)
    y=np.array([truth_of(c) for c in CLICKS])
    acc=float((oof==y).mean()); sm=y==30; rec=float((oof[sm]==30).mean())
    m09=infer_track(net,'09'); MAPS[kind]=m09
    ref={t:refscore(infer_track(net,t),t) for t in ['05','13','18']}
    RESULTS[kind]=dict(n_train='CV', train_sec=round(secs,1),
                       hades52=dict(n=52,accuracy=acc,smoke_recall=rec,smoke_hit=int(((oof==30)&sm).sum()),n_smoke=int(sm.sum()),
                                    pred_counts={str(k):int((oof==k).sum()) for k in [10,11,15,20,30,40]}, note='13-fold CV; not a fully independent test'),
                       hades52_display_map=score_arr(m09),
                       referee_051318=pool(ref), referee_per=ref,
                       crop=cshare(m09,okc), crop_bright=cshare(m09,bright),
                       fire_identical=bool(((m09==20)==(v009==20)).all()), sees_clicks=True, features=N_IN, water_features=True,
                       scores_are_cv=True)
    print(kind,'CV H52',RESULTS[kind]['hades52'],'ref',RESULTS[kind]['referee_051318'],
          'display bright',RESULTS[kind]['crop_bright'],'fire',RESULTS[kind]['fire_identical'],flush=True)
    torch.save({'state':net.state_dict(),'mu':torch.tensor(MU),'sd':torch.tensor(SD),'n_in':N_IN,
                'extra_names':['nd16','rat22_16','wvp94','nd19_16','nd19_22','r193']},
               f'{O}/head_state_{kind}.pt')

RESULTS['Wmask']=dict(hades52=score_arr(maskW), crop=cshare(maskW,okc), crop_bright=cshare(maskW,bright), note='physics water channel from 1.6/2.2 indices, no head')
RESULTS['Flabels']=dict(hades52=score_arr(maskF), crop=cshare(maskF,okc), crop_bright=cshare(maskF,bright), note='D labels with water override, no head')
RESULTS['water_thresholds']=WATER
RESULTS['features']=['r46','r54','r65','r87','r160','r188','r221','bt','bt12','bt86','dT','btd12','ndwi','nbr','tex']+[f'pca8_{i}' for i in range(8)]+['nd16','rat22_16','wvp94','nd19_16','nd19_22','r193']
json.dump(RESULTS,open(f'{O}/bakeoff_water_metrics.json','w'),indent=1)

COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),30:(225,205,120),40:(250,250,250),0:(120,120,120),255:(0,0,0)}
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im); d.rectangle([0,0,min(img.shape[1],len(txt)*7+12),16],fill=(0,0,0)); d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)
X=np.asarray(feats23('09')); st=lambda a,lo,hi: np.clip(np.nan_to_num((a-lo)/(hi-lo)),0,1)
tc=(np.dstack([st(X[...,2],0,.4),st(X[...,1],0,.4),st(X[...,0],0,.4)])*255).astype(np.uint8)
q=2; panels=[]
order=[
    ('true colour (track 09 cols 2500-3900)',tc),
    ('water channel 1.6/2.2 (white=water-rich; tan=water-poor)',paint(maskW)),
    ('v5',paint(v5)),
    ('v7',paint(v7)),
    ('Bw  physics+temporal + water+1.9 features',paint(MAPS.get('Bw',maskB))),
    ('Dw  A+B + water+1.9 features',paint(MAPS.get('Dw',maskD))),
    ('F  D labels + water channel + water+1.9 features',paint(MAPS.get('F',maskF))),
    ('Aw  GOES+HMS + water+1.9 features',paint(MAPS.get('Aw',maskA))),
]
for title,im in order:
    panels.append(lab(im[sl][::q,::q],title))
w=panels[0].shape[1]; lg=Image.new('RGB',(w,24),(15,15,15)); d=ImageDraw.Draw(lg); x=6
for n,c in [('LAND',COL[10]),('burn',COL[11]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40]),('unlab',COL[0])]:
    d.rectangle([x,5,x+12,17],fill=c,outline=(255,255,255)); d.text((x+16,5),n,fill=(255,255,255)); x+=16+len(n)*7+16
out=np.concatenate(panels+[np.asarray(lg)],0)
os.makedirs(f'{O}/figures',exist_ok=True)
Image.fromarray(out).save(f'{O}/figures/bakeoff_track09_plume_water.png')
print('wrote figure',out.shape,flush=True)
print('DONE',flush=True)
