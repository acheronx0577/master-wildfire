#!/usr/bin/env python3
"""Small CPU U-Net trained on v9c grow labels (not on held-out 05/09/13/18).

Input: 29-d stack = cached 23 (key vis/SWIR/BT/derived + pca8) + 6 water-content
features, full 50 m grid. Fire is stamped from v0 at inference. No post-hoc
region-grow on held-out tracks.
"""
import os, sys, time, json, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g
from osgeo import gdal; gdal.UseExceptions()

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
random.seed(0); np.random.seed(0); torch.manual_seed(0)

O=f'{V}/v9c'
MO=f'{O}/model'
os.makedirs(MO, exist_ok=True)
os.makedirs(f'{O}/figures', exist_ok=True)

TRAIN=['01','02','04','06','07','08','11','12','14','15','17','19']
VAL=['03','10','16']
HOLDOUT=['05','09','13','18']  # never trained on; 09 is the visual test

CODES=[0,10,11,15,20,30,40,45]
C2I={c:i for i,c in enumerate(CODES)}
I2C={i:c for c,i in C2I.items()}
NCL=len(CODES)
# names for logs
CNAMES=['unlab','LAND','BURN','WATER','FIRE','SMOKE','CLOUD','UNSURE']

P=128
CIN=29  # 23 + 6

def write_tif(path, arr, ref_path, nodata=255):
    ref=gdal.Open(ref_path)
    drv=gdal.GetDriverByName('GTiff')
    d=drv.Create(path, ref.RasterXSize, ref.RasterYSize, 1, gdal.GDT_Byte,
                 ['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection())
    d.GetRasterBand(1).WriteArray(arr); d.GetRasterBand(1).SetNoDataValue(nodata); d=None

def open_Xb(t):
    """Memmap the two feature files; do not materialize a 29-d cube."""
    a=np.load(f'/tmp/v7f/t{t}_feats.npy', mmap_mode='r')
    b=np.load(f'/tmp/v8w/t{t}_extra.npy', mmap_mode='r')
    return a,b

def load_X(t):
    a,b=open_Xb(t)
    X=np.concatenate([np.asarray(a), np.asarray(b)],-1).astype(np.float32, copy=False)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

def load_y(t):
    return g(f'{O}/tracks/{ST[t]}.class5_v9c.tif')

def load_v0(t):
    return g(f'{V}/layers4/tracks/{ST[t]}/{ST[t]}.class4.tif')

# ---------------- scaler on a sample of training pixels ----------------
print('fitting scaler', flush=True)
t0=time.time()
acc=[]
for t in TRAIN:
    X=load_X(t); v0=load_v0(t)
    valid=(v0!=255)
    idx=np.flatnonzero(valid)
    if idx.size>25000:
        idx=np.random.choice(idx, 25000, replace=False)
    acc.append(X.reshape(-1,CIN)[idx])
    del X
samp=np.concatenate(acc,0)
MU=samp.mean(0).astype(np.float32)
SD=samp.std(0).astype(np.float32); SD[SD<1e-6]=1.0
np.savez(f'{MO}/scaler.npz', mu=MU, sd=SD)
print('scaler', 'finite', np.isfinite(MU).all(), np.isfinite(SD).all(), 'dt', round(time.time()-t0,1), flush=True)

# ---------------- patch index ----------------
def build_centers(t, n_each=None):
    y=load_y(t); v0=load_v0(t)
    H,W=y.shape
    valid=(v0!=255)
    # valid centers must have a full PxP window
    m=np.zeros_like(valid)
    m[P//2:H-P//2, P//2:W-P//2]=valid[P//2:H-P//2, P//2:W-P//2]
    def take(mask, n):
        mask=mask & m
        ii=np.argwhere(mask)
        if len(ii)==0: return np.zeros((0,2),np.int32)
        if len(ii)>n:
            sel=np.random.choice(len(ii), n, replace=False)
            ii=ii[sel]
        return ii.astype(np.int32)
    cloud=y==40; uns=y==45; sm=y==30; fire=y==20; burn=y==11
    # boundaries (xor with erosion) to oversample edges
    def bnd(z):
        if not z.any(): return z
        return z & ~ndi.binary_erosion(z, iterations=1)
    n_c,n_u,n_s,n_e,n_r = 400, 250, 250, 80, 120
    parts=[
        take(bnd(cloud)|cloud, n_c),
        take(bnd(uns)|uns, n_u),
        take(bnd(sm)|sm, n_s),
        take(fire|burn, n_e),
        take(m, n_r),
    ]
    pts=np.concatenate([p for p in parts if len(p)],0)
    # tag track later
    return pts

print('indexing train/val centers', flush=True)
t1=time.time()
CENTERS={}
for t in TRAIN+VAL:
    CENTERS[t]=build_centers(t)
    print('  centers', t, len(CENTERS[t]), flush=True)
print('index dt', round(time.time()-t1,1), flush=True)

# cache labels (small) ; features stay mmap-on-demand per batch via a small cache
YCACHE={t:load_y(t) for t in TRAIN+VAL+HOLDOUT}
V0CACHE={t:load_v0(t) for t in TRAIN+VAL+HOLDOUT}
# memmap handles, opened once
_MM={}
def get_mm(t):
    if t not in _MM:
        _MM[t]=open_Xb(t)
    return _MM[t]

def read_patch(t, r, c, flip=0):
    a,b=get_mm(t); y=YCACHE[t]
    sl=(slice(r-P//2,r+P//2), slice(c-P//2,c+P//2))
    xp=np.concatenate([np.asarray(a[sl]), np.asarray(b[sl])], -1).astype(np.float32)
    np.nan_to_num(xp, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    yp=y[sl].copy()
    if flip&1: xp,yp=xp[::-1].copy(),yp[::-1].copy()
    if flip&2: xp,yp=xp[:,::-1].copy(),yp[:,::-1].copy()
    xp=(xp-MU)/SD
    yi=np.full(yp.shape, 255, np.int64)
    for code,i in C2I.items():
        yi[yp==code]=i
    yi[yp==255]=255
    return xp.transpose(2,0,1), yi

def make_batch(tracks, bs=4, augment=True):
    # draw the whole batch from one track to keep memmap pages hot
    t=random.choice(tracks)
    pts=CENTERS[t]
    xs,ys=[],[]
    for _ in range(bs):
        r,c=pts[random.randrange(len(pts))]
        flip=random.randrange(4) if augment else 0
        x,y=read_patch(t,int(r),int(c),flip)
        xs.append(x); ys.append(y)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))

# ---------------- model ----------------
class Conv(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.n=nn.Sequential(
            nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
    def forward(self,x): return self.n(x)

class TinyUNet(nn.Module):
    def __init__(self, cin=CIN, nclass=NCL, base=16):
        super().__init__()
        self.e1=Conv(cin, base)
        self.e2=Conv(base, base*2)
        self.e3=Conv(base*2, base*4)
        self.pool=nn.MaxPool2d(2)
        self.up2=nn.ConvTranspose2d(base*4, base*2, 2, 2)
        self.d2=Conv(base*4, base*2)
        self.up1=nn.ConvTranspose2d(base*2, base, 2, 2)
        self.d1=Conv(base*2, base)
        self.head=nn.Conv2d(base, nclass, 1)
    def forward(self,x):
        e1=self.e1(x)
        e2=self.e2(self.pool(e1))
        e3=self.e3(self.pool(e2))
        d2=self.d2(torch.cat([self.up2(e3), e2],1))
        d1=self.d1(torch.cat([self.up1(d2), e1],1))
        return self.head(d1)

# class weights: boost cloud, unsure, smoke, fire, burn, water
# order: unlab land burn water fire smoke cloud unsure
W=torch.tensor([0.4, 0.7, 2.0, 2.0, 1.5, 1.2, 3.0, 3.0], dtype=torch.float32)

def loss_fn(logits, target):
    # logits B,C,H,W ; target B,H,W with 255 ignore
    ce=F.cross_entropy(logits, target, weight=W, ignore_index=255)
    # dice on smoke/cloud/unsure (idxs 5,6,7)
    pr=logits.softmax(1)
    dsc=0.0; n=0
    for k in (5,6,7):
        m=(target!=255)
        tgt=(target==k).float()
        p=pr[:,k]
        num=2*(p*tgt*m).sum()
        den=(p*m).sum()+(tgt*m).sum()+1e-6
        dsc=dsc+(1-num/den); n+=1
    return ce + 0.5*(dsc/n)

net=TinyUNet()
npar=sum(p.numel() for p in net.parameters())
print('params', npar, flush=True)
opt=torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=1e-4)

# ---------------- benchmark and budget ----------------
net.train()
xb,yb=make_batch(TRAIN, bs=4, augment=True)
t_b=time.time()
for i in range(6):
    opt.zero_grad(set_to_none=True)
    loss=loss_fn(net(xb), yb)
    loss.backward(); opt.step()
    if i==0: t_b=time.time()  # skip compile-ish first
sec= (time.time()-t_b)/5
print(f'bench {sec:.2f} s/step  last_loss={float(loss.detach()):.3f}', flush=True)
# target ~50 min train
budget_s=50*60
steps_per_epoch=max(80, min(200, int(240/max(sec,0.2))))
n_epochs=max(6, min(16, int(budget_s/(steps_per_epoch*sec))))
print(f'plan epochs={n_epochs} steps/epoch={steps_per_epoch} est_min={n_epochs*steps_per_epoch*sec/60:.1f}', flush=True)

# ---------------- train ----------------
history=[]
best_val=1e9
t_train=time.time()
for ep in range(1, n_epochs+1):
    net.train(); run=0.0
    for s in range(steps_per_epoch):
        xb,yb=make_batch(TRAIN, bs=4, augment=True)
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(net(xb), yb)
        loss.backward(); opt.step()
        run+=float(loss)
    tr=run/steps_per_epoch
    net.eval(); vrun=0.0
    with torch.no_grad():
        for s in range(40):
            xb,yb=make_batch(VAL, bs=4, augment=False)
            vrun+=float(loss_fn(net(xb), yb))
    va=vrun/40
    history.append(dict(ep=ep, train=round(tr,4), val=round(va,4)))
    print(f'ep {ep}/{n_epochs} train {tr:.3f} val {va:.3f} elapsed {time.time()-t_train:.0f}s', flush=True)
    if va<best_val:
        best_val=va
        torch.save({'state':net.state_dict(),'mu':MU,'sd':SD,'ep':ep,'val':va}, f'{MO}/unet_best.pt')

train_s=time.time()-t_train
print('train_s', round(train_s,1), flush=True)
ckpt=torch.load(f'{MO}/unet_best.pt', map_location='cpu', weights_only=False)
net.load_state_dict(ckpt['state']); net.eval()

# ---------------- inference (no post-hoc grow) ----------------
def infer_track(t):
    X=load_X(t); v0=load_v0(t)
    H,W,C=X.shape
    logits=np.zeros((NCL,H,W), np.float32)
    wgt=np.zeros((H,W), np.float32)
    # cosine window to blend overlaps
    yy,xx=np.meshgrid(np.linspace(-1,1,P,dtype=np.float32), np.linspace(-1,1,P,dtype=np.float32), indexing='ij')
    win=np.clip(np.cos(xx*np.pi/2)*np.cos(yy*np.pi/2), 0, 1).astype(np.float32)
    stride=64
    rows=list(range(0, max(1,H-P+1), stride))
    cols=list(range(0, max(1,W-P+1), stride))
    if rows[-1]!=H-P: rows.append(max(0,H-P))
    if cols[-1]!=W-P: cols.append(max(0,W-P))
    with torch.no_grad():
        batch=[]; coords=[]
        def flush():
            if not batch: return
            xb=torch.from_numpy(np.stack(batch))
            lg=net(xb).numpy()  # B,C,P,P
            for (r0,c0), L in zip(coords, lg):
                logits[:,r0:r0+P,c0:c0+P]+=L*win
                wgt[r0:r0+P,c0:c0+P]+=win
            batch.clear(); coords.clear()
        for r0 in rows:
            for c0 in cols:
                patch=(X[r0:r0+P,c0:c0+P]-MU)/SD
                batch.append(patch.transpose(2,0,1).astype(np.float32))
                coords.append((r0,c0))
                if len(batch)==4: flush()
        flush()
    wgt=np.maximum(wgt, 1e-6)
    pred_i=np.argmax(logits/wgt, 0)
    out=np.full((H,W), 255, np.uint8)
    for i,c in I2C.items():
        out[pred_i==i]=c
    out[v0==255]=255
    out[v0==20]=20          # fire frozen
    return out

print('infer all tracks', flush=True)
t_inf=time.time()
MAPS={}
for t,s in ST.items():
    ti=time.time()
    pred=infer_track(t)
    MAPS[t]=pred
    ref=f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'
    write_tif(f'{MO}/{s}.class5_v9c_unet.tif', pred, ref)
    # also a flag for unsure
    write_tif(f'{MO}/{s}.v9c_unet_unsure_flag.tif', (pred==45).astype(np.uint8), ref, nodata=0)
    print('  infer', t, 'dt', round(time.time()-ti,1),
          {CNAMES[C2I[c]]:int((pred==c).sum()) for c in CODES if (pred==c).any()}, flush=True)
infer_s=time.time()-t_inf

# ---------------- scores on 52 and bright column (track 09 model) ----------------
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
                pred_counts={str(k):int((p==k).sum()) for k in CODES+[255]})

v9b09=g(f'{V}/v9b/tracks/{ST["09"]}.class5_v9b.tif')
v9c09=g(f'{O}/tracks/{ST["09"]}.class5_v9c.tif')
pred09=MAPS['09']; v009=V0CACHE['09']
X09=load_X('09'); r65=X09[...,2]
sl=(slice(None),slice(2500,3900))
ok09=(v009[sl]!=255)&np.isfinite(r65[sl]); bright09=ok09&(r65[sl]>=0.40)
def cshare(arr):
    def sh(m):
        return {k:round(100*float((arr[sl][m]==c).mean()),1) for k,c in
                [('LAND',10),('SMOKE',30),('CLOUD',40),('UNSURE',45),('FIRE',20),('unlab',0)]}
    return dict(crop=sh(ok09), bright=sh(bright09))

sc_b=score_arr(v9b09); sc_c=score_arr(v9c09); sc_m=score_arr(pred09)
print('SCORE v9b ', sc_b, 'bright', cshare(v9b09), flush=True)
print('SCORE v9c ', sc_c, 'bright', cshare(v9c09), flush=True)
print('SCORE unet', sc_m, 'bright', cshare(pred09), flush=True)
print('bright-column changed vs v9b', int(((v9b09!=pred09)[sl]&bright09).sum()),
      'vs v9c', int(((v9c09!=pred09)[sl]&bright09).sum()), flush=True)
print('fire identical v0', bool(((pred09==20)==(v009==20)).all()), flush=True)

# crop transitions v9b -> model
crop=np.zeros(pred09.shape,bool); crop[sl]=True
def trans(a,b,mask=None):
    d={}
    m=np.ones(a.shape,bool) if mask is None else mask
    for x in CODES:
        for z in CODES:
            if x==z: continue
            n=int(((a==x)&(b==z)&m).sum())
            if n: d[f'{x}->{z}']=n
    return d
print('T09 crop v9b->unet', trans(v9b09,pred09,crop), flush=True)

# ---------------- figures on held-out 09 ----------------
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
    if not mask.any(): return np.zeros_like(mask)
    dil=ndi.binary_dilation(mask, iterations=w)
    ero=ndi.binary_erosion(mask, iterations=1) if mask.sum()>10 else np.zeros_like(mask)
    return dil & ~ero
st=lambda a,lo,hi: np.clip(np.nan_to_num((a-lo)/(hi-lo)),0,1)
# true colour from r65,r54,r46 = feats 2,1,0
tc=(np.dstack([st(X09[...,2],0,.4),st(X09[...,1],0,.4),st(X09[...,0],0,.4)])*255).astype(np.uint8)

# true colour | v9b | model  (crop)
q=2
tc_c=tc[sl].copy(); v9bp=paint(v9b09)[sl].copy(); mp=paint(pred09)[sl].copy()
ol_c=thick_outline((pred09==40)[sl],3); ol_u=thick_outline((pred09==45)[sl],3)
ol_cb=thick_outline((v9b09==40)[sl],3); ol_ub=thick_outline((v9b09==45)[sl],3)
tc_show=tc[sl].copy(); tc_show[ol_c]=CYAN; tc_show[ol_u]=MAG
v9bp[ol_cb]=CYAN; v9bp[ol_ub]=MAG
mp[ol_c]=CYAN; mp[ol_u]=MAG
panels=[lab(tc_show[::q,::q],'true colour (t09 cols 2500-3900) + model outlines'),
        lab(v9bp[::q,::q],'v9b'),
        lab(mp[::q,::q],'U-Net (held-out track 09; no grow)')]
w=panels[0].shape[1]
lg=Image.new('RGB',(w,36),(15,15,15)); d=ImageDraw.Draw(lg); x=6
for n,c in [('LAND',COL[10]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40]),
            ('UNSURE',COL[45]),('CLOUD outline',CYAN),('UNSURE outline',MAG)]:
    d.rectangle([x,8,x+12,20],fill=c,outline=(255,255,255)); d.text((x+16,8),n,fill=(255,255,255)); x+=16+len(n)*7+16
fig=np.concatenate(panels+[np.asarray(lg)],0)
p_main=f'{O}/figures/v9c_unet_track09_plume.png'
Image.fromarray(fig).save(p_main)
print('wrote', p_main, fig.shape, flush=True)

def zoom_outline(rsl,csl, arr, title, path, cloud=True, uns=True):
    im=tc[rsl,csl].copy()
    if cloud: im[thick_outline((arr==40)[rsl,csl],2)]=CYAN
    if uns: im[thick_outline((arr==45)[rsl,csl],2)]=MAG
    im=np.repeat(np.repeat(im,2,0),2,1)
    Image.fromarray(lab(im,title)).save(path)
    print('wrote', path, im.shape, flush=True)

pr,pc=slice(580,900), slice(3320,3900)
vr,vc=slice(640,900), slice(2580,3500)
zoom_outline(pr,pc, pred09, 'U-Net  track 09 puff  (held out; cyan=CLOUD, magenta=UNSURE)',
             f'{O}/figures/v9c_unet_track09_puff_zoom.png', True, True)
zoom_outline(vr,vc, pred09, 'U-Net  track 09 bottom-left veil  (held out; magenta=UNSURE)',
             f'{O}/figures/v9c_unet_track09_veil_zoom.png', False, True)
# v9b vs unet vs v9c (reference labels) for both zooms
def trip(rsl,csl, cloud, uns, name):
    tiles=[]
    for arr,ttl in [(v9b09,'v9b'), (pred09,'U-Net (held-out)'), (v9c09,'v9c labels (ref only)')]:
        im=tc[rsl,csl].copy()
        if cloud: im[thick_outline((arr==40)[rsl,csl],2)]=CYAN
        if uns: im[thick_outline((arr==45)[rsl,csl],2)]=MAG
        im=np.repeat(np.repeat(im,2,0),2,1)
        tiles.append(lab(im,ttl))
    side=np.concatenate(tiles,1)
    path=f'{O}/figures/{name}'
    Image.fromarray(side).save(path)
    print('wrote', path, side.shape, flush=True)
trip(pr,pc, True, True, 'v9c_unet_track09_puff_compare.png')
trip(vr,vc, False, True, 'v9c_unet_track09_veil_compare.png')

# edge-quality note numbers on the puff: fraction of 'bright puff' pixels (r65>=0.20 in a window around the v9c puff)
# that the model calls cloud, and leftover bright-white (r65>=0.22) outside the model cloud in that window
puff_win=np.zeros(pred09.shape,bool); puff_win[pr,pc]=True
v9c_puff=(v9c09==40)&puff_win
halo=ndi.binary_dilation(v9c_puff, iterations=8)&puff_win
bright_white=puff_win&(r65>=0.22)&(v009!=20)&(v9b09!=30)  # not the main column
inside=float((pred09[bright_white]==40).mean()) if bright_white.any() else None
left_out=int(((r65>=0.22)&puff_win&(pred09!=40)&(pred09!=20)&(v9b09!=30)&(v009!=20)).sum())
print('edge: fraction of r65>=0.22 non-column puff-window pixels called CLOUD by model', inside,
      'leftover count', left_out, flush=True)

metrics=dict(
    model='TinyUNet base16 2-pool 29-d (23 feats + 6 water) CPU',
    params=npar,
    train_tracks=TRAIN, val_tracks=VAL, holdout_tracks=HOLDOUT,
    train_seconds=round(train_s,1), infer_seconds=round(infer_s,1),
    sec_per_step=round(sec,2), n_epochs=n_epochs, steps_per_epoch=steps_per_epoch,
    best_val=best_val, history=history,
    hades52_v9b=sc_b, hades52_v9c_labels=sc_c, hades52_unet=sc_m,
    track09_bright_v9b=cshare(v9b09), track09_bright_v9c=cshare(v9c09),
    track09_bright_unet=cshare(pred09),
    track09_crop_v9b_to_unet=trans(v9b09,pred09,crop),
    fire_identical_t09=bool(((pred09==20)==(v009==20)).all()),
    note=('Held-out track 09 was not used in training or for any post-hoc grow. '
          'Fire is stamped from v0. v9c grow labels on 09 are reference only.'),
)
json.dump(metrics, open(f'{MO}/unet_metrics.json','w'), indent=1)
print('DONE', 'train_min', round(train_s/60,1), 'infer_min', round(infer_s/60,1), flush=True)
