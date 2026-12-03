#!/usr/bin/env python3
"""Train a per-pixel head on dense GOES-18 + HMS masks. Track 09 is held out entirely (Hades's 52 labels are a check set, never trained on).
Fire is frozen to v0 (excluded from loss; written back from v0 at inference). CPU only. Features = the existing 23 (pca8 + 15 band/derived), already on disk.
Augmentation = additive Gaussian noise on the 10 reflectance/BT channels (sigma 0.02 reflectance / 1 K for BT) each step; no flips (per-pixel, not chips).
"""
import sys, os, json, numpy as np, torch
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g, load, prep, blend as blend5
from osgeo import gdal; gdal.UseExceptions()
O='/workspace/master-fire/vast_run_26-681-00/v8'; CLS=['LAND','WATER','SMOKE','CLOUD','BURN']; CODE=[10,15,30,40,11]; C2I={c:i for i,c in enumerate(CODE)}
TRAIN=[t for t in ST if t!='09']; assert '09' not in TRAIN
torch.set_num_threads(2)
# load features (23) + labels; sample up to CAP per class per track
CAP=8000; rng=np.random.default_rng(0)
Xtr=[]; ytr=[]; meta={'per_track':{}}
for t in TRAIN:
    s=ST[t]; X=np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r'); lab=g(f'{O}/masks/{s}.dense_label.tif'); v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif')
    ok=np.isfinite(X[...,0])&(lab!=255)&(lab!=20)&(lab!=0)&(v0!=20)&(v0!=255)
    counts={}
    Xt=[]; yt=[]
    for c,i in [('LAND',10),('SMOKE',30),('CLOUD',40)]:
        ii=np.flatnonzero((ok&(lab==c)).ravel()); counts[c]=int(len(ii))
        if len(ii)==0: continue
        if len(ii)>CAP: ii=rng.choice(ii,CAP,replace=False)
        r,cc=np.unravel_index(ii,lab.shape); Xt.append(np.nan_to_num(np.asarray(X[r,cc]),nan=0.0)); yt.append(np.full(len(ii),C2I[c],np.int64))
    meta['per_track'][t]=counts
    if Xt: Xtr.append(np.concatenate(Xt)); ytr.append(np.concatenate(yt))
    print(t,'available',counts,'sampled',sum(len(a) for a in yt),flush=True)
X=np.concatenate(Xtr).astype(np.float32); y=np.concatenate(ytr)
print('train pixels',len(y),{CLS[i]:int((y==i).sum()) for i in range(5)})
# model
base=torch.load(f'{V}/v4/portable/head_state.pt',weights_only=True)
MU,SD=base['mu'].numpy(),base['sd'].numpy()
# use training-set mu/sd so new sampling isn't tied to old seed stats? Keep shipped mu/sd so we can compare apples-to-apples with the v4 head at inference on the same 23 features.
def mk(): return torch.nn.Sequential(torch.nn.Linear(23,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5))
# spectral noise: channels 0-6 reflectance, 7-9 BT (K), 10-14 derived, 15-22 pca
SIG=np.array([0.02]*7+[1.0]*3+[0.0]*13,np.float32)
cw=torch.tensor([1.0/max(float((y==c).mean()),1e-3) for c in range(5)],dtype=torch.float32); cw=cw/cw[cw>0].mean(); cw=cw.clamp(max=4)
Xt=torch.tensor((X-MU)/SD,dtype=torch.float32); yt=torch.tensor(y); sig_t=torch.tensor(SIG/SD,dtype=torch.float32)  # noise in raw units, so divide by sd
nets=[]; EPOCHS=40; BS=4096; AUG=1  # one noisy view per step in addition to clean? we'll add noise in-batch (p=0.5)
for s in range(3):
    torch.manual_seed(s); n=mk(); opt=torch.optim.Adam(n.parameters(),1e-3,weight_decay=1e-3)
    for ep in range(EPOCHS):
        n.train(); perm=torch.randperm(len(Xt)); tl=0
        for i in range(0,len(perm),BS):
            b=perm[i:i+BS]; xb=Xt[b].clone(); 
            if True:
                noise=torch.randn_like(xb)*sig_t; xb=xb+noise
            l=(torch.nn.functional.cross_entropy(n(xb),yt[b],reduction='none')*cw[yt[b]]).mean()
            opt.zero_grad(); l.backward(); opt.step(); tl+=float(l.detach())
        if (ep+1)%10==0 or ep==0: print('seed',s,'ep',ep+1,'loss',round(tl/max(len(perm)/BS,1),4),flush=True)
    nets.append(n.eval())
torch.save({'states':[n.state_dict() for n in nets],'mu':torch.tensor(MU),'sd':torch.tensor(SD),'classes':CLS,'codes':CODE,
            'note':'trained on dense GOES+HMS masks; track 09 held out; fire frozen'}, f'{O}/head_state_dense.pt')
def predict(X):
    with torch.no_grad():
        x=torch.tensor((np.nan_to_num(X,nan=0.0)-MU)/SD,dtype=torch.float32)
        p=sum(torch.softmax(n(x),-1) for n in nets)/len(nets)
        return p.argmax(1).numpy(), p.numpy()
# infer all tracks (including 09) and write maps
from v6lib import shares as shfn
maps={}
for t,s in ST.items():
    X=np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r'); v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif')
    pred,prob=predict(np.asarray(X).reshape(-1,23)); pred=pred.reshape(v0.shape)
    out=np.array(CODE,np.uint8)[pred]; out[v0==20]=20; out[v0==255]=255; out[~np.isfinite(X[...,0])]=255
    # assert fire
    assert ((out==20)==(v0==20)).all(), t
    os.makedirs(f'{O}/tracks/{s}',exist_ok=True)
    ref=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
    drv=gdal.GetDriverByName('GTiff'); d=drv.Create(f'{O}/tracks/{s}/{s}.class5_v8.tif',ref.RasterXSize,ref.RasterYSize,1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection()); d.GetRasterBand(1).WriteArray(out); d.GetRasterBand(1).SetNoDataValue(255); d=None
    maps[t]=out; print(t,'shares',{k:round(float((out[v0!=255]==c).mean()*100),2) for k,c in [('L',10),('B',11),('S',30),('C',40),('F',20)]},flush=True)
# score 52 labels (track 09 only)
L=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json')); L=L['labels'] if isinstance(L,dict) else L
def lab_of(name,arr):
    hit={'n':0,'correct':0,'smoke_n':0,'smoke_hit':0,'rows':[]}
    for l in L:
        assert l['track']=='09'
        r,c=int(l['row']),int(l['col']); pred=arr[r,c]; truth={'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40,'BURN_SCAR':11}[str(l.get('label') or l.get('class')).upper()]
        hit['n']+=1; hit['correct']+=int(pred==truth)
        if truth==30: hit['smoke_n']+=1; hit['smoke_hit']+=int(pred==30)
        hit['rows'].append(dict(id=l.get('id'),truth=int(truth),pred=int(pred)))
    hit['accuracy']=hit['correct']/hit['n']; hit['smoke_recall']=hit['smoke_hit']/hit['smoke_n'] if hit['smoke_n'] else None
    return hit
s=ST['09']; v5=g(f'{V}/v6/tracks/{s}/{s}.class5_v5.tif') if os.path.exists(f'{V}/v6/tracks/{s}/{s}.class5_v5.tif') else blend5(prep(load('09')))
# v5 lives in v4 or v6?
v5p=f'{V}/v4/tracks/{s}/{s}.class5_v5.tif'
if not os.path.exists(v5p):
    # try v6 folder from earlier work
    v5=g(f'{V}/v6/tracks/{s}/{s}.class5_v5.tif') if os.path.exists(f'{V}/v6/tracks/{s}/{s}.class5_v5.tif') else None
else:
    v5=g(v5p)
v7=g(f'{V}/v7/tracks/{s}/{s}.class5_v7.tif')
v6=g(f'{V}/v6/tracks/{s}/{s}.class5_v6.tif')
H={'v5':lab_of('v5',v5),'v6':lab_of('v6',v6),'v7':lab_of('v7',v7),'v8':lab_of('v8',maps['09'])}
print('H52',{k:{a:H[k][a] for a in ('accuracy','smoke_recall','correct','n','smoke_hit','smoke_n')} for k in H})
# crop shares track 09 cols 2500-3900 and track 13 crop
def crop_shares(arr,sl,v0):
    ok=(v0[sl]!=255); return {k:round(100*float((arr[sl][ok]==c).mean()),2) for k,c in [('LAND',10),('SMOKE',30),('CLOUD',40)]}
meta.update(dict(train_tracks=TRAIN,held_out=['09'],n_train_pixels=int(len(y)),class_counts={CLS[i]:int((y==i).sum()) for i in range(5)},
                 cap_per_class_per_track=CAP,epochs=EPOCHS,batch=BS,seeds=3,aug='gaussian noise on raw refl (0.02) and BT (1K) every step; effective samples/epoch = n_train_pixels (one noisy copy per pixel per epoch)',
                 architecture='3-seed ensemble MLP 23-64-64-5, Adam 1e-3, class-balanced CE, CPU',
                 fire_identical_to_v0=True,hades52=H,
                 crop09={k:crop_shares(m,(slice(None),slice(2500,3900)),g(f'{V}/layers4/tracks/{ST["09"]}/{ST["09"]}.class4.tif')) for k,m in [('v5',v5),('v6',v6),('v7',v7),('v8',maps['09'])]},
                 crop13={k:crop_shares(g(p) if isinstance(p,str) else p,(slice(0,307),slice(1700,2900)),g(f'{V}/layers4/tracks/{ST["13"]}/{ST["13"]}.class4.tif'))
                         for k,p in [('v5',v5p if os.path.exists(v5p) else f'{V}/v6/tracks/{ST["13"]}/{ST["13"]}.class5_v5.tif'),
                                     ('v6',f'{V}/v6/tracks/{ST["13"]}/{ST["13"]}.class5_v6.tif'),
                                     ('v7',f'{V}/v7/tracks/{ST["13"]}/{ST["13"]}.class5_v7.tif'),
                                     ('v8',maps['13'])]}
                 ))
# referee secondary on track 09 only (held out)
z=np.load('/workspace/master-fire/v4_plan/referee/ref_09.npz'); R=z['ref']; rr,cc=z['rows'],z['cols']
def refbal(arr):
    p=arr[rr,cc]; land=R==1; sm=R==2
    lr=float((p[land]==10).mean()) if land.any() else None; sr=float((p[sm]==30).mean()) if sm.any() else None
    return dict(n_land=int(land.sum()),n_smoke=int(sm.sum()),land_recall=lr,smoke_recall=sr,balanced=None if lr is None or sr is None else 0.5*(lr+sr))
meta['referee_track09']={k:refbal(m) for k,m in [('v5',v5),('v6',v6),('v7',v7),('v8',maps['09'])]}
json.dump(meta,open(f'{O}/train_metrics.json','w'),indent=1)
print(json.dumps({k:meta[k] for k in ('n_train_pixels','class_counts','hades52','crop09','referee_track09')},indent=1))
