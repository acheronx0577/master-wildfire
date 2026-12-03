#!/usr/bin/env python3
"""v4 head (CPU). Frozen SIT-FUSE embedding (pca8) + MASTER band features -> 5 classes LAND, WATER, SMOKE, CLOUD, BURN. FIRE not a head class (frozen = v0).
Labels (TRAIN tracks only): v3 physics seeds (class-capped) + GOES-18/HMS referee points (LAND_ref, SMOKE_ref, weight 8).
Split of the 15 training tracks: VAL = 03,10,16 (early stopping on val loss), FIT = other 12. Held-out 05/09/13/18 never loaded here. 3 random seeds."""
import sys, json, time, numpy as np, torch
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v3/src')
from v3lib import *
import v3lib
torch.set_num_threads(1)
O=f'{V}/v4'; CLS=['LAND','WATER','SMOKE','CLOUD','BURN']; CODE=[10,15,30,40,11]
FN=['r46','r54','r65','r87','r160','r188','r221','bt','bt12','bt86']
TRAIN=[t for t in ST if t not in HELD]; VAL=['03','10','16']; FIT=[t for t in TRAIN if t not in VAL]
assert not set(TRAIN)&set(HELD) and len(TRAIN)==15
def feat_cols(t):
    s,src,h,F,ok=load3(t); D=ctx(F,ok); pca=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.pca8.tif').ReadAsArray().astype(np.float32)/1000
    return s,h,F,D,ok,[F[k] for k in FN]+[D['dT'],D['btd12'],D['ndwi'],D['nbr'],D['tex']]+[pca[i] for i in range(8)]
def stack(cols,idx): return np.stack([np.nan_to_num(c[idx],nan=0.0) for c in cols],1).astype(np.float32)
CAP=25000; rng=np.random.default_rng(0)
def sample(t):
    s,h,F,D,ok,cols=feat_cols(t); cls,brn,_=v3lib.pixel_classes(F,D,ok,h); fire=np.isin(h,fire_clusters())
    lab=np.full(cls.shape,-1,np.int8); lab[(cls==10)&~brn]=0; lab[cls==15]=1; lab[cls==30]=2; lab[cls==40]=3; lab[(cls==10)&brn]=4; lab[fire|~ok]=-1
    X=[];y=[];w=[];info={}
    for c in range(5):
        ii=np.flatnonzero((lab==c).ravel()); info[CLS[c]]=int(len(ii))
        if len(ii)>CAP: ii=rng.choice(ii,CAP,replace=False)
        r,cn=np.unravel_index(ii,lab.shape); X.append(stack(cols,(r,cn))); y.append(np.full(len(ii),c)); w.append(np.ones(len(ii)))
    ref=np.load(f'/workspace/master-fire/v4_plan/referee/ref_{t}.npz'); R=ref['ref']; m=((R==1)|(R==2))&ok[ref['rows'],ref['cols']]&~fire[ref['rows'],ref['cols']]
    r,c=ref['rows'][m],ref['cols'][m]; Xr=stack(cols,(r,c)); yr=np.where(R[m]==1,0,2)
    info['ref_LAND']=int((yr==0).sum()); info['ref_SMOKE']=int((yr==2).sum())
    return np.concatenate(X),np.concatenate(y),np.concatenate(w),Xr,yr,info
D_={}; support={}
for t in TRAIN:
    D_[t]=sample(t); support[t]=D_[t][5]; print(t,support[t],flush=True)
def cat(ts,k): return np.concatenate([D_[t][k] for t in ts])
Xf=np.concatenate([cat(FIT,0),cat(FIT,3)]); yf=np.concatenate([cat(FIT,1),cat(FIT,4)]); wf=np.concatenate([cat(FIT,2),np.full(len(cat(FIT,4)),8.0)])
Xv_s,yv_s=cat(VAL,0),cat(VAL,1); Xv_r,yv_r=cat(VAL,3),cat(VAL,4)
mu=Xf.mean(0);sd=Xf.std(0)+1e-6
tot={CLS[c]:int(sum(support[t][CLS[c]] for t in TRAIN)) for c in range(5)}; print('label support (px, all train tracks, before cap):',tot, 'referee pts LAND/SMOKE',int(sum(support[t]['ref_LAND'] for t in TRAIN)),int(sum(support[t]['ref_SMOKE'] for t in TRAIN)))
T=lambda a:torch.tensor((a-mu)/sd,dtype=torch.float32)
Xf_t,yf_t,wf_t=T(Xf),torch.tensor(yf),torch.tensor(wf,dtype=torch.float32); Vs=(T(Xv_s),torch.tensor(yv_s)); Vr=(T(Xv_r),torch.tensor(yv_r))
# class weights: balance classes in the seed part so rare WATER/BURN are not drowned
cw=torch.tensor([1.0/max(np.mean(yf==c),1e-3) for c in range(5)],dtype=torch.float32); cw=cw/cw.mean(); cw=cw.clamp(max=4.0)
curves={}; models=[]
for seed in (0,1,2):
    torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Linear(Xf_t.shape[1],64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5)); opt=torch.optim.Adam(net.parameters(),1e-3,weight_decay=1e-5)
    best=(1e9,None,0); curve=[]; bad=0
    for ep in range(1,61):
        net.train(); perm=torch.randperm(len(Xf_t)); tl=tw=0
        for i in range(0,len(perm),4096):
            b=perm[i:i+4096]; l=torch.nn.functional.cross_entropy(net(Xf_t[b]),yf_t[b],reduction='none')*wf_t[b]*cw[yf_t[b]]; loss=l.sum()/wf_t[b].sum(); opt.zero_grad();loss.backward();opt.step(); tl+=float(l.sum().detach());tw+=float(wf_t[b].sum())
        net.eval()
        with torch.no_grad(): vs=float(torch.nn.functional.cross_entropy(net(Vs[0]),Vs[1])); vr=float(torch.nn.functional.cross_entropy(net(Vr[0]),Vr[1])); pr=net(Vr[0]).argmax(1)
        bal=float(((pr[Vr[1]==0]==0).float().mean()+(pr[Vr[1]==2]==2).float().mean())/2); val=0.5*(vs+vr)
        curve.append({'epoch':ep,'train_loss':round(tl/tw,4),'val_seed_loss':round(vs,4),'val_referee_loss':round(vr,4),'val_loss':round(val,4),'val_referee_balanced':round(bal,4)})
        if val<best[0]-1e-4: best=(val,{k:v.clone() for k,v in net.state_dict().items()},ep); bad=0
        else: bad+=1
        if bad>=6: break
    net.load_state_dict(best[1]); models.append(net); curves[seed]={'best_epoch':best[2],'stopped_epoch':curve[-1]['epoch'],'curve':curve}
    print('seed',seed,'best epoch',best[2],'stopped',curve[-1]['epoch'],'train',curve[0]['train_loss'],'->',[c for c in curve if c['epoch']==best[2]][0],flush=True)
torch.save({'states':[m.state_dict() for m in models],'mu':mu,'sd':sd,'classes':CLS,'codes':CODE,'features':FN+['dT','btd12','ndwi','nbr','tex']+[f'pca8_{i}' for i in range(8)]},f'{O}/v4_head.pt')
json.dump({'fit_tracks':FIT,'val_tracks':VAL,'held_out_never_loaded':HELD,'label_support_train_px':tot,'per_track_support':support,'classes':CLS,'curves':curves,'class_weights':cw.tolist(),
 'n_fit_samples':int(len(yf)),'no_independent_referee_support':['WATER','CLOUD','BURN (physics seeds only; JRC/GOES give no usable cloud/burn reference)']},open(f'{O}/train_log_v4.json','w'),indent=1)
