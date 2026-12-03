#!/usr/bin/env python3
"""v9: plume-connectivity rule. Hades 10:26 AM PT 3 Dec 2026: the big white
column over the fire, including the brightest turret tops, is SMOKE.

Rule (all 19 tracks of 26-681-00; never 26-691-00):
  Plume pixels = (r65 >= 0.20) OR physics smoke OR physics cloud, valid, not fire.
  8-connected components.
  Seed = v0 fire dilated 40 px UNION physics smoke.
  A component that touches the seed, or whose gap to the growing smoke region is
  < N px, is SMOKE in its entirety (water-rich tops included).
  N=20 px (1 km at 50 m). Chosen from the data: hairline near-misses to the
  fire-connected plume on track 09 are 2-15 px; clearly isolated bright bodies
  sit tens of px away (detached d_giant p50=39). A 20 px gap is a clear break.
  Remaining plume components with a gap of at least N px = CLOUD.
  Physics LAND and v0 BURN fill the rest. FIRE is always v0. Never emit fire.

Two maps besides the rule itself:
  v9_train = small head, same setup as B (23-d, 15 ep, cap 3000/class/track),
             trained on these labels (all tracks' *masks*, never the 52 clicks).
  v9_post  = Bw inference, then the same connectivity rule overwrites
             fire-connected vis-bright cloud as SMOKE.

CPU only. Fire identical to v0.
"""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g
from osgeo import gdal; gdal.UseExceptions()
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

O=f'{V}/v9'
os.makedirs(f'{O}/masks',exist_ok=True)
os.makedirs(f'{O}/figures',exist_ok=True)
os.makedirs(f'{O}/tracks',exist_ok=True)
CLS=['LAND','WATER','SMOKE','CLOUD','BURN']; CODE=[10,15,30,40,11]; C2I={c:i for i,c in enumerate(CODE)}
RULE=dict(r65_min=0.20, fire_dilate_px=40, N_px=20, connectivity='8-connected')
print('V9_RULE',RULE,flush=True)

def feats(t): return np.load(f'/tmp/v7f/t{t}_feats.npy',mmap_mode='r')
def v0_of(t): s=ST[t]; return g(f'{V}/layers4/tracks/{s}/{s}.class4.tif')
def phys_of(t): s=ST[t]; return g(f'{V}/v8/masks/{s}.physics_label.tif')

def plume_rule(t, extra_seed=None):
    """Return (label map, info). extra_seed is an optional boolean mask OR-ed into the seed
    (used when post-processing a head: not needed; post-process uses the same seed)."""
    X=feats(t); r65=np.asarray(X[...,2])
    v0=v0_of(t); phys=phys_of(t)
    ok=(v0!=255)&np.isfinite(r65)
    fire=v0==20
    fire_d=ndi.binary_dilation(fire, iterations=RULE['fire_dilate_px']) if fire.any() else fire
    phys_sm=phys==30; phys_cl=phys==40
    plume=ok&(v0!=20)&((r65>=RULE['r65_min'])|phys_sm|phys_cl)
    lab,n=ndi.label(plume, structure=np.ones((3,3)))
    seed=fire_d|phys_sm
    if extra_seed is not None:
        seed=seed|extra_seed
    smoke=np.zeros(v0.shape,bool)
    if n:
        ids=np.unique(lab[seed&(lab>0)])
        if len(ids):
            smoke=np.isin(lab, ids)
    # merge components whose gap to current smoke (or seed) is < N
    N=RULE['N_px']
    if n and (smoke.any() or seed.any()):
        d=ndi.distance_transform_edt(~(smoke|seed))
        near=[]
        for i in range(1,n+1):
            m=lab==i
            if smoke[m].any():
                continue
            if float(d[m].min())<N:
                near.append(i)
        if near:
            smoke=smoke|np.isin(lab, near)
    cloud=plume&~smoke
    # residual physics smoke pixels already in plume; also keep any phys smoke just in case
    smoke=smoke| (phys_sm&ok&(v0!=20))
    cloud=cloud&~smoke
    out=np.zeros(v0.shape,np.uint8)
    # land / burn first, then smoke/cloud overwrite
    out[phys==10]=10
    out[v0==11]=11
    out[smoke]=30
    out[cloud]=40
    out[fire]=20
    out[v0==255]=255
    # never emit fire except v0
    out[(out==20)&~fire]=0
    assert ((out==20)==(v0==20)).all()
    info=dict(
        n_plume=int(plume.sum()), n_smoke=int((out==30).sum()), n_cloud=int((out==40).sum()),
        n_land=int((out==10).sum()), n_burn=int((out==11).sum()),
        n_comps=int(n), n_smoke_comps=int(len(np.unique(lab[smoke&(lab>0)]))) if smoke.any() else 0,
        n_cloud_comps=int(len(np.unique(lab[cloud&(lab>0)]))) if cloud.any() else 0,
    )
    return out, info

def write_tif(path, arr, ref_path):
    ref=gdal.Open(ref_path)
    drv=gdal.GetDriverByName('GTiff')
    d=drv.Create(path, ref.RasterXSize, ref.RasterYSize, 1, gdal.GDT_Byte, ['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection())
    d.GetRasterBand(1).WriteArray(arr); d.GetRasterBand(1).SetNoDataValue(255); d=None

# ---- 52 clicks ----
J=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json'))
CLICKS=J['labels']
assert all(c['track']=='09' for c in CLICKS) and len(CLICKS)==52
def truth_of(c):
    k=str(c.get('label') or c.get('class')).upper().replace('BURN_SCAR','BURN')
    return {'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40}[k]

def score_arr(arr, clicks=CLICKS):
    y=np.array([truth_of(c) for c in clicks]); p=np.array([int(arr[int(c['row']),int(c['col'])]) for c in clicks])
    acc=float((p==y).mean()); sm=y==30; cl=y==40
    rec=float((p[sm]==30).mean()) if sm.any() else None
    cl_acc=float((p[cl]==40).mean()) if cl.any() else None
    return dict(n=len(clicks), accuracy=acc,
                smoke_recall=rec, smoke_hit=int(((p==30)&sm).sum()), n_smoke=int(sm.sum()),
                cloud_acc_on_8=cl_acc, cloud_hit=int(((p==40)&cl).sum()), n_cloud=int(cl.sum()),
                pred_counts={str(k):int((p==k).sum()) for k in [10,11,15,20,30,40,0,255]})

def refscore(arr,t):
    z=np.load(f'/workspace/master-fire/v4_plan/referee/ref_{t}.npz'); R=z['ref']; rr,cc=z['rows'],z['cols']
    p=arr[rr,cc]; land=R==1; sm=R==2
    lr=float((np.isin(p[land],[10,11])).mean()) if land.any() else None
    sr=float((p[sm]==30).mean()) if sm.any() else None
    return dict(n_land=int(land.sum()), n_smoke=int(sm.sum()), land_recall=lr, smoke_recall=sr,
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

# ---- build rule masks for all 19 tracks ----
RULE_MAPS={}; rule_stats={}
for t,s in ST.items():
    t0=time.time()
    arr,info=plume_rule(t)
    RULE_MAPS[t]=arr
    heir=f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'
    write_tif(f'{O}/masks/{s}.v9_rule.tif', arr, heir)
    v0=v0_of(t)
    assert ((arr==20)==(v0==20)).all(), t
    rule_stats[t]=dict(info=info, sec=round(time.time()-t0,2))
    print('RULE',t,info,flush=True)

s09=ST['09']; v009=v0_of('09')
v5_09=g(f'{V}/v6/tracks/{s09}/{s09}.class5_v5.tif')
v7_09=g(f'{V}/v7/tracks/{s09}/{s09}.class5_v7.tif')
s13=ST['13']; v013=v0_of('13')
v5_13=g(f'{V}/v6/tracks/{s13}/{s13}.class5_v5.tif')
X09=feats('09'); sl09=(slice(None),slice(2500,3900))
ok09=(v009[sl09]!=255)&np.isfinite(X09[sl09][...,2]); bright09=ok09&(X09[sl09][...,2]>=0.40)
X13=feats('13'); sl13=(slice(0,307),slice(1700,2900))
ok13=(v013[sl13]!=255)&np.isfinite(X13[sl13][...,2]); bright13=ok13&(X13[sl13][...,2]>=0.40)

print('RULE vs 52', score_arr(RULE_MAPS['09']), flush=True)
print('RULE t09 bright', cshare(RULE_MAPS['09'],sl09,ok09,bright09), flush=True)
print('RULE t13 crop', cshare(RULE_MAPS['13'],sl13,ok13,bright13), flush=True)

# ---- train head like B on rule labels, 23-d, 52 never used as labels ----
base=torch.load(f'{V}/v4/portable/head_state.pt',weights_only=True)
MU,SD=base['mu'].numpy(), base['sd'].numpy()
def mk(): return torch.nn.Sequential(torch.nn.Linear(23,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5))
SIG=np.array([0.02]*7+[1.0]*3+[0.0]*13,np.float32); SIG_T=torch.tensor(SIG/SD,dtype=torch.float32)
CAP=3000; EPOCHS=15; BS=8192
rng=np.random.default_rng(0)

def gather(maps, tracks, cap=CAP):
    Xs,ys=[],[]
    for t in tracks:
        X=feats(t); lab=maps[t]; v0=v0_of(t)
        ok=np.isfinite(X[...,0])&(v0!=20)&(v0!=255)&np.isin(lab,[10,11,15,30,40])
        for code in (10,11,15,30,40):
            ii=np.flatnonzero((ok&(lab==code)).ravel())
            if len(ii)==0: continue
            if len(ii)>cap: ii=rng.choice(ii,cap,replace=False)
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
Xtr,ytr=gather(RULE_MAPS,list(ST))
net,sec=train_xy(Xtr,ytr)
print('trained n',len(ytr),'sec',round(sec,1),flush=True)
TRAIN_MAPS={t: infer23(net,t) for t in ST}
torch.save({'state':net.state_dict(),'mu':torch.tensor(MU),'sd':torch.tensor(SD),'n_in':23}, f'{O}/head_state_v9_train.pt')
for t,s in ST.items():
    write_tif(f'{O}/tracks/{s}.class5_v9_train.tif', TRAIN_MAPS[t], f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
print('TRAIN vs 52', score_arr(TRAIN_MAPS['09']), 'bright', cshare(TRAIN_MAPS['09'],sl09,ok09,bright09), flush=True)

# ---- post-process Bw ----
def extras(t): return np.load(f'/tmp/v8w/t{t}_extra.npy',mmap_mode='r')
def feats29(t):
    X=np.asarray(feats(t)); E=np.nan_to_num(np.asarray(extras(t)), nan=0.0, posinf=0.0, neginf=0.0)
    return np.concatenate([X,E],-1)

bw=torch.load(f'{V}/v8/head_state_Bw.pt',weights_only=True)
assert int(bw['n_in'])==29
MUw,SDw=bw['mu'].numpy(), bw['sd'].numpy()
netw=torch.nn.Sequential(torch.nn.Linear(29,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5))
netw.load_state_dict(bw['state']); netw.eval()

def infer29(n,t,mu,sd):
    X=feats29(t); v0=v0_of(t)
    p=pred_net(n,X.reshape(-1,29),mu,sd).reshape(v0.shape)
    out=np.array(CODE,np.uint8)[p]; out[v0==20]=20; out[v0==255]=255; out[~np.isfinite(X[...,0])]=255
    assert ((out==20)==(v0==20)).all()
    return out

def postprocess(bw_map, t):
    """Start from Bw, then force fire-connected plume components to SMOKE; keep
    detached (gap>=N) bright as CLOUD if Bw or the rule says cloud; fire=v0."""
    rule,_=plume_rule(t)  # already have RULE_MAPS[t]
    rule=RULE_MAPS[t]
    v0=v0_of(t)
    out=bw_map.copy()
    # fire-connected smoke from the rule overwrites Bw cloud/land in those pixels
    out[rule==30]=30
    # detached cloud from the rule: if Bw said smoke there, leave Bw? Hades: cloud only if clearly detached.
    # Use rule cloud where the rule is cloud (detached). Don't turn rule-cloud back into smoke from Bw? 
    # Safer: rule is the authority on plume vs detached: rule smoke and rule cloud overwrite Bw in plume pixels.
    out[rule==40]=40
    out[v0==20]=20; out[v0==255]=255
    assert ((out==20)==(v0==20)).all()
    return out

print('INFER Bw + post',flush=True)
POST_MAPS={}
for t,s in ST.items():
    bw_map=infer29(netw,t,MUw,SDw)
    post=postprocess(bw_map,t)
    POST_MAPS[t]=post
    write_tif(f'{O}/tracks/{s}.class5_v9_post.tif', post, f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')
    print('POST',t,'fire_ok',((post==20)==(v0_of(t)==20)).all(),flush=True)
print('POST vs 52', score_arr(POST_MAPS['09']), 'bright', cshare(POST_MAPS['09'],sl09,ok09,bright09), flush=True)

# also score raw Bw for reference
BW09=infer29(netw,'09',MUw,SDw)
print('Bw vs 52 (ref)', score_arr(BW09), 'bright', cshare(BW09,sl09,ok09,bright09), flush=True)

# ---- score all variants ----
def pack(name, maps, train_sec=None, notes=''):
    ref={t:refscore(maps[t],t) for t in ['05','13','18']}
    rec=dict(hades52=score_arr(maps['09']),
             referee_051318=pool(ref), referee_per=ref,
             track09=cshare(maps['09'],sl09,ok09,bright09),
             track13=cshare(maps['13'],sl13,ok13,bright13),
             fire_identical_09=bool(((maps['09']==20)==(v009==20)).all()),
             fire_identical_all=bool(all(((maps[t]==20)==(v0_of(t)==20)).all() for t in ST)),
             train_sec=train_sec, notes=notes)
    return rec

RESULTS=dict(rule=RULE,
             v9_rule=pack('v9_rule', RULE_MAPS, notes='direct connectivity labels'),
             v9_train=pack('v9_train', TRAIN_MAPS, train_sec=round(sec,1), notes='head trained on rule labels, 23-d like B; 52 not used as labels'),
             v9_post=pack('v9_post', POST_MAPS, notes='Bw then rule overwrite of fire-connected plume as smoke'),
             v5=dict(hades52=score_arr(v5_09), track09=cshare(v5_09,sl09,ok09,bright09), track13=cshare(v5_13,sl13,ok13,bright13)),
             )
# pick better: must have ~all smoke on the bright column; then 52 smoke recall / acc
def bright_smoke(rec): return rec['track09']['bright']['SMOKE']
def rank_key(name):
    r=RESULTS[name]
    return (bright_smoke(r), r['hades52']['smoke_recall'] or 0, r['hades52']['accuracy'])
cands=['v9_rule','v9_train','v9_post']
winner=max(cands, key=rank_key)
RESULTS['winner']=winner
RESULTS['winner_reason']=('highest bright-column smoke share, then 52 smoke recall, then 52 acc. '
                          'Hades target is about all smoke on the fire-connected column including turret tops.')
print('WINNER',winner,'bright_sm',bright_smoke(RESULTS[winner]), RESULTS[winner]['hades52'], flush=True)
json.dump(RESULTS, open(f'{O}/v9_metrics.json','w'), indent=1)

# official v9 map = winner
WIN_MAPS={'v9_rule':RULE_MAPS,'v9_train':TRAIN_MAPS,'v9_post':POST_MAPS}[winner]
for t,s in ST.items():
    write_tif(f'{O}/tracks/{s}.class5_v9.tif', WIN_MAPS[t], f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif')

# ---- figures: true colour | v5 | v9  for t09 plume and t13 crop ----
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
    return path

make_fig('v9_track09_plume', X09, sl09, v5_09, WIN_MAPS['09'], 'track 09 cols 2500-3900', q=2)
make_fig('v9_track13_crop', X13, sl13, v5_13, WIN_MAPS['13'], 'track 13 crop rows 0-307 cols 1700-2900', q=1)

# also a comparison of rule vs train vs post on t09 for QA (not the deliverable figure)
qa_panels=[
    lab(tc_of(np.asarray(X09))[sl09][::2,::2], 'true colour (track 09 cols 2500-3900)'),
    lab(paint(RULE_MAPS['09'])[sl09][::2,::2], 'v9_rule (direct)'),
    lab(paint(TRAIN_MAPS['09'])[sl09][::2,::2], 'v9_train (head)'),
    lab(paint(POST_MAPS['09'])[sl09][::2,::2], 'v9_post (Bw+rule)'),
]
Image.fromarray(np.concatenate(qa_panels+[legend(qa_panels[0].shape[1])],0)).save(f'{O}/figures/v9_t09_rule_train_post.png')
print('DONE winner',winner,flush=True)
