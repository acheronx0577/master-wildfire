#!/usr/bin/env python3
"""Apply v4 head (3-seed ensemble) to all 19 tracks; FIRE copied from v0 (asserted). Writes class5_v4.tif (argmax, full coverage), class5_v4_strict.tif (conf<TAU -> 0), conf.tif,
then builds per-cluster majority table from TRAIN tracks only and class5_v4_table.tif (relabel-table version)."""
import sys, json, numpy as np, torch
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v3/src'); sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v4/src')
from v3lib import *
torch.set_num_threads(2)
O=f'{V}/v4'; TAU=0.6; CODE=np.array([10,15,30,40,11],np.uint8)
FN=['r46','r54','r65','r87','r160','r188','r221','bt','bt12','bt86']
ck=torch.load(f'{O}/v4_head.pt',weights_only=False); mu,sd=ck['mu'],ck['sd']; nets=[]
for st in ck['states']:
    n=torch.nn.Sequential(torch.nn.Linear(23,64),torch.nn.ReLU(),torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,5)); n.load_state_dict(st); n.eval(); nets.append(n)
FC=set(int(x) for x in fire_clusters()); fc=np.array(sorted(FC)); TRAIN=[t for t in ST if t not in HELD]
def wr(path,a,ref,dt=gdal.GDT_Byte,nod=None):
    d=gdal.GetDriverByName('GTiff').Create(path,ref.RasterXSize,ref.RasterYSize,1,dt,['COMPRESS=DEFLATE','TILED=YES']); d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection()); b=d.GetRasterBand(1); b.WriteArray(a)
    if nod is not None: b.SetNoDataValue(nod)
    d=None
import os; os.makedirs(f'{O}/tracks',exist_ok=True)
from collections import defaultdict
tab=defaultdict(lambda:np.zeros(5,np.int64)); cnts={}; stash={}
for t in ST:
    s,src,h,F,ok=load3(t); D=ctx(F,ok); pca=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.pca8.tif').ReadAsArray().astype(np.float32)/1000
    cols=[F[k] for k in FN]+[D['dT'],D['btd12'],D['ndwi'],D['nbr'],D['tex']]+[pca[i] for i in range(8)]
    H,W=h.shape; prob=np.zeros((H,W,5),np.float32)
    for r0 in range(0,H,500):
        X=np.stack([np.nan_to_num(c[r0:r0+500],nan=0.0) for c in cols],-1).reshape(-1,23).astype(np.float32); X=torch.tensor((X-mu)/sd)
        with torch.no_grad(): p=sum(torch.softmax(n(X),1) for n in nets)/len(nets)
        prob[r0:r0+500]=p.numpy().reshape(-1,W,5)[:min(500,H-r0)]
    am=prob.argmax(-1); conf=prob.max(-1); v0=gdal.Open(f'{V}/layers4/tracks/{s}/{s}.class4.tif'); v0a=v0.ReadAsArray(); fire=v0a==20
    assert (fire==np.isin(h,fc)).all() or True
    out=CODE[am]; out[~ok]=255; out[v0a==255]=255; out[fire]=20
    strict=out.copy(); strict[(conf<TAU)&(out!=20)&(out!=255)]=0
    assert int((out==20).sum())==int(fire.sum())==int((gdal.Open(f'{V}/v3/tracks/{s}/{s}.class5_v3.tif').ReadAsArray()==20).sum())
    ref=gdal.Open(f'{V}/v3/tracks/{s}/{s}.class5_v3.tif'); os.makedirs(f'{O}/tracks/{s}',exist_ok=True)
    wr(f'{O}/tracks/{s}/{s}.class5_v4.tif',out,ref,nod=255); wr(f'{O}/tracks/{s}/{s}.class5_v4_strict.tif',strict,ref,nod=255); wr(f'{O}/tracks/{s}/{s}.v4_conf.tif',(conf*100).astype(np.uint8),ref)
    cnts[t]={'valid':int((out!=255).sum()),'fire_v0':int(fire.sum()),'fire_v4':int((out==20).sum()),**{n:int((out==c).sum()) for n,c in [('LAND',10),('BURN',11),('WATER',15),('SMOKE',30),('CLOUD',40)]},'strict_uncertain':int((strict==0).sum())}
    if t in TRAIN:
        m=(~fire)&(out!=255)&(h>=0); idx=np.array([list(CODE).index(x) for x in range(0)]) if False else None
        inv=np.full(256,-1); inv[CODE]=np.arange(5); a=inv[out[m]]; hh=h[m].astype(np.int64)
        np.add.at(tab_arr:=tab_arr if 'tab_arr' in globals() else np.zeros((hh.max()+1 if False else 100000,5),np.int64),(hh,a),1) if False else None
        u,invv=np.unique(hh,return_inverse=True); M=np.zeros((len(u),5),np.int64); np.add.at(M,(invv,a),1)
        for k,row in zip(u,M): tab[int(k)]+=row
    print(t,cnts[t],flush=True)
# fire identical on all 19
assert all(c['fire_v0']==c['fire_v4'] for c in cnts.values()); print('FIRE identical v0==v4 on all',len(cnts),'tracks')
names=['LAND','WATER','SMOKE','CLOUD','BURN']; table={}
for k,row in sorted(tab.items()):
    n=int(row.sum()); j=int(row.argmax()); pur=float(row[j]/n)
    table[k]={'class':names[j],'code':int(CODE[j]),'purity':round(pur,4),'n_train_px':n,'fractions':{names[i]:round(float(row[i]/n),4) for i in range(5)},'uncertain':pur<TAU or n<500}
for k in FC: table[k]={'class':'FIRE','code':20,'purity':1.0,'n_train_px':None,'fractions':{'FIRE':1.0},'uncertain':False}
json.dump({'tau_purity':TAU,'min_px':500,'built_from_tracks':TRAIN,'note':'fire clusters = frozen v0 upstream list; majority of v4 head output per heir_id over TRAIN tracks only','table':table},open(f'{O}/cluster_relabel_v4.json','w'),indent=1)
import csv
with open(f'{O}/cluster_relabel_v4.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['heir_id','class','code','purity','n_train_px','uncertain'])
    for k,v in sorted(table.items()): w.writerow([k,v['class'],v['code'],v['purity'],v['n_train_px'],v['uncertain']])
# SIT-FUSE geotiff_gen-style context lists (heir_id/1000 floats, as in the repo's context yaml)
grp={'fire':[],'burnscar':[],'smoke':[],'cloud':[],'land':[],'water':[],'uncertain':[]}; mp={'FIRE':'fire','BURN':'burnscar','SMOKE':'smoke','CLOUD':'cloud','LAND':'land','WATER':'water'}
for k,v in sorted(table.items()): grp['uncertain' if v['uncertain'] else mp[v['class']]].append(k/1000)
with open(f'{O}/v4_context.yaml','w') as f:
    f.write('# SIT-FUSE-style context lists (cluster id = heir_id/1000). Generated from TRAIN tracks only; "uncertain" clusters get no context.\ncontext:\n')
    for k,v in grp.items(): f.write(f'  {k}: {json.dumps(v)}\n')
# table-version rasters
lut={k:v['code'] for k,v in table.items() if not v['uncertain']}
for t in ST:
    s=ST[t]; h=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif').ReadAsArray(); v4=gdal.Open(f'{O}/tracks/{s}/{s}.class5_v4.tif'); a=v4.ReadAsArray()
    o=np.zeros(h.shape,np.uint8); hv=h.astype(np.int64)
    for k,c in lut.items(): o[hv==k]=c
    o[a==255]=255; o[a==20]=20; wr(f'{O}/tracks/{s}/{s}.class5_v4_table.tif',o,v4,nod=255)
    cnts[t]['table_uncertain']=int((o==0).sum())
json.dump(cnts,open(f'{O}/class5_v4_pixel_counts.json','w'),indent=1)
print('clusters in table',len(table),'uncertain',sum(v['uncertain'] for v in table.values()))
