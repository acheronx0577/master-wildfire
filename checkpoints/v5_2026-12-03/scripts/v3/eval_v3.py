#!/usr/bin/env python3
"""Evaluate v0 / v2 / v3 exactly like v2 (Hades 52 labels w/ and w/o disputed, held-out v2 physics seeds [NOT independent], pixel shares, uncertain %), + water vs JRC."""
import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v3/src')
from v3lib import *
O=V3; CL=['LAND','SMOKE','CLOUD']
A=json.load(open(f'{O}/cluster_assignment_v3.json')); assert A['held_out']==HELD and not set(HELD)&set(A['train'])
def layer(a):
    o=np.zeros(a.shape,np.uint8); o[(a==10)|(a==11)]=1; o[a==30]=2; o[a==40]=3; o[a==20]=4; o[a==15]=5; return o
def metrics(true,pred):
    out={}
    for i,c in enumerate(CL,1):
        tp=int(((true==i)&(pred==i)).sum()); fp=int(((true!=i)&(pred==i)).sum()); fn=int(((true==i)&(pred!=i)).sum())
        out[c]={'n_true':int((true==i).sum()),'TP':tp,'FP':fp,'FN':fn,'precision':round(tp/(tp+fp),4) if tp+fp else None,'recall':round(tp/(tp+fn),4) if tp+fn else None,'IoU':round(tp/(tp+fp+fn),4) if tp+fp+fn else None}
    out['coverage']=round(float(((pred>=1)&(pred<=3)).mean()),4); out['overall_acc']=round(float((true==pred).mean()),4)
    out['mean_IoU']=round(float(np.mean([out[c]['IoU'] for c in CL if out[c]['IoU'] is not None])),4); return out
g=lambda p:gdal.Open(p).ReadAsArray()
def maps(t):
    s=ST[t]; M={'v0':g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'),'v2':g(f'{V}/v2/tracks/{s}/{s}.class4_v2.tif'),'v2_filled':g(f'{V}/v2/tracks/{s}/{s}.class4_v2_filled.tif'),
       'v3':g(f'{O}/tracks/{s}/{s}.class5_v3.tif'),'v3_filled':g(f'{O}/tracks/{s}/{s}.class5_v3_filled.tif')}
    u=M['v3_filled'].copy(); u[(M['v0']==11)&np.isin(u,[10])]=11; M['v3_filled+upstream_burn']=u   # burn variant using v0 upstream burn list (not pure physics)
    return M
MS=['v0','v2','v2_filled','v3','v3_filled','v3_filled+upstream_burn']
res={'held_out':HELD,'methods':MS}
Lb=json.load(open(f'{R}/labeler/hades_labels_1126pm.json')); Lb=Lb['labels'] if isinstance(Lb,dict) and 'labels' in Lb else Lb
M=maps('09'); DISP={'t09-0007','t09-0042'}; mp={'LAND':1,'BURN_SCAR':1,'SMOKE':2,'CLOUD':3}; res['hades52']={}
for name,excl in [('all_52',set()),('minus_disputed_50',DISP)]:
    pts=[l for l in Lb if l['id'] not in excl]; r=np.array([l['row'] for l in pts]); c=np.array([l['col'] for l in pts]); tr=np.array([mp[l['label']] for l in pts]); bs=np.array([l['label']=='BURN_SCAR' for l in pts])
    d={'n':len(pts)}
    for m in MS:
        a=M[m]; p=layer(a[r,c]); d[m]=metrics(tr,p); d[m].update(n_abstain=int((p==0).sum()),n_pred_water=int((p==5).sum()),n_pred_fire=int((p==4).sum()),burn_recall_code11=f"{int((a[r,c][bs]==11).sum())}/{int(bs.sum())}")
    res['hades52'][name]=d
res['heldout_seeds']={}; pool={m:([],[]) for m in MS}; shares={}; burn={m:[0,0] for m in MS}
for t in HELD:
    s,src,h,F,ok=load(t); S,fl=seeds(F,ok,h); tr=np.zeros(S.shape,np.uint8); tr[S==10]=1; tr[S==30]=2; tr[S==40]=3; tr[S==11]=1; m_=tr>0; M=maps(t); v=h>=0; d={}
    for m in MS:
        a=M[m]; p=layer(a)[m_]; d[m]=metrics(tr[m_],p); pool[m][0].append(tr[m_]); pool[m][1].append(p)
        bt=(S==11); d[m]['burn_seed_recall_code11']=round(float((a[bt]==11).mean()),4) if bt.any() else None
        burn[m][0]+=int((a[bt]==11).sum()); burn[m][1]+=int(bt.sum())
    res['heldout_seeds'][t]=d
    shares[t]={'valid_px':int(v.sum()),**{m:{n:round(100*float((M[m][v]==k).sum())/v.sum(),2) for n,k in [('LAND',10),('BURN',11),('WATER',15),('FIRE',20),('SMOKE',30),('CLOUD',40),('uncertain/abstain',0 if m.startswith('v3') and 'filled' not in m else 255)]} for m in ['v0','v2','v3']}}
    shares[t]['v3']['uncertain/abstain']=round(100*float((M['v3'][v]==0).sum())/v.sum(),2)
    shares[t]['v3_filled_uncertain_px_pct']=shares[t]['v3']['uncertain/abstain']
    shares[t]['v2']['uncertain/abstain']=round(100*float((M['v2'][v]==255).sum())/v.sum(),2)
res['heldout_seeds_pooled']={m:metrics(np.concatenate(pool[m][0]),np.concatenate(pool[m][1])) for m in MS}
res['heldout_burn_seed_recall_pooled']={m:f'{a}/{b}' for m,(a,b) in burn.items()}; res['pixel_shares_pct_heldout']=shares
# all-track shares for v3
cnt=json.load(open(f'{O}/class5_v3_pixel_counts.json')); res['v3_pixel_shares_all_tracks_pct']={t:{k[3:]:round(100*c[k]/c['valid'],2) for k in c if k.startswith('v3_') and not k.startswith('v3_filled') } for t,c in cnt.items()}
res['fire_identical_v0_v3']={t:[c['v0_fire'],c['v3_fire']] for t,c in cnt.items()}
# water vs JRC (30 m occurrence %, reference check only)
jrc=gdal.Open(f'{R}/reference/jrc_occurrence_120W_50N.tif'); res['water_vs_jrc']={}
for t,s in ST.items():
    src=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'); gt=src.GetGeoTransform(); W,Hh=src.RasterXSize,src.RasterYSize
    j=gdal.Warp('',jrc,format='MEM',dstSRS='EPSG:4326',outputBounds=(gt[0],gt[3]+gt[5]*Hh,gt[0]+gt[1]*W,gt[3]),width=W,height=Hh,resampleAlg='max').ReadAsArray()
    w=g(f'{O}/tracks/{s}/{s}.class5_v3.tif')==15; ref50=j>=50; ref_any=(j>=10)&(j<=100)
    res['water_vs_jrc'][t]={'v3_water_px':int(w.sum()),'jrc_occ>=50_px':int(ref50.sum()),'v3_water_px_in_jrc>=10':int((w&ref_any).sum()),'v3_water_precision_vs_jrc>=10':round(float((w&ref_any).sum()/w.sum()),3) if w.sum() else None,
       'jrc>=50_recalled_by_v3':round(float((w&ref50).sum()/ref50.sum()),3) if ref50.sum() else None}
res['notes']=['Held-out physics seeds use the v2 seed rules, which overlap with v3 pixel tests, so scores are NOT independent evidence.',
 'Hades 52 labels were confirmed against v0 guesses (51/52 equal v0), so v0 is favoured by construction.',
 'v3 thresholds were tuned by eye on TRAIN tracks only; held-out used only here.','JRC GSW occurrence is a long-term 30 m water frequency map, used as a check only (2026 lake level/smoke may differ).']
json.dump(res,open(f'{O}/heldout_metrics_v3.json','w'),indent=1)
def row(c,d): return f"{c[:5]} P={d[c]['precision']} R={d[c]['recall']} IoU={d[c]['IoU']}"
for k,d in res['hades52'].items():
    for m in MS: print('HADES',k,m,'cov',d[m]['coverage'],'acc',d[m]['overall_acc'],'mIoU',d[m]['mean_IoU'],'|',' | '.join(row(c,d[m]) for c in CL),'burn',d[m]['burn_recall_code11'],'predwater',d[m]['n_pred_water'])
for m,d in res['heldout_seeds_pooled'].items(): print('SEEDS',m,'cov',d['coverage'],'acc',d['overall_acc'],'mIoU',d['mean_IoU'],'|',' | '.join(row(c,d) for c in CL))
print('burn seed recall',res['heldout_burn_seed_recall_pooled'])
for t,s in shares.items(): print(t,s['valid_px'],{m:s[m] for m in ['v0','v2','v3']})
for t,s in res['water_vs_jrc'].items(): print('JRC',t,s)
