#!/usr/bin/env python3
"""Step 5: held-out evaluation, v0 vs v2 (abstain-aware) vs v2_filled (uncertain -> v0)."""
import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src')
from v2lib import *
O=f'{V}/v2'; A=json.load(open(f'{O}/cluster_assignment_v2.json')); assert A['held_out']==HELD and not set(HELD)&set(A['train'])
LAY={10:'LAND',11:'LAND',30:'SMOKE',40:'CLOUD'}; CL=['LAND','SMOKE','CLOUD']
def layer(a):  # -> 0 abstain/NoData, 1 LAND,2 SMOKE,3 CLOUD,4 FIRE
    o=np.zeros(a.shape,np.uint8); o[(a==10)|(a==11)]=1; o[a==30]=2; o[a==40]=3; o[a==20]=4; return o
def metrics(true,pred):
    """true,pred in {1,2,3(,4/0 pred)}; abstain (0) counts as miss for recall and not as FP."""
    out={}
    for i,c in enumerate(CL,1):
        tp=int(((true==i)&(pred==i)).sum()); fp=int(((true!=i)&(pred==i)).sum()); fn=int(((true==i)&(pred!=i)).sum())
        out[c]={'n_true':int((true==i).sum()),'TP':tp,'FP':fp,'FN':fn,'precision':round(tp/(tp+fp),4) if tp+fp else None,'recall':round(tp/(tp+fn),4) if tp+fn else None,'IoU':round(tp/(tp+fp+fn),4) if tp+fp+fn else None}
    out['coverage']=round(float(((pred>=1)&(pred<=3)).mean()),4); out['overall_acc']=round(float((true==pred).mean()),4)
    iou=[out[c]['IoU'] for c in CL if out[c]['IoU'] is not None]; out['mean_IoU']=round(float(np.mean(iou)),4)
    return out
def maps(t):
    s=ST[t]; g=lambda p:gdal.Open(p).ReadAsArray()
    return {'v0':g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'),'v2':g(f'{O}/tracks/{s}/{s}.class4_v2.tif'),'v2_filled':g(f'{O}/tracks/{s}/{s}.class4_v2_filled.tif')}
res={'held_out':HELD}
# (a) Hades's 52 labels on track 09
Lb=json.load(open(f'{R}/labeler/hades_labels_1126pm.json')); Lb=Lb['labels'] if isinstance(Lb,dict) and 'labels' in Lb else Lb
M=maps('09'); DISP={'t09-0007','t09-0042'}; mp={'LAND':1,'BURN_SCAR':1,'SMOKE':2,'CLOUD':3}
res['hades52']={}
for name,excl in [('all_52',set()),('minus_disputed_50',DISP)]:
    pts=[l for l in Lb if l['id'] not in excl]; r=np.array([l['row'] for l in pts]); c=np.array([l['col'] for l in pts]); tr=np.array([mp[l['label']] for l in pts])
    d={'n':len(pts),'label_counts':{k:int(sum(1 for l in pts if l['label']==k)) for k in mp}}
    for m,a in M.items():
        p=layer(a[r,c]); d[m]=metrics(tr,p); d[m]['n_abstain']=int((p==0).sum()); d[m]['n_pred_fire']=int((p==4).sum())
        bs=np.array([l['label']=='BURN_SCAR' for l in pts]); d[m]['burn_recall_code11']=f"{int((a[r,c][bs]==11).sum())}/{int(bs.sum())}"
    res['hades52'][name]=d
# (b) held-out physics seeds (computed here only for held-out tracks, never fed to assignment)
res['heldout_seeds']={}; tot={m:np.zeros((4,5),np.int64) for m in ['v0','v2','v2_filled']}  # rows true 1..3 +burn ; cols pred 0..4
shares={}
for t in HELD:
    s,src,h,F,ok=load(t); S,fl=seeds(F,ok,h); tr=np.zeros(S.shape,np.uint8); tr[S==10]=1; tr[S==30]=2; tr[S==40]=3; tr[S==11]=1
    M=maps(t); d={'floor_r46':fl,'seed_px':{k:int((S==c).sum()) for k,c in [('LAND',10),('BURN',11),('SMOKE',30),('CLOUD',40)]}}
    m_=tr>0
    for m,a in M.items():
        d[m]=metrics(tr[m_],layer(a)[m_]); p=layer(a)[m_]
        burn_true=(S==11)[m_]; d[m]['burn_recall_code11']=round(float((a[m_][burn_true]==11).mean()),4) if burn_true.any() else None
        d[m]['burn_precision_code11']=round(float((S[a==11]==11).mean()),4) if (a==11).any() else None
    res['heldout_seeds'][t]=d
    v=h>=0; shares[t]={m:{n:round(100*float((a[v]==k).sum())/v.sum(),2) for n,k in [('LAND',10),('BURN',11),('FIRE',20),('SMOKE',30),('CLOUD',40),('uncertain/abstain',255)]} for m,a in M.items() if m!='v2_filled'}
    shares[t]['valid_px']=int(v.sum()); print(t,'done',flush=True)
res['heldout_seeds_pooled']={}
# pooled across the 4 held-out tracks, pixel counts
import itertools
pool={m:{'tr':[],'p':[]} for m in ['v0','v2','v2_filled']}
for t in HELD:
    s,src,h,F,ok=load(t); S,fl=seeds(F,ok,h); tr=np.zeros(S.shape,np.uint8); tr[S==10]=1; tr[S==30]=2; tr[S==40]=3; tr[S==11]=1; m_=tr>0; M=maps(t)
    for m,a in M.items(): pool[m]['tr'].append(tr[m_]); pool[m]['p'].append(layer(a)[m_])
for m,v in pool.items(): res['heldout_seeds_pooled'][m]=metrics(np.concatenate(v['tr']),np.concatenate(v['p']))
res['pixel_shares_pct_heldout']=shares
res['notes']=['Seeds are physics-rule pixels; v0 rules are also spectral, so (b) is not independent of the physics; it only proves the cluster LUT built from train tracks generalises to unseen tracks.',
 'Hades labels n=52 (track 09 only): intervals are wide; label t09-0007 and t09-0042 disputed by spectral check, reported with and without.',
 'abstain = uncertain cluster (255) counts as a miss for recall and not as FP; v2_filled gives uncertain clusters the v0 class (full coverage).',
 'FIRE (20) frozen: predictions of FIRE on a LAND/SMOKE/CLOUD seed/label count as errors for all variants alike.']
json.dump(res,open(f'{O}/heldout_metrics_v2.json','w'),indent=1)
def row(c,d): return f"{c:6s} P={d[c]['precision']} R={d[c]['recall']} IoU={d[c]['IoU']}"
for k,d in res['hades52'].items():
    for m in ['v0','v2','v2_filled']: print('HADES',k,m,'cov',d[m]['coverage'],'acc',d[m]['overall_acc'],'mIoU',d[m]['mean_IoU'],'|',' | '.join(row(c,d[m]) for c in CL),'burn',d[m]['burn_recall_code11'])
for m,d in res['heldout_seeds_pooled'].items(): print('SEEDS pooled',m,'cov',d['coverage'],'acc',d['overall_acc'],'mIoU',d['mean_IoU'],'|',' | '.join(row(c,d) for c in CL))
