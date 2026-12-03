import sys, json, numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src'); sys.path.insert(0,'/workspace/master-fire/v4_plan/src')
from v2lib import ST, V, HELD, R
import referee_eval as RE
from osgeo import gdal; gdal.UseExceptions()
g=lambda p:gdal.Open(p).ReadAsArray(); O=f'{V}/v4'
def loader(m,t):
    s=ST[t]
    if m in ('v5','v5b'): return g(f"{O}/v5/tracks/{s}/{s}.class5_{m}.tif")
    if m.startswith('v4'): return g(f"{O}/tracks/{s}/{s}.class5_{m}.tif")
    return RE.maps_std(m,t)
MS=['v0','v3_filled','v4','v5','v5b']
res={'held_out':HELD,'methods':MS,'referee_heldout':{},'referee_per_track':{}}
for m in MS:
    per,P=RE.score(m,HELD,loader); res['referee_heldout'][m]=P; res['referee_per_track'][m]=per
res['referee_train_tracks_NOTE_trained_on']={m:RE.score(m,[t for t in ST if t not in HELD],loader)[1] for m in ['v0','v3_filled','v4','v5']}
# Hades 52
CLn=['LAND','SMOKE','CLOUD']
def layer(a):
    o=np.zeros(a.shape,np.uint8); o[(a==10)|(a==11)]=1; o[a==30]=2; o[a==40]=3; o[a==20]=4; o[a==15]=5; return o
Lb=json.load(open(f'{R}/labeler/hades_labels_1126pm.json')); Lb=Lb['labels'] if isinstance(Lb,dict) and 'labels' in Lb else Lb
mp={'LAND':1,'BURN_SCAR':1,'SMOKE':2,'CLOUD':3}; DISP={'t09-0007','t09-0042'}; res['hades52']={}
for name,ex in [('all_52',set()),('minus_disputed_50',DISP)]:
    pts=[l for l in Lb if l['id'] not in ex]; r=np.array([l['row'] for l in pts]); c=np.array([l['col'] for l in pts]); tr=np.array([mp[l['label']] for l in pts]); bs=np.array([l['label']=='BURN_SCAR' for l in pts]); d={'n':len(pts)}
    for m in MS:
        a=loader(m,'09')[r,c]; p=layer(a); d[m]={'accuracy':round(float((p==tr).mean()),4),'n_correct':int((p==tr).sum()),'n_abstain':int((p==0).sum()),
          'recall':{n:(round(float((p[tr==i]==i).mean()),4),int((tr==i).sum())) for i,n in enumerate(CLn,1)},'pred_water':int((p==5).sum()),'burn_scar_labels_called_code11':f"{int((a[bs]==11).sum())}/{int(bs.sum())}"}
    res['hades52'][name]=d
# pixel shares
sh={}
for t in HELD:
    s=ST[t]; v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'); v=v0!=255; sh[t]={}
    for m in MS:
        a=loader(m,t); sh[t][m]={n:round(100*float((a[v]==k).sum())/v.sum(),2) for n,k in [('LAND',10),('BURN',11),('WATER',15),('FIRE',20),('SMOKE',30),('CLOUD',40),('uncertain',0),('nodata',255)]}
res['pixel_shares_pct_heldout']=sh; pass
json.dump(res,open(f'{O}/heldout_metrics_v5.json','w'),indent=1)
for m in MS:
    P=res['referee_heldout'][m]; print('REF',m,'LANDrec',P['LAND_ref']['pred_LAND'],'SMOKErec',P['SMOKE_ref']['pred_SMOKE'],'bal',P.get('balanced_recall'),'unc L/S',P['LAND_ref']['pred_UNCERTAIN'],P['SMOKE_ref']['pred_UNCERTAIN'],'n',P['LAND_ref']['n'],P['SMOKE_ref']['n'])
for t in HELD:
    for m in MS:
        d=res['referee_per_track'][m][t]; print(' trk',t,m,'LAND',d['LAND_ref']['n'],d['LAND_ref']['pred_LAND'],'SMOKE',d['SMOKE_ref']['n'],d['SMOKE_ref']['pred_SMOKE'])
for k,d in res['hades52'].items():
    for m in MS: print('H52',k,m,d[m]['accuracy'],d[m]['n_correct'],d[m]['n_abstain'],d[m]['recall'],d[m]['burn_scar_labels_called_code11'])
for t in HELD:
    for m in MS: print('SHARE',t,m,sh[t][m])
