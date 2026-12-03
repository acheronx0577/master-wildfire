import sys, json, numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src')
from v2lib import ST, V, HELD
from osgeo import gdal; gdal.UseExceptions()
g=lambda p:gdal.Open(p).ReadAsArray()
NAMES={10:'LAND',11:'LAND',15:'WATER',20:'FIRE',30:'SMOKE',40:'CLOUD',0:'UNC',255:'UNC'}
def maps_std(method,t):
    s=ST[t]; R='/workspace/master-fire/vast_run_26-681-00'
    p={'v0':f'{R}/layers4/tracks/{s}/{s}.class4.tif','v2':f'{R}/v2/tracks/{s}/{s}.class4_v2.tif','v2_filled':f'{R}/v2/tracks/{s}/{s}.class4_v2_filled.tif',
       'v3':f'{R}/v3/tracks/{s}/{s}.class5_v3.tif','v3_filled':f'{R}/v3/tracks/{s}/{s}.class5_v3_filled.tif'}
    return g(p[method]) if method in p else None
def score(method,tracks,loader=maps_std):
    out={}; pooled={1:np.zeros(7,int),2:np.zeros(7,int)}   # ref class -> counts of predicted [LAND,SMOKE,CLOUD,WATER,FIRE,UNC,total]
    for t in tracks:
        ref=np.load(f'/workspace/master-fire/v4_plan/referee/ref_{t}.npz'); r=ref['rows']; c=ref['cols']; R=ref['ref']; a=loader(method,t)[r,c]
        pred=np.vectorize(lambda x:NAMES.get(int(x),'UNC'))(a) if a.size<1 else np.select([(a==10)|(a==11),a==30,a==40,a==15,a==20],[0,1,2,3,4],5)
        d={}
        for k,nm in ((1,'LAND_ref'),(2,'SMOKE_ref'),(9,'AMBIG_cloudy_or_thick')):
            m=(R==k); n=int(m.sum()); cnt=np.bincount(pred[m],minlength=6)
            d[nm]={'n':n,**{lab:(round(float(cnt[i])/n,4) if n else None) for i,lab in enumerate(['pred_LAND','pred_SMOKE','pred_CLOUD','pred_WATER','pred_FIRE','pred_UNCERTAIN'])}}
            if k in pooled: pooled[k]+=np.r_[cnt,n]
        out[t]=d
    P={}
    for k,nm in ((1,'LAND_ref'),(2,'SMOKE_ref')):
        v=pooled[k]; n=v[6]; P[nm]={'n':int(n),**{lab:round(float(v[i])/n,4) if n else None for i,lab in enumerate(['pred_LAND','pred_SMOKE','pred_CLOUD','pred_WATER','pred_FIRE','pred_UNCERTAIN'])}}
    # balanced score: mean of (LAND_ref predicted LAND) and (SMOKE_ref predicted SMOKE), abstain counts as miss
    if P['LAND_ref']['n'] and P['SMOKE_ref']['n']: P['balanced_recall']=round((P['LAND_ref']['pred_LAND']+P['SMOKE_ref']['pred_SMOKE'])/2,4)
    return out,P
if __name__=='__main__':
    for grp,tr in (('HELD-OUT',HELD),('TRAIN',[t for t in ST if t not in HELD])):
        for m in ['v0','v2','v2_filled','v3','v3_filled']:
            per,P=score(m,tr); print(grp,m,json.dumps(P)[:420])
