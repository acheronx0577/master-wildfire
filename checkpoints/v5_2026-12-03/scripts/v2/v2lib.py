import glob, os, json, math, numpy as np
from osgeo import gdal; gdal.UseExceptions()
R='/workspace/master-fire'; V=f'{R}/vast_run_26-681-00'
HELD=['05','09','13','18']          # held-out tracks: NEVER used for seeds or cluster assignment
E0={1:1939.712158203125,3:1836.86474609375,5:1507.1224365234375,9:929.003173828125,22:78.0087890625}
J=json.load(open(f'{V}/layers4/cluster_spectra.json'))
SZA={k:v['sza_deg'] for k,v in J['tracks'].items()} if isinstance(J['tracks'],dict) else {t[0]:t[1]['sza_deg'] for t in J['tracks']}
def stems():
    out={}
    for d in sorted(glob.glob(f'{V}/runs/tracks/*/')):
        s=os.path.basename(d.rstrip('/')); assert '2669100' not in s; out[s.split('_')[2]]=s
    return out
ST=stems()
def load(t):
    """returns dict of float32 arrays (nan where invalid) + heir (int32) + gdal ref"""
    s=ST[t]; src=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'); h=src.ReadAsArray()
    b=gdal.Open(f'{R}/bg_26-681-00/{s}.bg6.tif').ReadAsArray(); bt=gdal.Open(f'{R}/bg_tir_26-681-00/{s}.bt11.tif').ReadAsArray()
    c=math.cos(math.radians(SZA[t])); F={}
    for n,(k,i) in {'r46':(1,0),'r54':(3,1),'r65':(5,2),'r87':(9,3),'r221':(22,4)}.items():
        F[n]=(math.pi*b[i]/(E0[k]*c)).astype(np.float32)
    F['L39']=b[5].astype(np.float32); bt=bt.astype(np.float32); bt[bt==-9999]=np.nan; F['bt']=bt
    ok=(h>=0)&np.isfinite(bt)&np.isfinite(F['r46'])&np.isfinite(F['r221'])&(b[0]>0)
    return s,src,h,F,ok

CODES={'LAND':10,'BURN':11,'SMOKE':30,'CLOUD':40}
P=dict(cld_bt=270.0,cld_r65=0.30,cld_r87=0.35,cld_r221=0.18,           # cloud: bright VIS+NIR+SWIR AND cold at 11.2um
       smk_bt_min=285.0,smk_dr46=0.12,smk_blue_red=1.20,smk_blue_swir=2.5,smk_r221_max=0.14,smk_r65_max=0.30,  # smoke: blue haze above clear floor, SWIR dark, red<blue, not cold
       lnd_dr46=0.03,lnd_bt_min=285.0,lnd_r221_min=0.0,
       brn_nbr_lo=-0.05,brn_nbr_hi=0.15,brn_r87_min=0.07,brn_r87_max=0.17,brn_r65_max=0.15,brn_dr46=0.06,brn_bt_min=300.0)
def fire_clusters():
    d=json.load(open(f'{V}/layers4/cluster_to_class4_v0.json'))['clusters']
    return np.array(sorted(int(k) for k,v in d.items() if v['class']==20))
def floor46(F,ok):
    m=ok&(F['bt']>=285); return float(np.percentile(F['r46'][m],5))
def seeds(F,ok,h,P=P):
    """physics seeds, 0=none/disagree. Fire-list clusters excluded (FIRE frozen). Rules are track-agnostic except the clear-sky blue floor (5th pct of r46 of that track's non-cold valid px)."""
    fl=floor46(F,ok); r46,r65,r87,r221,bt=[F[k] for k in ['r46','r65','r87','r221','bt']]
    with np.errstate(all='ignore'):
        nbr=(r87-r221)/(r87+r221)
        cld=ok&(bt<P['cld_bt'])&(r65>=P['cld_r65'])&(r87>=P['cld_r87'])&(r221>=P['cld_r221'])
        smk=ok&(bt>=P['smk_bt_min'])&(r46>=fl+P['smk_dr46'])&(r46/r65>=P['smk_blue_red'])&(r46/r221>=P['smk_blue_swir'])&(r221<=P['smk_r221_max'])&(r65<=P['smk_r65_max'])
        lnd=ok&(bt>=P['lnd_bt_min'])&(r46<=fl+P['lnd_dr46'])&(r65<=r46)&(r87>=0.0)
        brn=ok&(bt>=P['brn_bt_min'])&(nbr>=P['brn_nbr_lo'])&(nbr<=P['brn_nbr_hi'])&(r87>=P['brn_r87_min'])&(r87<=P['brn_r87_max'])&(r65<=P['brn_r65_max'])&(r46<=fl+P['brn_dr46'])
    n=(cld.astype(int)+smk+lnd+brn); amb=n>1
    S=np.zeros(h.shape,np.uint8); S[cld]=40; S[smk]=30; S[lnd]=10; S[brn]=11; S[amb]=0   # disagreement -> unlabelled
    S[np.isin(h,fire_clusters())]=0
    return S,fl
