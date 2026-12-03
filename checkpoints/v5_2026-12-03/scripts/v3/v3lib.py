import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src')
from v2lib import *
from scipy import ndimage as ndi
V3=f'{V}/v3'
E0X={'r160':234.79,'r188':137.5}
def load3(t):
    s,src,h,F,ok=load(t); c=math.cos(math.radians(SZA[t]))
    x=gdal.Open(f'{R}/bg_extra_26-681-00/{s}.extra.tif').ReadAsArray(); 
    for n,i in (('r160',0),('r188',1)):
        a=x[i].astype(np.float32); a[a==-9999]=np.nan; F[n]=(math.pi*a/(E0X[n]*c)).astype(np.float32)
    for n,i in (('bt86',2),('bt12',3)):
        a=x[i].astype(np.float32); a[a==-9999]=np.nan; F[n]=a
    del x
    ok=ok&np.isfinite(F['r160'])&np.isfinite(F['bt12'])&np.isfinite(F['bt86'])
    return s,src,h,F,ok
def tref(bt,ok,blk=64,reach=4):
    """clear-land reference BT: p80 per 64px block, grey-dilated over +-8 blocks, smoothed, upsampled. Unlabelled-input statistic only."""
    H,W=bt.shape; hb,wb=-(-H//blk),-(-W//blk); g=np.full((hb,wb),np.nan,np.float32)
    for i in range(hb):
        for j in range(wb):
            v=bt[i*blk:(i+1)*blk,j*blk:(j+1)*blk]; v=v[np.isfinite(v)&(v>=270)&(v<=330)]
            if v.size>300: g[i,j]=np.percentile(v,60)
    fill=np.nanpercentile(g,60); g=np.where(np.isfinite(g),g,fill)
    g=ndi.maximum_filter(g,size=2*reach+1,mode='nearest'); g=ndi.uniform_filter(g,size=5,mode='nearest')
    return ndi.zoom(g,(blk,blk),order=1,mode='nearest')[:H,:W][:H,:W] if False else np.kron(g,np.ones((blk,blk),np.float32))[:H,:W]
def ctx(F,ok):
    """derived per-pixel features"""
    D={}; bt=F['bt']; D['tref']=tref(np.where(ok,bt,np.nan),ok); D['dT']=D['tref']-bt
    with np.errstate(all='ignore'):
        D['ndwi']=(F['r54']-F['r87'])/(F['r54']+F['r87']); D['nbr']=(F['r87']-F['r221'])/(F['r87']+F['r221'])
        D['btd12']=bt-F['bt12']; D['btd86']=F['bt86']-bt
        m=ndi.uniform_filter(np.nan_to_num(F['r65']),5); m2=ndi.uniform_filter(np.nan_to_num(F['r65'])**2,5); D['tex']=np.sqrt(np.maximum(m2-m*m,0))/np.maximum(m,1e-3)
        D['bt_tex']=np.sqrt(np.maximum(ndi.uniform_filter(np.nan_to_num(bt)**2,5)-ndi.uniform_filter(np.nan_to_num(bt),5)**2,0))
    return D

# ---------------- v3 pixel tests (thresholds tuned by eye on TRAIN tracks only; held-out 05/09/13/18 never inspected for tuning) ---------------
P3=dict(cld_r65=0.25,cld_r221=0.12,cld_dT=25.0,cld_dT_lo=15.0,cld_r188=0.04,
        smk_dr46=0.05,smk_blue_red=1.05,smk_blue_swir=1.5,smk_tex=0.12,smk_dT_max=25.0,smk_r188_max=0.04,smk_strong_dr46=0.10,smk_min_area=2000,
        lnd_dr46=0.04,
        wat_r87=0.09,wat_r221=0.035,wat_r160=0.07,wat_ndwi=0.0,wat_r87_65=1.3,wat_dT_min=14.0,wat_bt_min=275.0,wat_dr46=0.06,wat_min_area=30,
        brn_nbr_lo=-0.05,brn_nbr_hi=0.20,brn_r87_lo=0.07,brn_r87_hi=0.17,brn_r65_max=0.15,brn_dr46=0.06,brn_dT_max=8.0)
def pixel_classes(F,D,ok,h,P=P3):
    """returns (cls uint8: 10 land,15 water,30 smoke,40 cloud, 0 unresolved; burn bool; pyrocu bool; info). FIRE not handled here (frozen, applied later)."""
    fl=floor46(F,ok); r46,r65,r87,r221,r160,r188,bt=[F[k] for k in ['r46','r65','r87','r221','r160','r188','bt']]
    fire=np.isin(h,fire_clusters())
    with np.errstate(all='ignore'):
        cld=ok&(r65>=P['cld_r65'])&(r221>=P['cld_r221'])&((D['dT']>=P['cld_dT'])|((D['dT']>=P['cld_dT_lo'])&(r188>=P['cld_r188'])))&~fire
        wat=ok&(r87<=P['wat_r87'])&(r221<=P['wat_r221'])&(r160<=P['wat_r160'])&(D['ndwi']>=P['wat_ndwi'])&(r87/r65<=P['wat_r87_65'])&(D['dT']>=P['wat_dT_min'])&(bt>=P['wat_bt_min'])&(r46<=fl+P['wat_dr46'])&~cld&~fire
        lw,_k=ndi.label(wat); aw=np.bincount(lw.ravel()); wat=wat&(aw[lw]>=P['wat_min_area'])
        slike=ok&~cld&~wat&~fire&(r46>=fl+P['smk_dr46'])&(r46/r65>=P['smk_blue_red'])&(r46/r221>=P['smk_blue_swir'])&(D['dT']<P['smk_dT_max'])&(r188<P['smk_r188_max'])&(D['tex']<=P['smk_tex'])
        lnd=ok&~cld&~wat&~fire&(r46<=fl+P['lnd_dr46'])&(r65<=r46)&(D['dT']<P['smk_dT_max'])
        brn=ok&~cld&~wat&~fire&(D['nbr']>=P['brn_nbr_lo'])&(D['nbr']<=P['brn_nbr_hi'])&(r87>=P['brn_r87_lo'])&(r87<=P['brn_r87_hi'])&(r65<=P['brn_r65_max'])&(r46<=fl+P['brn_dr46'])&(D['dT']<=P['brn_dT_max'])
    # region growing at 1/4 resolution: smoke-like components that touch (dilated) fire
    q=4; sl=slike[::q,::q]; fr=fire[::q,::q]
    sl_c=ndi.binary_closing(sl,iterations=2); lab,n=ndi.label(sl_c,structure=np.ones((3,3)))
    touch=np.unique(lab[ndi.binary_dilation(fr,iterations=6)&(lab>0)]); conn=np.isin(lab,touch[touch>0])
    area=np.bincount(lab.ravel(),minlength=n+1)*q*q; big=area>=P['smk_min_area']
    strong=(r46>=fl+P['smk_strong_dr46'])
    connF=np.kron(conn,np.ones((q,q),bool))[:slike.shape[0],:slike.shape[1]]; bigF=np.kron(big[lab],np.ones((q,q),bool))[:slike.shape[0],:slike.shape[1]]
    smk=slike&(connF|(bigF&strong))
    cls=np.zeros(h.shape,np.uint8); cls[lnd]=10; cls[smk]=30; cls[wat]=15; cls[cld]=40
    cls[(cld&(0)) ]=0
    # unresolved: slike but unconnected/weak stays 0
    return cls,brn,{'floor_r46':fl,'slike':int(slike.sum()),'smoke_connected_or_strong':int(smk.sum())}
