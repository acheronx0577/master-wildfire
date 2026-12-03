#!/usr/bin/env python3
"""Dense 50 m per-pixel training masks for flight 26-681-00 (never 26-691-00).
Sources (already on the box; no ABI CMI/L1b radiances are present):
  GOES-18 ABI L2 ACMC (4-level cloud mask, CONUS ~2 km) and ADPC (smoke/cloud flags, ~2 km),
    resampled to the MASTER Fire-D grid by nearest neighbour in the GOES geostationary projection.
    No parallax correction (same as v4_plan/src/refs.py). Categorical fields are nearest, not bilinear.
  NOAA HMS smoke polygons, EPSG:4326, rasterized to the same grid. Inside boundary = smoke, no buffer/feather.
    One analysis window is chosen: the window that contains the track mid-time, else the nearest window
    (gap recorded in minutes). Light/Medium/Heavy are all treated as smoke (binary).
Precedence (first match wins): v0 nodata 255; v0 FIRE 20 (frozen, not a loss target);
  SMOKE 30 = inside an HMS polygon AND GOES-18 ADP smoke==1 (intersection). HMS alone is a regional outline
    that covers ~99% of these swaths, so "inside HMS = smoke" is not a usable 50 m label; that is reported, not hidden.
  else CLOUD 40 = ACM==3 (cloudy).
  else LAND 10 = ACM<=1 and ADP smoke==0.
  else 0 (ignore: probably-cloudy ACM==2, ADP smoke outside HMS, out of GOES disk).
  RISK: ACM-cloudy + no ADP smoke inside HMS, including the bright convective column, is labelled CLOUD.
Water and burn are not produced by GOES/HMS; they stay 0 (unlabelled).
"""
import sys, os, json, datetime as dt, numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g
from osgeo import gdal, ogr, osr; gdal.UseExceptions(); ogr.UseExceptions()
from pyproj import Proj
import netCDF4 as nc
RF='/workspace/master-fire/v4_plan/refs'; O='/workspace/master-fire/vast_run_26-681-00/v8'
man=json.load(open(f'{RF}/refs_manifest.json'))
def pc(s): return dt.datetime.strptime(s.strip(),'%Y%j %H%M')
# pre-index HMS windows
HMS=[]
for zz in ('hms_smoke20260811.zip','hms_smoke20260812.zip'):
    D=ogr.Open('/vsizip/'+RF+'/'+zz); L=D.GetLayer(0)
    for f in L:
        a,b=pc(f.GetField('Start')),pc(f.GetField('End')); HMS.append((a,b,zz,f.GetFID(),f.GetField('Density')))
windows=sorted({(a,b) for a,b,_,_,_ in HMS if (b-a).total_seconds()>=60})  # drop degenerate 0-length "windows"
def pick_window(mid):
    contain=[(a,b) for a,b in windows if a<=mid<=b]
    if contain:
        # if several overlap, take the narrowest
        a,b=min(contain,key=lambda ab:(ab[1]-ab[0],ab[0])); gap=0.0
    else:
        a,b=min(windows,key=lambda ab: abs(((ab[0]+(ab[1]-ab[0])/2)-mid).total_seconds())); gap=abs(((a+(b-a)/2)-mid).total_seconds())/60.0
    return a,b,gap
def hms_mask(gt,W,H,mid):
    a,b,gap=pick_window(mid)
    srs=osr.SpatialReference(); srs.ImportFromEPSG(4326)
    mem=ogr.GetDriverByName('Memory').CreateDataSource('m'); lyr=mem.CreateLayer('p',srs=srs,geom_type=ogr.wkbPolygon); n=0
    for zz in ('hms_smoke20260811.zip','hms_smoke20260812.zip'):
        D=ogr.Open('/vsizip/'+RF+'/'+zz); L=D.GetLayer(0)
        for f in L:
            if pc(f.GetField('Start'))==a and pc(f.GetField('End'))==b:
                nf=ogr.Feature(lyr.GetLayerDefn()); nf.SetGeometry(f.GetGeometryRef().Clone()); lyr.CreateFeature(nf); n+=1
    r=gdal.GetDriverByName('MEM').Create('',W,H,1,gdal.GDT_Byte); r.SetGeoTransform(gt); r.SetProjection(srs.ExportToWkt())
    if n: gdal.RasterizeLayer(r,[1],lyr,burn_values=[1],options=['ALL_TOUCHED=FALSE'])
    return r.ReadAsArray().astype(bool), {'start':a.isoformat(),'end':b.isoformat(),'n_polys':n,'gap_min':round(float(gap),1),
        'start_yyyydoy_hhmm':a.strftime('%Y%j %H%M'),'end_yyyydoy_hhmm':b.strftime('%Y%j %H%M')}
def goes_idx(path, lon, lat):
    d=nc.Dataset(f'{RF}/{path}'); g=d['goes_imager_projection']; h=float(g.perspective_point_height)
    P=Proj(proj='geos',h=h,lon_0=float(g.longitude_of_projection_origin),sweep='x',a=float(g.semi_major_axis),b=float(g.semi_minor_axis))
    X,Y=P(lon,lat); x=np.asarray(d['x'][:])*h; y=np.asarray(d['y'][:])*h
    ci=np.round((X-x[0])/(x[1]-x[0])).astype(np.int32); ri=np.round((Y-y[0])/(y[1]-y[0])).astype(np.int32)
    return d,ri,ci
def wr(path,arr,ref,nd=255):
    drv=gdal.GetDriverByName('GTiff'); d=drv.Create(path,ref.RasterXSize,ref.RasterYSize,1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES'])
    d.SetGeoTransform(ref.GetGeoTransform()); d.SetProjection(ref.GetProjection()); b=d.GetRasterBand(1); b.WriteArray(arr); b.SetNoDataValue(nd); d=None
stats={}
for t,s in ST.items():
    assert '2669100' not in s and '691' not in s
    ref=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'); W,H=ref.RasterXSize,ref.RasterYSize; gt=ref.GetGeoTransform()
    v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif')
    mid=dt.datetime.fromisoformat(man[t]['mid_utc'].rstrip('Z'))
    rows,cols=np.mgrid[0:H,0:W]; lon=gt[0]+(cols+0.5)*gt[1]; lat=gt[3]+(rows+0.5)*gt[5]
    hms,hinfo=hms_mask(gt,W,H,mid)
    # ACM nearest
    d,ri,ci=goes_idx(man[t]['ABI-L2-ACMC']['file'], lon, lat)
    ok=(ri>=0)&(ri<d['ACM'].shape[0])&(ci>=0)&(ci<d['ACM'].shape[1])
    ri_c=np.clip(ri,0,d['ACM'].shape[0]-1); ci_c=np.clip(ci,0,d['ACM'].shape[1]-1)
    acm=np.where(ok, np.asarray(d['ACM'][:].filled(255))[ri_c,ci_c], 255).astype(np.uint8)
    d,ri,ci=goes_idx(man[t]['ABI-L2-ADPC']['file'], lon, lat)
    ok2=(ri>=0)&(ri<d['Smoke'].shape[0])&(ci>=0)&(ci<d['Smoke'].shape[1])
    ri_c=np.clip(ri,0,d['Smoke'].shape[0]-1); ci_c=np.clip(ci,0,d['Smoke'].shape[1]-1)
    adp_sm=np.where(ok2, np.asarray(d['Smoke'][:].filled(-1))[ri_c,ci_c], -1)
    adp_cl=np.where(ok2, np.asarray(d['Cloud'][:].filled(-1))[ri_c,ci_c], -1)
    # dense class mask
    lab=np.zeros((H,W),np.uint8)
    # Conflict rule (see module docstring): HMS is a regional outline, not a 50 m class.
    # Painting every HMS-inside pixel SMOKE labels ~99% of these swaths smoke (the 2010-2330 "Heavy"
    # analysis covers the whole flight). Smoke is therefore the intersection HMS AND ADP-smoke.
    # Cloud and land come from ACM outside that intersection.
    smoke=hms&(adp_sm==1)&ok2
    land=(acm<=1)&(adp_sm==0)&ok&~smoke
    cloud=(acm==3)&ok&~smoke
    lab[land]=10; lab[cloud]=40; lab[smoke]=30
    lab[v0==20]=20; lab[v0==255]=255
    wr(f'{O}/masks/{s}.dense_label.tif',lab,ref)
    valid=(v0!=255)
    def frac(m): return round(100*float(m[valid].mean()),2)
    # agreement on valid px that are also in the GOES disk
    gok=valid&ok
    agr={
        'hms_and_adp_smoke': float(((hms)&(adp_sm==1)&gok).sum()),
        'hms_not_adp_smoke': float(((hms)&(adp_sm!=1)&gok).sum()),
        'adp_smoke_not_hms': float(((~hms)&(adp_sm==1)&gok).sum()),
        'hms_and_acm_cloud': float(((hms)&(acm==3)&gok).sum()),
        'hms_and_acm_clear': float(((hms)&(acm<=1)&gok).sum()),
        'n_goes_disk': float(gok.sum()),
        'n_valid': float(valid.sum()),
    }
    agr['agree_hms_adp_among_either']= None if (agr['hms_and_adp_smoke']+agr['hms_not_adp_smoke']+agr['adp_smoke_not_hms'])==0 else agr['hms_and_adp_smoke']/(agr['hms_and_adp_smoke']+agr['hms_not_adp_smoke']+agr['adp_smoke_not_hms'])
    stats[t]=dict(shares={k:frac(lab==c) for k,c in [('LAND',10),('FIRE',20),('SMOKE',30),('CLOUD',40),('ignore',0)]},
                  hms=hinfo, goes={'acm_file':man[t]['ABI-L2-ACMC']['file'],'acm_dt_s':man[t]['ABI-L2-ACMC']['dt_from_track_mid_s'],
                                   'adp_file':man[t]['ABI-L2-ADPC']['file'],'adp_dt_s':man[t]['ABI-L2-ADPC']['dt_from_track_mid_s'],
                                   'resample':'nearest in GOES ABI fixed-grid (geostationary), no parallax'},
                  agreement=agr, mid_utc=man[t]['mid_utc'], shape=[H,W])
    print(t,stats[t]['shares'],'hms',hinfo['start_yyyydoy_hhmm'],hinfo['end_yyyydoy_hhmm'],'gap_min',hinfo['gap_min'],'hms_vs_acm_cloud',round(100*agr['hms_and_acm_cloud']/max(agr['n_goes_disk'],1),1),flush=True)
json.dump(stats,open(f'{O}/mask_stats.json','w'),indent=1)
print('wrote masks',len(stats))
