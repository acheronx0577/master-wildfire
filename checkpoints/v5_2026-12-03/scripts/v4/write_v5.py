import sys,json,os; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v4/src')
from blend_v5 import *
CFG={'v5':(80,30,0.7,0.8),'v5b':(80,120,0.5,0.8)}   # v5: core-kept (E<=30, declared before seeing held-out); v5b: unconstrained train-referee optimum
json.dump({'v5':dict(zip(['R','E','C','CB'],CFG['v5'])),'v5b':dict(zip(['R','E','C','CB'],CFG['v5b'])),'note':'v5 = best train-referee config with edge band E<=30 px (keeps v0 plume core); v5b = unconstrained train-referee best (E=120 ~ v4 almost everywhere)'},open(f'{O}/v5/v5_params.json','w'),indent=1)
for t in ST:
    d=load(t); s=d['s']; ref=gdal.Open(f'{V}/v3/tracks/{s}/{s}.class5_v3.tif')
    for nm,k in CFG.items():
        out=blend(d,*k,key=t); assert int((out==20).sum())==int((d['v0']==20).sum()) and ((out==20)==(d['v0']==20)).all()
        os.makedirs(f'{O}/v5/tracks/{s}',exist_ok=True); dr=gdal.GetDriverByName('GTiff').Create(f'{O}/v5/tracks/{s}/{s}.class5_{nm}.tif',ref.RasterXSize,ref.RasterYSize,1,gdal.GDT_Byte,['COMPRESS=DEFLATE','TILED=YES']); dr.SetGeoTransform(ref.GetGeoTransform()); dr.SetProjection(ref.GetProjection()); b=dr.GetRasterBand(1); b.WriteArray(out); b.SetNoDataValue(255); dr=None
    print(t,'ok',flush=True)
print('FIRE pixel-identical to v0 on all 19 tracks (both blends)')
