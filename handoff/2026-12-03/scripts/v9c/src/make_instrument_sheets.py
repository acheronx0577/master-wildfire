#!/usr/bin/env python3
"""Raw-instrument-only figures for MASTER track 09, crop cols 2500-3900.
No model masks, no class colours, no click markers.
Radiance for VNIR/SWIR, Planck BT at L1B centre wavelength for thermal
(no temperature-correction). 2–98th percentile stretch per band.
Flight 26-681-00 only; refuses 26-691-00. CPU only. No commit.
"""
import os, sys, json, math, time
import numpy as np
from pyhdf.SD import SD, SDC
from osgeo import gdal, osr; gdal.UseExceptions()
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V

assert '2669100' not in ST['09'] and '26-691' not in ST['09']
s=ST['09']
HDF=f'/workspace/master-fire/data/inspyre_all/{s}.hdf'
MAN=f'{V}/ingest/{s}/{s}.manifest.json'
HEIR=f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'
OUT=f'{V}/v9c/figures/validation/instrument'
CACHE='/tmp/t09_l1b50_firedgrid.tif'
os.makedirs(OUT, exist_ok=True)
CROP=slice(2500,3900)
NODATA=-9999.0
SZA=49.18007776819001  # track 09, from layers4/cluster_spectra.json
cosSZA=math.cos(math.radians(SZA))

MANIFEST=json.load(open(MAN))
BANDS=MANIFEST['bands']
assert len(BANDS)==50
# scale factors from L1B (also in manifest)
SC=np.asarray(MANIFEST['radiance']['scale_factor'], dtype=np.float64)

def font(sz, bold=False):
    cands=(
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf' if bold else
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    )
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()
F,FB,FS,FH=font(13),font(14,True),font(11),font(18,True)

def planck_bt(L, lam_um):
    """Brightness temperature (K) from radiance L (W m-2 sr-1 um-1)
    at wavelength lam_um (µm). Planck at band centre, no T-correction."""
    L=np.asarray(L, dtype=np.float64)
    c1=1.191042e8
    c2=14387.752
    arg=c1/(lam_um**5 * np.maximum(L, 1e-12)) + 1.0
    T=c2/(lam_um * np.log(arg))
    T=np.where(np.isfinite(L)&(L>0), T, np.nan).astype(np.float32)
    return T

def warp_50():
    if os.path.exists(CACHE):
        ds=gdal.Open(CACHE)
        if ds and ds.RasterCount==50 and ds.RasterXSize==5348 and ds.RasterYSize==900:
            print('cache hit', CACHE, flush=True)
            return ds.ReadAsArray().astype(np.float32)
    print('reading HDF + warping 50 bands to fire grid…', flush=True)
    t0=time.time()
    sd=SD(HDF, SDC.READ)
    r=sd.select('CalibratedData'); at=r.attributes(full=1)
    fill=int(at['_FillValue'][0])
    raw=r.get()  # (lines, 50, pixels) int16
    sc=np.asarray(at['scale_factor'][0], dtype=np.float64)
    assert sc.shape==(50,)
    nl, nb, npx = raw.shape
    assert nb==50
    rad=np.empty((50, nl, npx), np.float32)
    for b in range(50):
        L=raw[:,b,:].astype(np.float64)*sc[b]
        rad[b]=np.where((raw[:,b,:]==fill)|~np.isfinite(L), NODATA, L).astype(np.float32)
    del raw
    lat=sd.select('PixelLatitude').get().astype(np.float64)
    lon=sd.select('PixelLongitude').get().astype(np.float64)
    sd=None
    drv=gdal.GetDriverByName('GTiff')
    src='/tmp/t09_src_50.tif'
    s=drv.Create(src, npx, nl, 50, gdal.GDT_Float32, ['TILED=YES','COMPRESS=DEFLATE'])
    for b in range(50):
        s.GetRasterBand(b+1).WriteArray(rad[b])
        s.GetRasterBand(b+1).SetNoDataValue(NODATA)
    s=None
    del rad
    gpath='/tmp/t09_geoloc.tif'
    g=drv.Create(gpath, npx, nl, 2, gdal.GDT_Float64)
    g.GetRasterBand(1).WriteArray(lon); g.GetRasterBand(2).WriteArray(lat); g=None
    vrt='/tmp/t09_src_50.vrt'
    v=gdal.Translate(vrt, src, format='VRT')
    v.SetMetadata({'X_DATASET':gpath,'X_BAND':'1','Y_DATASET':gpath,'Y_BAND':'2',
                   'PIXEL_OFFSET':'0','LINE_OFFSET':'0','PIXEL_STEP':'1','LINE_STEP':'1',
                   'SRS':osr.SRS_WKT_WGS84_LAT_LONG}, 'GEOLOCATION')
    v=None
    H=gdal.Open(HEIR); gt=H.GetGeoTransform(); W,Hh=H.RasterXSize,H.RasterYSize
    assert (W,Hh)==(5348,900)
    gdal.Warp(CACHE, vrt, geoloc=True, dstSRS='EPSG:4326',
              outputBounds=(gt[0], gt[3]+gt[5]*Hh, gt[0]+gt[1]*W, gt[3]),
              width=W, height=Hh, resampleAlg='near',
              srcNodata=NODATA, dstNodata=NODATA, multithread=False,
              creationOptions=['COMPRESS=DEFLATE','TILED=YES','BIGTIFF=IF_SAFER'])
    print('warp done', round(time.time()-t0,1),'s', flush=True)
    return gdal.Open(CACHE).ReadAsArray().astype(np.float32)

CUBE=warp_50()  # (50, 900, 5348)
print('cube', CUBE.shape, flush=True)

def valid(a):
    return np.isfinite(a)&(a!=NODATA)

# ---------- per-band QA on the crop (and a little on the full swath-grid cube) ----------
qa=[]
crop=CUBE[:,:,CROP]  # 50, 900, 1400
for i,b in enumerate(BANDS):
    a=crop[i]
    m=valid(a)
    vf=float(m.mean())
    if m.any():
        vv=a[m]
        p2,p50,p98=np.percentile(vv,[2,50,98])
        mn,mx,sd=float(vv.min()),float(vv.max()),float(vv.std())
        neg=float((vv<0).mean())
    else:
        p2=p50=p98=mn=mx=sd=neg=float('nan')
    # thermal?
    is_ir=b['center_um']>=3.0  # bands 26-50
    rec=dict(band=b['band'], center_um=float(b['center_um']),
             left=float(b['left50_um']), right=float(b['right50_um']),
             ssi=float(b['solar_irradiance']), is_ir=is_ir,
             valid_frac=vf, min=mn, max=mx, p2=float(p2), p50=float(p50),
             p98=float(p98), std=sd, frac_neg=neg, notes=[])
    # flags
    if vf<0.5:
        rec['notes'].append('mostly nodata in this crop')
    if neg>0.01:
        rec['notes'].append(f'{100*neg:.1f}% of valid crop pixels have negative radiance')
    if m.any() and (p98-p2)<1e-6:
        rec['notes'].append('DEAD or constant in this crop (p98-p2≈0)')
    qa.append(rec)

# B26 and B32 share identical L1B wavelengths; measure how similar the images are
a26,a32=crop[25],crop[31]
m=valid(a26)&valid(a32)
if m.any():
    corr=float(np.corrcoef(a26[m].ravel(), a32[m].ravel())[0,1])
    qa[25]['notes'].append(f'L1B lists the same centre as B32 (4.065 µm); different gain (scale 0.012 vs 0.003); crop correlation vs B32 = {corr:.3f}')
    qa[31]['notes'].append(f'L1B lists the same centre as B26 (4.065 µm); different gain (scale 0.003 vs 0.012); crop correlation vs B26 = {corr:.3f}')
    print('B26 vs B32 correlation in crop', corr, flush=True)

# CO2 region
for i in (33,):  # B34 4.375 µm
    qa[i]['notes'].append('in the 4.3 µm CO2 absorption region; typically very low signal')

json.dump(qa, open(f'{OUT}/band_qa_crop.json','w'), indent=1)

# ---------- display helpers ----------
def stretch(a, p_lo=2, p_hi=98, lo=None, hi=None):
    m=valid(a)
    if lo is None or hi is None:
        if not m.any():
            return np.zeros(a.shape, np.float32), np.nan, np.nan
        lo,hi=np.percentile(a[m],[p_lo,p_hi])
        if hi<=lo: hi=lo+1e-6
    x=np.clip((a-lo)/(hi-lo), 0, 1)
    x=np.where(m, x, 0.0)
    return x.astype(np.float32), float(lo), float(hi)

def gray_u8(a, p_lo=2, p_hi=98):
    x,lo,hi=stretch(a,p_lo,p_hi)
    g=(x*255).astype(np.uint8)
    rgb=np.dstack([g,g,g])
    rgb[~valid(a)]=(0,0,0)
    return rgb, lo, hi

def colorize(a, cmap='inferno', p_lo=2, p_hi=98, lo=None, hi=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x,lo,hi=stretch(a,p_lo,p_hi,lo,hi)
    rgba=plt.get_cmap(cmap)(x)
    rgb=(np.clip(rgba[...,:3],0,1)*255).astype(np.uint8)
    rgb[~valid(a)]=(0,0,0)
    return rgb, lo, hi

def refl(band_idx):
    """πL / (E0 cos SZA) from warped radiance (SSI from L1B table)."""
    L=CUBE[band_idx].astype(np.float32)
    E0=BANDS[band_idx]['solar_irradiance']
    r=np.pi*np.where(valid(L), L, np.nan)/(E0*cosSZA)
    return r.astype(np.float32)

def panel_gray(arr, title, tag=None, q=2):
    rgb,lo,hi=gray_u8(arr)
    small=rgb[::q,::q]
    bar=22
    im=Image.fromarray(small)
    canvas=Image.new('RGB', (im.size[0], im.size[1]+bar), (10,10,10))
    canvas.paste(im,(0,bar))
    d=ImageDraw.Draw(canvas)
    d.text((5,3), title, fill=(255,255,255), font=FB)
    if tag:
        # badge bottom-left
        tw=d.textlength(tag, font=FS)
        d.rectangle([4, canvas.size[1]-18, 10+tw, canvas.size[1]-3], fill=(120,20,20))
        d.text((6, canvas.size[1]-17), tag, fill=(255,230,230), font=FS)
    return canvas

def contact_sheet(indices, path, header, ncol):
    # build display array: IR -> BT, else radiance
    tiles=[]
    notes_for_header=[]
    for i in indices:
        b=BANDS[i]; a=crop[i]
        lam=b['center_um']
        if b['center_um']>=3.0:
            disp=planck_bt(np.where(valid(a), a, np.nan), lam)
            unit='BT K'
        else:
            disp=np.where(valid(a), a, np.nan).astype(np.float32)
            unit='rad'
        tag=None
        if any('DEAD' in n or 'constant' in n for n in qa[i]['notes']):
            tag='DEAD / constant'
        elif any('negative' in n for n in qa[i]['notes']):
            tag='has negative radiance'
        elif any('CO2' in n for n in qa[i]['notes']):
            tag='CO2 region, low signal'
        elif any('same centre' in n for n in qa[i]['notes']):
            tag='same listed λ as twin channel'
        title=f"B{b['band']:02d}   {lam:.3f} µm   ({unit})"
        tiles.append(panel_gray(disp, title, tag=tag, q=2))
    pw,ph=tiles[0].size
    nrow=math.ceil(len(tiles)/ncol)
    head_h=52
    W=ncol*pw
    H=head_h+nrow*ph
    sh=Image.new('RGB', (W,H), (12,12,12))
    d=ImageDraw.Draw(sh)
    d.text((10,6), header, fill=(255,255,255), font=FH)
    d.text((10,28),
           'Track 09 crop cols 2500–3900  ·  2–98th percentile stretch per band  ·  '
           'VNIR/SWIR = radiance (W m⁻² sr⁻¹ µm⁻¹)  ·  thermal = brightness temperature (K) at L1B centre, no T-correction  ·  no model overlay',
           fill=(200,200,200), font=FS)
    for k,t in enumerate(tiles):
        r,c=divmod(k,ncol)
        sh.paste(t,(c*pw, head_h+r*ph))
    sh.save(path, optimize=True)
    print('wrote', path, sh.size, os.path.getsize(path), flush=True)
    return path

p1=contact_sheet(list(range(0,11)),  f'{OUT}/track09_bands_VNIR_B01-B11.png',
                 'MASTER L1B  ·  flight 26-681-00  ·  track 09  ·  VNIR  B01–B11', ncol=4)
p2=contact_sheet(list(range(11,25)), f'{OUT}/track09_bands_SWIR_B12-B25.png',
                 'MASTER L1B  ·  flight 26-681-00  ·  track 09  ·  SWIR  B12–B25', ncol=4)
p3=contact_sheet(list(range(25,50)), f'{OUT}/track09_bands_MWIR_TIR_B26-B50.png',
                 'MASTER L1B  ·  flight 26-681-00  ·  track 09  ·  MWIR B26–B40  and  TIR B41–B50', ncol=5)

# ---------- composites (instrument bands only) ----------
# true colour / SWIR use reflectance so the picture looks like a photograph
# (contact sheets above are radiance, as requested)
R5,R3,R1=refl(4)[:,CROP],refl(2)[:,CROP],refl(0)[:,CROP]
def rgb_stack(r,g,b, vlo=0.0, vhi=0.40):
    def s(a):
        x=np.clip(np.nan_to_num((a-vlo)/(vhi-vlo), nan=0.0),0,1)
        x=np.where(np.isfinite(a), x, 0)
        return x
    return (np.dstack([s(r),s(g),s(b)])*255).astype(np.uint8)

tc=rgb_stack(R5,R3,R1)
sw=rgb_stack(refl(21)[:,CROP], refl(11)[:,CROP], refl(8)[:,CROP])  # B22, B12, B9

# fire / MWIR: B31 3.910 µm BT, inferno, slightly open top so the fire is visible
bt31=planck_bt(np.where(valid(crop[30]), crop[30], np.nan), 3.910)
fire_rgb,_lo,_hi=colorize(bt31, 'inferno', p_lo=2, p_hi=99.5)

# TIR 11 µm: B48 11.220 µm BT
bt48=planck_bt(np.where(valid(crop[47]), crop[47], np.nan), 11.220)
tir_rgb,_,_=colorize(bt48, 'inferno', p_lo=2, p_hi=98)

# 1.9 µm index from reflectance of B17, B18 vs B12
r12,r17,r18=refl(11)[:,CROP],refl(16)[:,CROP],refl(17)[:,CROP]
r19=0.5*(r17+r18)
nd19=(r12-r19)/(r12+r19)
w_rgb,_,_=colorize(nd19, 'inferno', p_lo=2, p_hi=98)

# full-track true colour with crop box
R5f,R3f,R1f=refl(4),refl(2),refl(0)
tc_full=rgb_stack(R5f,R3f,R1f)
# draw box on a lightly downsampled full track (q=3) so it's a readable strip
Qf=3
full_s=tc_full[::Qf, ::Qf].copy()
# crop cols 2500-3900 inclusive-exclusive, all rows
x0,x1=2500//Qf, 3900//Qf
y0,y1=0, full_s.shape[0]-1
# yellow box (not a class colour — just a crop outline)
imf=Image.fromarray(full_s)
d=ImageDraw.Draw(imf)
for w in (0,1,2):
    d.rectangle([x0-w, y0+w, x1+w-1, y1-w], outline=(255,220,0))
d.text((x0+6, 8), 'crop  cols 2500–3900', fill=(255,220,0), font=FB)
full_box=np.asarray(imf)

def titled(rgb, title, q=2):
    small=rgb if q==1 else rgb[::q,::q]
    im=Image.fromarray(small)
    bar=24
    canvas=Image.new('RGB', (im.size[0], im.size[1]+bar), (10,10,10))
    canvas.paste(im,(0,bar))
    ImageDraw.Draw(canvas).text((6,4), title, fill=(255,255,255), font=FB)
    return canvas

comp_tiles=[
    titled(tc, '(a)  True colour   B5 0.652 / B3 0.542 / B1 0.462 µm   (reflectance)'),
    titled(sw, '(b)  SWIR false colour   B22 2.210 / B12 1.602 / B9 0.866 µm   (reflectance)'),
    titled(fire_rgb, '(c)  Fire / MWIR   B31 3.910 µm brightness temperature  (2–99.5th pct stretch)'),
    titled(tir_rgb, '(d)  TIR   B48 11.220 µm brightness temperature  (2–98th pct stretch)'),
    titled(w_rgb, '(e)  1.9 µm index   (B12 − mean(B17 1.876, B18 1.928)) / sum   (reflectance)'),
]
# first 5 in a row of 3 + 2
pw,ph=comp_tiles[0].size
head_h=58
# full track width should span the sheet
# layout: 3 on row1, 2 on row2 (left-aligned), full track on row3 scaled to sheet width
row1=Image.new('RGB', (pw*3, ph), (10,10,10))
for i in range(3):
    row1.paste(comp_tiles[i], (i*pw,0))
row2=Image.new('RGB', (pw*3, ph), (10,10,10))
row2.paste(comp_tiles[3], (0,0)); row2.paste(comp_tiles[4], (pw,0))

# scale full-track strip to width pw*3
fw,fh=imf.size
scale=(pw*3)/fw
nh=max(80, int(fh*scale))
full_r=imf.resize((pw*3, nh), Image.Resampling.BILINEAR)
full_c=Image.new('RGB', (pw*3, nh+24), (10,10,10))
full_c.paste(full_r,(0,24))
ImageDraw.Draw(full_c).text((6,4),
    '(f)  Full-track true colour  (same bands as a)  ·  yellow box = the crop used in every other panel  ·  track 09, 5348 columns',
    fill=(255,255,255), font=FB)

W=pw*3
H=head_h+row1.size[1]+row2.size[1]+full_c.size[1]+36
sheet=Image.new('RGB', (W,H), (12,12,12))
d=ImageDraw.Draw(sheet)
d.text((10,6), 'MASTER L1B instrument composites  ·  flight 26-681-00  ·  track 09  ·  no model overlay', fill=(255,255,255), font=FH)
d.text((10,30),
       'Crop cols 2500–3900 in (a–e), same grid as the earlier one-view figure.  '
       'True colour and SWIR are reflectance (πL / (E0 cos SZA), SZA = 49.18°).  '
       'Thermal panels are brightness temperature at the L1B centre wavelength, no T-correction.',
       fill=(200,200,200), font=FS)
y=head_h
sheet.paste(row1,(0,y)); y+=row1.size[1]
sheet.paste(row2,(0,y)); y+=row2.size[1]
sheet.paste(full_c,(0,y)); y+=full_c.size[1]
# footer
ImageDraw.Draw(sheet).text((10,y+8),
    'Not from any model.  Band centres from the track 09 L1B table (Central100%ResponseWavelength).  '
    'B26 and B32 are both listed at 4.065 µm (two channels, different gains).  '
    'B34 4.375 µm sits in the 4.3 µm CO2 absorption region.',
    fill=(200,200,200), font=FS)
cpath=f'{OUT}/track09_composites.png'
sheet.save(cpath, optimize=True)
print('wrote', cpath, sheet.size, os.path.getsize(cpath), flush=True)

# notable printout
print('--- notable ---', flush=True)
for rec in qa:
    if rec['notes']:
        print(f"  B{rec['band']:02d} {rec['center_um']:.3f} µm  p2/50/98={rec['p2']:.3g}/{rec['p50']:.3g}/{rec['p98']:.3g}  {'; '.join(rec['notes'])}", flush=True)
print('DONE', flush=True)
