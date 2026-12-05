"""Render Track 01 image layers with the repo's own formulas (code/make_click_tool.py views + selflearn.load),
then regrid north-up exactly like code/write_geotiff.py / app_pipeline.write_geotiff_track (nearest neighbour, 1.5 px cut)."""
import sys, numpy as np
from pyhdf import SD
from scipy.spatial import cKDTree
from PIL import Image
HDF = '/workspace/master-wildfire-test/l1b/MASTERL1B_2668100_01_20260811_2037_2045_V01.hdf'
NPZ = sys.argv[1]
OUT = '/workspace/share/master-redesign/v3/mock/img/'

def planck_bt(L, lam):                      # code/selflearn.py
    c1, c2 = 1.191042e8, 1.4387752e4
    with np.errstate(invalid="ignore", divide="ignore"):
        return c2 / (lam * np.log1p(c1 / (lam ** 5 * np.clip(L, 1e-6, None))))
def load(granule):                          # code/selflearn.py load()
    sd = SD.SD(granule); r = sd.select("CalibratedData"); at = r.attributes(full=1)
    rad = r.get().astype(np.float32) * np.asarray(at["scale_factor"][0], np.float32)[None, :, None]
    rad = np.transpose(rad, (1, 0, 2))
    sza = sd.select("SolarZenithAngle").get().astype(np.float32)
    if sza.max() > 1000: sza /= 100
    mu = np.cos(np.deg2rad(sza)).clip(0.05)
    esun = np.asarray(sd.select("SolarSpectralIrradiance").get(), np.float32)
    lam = np.asarray(sd.select("EffectiveCentralWavelength_IR_bands").get(), np.float32)
    b = np.empty_like(rad)
    b[:25] = np.pi * rad[:25] / (esun[:25, None, None] * mu)
    b[25:] = planck_bt(rad[25:], lam[25:, None, None])
    lat = sd.select("PixelLatitude").get().astype(np.float32); lon = sd.select("PixelLongitude").get().astype(np.float32)
    wl = np.asarray(sd.select("Central100%ResponseWavelength").get(), np.float32) if "Central100%ResponseWavelength" in sd.datasets() else None
    return b, mu, lat, lon, wl, list(sd.datasets())
def stretch(a, lo=2, hi=98):                # code/make_click_tool.py
    v = np.nanpercentile(a, [lo, hi]); return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)

b, mu, lat_h, lon_h, wl, names = load(HDF)
print('bands', b.shape, 'wl', None if wl is None else [round(float(w),3) for w in wl[[0,2,4,8,20,30,47]]])
views = {"true": np.dstack([stretch(b[i]) for i in (4, 2, 0)]) ** 0.8,
         "swir": np.dstack([stretch(b[i]) for i in (20, 8, 4)]),
         "thermal": np.repeat(stretch(b[47], 1, 99)[..., None], 3, -1)}
d = np.load(NPZ); cls = d["classes"]; lat = d["lat"].astype(np.float64); lon = d["lon"].astype(np.float64)
print('npz', cls.shape, 'latlon match HDF:', np.nanmax(np.abs(lat - lat_h)), np.nanmax(np.abs(lon - lon_h)))
for k, v in views.items():
    Image.fromarray((np.nan_to_num(v) * 255).astype(np.uint8)).save(f"{OUT}native-{k}.png")
# write_geotiff regrid
ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)
lat0 = np.nanmean(lat[ok]); kx = np.cos(np.radians(lat0))
dy = np.nanmedian(np.hypot(np.diff(lat, axis=0), np.diff(lon, axis=0) * kx))
dx = np.nanmedian(np.hypot(np.diff(lat, axis=1), np.diff(lon, axis=1) * kx))
res = float(min(dx, dy)); W, E, S, N = lon[ok].min(), lon[ok].max(), lat[ok].min(), lat[ok].max()
nx = int(np.ceil((E - W) * kx / res)) + 1; ny = int(np.ceil((N - S) / res)) + 1; resx = res / kx
tree = cKDTree(np.c_[lat[ok], lon[ok] * kx]); gy, gx = np.mgrid[0:ny, 0:nx]
dist, idx = tree.query(np.c_[(N - (gy + .5) * res).ravel(), ((W + (gx + .5) * resx) * kx).ravel()], distance_upper_bound=1.5 * max(dx, dy))
hit = np.isfinite(dist); print('grid', ny, nx, 'cell m', res * 111320)
def regrid(rgb):
    flat = rgb.reshape(-1, 3)[ok.ravel()]; o = np.zeros((ny * nx, 4), np.uint8)
    o[hit, :3] = flat[idx[hit]]; o[hit, 3] = 255; return o.reshape(ny, nx, 4)
# registration check: regrid the class colours and compare with the existing map-classes.png
LUT = np.array([[0,0,0],[255,34,34],[255,238,85],[217,178,111],[46,158,60],[30,90,255],[255,153,0],[51,221,255]], np.uint8)
mc = regrid(LUT[cls]); old = np.asarray(Image.open(OUT + 'map-classes.png').convert('RGBA'))
if old.shape == mc.shape:
    m = (old[..., 3] > 0) | (mc[..., 3] > 0); print('registration vs map-classes.png: identical px', float((old[m] == mc[m]).all(-1).mean()))
else: print('shape differs', old.shape, mc.shape)
mp = regrid((np.asarray(Image.open(OUT + 'track01-photo.png').convert('RGB')))); oldp = np.asarray(Image.open(OUT + 'map-photo.png').convert('RGBA'))
print('registration vs map-photo.png identical:', float((oldp == mp).all(-1).mean()) if oldp.shape == mp.shape else 'shape')
for k, v in views.items():
    m = regrid((np.nan_to_num(v) * 255).astype(np.uint8)); im = Image.fromarray(m)
    im.save(f"{OUT}map-{k}.png"); im.rotate(-90, expand=True).save(f"{OUT}map-{k}-v.png")
    print(k, 'saved', m.shape)
# is the existing photo layer the same as the true-colour view?
tp = np.asarray(Image.open(OUT + 'track01-photo.png').convert('RGB')).astype(int); tv = (np.nan_to_num(views['true']) * 255).astype(int)
print('photo vs true-colour formula mean abs diff', np.abs(tp - tv).mean())
