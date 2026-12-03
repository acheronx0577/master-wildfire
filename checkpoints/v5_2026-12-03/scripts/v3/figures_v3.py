import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v3/src')
from v3lib import *
from PIL import Image, ImageDraw
O=V3; COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),30:(225,205,120),40:(250,250,250),0:(120,120,120),255:(0,0,0)}
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im); d.rectangle([0,0,len(txt)*7+8,16],fill=(0,0,0)); d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)
def legend(w):
    im=Image.new('RGB',(w,26),(15,15,15)); d=ImageDraw.Draw(im); x=6
    for n,c in [('LAND',COL[10]),('burn scar',COL[11]),('WATER',COL[15]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40]),('uncertain / v2 abstain',COL[0])]:
        d.rectangle([x,6,x+14,20],fill=c,outline=(255,255,255)); d.text((x+19,8),n,fill=(255,255,255)); x+=19+len(n)*7+22
    return np.asarray(im)
g=lambda p:gdal.Open(p).ReadAsArray()
def triptych(t,q,crop=None):
    s,src,h,F,ok=load3(t) if False else (None,)*5
    s=ST[t]; F=load(t)[3]; st=lambda a,lo,hi: np.clip((a-lo)/(hi-lo),0,1)
    tc=(np.dstack([st(F['r65'],0,.4),st(F['r54'],0,.4),st(F['r46'],0,.4)])*255).astype(np.uint8)
    v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'); v2=g(f'{V}/v2/tracks/{s}/{s}.class4_v2.tif'); v2=np.where(v2==255,np.where(v0==255,255,0),v2)
    v3=g(f'{O}/tracks/{s}/{s}.class5_v3.tif')
    sl=(slice(None),slice(None)) if crop is None else crop
    tag='HELD-OUT' if t in HELD else 'train track'
    pn=[lab(tc[sl][::q,::q],f'track {t} true colour ({tag})'),lab(paint(v0)[sl][::q,::q],'v0 (4 layers)'),lab(paint(v2)[sl][::q,::q],'v2'),lab(paint(v3)[sl][::q,::q],'v3 (5 layers)')]
    return np.concatenate(pn+[legend(pn[0].shape[1])],0)
Image.fromarray(triptych('09',3)).save(f'{O}/figures/v0_v2_v3_track09.png')
Image.fromarray(triptych('13',2)).save(f'{O}/figures/v0_v2_v3_track13.png')
# water track: pick train track 11 (3369 water px, near fire) and 04; show crop around largest v3 water component with JRC outline
jrc=gdal.Open(f'{R}/reference/jrc_occurrence_120W_50N.tif')
rows=[]
for t in ['04','11','09']:
    s=ST[t]; src=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif'); gt=src.GetGeoTransform(); W,Hh=src.RasterXSize,src.RasterYSize
    j=gdal.Warp('',jrc,format='MEM',dstSRS='EPSG:4326',outputBounds=(gt[0],gt[3]+gt[5]*Hh,gt[0]+gt[1]*W,gt[3]),width=W,height=Hh,resampleAlg='near').ReadAsArray()
    v3=g(f'{O}/tracks/{s}/{s}.class5_v3.tif'); lab_,n=ndi.label(v3==15); sz=np.bincount(lab_.ravel()); sz[0]=0; k=sz.argmax(); ys,xs=np.where(lab_==k); cy,cx=int(ys.mean()),int(xs.mean())
    y0=int(np.clip(cy-100,0,Hh-200)); x0=int(np.clip(cx-150,0,W-300)); sl=(slice(y0,y0+200),slice(x0,x0+300)); F=load(t)[3]; st=lambda a,lo,hi: np.clip((a-lo)/(hi-lo),0,1)
    tc=(np.dstack([st(F['r65'],0,.3),st(F['r54'],0,.3),st(F['r46'],0,.3)])*255).astype(np.uint8)[sl]; sw=(np.dstack([st(F['r221'],0,.4),st(F['r87'],0,.5),st(F['r65'],0,.4)])*255).astype(np.uint8)[sl]
    ov=tc.copy(); jm=(j[sl]>=10); ov[jm&~ndi.binary_erosion(jm)]=(0,255,255); wm=(v3[sl]==15); ov[wm&~ndi.binary_erosion(wm)]=(255,0,255)
    row=np.concatenate([lab(np.kron(x,np.ones((2,2,1),np.uint8)),n) for x,n in [(tc,f'{t} true colour'),(sw,'SWIR false colour'),(ov,'magenta=v3 WATER outline, cyan=JRC water (>=10%)')]],1); rows.append(row); print(t,'largest water comp px',int(sz[k]),'at',cy,cx)
Image.fromarray(np.concatenate(rows,0)).save(f'{O}/figures/water_check_zoom.png')
