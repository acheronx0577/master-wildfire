import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v3/src')
from v3lib import *
from PIL import Image, ImageDraw
O=f'{V}/v4'; COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),30:(225,205,120),40:(250,250,250),0:(120,120,120),255:(0,0,0)}
def paint(a):
    o=np.zeros(a.shape+(3,),np.uint8)
    for k,v in COL.items(): o[a==k]=v
    return o
def lab(img,txt):
    im=Image.fromarray(img); d=ImageDraw.Draw(im); d.rectangle([0,0,len(txt)*7+8,16],fill=(0,0,0)); d.text((4,2),txt,fill=(255,255,255)); return np.asarray(im)
def legend(w):
    im=Image.new('RGB',(w,26),(15,15,15)); d=ImageDraw.Draw(im); x=6
    for n,c in [('LAND',COL[10]),('burn scar',COL[11]),('WATER',COL[15]),('FIRE',COL[20]),('SMOKE',COL[30]),('CLOUD',COL[40]),('uncertain',COL[0])]:
        d.rectangle([x,6,x+14,20],fill=c,outline=(255,255,255)); d.text((x+19,8),n,fill=(255,255,255)); x+=19+len(n)*7+22
    return np.asarray(im)
g=lambda p:gdal.Open(p).ReadAsArray()
for t,q in (('09',3),('13',2),('18',2)):
    s=ST[t]; F=load(t)[3]; st=lambda a,lo,hi: np.clip((a-lo)/(hi-lo),0,1)
    tc=(np.dstack([st(F['r65'],0,.4),st(F['r54'],0,.4),st(F['r46'],0,.4)])*255).astype(np.uint8)
    v0=g(f'{V}/layers4/tracks/{s}/{s}.class4.tif'); v3=g(f'{V}/v3/tracks/{s}/{s}.class5_v3_filled.tif'); v4=g(f'{O}/tracks/{s}/{s}.class5_v4.tif'); v5=g(f'{O}/v5/tracks/{s}/{s}.class5_v5.tif')
    pn=[lab(tc[::q,::q],f'track {t} true colour (HELD-OUT)'),lab(paint(v0)[::q,::q],'v0'),lab(paint(v3)[::q,::q],'v3 (filled)'),lab(paint(v4)[::q,::q],'v4 head'),lab(paint(v5)[::q,::q],'v5 blend (v0 plume core + v4 edges)')]
    Image.fromarray(np.concatenate(pn+[legend(pn[0].shape[1])],0)).save(f'{O}/figures/v0_v3_v4_v5_track{t}.png')
    print(t,pn[0].shape)
