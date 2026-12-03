#!/usr/bin/env python3
"""Review sheet: top-30 UNCERTAIN clusters (by pixel count over train tracks; exemplars drawn from non-held-out tracks only)."""
import sys; sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v2/src')
from v2lib import *
from PIL import Image, ImageDraw
O=f'{V}/v2'; A=json.load(open(f'{O}/cluster_assignment_v2.json')); C=A['clusters']
unc=[int(k) for k,v in C.items() if v['cls']==0]
ranked=sorted(unc,key=lambda k:-C[str(k)]['n_train_px']); top=ranked[:30]
tot=sum(C[str(k)]['n_train_px'] for k in C if C[str(k)]['cls']!=20); utot=sum(C[str(k)]['n_train_px'] for k in unc)
json.dump({'n_uncertain_clusters':len(unc),'n_clusters':len(C),'uncertain_share_of_train_px_pct':round(100*utot/tot,2),
 'top30_share_of_uncertain_px_pct':round(100*sum(C[str(k)]['n_train_px'] for k in top)/utot,2),
 'list':[{'cluster':k,**C[str(k)]} for k in ranked]},open(f'{O}/uncertain_clusters_v2.json','w'),indent=1)
print('uncertain clusters',len(unc),'of',len(C),'| top30 cover',round(100*sum(C[str(k)]['n_train_px'] for k in top)/utot,1),'% of uncertain px')
train=[t for t in ST if t not in HELD]
best={}   # cluster -> (track, count)
for t in train:
    s=ST[t]; h=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.heir_id.tif').ReadAsArray()
    for k in top:
        n=int((h==k).sum())
        if n>best.get(k,(None,0))[1]: best[k]=(t,n)
cols={}; R_=64
for t in sorted({v[0] for v in best.values()}):
    s,src,h,F,ok=load(t); st=lambda a,lo,hi: np.clip((a-lo)/(hi-lo),0,1)
    tc=np.dstack([st(F['r65'],0,.4),st(F['r54'],0,.4),st(F['r46'],0,.4)]); sw=np.dstack([st(F['r221'],0,.4),st(F['r87'],0,.5),st(F['r65'],0,.4)])
    btn=np.dstack([st(np.nan_to_num(F['bt'],nan=300),240,320)]*3)
    for k in [k for k in top if best[k][0]==t]:
        m=(h==k); ys,xs=np.where(m); Hh,W=m.shape
        # densest 96x96 window centre
        bs=96; by=(ys//bs)*(W//bs+1)+(xs//bs); u,c=np.unique(by,return_counts=True); b=u[c.argmax()]; sel=by==b; cy=int(np.median(ys[sel])); cx=int(np.median(xs[sel]))
        y0=int(np.clip(cy-R_,0,Hh-2*R_)); x0=int(np.clip(cx-R_,0,W-2*R_)); sl=(slice(y0,y0+2*R_),slice(x0,x0+2*R_))
        def up(a): return np.kron((a*255).astype(np.uint8),np.ones((2,2,1),np.uint8))
        ov=tc[sl].copy(); mm=np.kron(m[sl],np.ones((2,2),bool))
        o1=up(tc[sl]); o3=up(sw[sl]); o4=up(btn[sl]); o2=o1.copy(); o2[mm]=(0.4*o2[mm]+0.6*np.array([255,0,255])).astype(np.uint8)
        cols[k]=np.concatenate([o1,o3,o2,o4],1)[::2,::2]
rows=[]
for k in top:
    img=Image.new("RGB",(4*128+210,128),(20,20,20)); img.paste(Image.fromarray(cols[k]),(0,0)); d=ImageDraw.Draw(img); v=C[str(k)]; sd=v['seeds']
    d.text((4*128+6,6),f"cluster {k}",fill=(255,255,255)); d.text((4*128+6,22),f"{v['n_train_px']:,} px",fill=(200,200,200)); d.text((4*128+6,40),f"track {best[k][0]}",fill=(200,200,200))
    d.text((4*128+6,60),f"L{sd['LAND']+sd['BURN']} S{sd['SMOKE']} C{sd['CLOUD']}",fill=(120,220,120)); d.text((4*128+6,80),v['why'][:28],fill=(255,200,100)); rows.append(np.asarray(img))
half=15; left=np.concatenate(rows[:half],0); right=np.concatenate(rows[half:],0)
hdr=Image.new('RGB',(2*left.shape[1],34),(0,0,0)); d=ImageDraw.Draw(hdr); d.text((6,4),"UNCERTAIN clusters (top 30 by pixels). Per row: true colour | SWIR false colour (R=2.2um,G=0.87,B=0.65) | cluster overlay (magenta) | 11um BT (dark=cold).",fill=(255,255,255)); d.text((6,18),"Seeds L=land(+burn) S=smoke C=cloud counted over train tracks. Question: which class is this cluster? (LAND / BURN / SMOKE / CLOUD / leave mixed)",fill=(255,220,120))
Image.fromarray(np.concatenate([np.asarray(hdr),np.concatenate([left,right],1)],0)).save(f'{O}/figures/review_sheet_top30_uncertain.png')
