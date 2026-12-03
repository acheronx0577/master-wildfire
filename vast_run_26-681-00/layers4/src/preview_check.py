import sys, glob, numpy as np
from osgeo import gdal; gdal.UseExceptions()
from PIL import Image
R='/workspace/master-fire'; V=f'{R}/vast_run_26-681-00'
COL={10:(150,120,80),11:(90,50,20),20:(255,0,0),30:(160,160,170),40:(80,200,255),255:(255,255,255)}
ims=[]
for t in sys.argv[2:]:
    s=[x.split('/')[-2] for x in glob.glob(f'{V}/runs/tracks/*_{t}_*/')][0]
    c=gdal.Open(f'{V}/layers4/tracks/{s}/{s}.class4.tif').ReadAsArray(); b=gdal.Open(f'{R}/bg_26-681-00/{s}.bg6.tif').ReadAsArray()
    f=c.shape[1]/1500; yi=(np.arange(int(c.shape[0]/f))*f).astype(int); xi=(np.arange(1500)*f).astype(int)
    cc=c[yi][:,xi]; bb=b[:,yi][:,:,xi]
    A=np.zeros(cc.shape+(3,))
    for k,i in enumerate((4,3,2)):
        v=bb[i][bb[i]!=-9999]; lo,hi=np.percentile(v,[2,99]); A[...,k]=np.clip((bb[i]-lo)/(hi-lo),0,1)
    C=np.zeros(cc.shape+(3,))
    for k,col in COL.items(): C[cc==k]=np.array(col)/255
    ims.append(np.concatenate([A,np.ones((6,1500,3)),C,np.ones((20,1500,3))]))
Image.fromarray((np.concatenate(ims)*255).astype(np.uint8)).save(sys.argv[1])
