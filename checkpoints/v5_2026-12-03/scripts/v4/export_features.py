"""Box-only: dump the 23 head features for one track to .npy (same code path as training/inference) + heir_id/fire for the parity test."""
import sys, numpy as np
sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v3/src')
from v3lib import *
t=sys.argv[1]; out=sys.argv[2]; FN=['r46','r54','r65','r87','r160','r188','r221','bt','bt12','bt86']
s,src,h,F,ok=load3(t); D=ctx(F,ok); pca=gdal.Open(f'{V}/runs/tracks/{s}/{s}_firedgrid.pca8.tif').ReadAsArray().astype(np.float32)/1000
cols=[F[k] for k in FN]+[D['dT'],D['btd12'],D['ndwi'],D['nbr'],D['tex']]+[pca[i] for i in range(8)]
X=np.stack(cols,-1).astype(np.float32); X[~ok]=np.nan   # pipeline used nan->0 and ok-mask; predict.py maps non-finite->0 and nodata 255
np.save(out+'_feats.npy',X); np.save(out+'_heir.npy',h.astype(np.int32)); print(X.shape)
