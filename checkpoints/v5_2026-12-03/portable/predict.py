#!/usr/bin/env python3
"""Portable v4 head inference (SIT-FUSE-compatible). Devices: auto (CUDA > Apple MPS > CPU) | cpu | cuda | mps.
Hybrid mode: the raster is processed in row-tiles; each tile runs on the chosen device; on OOM the tile is halved and retried, and on any other
device error (missing op, driver issue) that tile falls back to CPU. Backends: torch (default) or onnx (onnxruntime).
Usage:
  python predict.py --features feats.npy --out out_prefix [--device auto] [--backend torch|onnx] [--tile-rows 512]
         [--fire-mask fire.npy|v0_class4.tif] [--heir heir_id.tif|.npy --table cluster_table.json]
feats: (H,W,23) or (N,23) float32 .npy, or a 23-band GeoTIFF; feature order in model_config.json. Outputs: <out>_class.npy|tif (codes 10/11/15/30/40,20 fire,255 nodata), <out>_conf.npy, <out>_table.npy (if --heir)."""
import argparse, json, os, sys, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); CFG=json.load(open(os.path.join(HERE,'model_config.json'))); CODE=np.array(CFG['codes'],np.uint8)
def pick_device(req):
    import torch
    if req in ('auto','cuda') and torch.cuda.is_available(): return 'cuda'
    if req in ('auto','mps') and getattr(torch.backends,'mps',None) and torch.backends.mps.is_available(): return 'mps'
    if req not in ('auto','cpu'): print(f'[warn] requested device {req} not available -> CPU',file=sys.stderr)
    return 'cpu'
class Runner:
    def __init__(s,backend,device):
        s.backend=backend; s.dev=device; s.used=set(); s.log={'tiles':0,'fallback_cpu_tiles':0,'oom_splits':0,'device_used':device,'errors':[]}
        if backend=='torch':
            import torch; from model import load; s.torch=torch; torch.set_num_threads(max(1,os.cpu_count() or 1)); s.cpu=load(os.path.join(HERE,'head_state.pt')); s.m=s.cpu if device=='cpu' else load(os.path.join(HERE,'head_state.pt')).to(device)
        else:
            import onnxruntime as ort; av=ort.get_available_providers(); want={'cuda':['CUDAExecutionProvider'],'mps':['CoreMLExecutionProvider'],'cpu':[]}[device]
            pr=[p for p in want if p in av]+['CPUExecutionProvider']; s.sess=ort.InferenceSession(os.path.join(HERE,'head.onnx'),providers=pr); s.cpu_sess=ort.InferenceSession(os.path.join(HERE,'head.onnx'),providers=['CPUExecutionProvider']); s.log['onnx_providers']=s.sess.get_providers()
    def _run(s,x,on_cpu):
        if s.backend=='torch':
            T=s.torch; m=s.cpu if on_cpu else s.m
            with T.no_grad(): return m(T.from_numpy(x).to('cpu' if (on_cpu or s.dev=='cpu') else s.dev)).cpu().numpy()
        return (s.cpu_sess if on_cpu else s.sess).run(None,{'features':x})[0]
    def tile(s,x,tid):
        sim=os.environ.get('PREDICT_SIMULATE','')   # test hook: "oom:1,err:3" forces device failures on those tile ids
        sims={a.split(':')[0]+a.split(':')[1] for a in sim.split(',') if ':' in a and int(a.split(':')[1])==tid}-s.used
        s.log['tiles']+=1
        if s.dev=='cpu' and not os.environ.get('PREDICT_FAKE_DEVICE'): return s._run(x,True)
        try:
            if f'oom{tid}' in sims: raise RuntimeError('CUDA out of memory (simulated)')
            if f'err{tid}' in sims: raise NotImplementedError('missing op (simulated)')
            return s._run(x,False)
        except Exception as e:
            msg=str(e); s.log['errors'].append(f'tile{tid}: {type(e).__name__}: {msg[:80]}')
            if 'out of memory' in msg.lower() and len(x)>2048:
                s.log['oom_splits']+=1; h=len(x)//2; s.used|=sims
                return np.concatenate([s.tile(x[:h],tid),s.tile(x[h:],tid)])
            s.log['fallback_cpu_tiles']+=1; return s._run(x,True)
def read_feats(p):
    if p.endswith('.npy'): a=np.load(p); prof=None
    else:
        import rasterio; r=rasterio.open(p); a=np.moveaxis(r.read(),0,-1); prof=r.profile
    assert a.shape[-1]==23, f'need 23 features, got {a.shape}'; return a.astype(np.float32),prof
def read_arr(p):
    if p.endswith('.npy'): return np.load(p)
    import rasterio; return rasterio.open(p).read(1)
def main(a=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--features',required=True); ap.add_argument('--out',required=True); ap.add_argument('--device',default='auto',choices=['auto','cpu','cuda','mps'])
    ap.add_argument('--backend',default='torch',choices=['torch','onnx']); ap.add_argument('--tile-rows',type=int,default=512); ap.add_argument('--fire-mask'); ap.add_argument('--heir'); ap.add_argument('--table'); ap.add_argument('--tau',type=float,default=CFG['tau_conf'])
    A=ap.parse_args(a); os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1'); sys.path.insert(0,HERE)
    X,prof=read_feats(A.features); shp=X.shape[:-1]; X2=X.reshape(-1,23) if X.ndim==3 else X; W=shp[1] if len(shp)==2 else 1
    dev=pick_device(A.device); R=Runner(A.backend,dev); print(f'device={dev} backend={A.backend} px={len(X2)}',flush=True)
    bad=~np.isfinite(X2).any(1); X2=np.nan_to_num(X2,nan=0.0); step=max(1,A.tile_rows*W); P=np.empty((len(X2),5),np.float32); t0=time.time()
    for k,i in enumerate(range(0,len(X2),step)): P[i:i+step]=R.tile(np.ascontiguousarray(X2[i:i+step]),k)
    am=P.argmax(1); conf=P.max(1); cls=CODE[am]; cls[bad]=255
    if A.fire_mask:
        f=read_arr(A.fire_mask); f=(f==20) if f.dtype!=bool else f; cls[f.reshape(-1)[:len(cls)]]=20
    R.log['seconds']=round(time.time()-t0,2); out=cls.reshape(shp); np.save(A.out+'_conf.npy',conf.reshape(shp).astype(np.float32)); np.save(A.out+'_probs.npy',P.reshape(shp+(5,)))
    if prof is not None:
        import rasterio; prof.update(count=1,dtype='uint8',nodata=255,compress='deflate'); 
        with rasterio.open(A.out+'_class.tif','w',**prof) as d: d.write(out,1)
    np.save(A.out+'_class.npy',out)
    if A.heir:
        T=json.load(open(A.table or os.path.join(HERE,'cluster_table.json')))['table']; h=read_arr(A.heir).astype(np.int64); o=np.zeros(h.shape,np.uint8)
        for k,v in T.items():
            if not v['uncertain']: o[h==int(k)]=v['code']
        o[out==255]=255
        if A.fire_mask: o[out==20]=20
        np.save(A.out+'_table.npy',o)
    json.dump(R.log,open(A.out+'_runlog.json','w'),indent=1); print(json.dumps(R.log)); return R.log
if __name__=='__main__': main()
