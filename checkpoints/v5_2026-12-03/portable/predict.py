#!/usr/bin/env python3
"""Portable v4 head inference (SIT-FUSE-compatible). Devices: auto (CUDA > Apple MPS > CPU) | cpu | cuda | mps.
Hybrid mode: the raster is processed in row-tiles. On OOM a tile is halved and retried; if splitting cannot recover
or the CUDA/MPS context looks poisoned, the rest of the run switches to a clean CPU path (a fresh model loaded from
the saved state_dict; never reuse tensors from the failed accelerator context). OOM or CUDA errors during model
load / .to(device) also fall back to CPU, with a warning. Backends: torch (default) or onnx (onnxruntime).
Usage:
  python predict.py --features feats.npy --out out_prefix [--device auto] [--backend torch|onnx] [--tile-rows 512]
         [--fire-mask fire.npy|v0_class4.tif] [--heir heir_id.tif|.npy --table cluster_table.json]
feats: (H,W,23) or (N,23) float32 .npy, or a 23-band GeoTIFF; feature order in model_config.json. Outputs: <out>_class.npy|tif (codes 10/11/15/30/40,20 fire,255 nodata), <out>_conf.npy, <out>_table.npy (if --heir)."""
import argparse, json, os, sys, time, tempfile, subprocess
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); CFG=json.load(open(os.path.join(HERE,'model_config.json'))); CODE=np.array(CFG['codes'],np.uint8)
WEIGHTS=os.path.join(HERE,'head_state.pt'); ONNX=os.path.join(HERE,'head.onnx')
MIN_SPLIT=2048

def _sim():
    """Test hook PREDICT_SIMULATE: 'load_oom', 'oom:1', 'err:3', 'poison:1' (comma-separated)."""
    flags, tiles = set(), {'oom':set(),'err':set(),'poison':set()}
    for a in os.environ.get('PREDICT_SIMULATE','').split(','):
        a=a.strip()
        if not a: continue
        if ':' in a:
            k,v=a.split(':',1)
            if k in tiles:
                try: tiles[k].add(int(v))
                except ValueError: pass
        else:
            flags.add(a)
    return flags, tiles

def _is_oom(exc):
    name=type(exc).__name__; msg=str(exc).lower()
    return (name in ('OutOfMemoryError','AcceleratorError') or 'out of memory' in msg
            or 'cudaerrormemoryallocation' in msg or 'cuda error' in msg)

def _is_cudaish(exc):
    name=type(exc).__name__; msg=f'{name}: {exc}'.lower()
    return _is_oom(exc) or 'cuda' in msg or 'accelerator' in msg or name in ('AcceleratorError','NotImplementedError')

def pick_device(req):
    import torch
    fake=os.environ.get('PREDICT_FAKE_DEVICE','')
    if fake in ('1','cuda','mps'):
        if req in ('auto','cuda') or fake=='cuda': return 'cuda'
        if req=='mps' or fake=='mps': return 'mps'
    if req in ('auto','cuda') and torch.cuda.is_available(): return 'cuda'
    if req in ('auto','mps') and getattr(torch.backends,'mps',None) and torch.backends.mps.is_available(): return 'mps'
    if req not in ('auto','cpu'): print(f'[warn] requested device {req} not available -> CPU',file=sys.stderr)
    return 'cpu'

def _real_accel(dev):
    import torch
    if dev=='cuda': return torch.cuda.is_available()
    if dev=='mps': return bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())
    return False

class Runner:
    def __init__(s,backend,device):
        s.backend=backend; s.dev=device; s.requested=device
        s.abandoned=False; s.isolate_cpu=False; s.gpu_failed_once=False; s._fake=not _real_accel(device) and device!='cpu'
        s.log={'tiles':0,'fallback_cpu_tiles':0,'oom_splits':0,'device_used':device,'device_final':device,
               'load_fallback_cpu':False,'abandoned_gpu':False,'abandon_reason':None,'ran_accelerator':False,
               'isolated_cpu':False,'errors':[]}
        flags,_=_sim()
        if backend=='torch':
            import torch; from model import load
            s.torch=torch; torch.set_num_threads(max(1,os.cpu_count() or 1))
            # Always keep a CPU copy that is never moved to an accelerator.
            s.cpu=load(WEIGHTS)
            s.m=s.cpu
            if device!='cpu':
                if 'load_oom' in flags:
                    s._fallback_load('simulated OOM during model load / .to(%s)'%device)
                else:
                    try:
                        if s._fake:
                            # Tests only: pretend the accelerator is up; weights stay on CPU.
                            s.m=s.cpu
                        else:
                            s.m=load(WEIGHTS).to(device)  # a second copy; s.cpu stays on CPU
                    except Exception as e:
                        if _is_oom(e) or _is_cudaish(e):
                            s._fallback_load(f'{type(e).__name__}: {str(e)[:160]}')
                        else:
                            raise
        else:
            import onnxruntime as ort
            av=ort.get_available_providers()
            want={'cuda':['CUDAExecutionProvider'],'mps':['CoreMLExecutionProvider'],'cpu':[]}[device]
            s.cpu_sess=ort.InferenceSession(ONNX,providers=['CPUExecutionProvider'])
            s.sess=s.cpu_sess
            if device!='cpu':
                if 'load_oom' in flags:
                    s._fallback_load('simulated OOM during ONNX session init on %s'%device)
                else:
                    try:
                        pr=[p for p in want if p in av]+['CPUExecutionProvider']
                        if s._fake and 'load_oom' not in flags:
                            s.sess=s.cpu_sess
                        else:
                            s.sess=ort.InferenceSession(ONNX,providers=pr)
                        s.log['onnx_providers']=s.sess.get_providers()
                    except Exception as e:
                        if _is_oom(e) or _is_cudaish(e) or 'cuda' in str(e).lower():
                            s._fallback_load(f'{type(e).__name__}: {str(e)[:160]}')
                        else:
                            raise

    def _fallback_load(s, reason):
        print(f'[warn] model load on {s.requested} failed ({reason}); falling back to CPU',file=sys.stderr)
        s.dev='cpu'; s.m=s.cpu; s.log['load_fallback_cpu']=True; s.log['device_final']='cpu'
        s.log['errors'].append(f'load: {reason[:160]}')

    def _abandon_gpu(s, reason):
        if s.abandoned or s.dev=='cpu':
            return
        print(f'[warn] abandoning {s.requested}; rest of run uses a clean CPU model ({reason})',file=sys.stderr)
        s.abandoned=True; s.dev='cpu'; s.isolate_cpu=True
        s.log['abandoned_gpu']=True; s.log['abandon_reason']=reason; s.log['device_final']='cpu'; s.log['isolated_cpu']=True
        s.m=None
        try:
            if s.backend=='torch' and s.torch.cuda.is_available():
                s.torch.cuda.empty_cache()
        except Exception as e:
            s.log['errors'].append(f'empty_cache: {type(e).__name__}: {str(e)[:80]}')

    def _run_gpu(s,x):
        if s.backend=='torch':
            T=s.torch; dev=s.requested
            with T.no_grad():
                y=s.m(T.from_numpy(x).to(dev))
                s.log['ran_accelerator']=True
                return y.cpu().numpy()
        s.log['ran_accelerator']=True
        return s.sess.run(None,{'features':x})[0]

    def _run_cpu_inplace(s,x):
        if s.backend=='torch':
            T=s.torch
            with T.no_grad():
                return s.cpu(T.from_numpy(x)).numpy()
        return s.cpu_sess.run(None,{'features':x})[0]

    def _run_cpu_isolated(s,x,mark=True):
        """Fresh interpreter + fresh state_dict load. No tensors from a failed CUDA context."""
        fd,inp=tempfile.mkstemp(suffix='.npy'); os.close(fd)
        fd,outp=tempfile.mkstemp(suffix='.npy'); os.close(fd)
        try:
            np.save(inp, np.ascontiguousarray(x))
            env=dict(os.environ); env.pop('PREDICT_SIMULATE',None); env.pop('PREDICT_FAKE_DEVICE',None)
            worker=(
                'import sys,numpy as np,torch\n'
                f'sys.path.insert(0, {HERE!r})\n'
                'from model import load\n'
                f'm=load({WEIGHTS!r})\n'
                f'x=np.load({inp!r})\n'
                'with torch.no_grad():\n'
                '    y=m(torch.from_numpy(np.ascontiguousarray(x))).numpy()\n'
                f'np.save({outp!r}, y)\n'
            )
            r=subprocess.run([sys.executable,'-c',worker],capture_output=True,text=True,env=env,cwd=HERE)
            if r.returncode!=0:
                raise RuntimeError('isolated CPU worker failed: '+(r.stderr or r.stdout)[-400:])
            return np.load(outp)
        finally:
            for pth in (inp,outp):
                try: os.remove(pth)
                except OSError: pass
            if mark:
                s.log['isolated_cpu']=True

    def cpu_infer(s,x,force_isolate=False):
        x=np.ascontiguousarray(x)
        if (s.isolate_cpu or force_isolate) and s.backend=='torch':
            return s._run_cpu_isolated(x, mark=bool(s.isolate_cpu))
        return s._run_cpu_inplace(x)

    def tile(s,x,tid):
        flags,tiles=_sim(); s.log['tiles']+=1
        if s.dev=='cpu' or s.abandoned:
            s.log['fallback_cpu_tiles']+=1
            return s.cpu_infer(x)
        # simulated accelerator errors (used on CPU boxes with PREDICT_FAKE_DEVICE)
        try:
            if tiles['poison'] and s.gpu_failed_once:
                raise RuntimeError('CUDA error: out of memory (simulated poisoned context)')
            if (tid in tiles['oom'] or tid in tiles['poison']) and not s.gpu_failed_once:
                raise RuntimeError('CUDA out of memory (simulated)')
            if tid in tiles['err'] and not s.gpu_failed_once:
                raise NotImplementedError('missing op (simulated)')
            if s._fake:
                # Fake accelerator: compute on the never-moved CPU copy, but go through the GPU control flow.
                return s._run_cpu_inplace(x)
            return s._run_gpu(x)
        except Exception as e:
            msg=f'{type(e).__name__}: {e}'; s.log['errors'].append(f'tile{tid}: {msg[:160]}')
            oom=_is_oom(e); cudaish=_is_cudaish(e)
            # Poisoned or a second failure after a previous OOM, or a tile too small to split: leave the accelerator.
            poisoned=('poisoned' in msg.lower() or (s.gpu_failed_once and cudaish)
                      or (oom and len(x)<=MIN_SPLIT))
            if oom and len(x)>MIN_SPLIT and not poisoned:
                s.gpu_failed_once=True; s.log['oom_splits']+=1
                h=len(x)//2
                return np.concatenate([s.tile(x[:h],tid),s.tile(x[h:],tid)])
            if poisoned or (oom and len(x)<=MIN_SPLIT):
                s._abandon_gpu('poisoned CUDA/MPS context' if (s.gpu_failed_once or 'poisoned' in msg.lower()) else f'OOM on tile of {len(x)} rows')
                return s.cpu_infer(x)
            # Non-OOM device error (missing op, etc.): this tile on CPU, later tiles may still try the accelerator.
            s.log['fallback_cpu_tiles']+=1
            return s.cpu_infer(x, force_isolate=False)


def _hog_after_load(dev):
    """Test hook PREDICT_HOG_AFTER_LOAD_MB=<int>: after a successful accelerator load, fill VRAM and leave about that many MiB free. The tensor is returned so the caller can keep it alive."""
    raw=os.environ.get('PREDICT_HOG_AFTER_LOAD_MB','').strip()
    if not raw or dev=='cpu':
        return None
    try: leave=int(raw)
    except ValueError: return None
    import torch
    if dev=='cuda' and torch.cuda.is_available():
        torch.cuda.empty_cache()
        free,_=torch.cuda.mem_get_info()
        n=max(0,(int(free)-max(0,leave)*1024*1024)//4)
        if n<=0:
            print(f'[warn] PREDICT_HOG_AFTER_LOAD_MB={leave}: not enough free VRAM to hog',file=sys.stderr)
            return None
        hog=torch.empty((n,),dtype=torch.float32,device='cuda')
        free2,_=torch.cuda.mem_get_info()
        print(f'[info] VRAM hog after load: left {free2//2**20} MiB free (target {leave})',flush=True)
        return hog
    return None

def read_feats(p):
    if p.endswith('.npy'): a=np.load(p); prof=None
    else:
        import rasterio; r=rasterio.open(p); a=np.moveaxis(r.read(),0,-1); prof=r.profile
    assert a.shape[-1]==23, f'need 23 features, got {a.shape}'; return a.astype(np.float32),prof

def read_arr(p):
    if p.endswith('.npy'): return np.load(p)
    import rasterio; return rasterio.open(p).read(1)

def main(a=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--features',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--device',default='auto',choices=['auto','cpu','cuda','mps'])
    ap.add_argument('--backend',default='torch',choices=['torch','onnx']); ap.add_argument('--tile-rows',type=int,default=512)
    ap.add_argument('--fire-mask'); ap.add_argument('--heir'); ap.add_argument('--table'); ap.add_argument('--tau',type=float,default=CFG['tau_conf'])
    ap.add_argument('--verify-cpu',action='store_true',help='after a fallback, re-run remaining-style CPU check is done by tests; this flag re-infers all pixels on an isolated CPU model and logs class mismatches')
    A=ap.parse_args(a); os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1'); sys.path.insert(0,HERE)
    X,prof=read_feats(A.features); shp=X.shape[:-1]; X2=X.reshape(-1,23) if X.ndim==3 else X; W=shp[1] if len(shp)==2 else 1
    dev=pick_device(A.device); R=Runner(A.backend,dev)
    print(f'device={R.dev} backend={A.backend} px={len(X2)} requested={A.device}',flush=True)
    _hog=_hog_after_load(R.dev)  # kept referenced until main returns
    bad=~np.isfinite(X2).any(1); X2=np.nan_to_num(X2,nan=0.0); step=max(1,A.tile_rows*W); P=np.empty((len(X2),5),np.float32); t0=time.time()
    i=k=0
    while i<len(X2):
        if R.abandoned:
            rest=np.ascontiguousarray(X2[i:])
            P[i:]=R.cpu_infer(rest)
            n=int(np.ceil(len(rest)/max(step,1))); R.log['tiles']+=n; R.log['fallback_cpu_tiles']+=n
            break
        sl=min(step,len(X2)-i); P[i:i+sl]=R.tile(np.ascontiguousarray(X2[i:i+sl]),k); i+=sl; k+=1
    am=P.argmax(1); conf=P.max(1); cls=CODE[am]; cls[bad]=255
    if A.fire_mask:
        f=read_arr(A.fire_mask); f=(f==20) if f.dtype!=bool else f; cls[f.reshape(-1)[:len(cls)]]=20
    R.log['seconds']=round(time.time()-t0,2); R.log['device_final']=R.dev
    if A.verify_cpu and (R.log['load_fallback_cpu'] or R.log['abandoned_gpu'] or R.log['fallback_cpu_tiles'] or R.log['oom_splits']):
        v=R.cpu_infer(np.ascontiguousarray(X2), force_isolate=True)
        vcls=CODE[v.argmax(1)]; vcls[bad]=255
        if A.fire_mask: vcls[f.reshape(-1)[:len(vcls)]]=20
        mm=int((vcls!=cls).sum()); R.log['verify_cpu_class_mismatches']=mm
        if mm:
            print(f'[warn] --verify-cpu: {mm} class mismatches vs isolated CPU',file=sys.stderr)
        else:
            print('[info] --verify-cpu: 0 class mismatches vs isolated CPU',flush=True)
    out=cls.reshape(shp); np.save(A.out+'_conf.npy',conf.reshape(shp).astype(np.float32)); np.save(A.out+'_probs.npy',P.reshape(shp+(5,)))
    if prof is not None:
        import rasterio; prof.update(count=1,dtype='uint8',nodata=255,compress='deflate')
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
