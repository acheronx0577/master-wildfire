"""Parity tests. Usage: python tests/parity_test.py FEATS.npy [REF_class5_v4.tif] [FIRE_v0_class4.tif]
1 torch cpu vs torch auto  2 tile sizes 512 vs 77  3 simulated device failures (OOM split + op error -> CPU fallback) vs plain cpu
4 ONNX vs torch  5 vs the original pipeline raster class5_v4.tif (if given)."""
import sys, os, json, subprocess, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.join(H,'..','predict.py'); F=sys.argv[1]; REF=sys.argv[2] if len(sys.argv)>2 else None; FIRE=sys.argv[3] if len(sys.argv)>3 else None
def run(tag,*args,env=None):
    e=dict(os.environ); e.update(env or {}); o='/tmp/par_'+tag
    r=subprocess.run([sys.executable,P,'--features',F,'--out',o,*args]+(['--fire-mask',FIRE] if FIRE else []),env=e,capture_output=True,text=True); assert r.returncode==0,r.stderr[-800:]
    return np.load(o+'_class.npy'),np.load(o+'_probs.npy'),json.load(open(o+'_runlog.json')),r.stdout.splitlines()[0]
ok=True
def cmp(name,a,b,tol=1e-6):
    global ok; ca,pa=a[0],a[1]; cb,pb=b[0],b[1]; d=float(np.abs(pa-pb).max()); eq=int((ca!=cb).sum()); good=eq==0 and d<=tol*10 if tol else eq==0; ok&=good
    print(f'{"PASS" if good else "FAIL"} {name}: max|dprob|={d:.2e}  class mismatches={eq}/{ca.size}')
cpu=run('cpu','--device','cpu'); print(cpu[3]); auto=run('auto','--device','auto'); print(auto[3],'| auto resolved to',auto[2]['device_used'])
cmp('torch cpu vs torch auto',cpu,auto,1e-9)
t77=run('t77','--device','cpu','--tile-rows','77'); cmp('tile-rows 512 vs 77',cpu,t77,1e-9)
hy=run('hy','--device','cpu','--tile-rows','64',env={'PREDICT_FAKE_DEVICE':'1','PREDICT_SIMULATE':'oom:1,err:3'}); cmp('hybrid w/ simulated OOM(tile1)+op-error(tile3) vs cpu',cpu,hy,1e-9); print('  hybrid log:',{k:hy[2][k] for k in ['tiles','oom_splits','fallback_cpu_tiles','errors']})
on=run('onnx','--device','cpu','--backend','onnx'); print(on[3]); cmp('ONNX(cpu) vs torch(cpu)',cpu,on,1e-5)
cuda=run('cudareq','--device','cuda'); print('--device cuda on a box without CUDA ->',cuda[2]['device_used'],'(falls back, no crash)'); cmp('--device cuda(fallback) vs cpu',cpu,cuda,1e-9)
if REF:
    import rasterio; r=rasterio.open(REF).read(1).reshape(-1); c=cpu[0].reshape(-1); m=(r!=255)&(c!=255)&(r!=20)&(c!=20)
    print(f'vs pipeline class5_v4.tif: compared {int(m.sum())} px, mismatches {int((r[m]!=c[m]).sum())}; pipeline-valid pixels package called nodata: {int(((r!=255)&(r!=20)&(c==255)).sum())}'); ok&=int((r[m]!=c[m]).sum())==0
    if FIRE: print('fire pixels in package output:',int((c==20).sum()),'ref:',int((r==20).sum())); ok&=int((c==20).sum())==int((r==20).sum())
print('ALL PASS' if ok else 'SOME FAILED'); sys.exit(0 if ok else 1)
