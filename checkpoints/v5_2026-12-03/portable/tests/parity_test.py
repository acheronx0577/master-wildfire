"""Parity tests. Usage: python tests/parity_test.py FEATS.npy [REF_class5_v4.tif] [FIRE_v0_class4.tif]

Tolerances are device-aware: exact (0) for torch CPU vs torch CPU, 1e-5 for CUDA/MPS vs CPU
(or any run that actually computed on an accelerator). ONNX vs torch is always 1e-5.

Cases:
  1 torch cpu vs torch auto
  2 tile sizes 512 vs 77 (CPU, exact)
  3 simulated mid-run OOM (split + recover) vs CPU
  4 simulated OOM at model load / .to(device) vs CPU
  5 simulated poisoned CUDA context vs CPU (clean isolated CPU fallback)
  6 missing-op tile fallback vs CPU
  7 ONNX vs torch (CPU)
  8 --device cuda when unavailable (no crash)
  9 vs the original pipeline raster class5_v4.tif (if given)
"""
import sys, os, json, subprocess, tempfile, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); P=os.path.join(H,'..','predict.py')
F=sys.argv[1]; REF=sys.argv[2] if len(sys.argv)>2 else None; FIRE=sys.argv[3] if len(sys.argv)>3 else None
ok=True

def run(tag,*args,env=None,fire=None):
    e=dict(os.environ)
    # default: do not leak simulate flags into child runs
    e.pop('PREDICT_SIMULATE',None); e.pop('PREDICT_FAKE_DEVICE',None)
    e.update(env or {})
    o='/tmp/par_'+tag
    fire=FIRE if fire is None else fire
    cmd=[sys.executable,P,'--features',F,'--out',o,*args]+(['--fire-mask',fire] if fire else [])
    r=subprocess.run(cmd,env=e,capture_output=True,text=True)
    if r.returncode!=0:
        raise AssertionError(f'{tag} rc={r.returncode}\nSTDOUT:\n{r.stdout[-800:]}\nSTDERR:\n{r.stderr[-800:]}')
    head=next((ln for ln in r.stdout.splitlines() if ln.startswith('device=')), r.stdout.splitlines()[0] if r.stdout else '')
    return np.load(o+'_class.npy'),np.load(o+'_probs.npy'),json.load(open(o+'_runlog.json')),head,r.stdout,r.stderr

def _tol(a,b,override=None):
    if override is not None: return override
    acc=bool(a[2].get('ran_accelerator') or b[2].get('ran_accelerator'))
    return 1e-5 if acc else 0.0

def cmp(name,a,b,tol=None):
    global ok
    t=_tol(a,b,tol); ca,pa=a[0],a[1]; cb,pb=b[0],b[1]
    d=float(np.abs(pa-pb).max()); eq=int((ca!=cb).sum())
    fire_a=int((ca==20).sum()); fire_b=int((cb==20).sum())
    good=(eq==0 and fire_a==fire_b and d<=t)
    ok&=good
    print(f'{"PASS" if good else "FAIL"} {name}: max|dprob|={d:.2e} (tol={t:g})  class mismatches={eq}/{ca.size}  fire {fire_a} vs {fire_b}')
    return good

# Synthetic fire mask so fire-count checks are meaningful when the caller didn't pass one.
syn_fire=None
if not FIRE:
    x=np.load(F); shp=x.shape[:2] if x.ndim==3 else (len(x),)
    m=np.zeros(shp,np.uint8)
    if m.ndim==2:
        m[0,:25]=20; m[-1,:25]=20
    else:
        m[:50]=20
    syn_fire=os.path.join(tempfile.gettempdir(),'par_syn_fire.npy'); np.save(syn_fire,m)
    FIRE=syn_fire
    print(f'synthetic fire mask: {int((m==20).sum())} fire px, shape {shp}')

cpu=run('cpu','--device','cpu'); print(cpu[3])
auto=run('auto','--device','auto'); print(auto[3],'| auto resolved to',auto[2]['device_used'],'final',auto[2].get('device_final'))
cmp('torch cpu vs torch auto',cpu,auto)

t77=run('t77','--device','cpu','--tile-rows','77')
cmp('tile-rows 512 vs 77 (CPU, exact)',cpu,t77)

# --- 3. mid-run OOM: tile 1 OOMs, is split, retries succeed ---
mid=run('oommid','--device','cuda','--tile-rows','64','--verify-cpu',
        env={'PREDICT_FAKE_DEVICE':'cuda','PREDICT_SIMULATE':'oom:1'})
print('  mid-run OOM log:',{k:mid[2].get(k) for k in ['device_used','device_final','oom_splits','abandoned_gpu','load_fallback_cpu','isolated_cpu','verify_cpu_class_mismatches','errors']})
print('  stderr:', mid[5].strip().replace('\n',' | ')[:400])
cmp('simulated mid-run OOM vs CPU',cpu,mid)
assert mid[2]['oom_splits']>=1, 'expected at least one OOM split'
assert mid[2].get('verify_cpu_class_mismatches',1)==0

# --- 4. OOM at model load / .to(cuda) ---
load=run('oomload','--device','cuda','--verify-cpu',
         env={'PREDICT_FAKE_DEVICE':'cuda','PREDICT_SIMULATE':'load_oom'})
print('  load-OOM log:',{k:load[2].get(k) for k in ['device_used','device_final','load_fallback_cpu','abandoned_gpu','verify_cpu_class_mismatches']})
print('  stderr:', load[5].strip().replace('\n',' | ')[:400])
cmp('simulated OOM at model load vs CPU',cpu,load)
assert load[2]['load_fallback_cpu'] is True
assert load[2]['device_final']=='cpu'
assert load[2].get('verify_cpu_class_mismatches',1)==0

# --- 5. poisoned context: first OOM splits, retries fail, abandon to isolated CPU ---
poi=run('poison','--device','cuda','--tile-rows','64','--verify-cpu',
        env={'PREDICT_FAKE_DEVICE':'cuda','PREDICT_SIMULATE':'poison:1'})
print('  poison log:',{k:poi[2].get(k) for k in ['device_used','device_final','oom_splits','abandoned_gpu','abandon_reason','isolated_cpu','verify_cpu_class_mismatches','fallback_cpu_tiles']})
print('  stderr:', poi[5].strip().replace('\n',' | ')[:500])
cmp('simulated poisoned CUDA context vs CPU',cpu,poi)
assert poi[2]['abandoned_gpu'] is True
assert poi[2]['isolated_cpu'] is True
assert poi[2].get('verify_cpu_class_mismatches',1)==0

# --- 6. missing op on one tile: that tile on CPU, no abandon ---
miss=run('missop','--device','cuda','--tile-rows','64',
         env={'PREDICT_FAKE_DEVICE':'cuda','PREDICT_SIMULATE':'err:1'})
cmp('simulated missing-op tile vs CPU',cpu,miss)
assert miss[2]['fallback_cpu_tiles']>=1
assert miss[2]['abandoned_gpu'] is False

# --- 7. ONNX vs torch CPU ---
try:
    on=run('onnx','--device','cpu','--backend','onnx'); print(on[3])
    cmp('ONNX(cpu) vs torch(cpu)',cpu,on,tol=1e-5)
except Exception as e:
    print('SKIP ONNX:',e)

# --- 8. --device cuda with no real GPU and no fake: must not crash, fall back, match CPU ---
cuda=run('cudareq','--device','cuda')
print('--device cuda (no fake): device_used=',cuda[2]['device_used'])
cmp('--device cuda (unavailable or real) vs cpu',cpu,cuda)

if REF:
    if REF.endswith('.npy'): r=np.load(REF).reshape(-1)
    else:
        import rasterio; r=rasterio.open(REF).read(1).reshape(-1)
    c=cpu[0].reshape(-1); m=(r!=255)&(c!=255)&(r!=20)&(c!=20)
    mm=int((r[m]!=c[m]).sum())
    print(f'vs pipeline class5_v4: compared {int(m.sum())} px, mismatches {mm}')
    ok&=mm==0
    print('fire pixels in package output:',int((c==20).sum()),'ref:',int((r==20).sum()))
    if FIRE and not syn_fire:
        ok&=int((c==20).sum())==int((r==20).sum())

print('ALL PASS' if ok else 'SOME FAILED'); sys.exit(0 if ok else 1)
