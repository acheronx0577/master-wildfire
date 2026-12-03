#!/usr/bin/env python3
"""One-pass streaming inventory of an ASAP MASTER .tgz: sha256 of whole archive and of every
member, sizes, mtimes; extracts only members whose name matches --keep regex. Deterministic, no
random access needed. Usage: curl -sL URL | python3 stream_inventory.py --out inv.json --keep REGEX --dest DIR"""
import sys, tarfile, hashlib, json, re, argparse, os, time
ap=argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--keep'); ap.add_argument('--dest'); ap.add_argument('--url')
a=ap.parse_args()
class H:
    def __init__(s,f): s.f=f; s.h=hashlib.sha256(); s.m=hashlib.md5(); s.n=0
    def read(s,k=-1):
        b=s.f.read(k); s.h.update(b); s.m.update(b); s.n+=len(b); return b
src=H(sys.stdin.buffer); keep=re.compile(a.keep) if a.keep else None
t0=time.time(); members=[]
with tarfile.open(fileobj=src, mode='r|gz') as tf:
    for m in tf:
        rec={'name':m.name,'size':m.size,'mtime_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(m.mtime)),'type':'file' if m.isfile() else 'other'}
        if m.isfile():
            f=tf.extractfile(m); h=hashlib.sha256(); kept=keep and keep.search(m.name)
            out=None
            if kept:
                p=os.path.join(a.dest,os.path.basename(m.name)); out=open(p,'wb'); rec['extracted_to']=p
            while True:
                b=f.read(1<<20)
                if not b: break
                h.update(b)
                if out: out.write(b)
            if out: out.close()
            rec['sha256']=h.hexdigest()
        members.append(rec); print(json.dumps(rec),flush=True)
    while src.read(1<<20): pass
json.dump({'url':a.url,'archive_bytes':src.n,'archive_sha256':src.h.hexdigest(),'archive_md5':src.m.hexdigest(),'elapsed_s':round(time.time()-t0,1),'members':members},open(a.out,'w'),indent=1)
print('DONE',src.n,src.h.hexdigest(),src.m.hexdigest(),flush=True)
