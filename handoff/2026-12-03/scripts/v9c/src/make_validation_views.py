#!/usr/bin/env python3
"""Track 09 one-view validation: instrument panels + v0/v9/v9b/v9c/U-Net,
Hades 52-click overlay, and a scoreboard. CPU only. No commit.
Flight 26-681-00 only (does not touch 26-691-00).
"""
import sys, os, json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from osgeo import gdal; gdal.UseExceptions()

sys.path.insert(0,'/workspace/master-fire/vast_run_26-681-00/v6/src')
from v6lib import ST, V, g

O=f'{V}/v9c/figures/validation'
os.makedirs(O, exist_ok=True)
s=ST['09']
CROP=slice(2500,3900)  # the crop Hades has been looking at
# class colours (same as v9/v9b/v9c figures)
COL={10:(46,160,60),11:(139,90,43),15:(30,90,255),20:(255,40,40),
     30:(225,205,120),40:(250,250,250),45:(180,80,220),
     0:(120,120,120),255:(0,0,0)}
LAB_NAME={10:'LAND',11:'BURN',15:'WATER',20:'FIRE',30:'SMOKE',40:'CLOUD',45:'UNSURE'}
TRUTH_NAME={'LAND':10,'BURN':11,'WATER':15,'SMOKE':30,'CLOUD':40}

def truth_of(c):
    k=str(c['label']).upper().replace('BURN_SCAR','BURN')
    return TRUTH_NAME[k]

J=json.load(open('/workspace/master-fire/labeler/hades_labels_1126pm.json'))
CLICKS=J['labels']
assert len(CLICKS)==52

def load_map(path):
    return g(path)

maps={
    'v0':  f'{V}/layers4/tracks/{s}/{s}.class4.tif',
    'v5':  f'{V}/v6/tracks/{s}/{s}.class5_v5.tif',
    'v6':  f'{V}/v6/tracks/{s}/{s}.class5_v6.tif',
    'v7':  f'{V}/v7/tracks/{s}/{s}.class5_v7.tif',
    'v9':  f'{V}/v9/tracks/{s}.class5_v9.tif',
    'v9b': f'{V}/v9b/tracks/{s}.class5_v9b.tif',
    'v9c labels': f'{V}/v9c/tracks/{s}.class5_v9c.tif',
    'U-Net': f'{V}/v9c/model/{s}.class5_v9c_unet.tif',
}
ARR={k:load_map(p) for k,p in maps.items()}
v0=ARR['v0']
# fire identity checks for products that must be frozen
for k in ('v9','v9b','v9c labels','U-Net'):
    ok=bool(((ARR[k]==20)==(v0==20)).all())
    print(f'fire identical to v0: {k}: {ok}', flush=True)

X=np.asarray(np.load('/tmp/v7f/t09_feats.npy', mmap_mode='r'))  # 23-d
E=np.asarray(np.load('/tmp/v8w/t09_extra.npy', mmap_mode='r'))
# channels: r46,r54,r65,r87,r160,r188,r221,bt,...
r46,r54,r65,r87,r160,r188,r221,bt = [X[...,i] for i in (0,1,2,3,4,5,6,7)]
r193=E[...,5]
nd19_16=E[...,3]
ok=(v0!=255)&np.isfinite(r65)&np.isfinite(bt)

# BT39 from B31 3.91 µm radiance (bg6 band 6, index 5), Planck at band centre (no T correction)
bg=gdal.Open(f'/workspace/master-fire/bg_26-681-00/{s}.bg6.tif').ReadAsArray()[5].astype(np.float32)
bg=np.where(bg==-9999, np.nan, bg)
lam=3.91
bt39=14387.752/(lam*np.log(1.191042e8/(lam**5*np.maximum(bg,1e-8))+1.0))
bt39=np.where(np.isfinite(bg), bt39, np.nan)

# ---------- scores ----------
def score(arr):
    y=np.array([truth_of(c) for c in CLICKS])
    p=np.array([int(arr[int(c['row']),int(c['col'])]) for c in CLICKS])
    overall=int((p==y).sum())
    per={}
    for name,code in [('LAND',10),('BURN',11),('SMOKE',30),('CLOUD',40)]:
        m=y==code
        hit=int((p[m]==code).sum()); n=int(m.sum())
        per[name]=dict(hit=hit, n=n, frac=(hit/n if n else None))
    # bright column
    sl=(slice(None), CROP)
    bright=ok[sl]&(r65[sl]>=0.40)
    n_b=int(bright.sum())
    smk=float((arr[sl][bright]==30).mean()) if n_b else None
    cld=float((arr[sl][bright]==40).mean()) if n_b else None
    fire=float((arr[sl][bright]==20).mean()) if n_b else None
    return dict(overall_hit=overall, overall_n=52, accuracy=overall/52,
                per_class=per, bright_n=n_b,
                bright_smoke=smk, bright_cloud=cld, bright_fire=fire)

SCORES={k:score(a) for k,a in ARR.items()}
json.dump(SCORES, open(f'{O}/scoreboard.json','w'), indent=1)
print('SCORES', flush=True)
for k,d in SCORES.items():
    pc=', '.join(f"{n} {d['per_class'][n]['hit']}/{d['per_class'][n]['n']}" for n in ['LAND','BURN','SMOKE','CLOUD'])
    print(f"  {k:12} acc={d['accuracy']:.4f} ({d['overall_hit']}/52)  {pc}  bright_smoke={100*d['bright_smoke']:.1f}%", flush=True)

# clicks in the crop (for overlay)
in_crop=[c for c in CLICKS if 2500<=int(c['col'])<3900 and 0<=int(c['row'])<v0.shape[0]]
print(f'clicks in crop: {len(in_crop)} / 52', flush=True)

# ---------- imaging helpers ----------
def st(a, lo, hi):
    return np.clip(np.nan_to_num((a-lo)/(hi-lo), nan=0.0), 0, 1)

def to_u8(rgb):
    return (np.clip(rgb,0,1)*255).astype(np.uint8)

def paint(a):
    o=np.zeros(a.shape+(3,), np.uint8)
    for k,v in COL.items():
        o[a==k]=v
    return o

def colorize(val, lo, hi, cmap='turbo'):
    """val 2d -> RGB u8 using a matplotlib cmap."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cm=plt.get_cmap(cmap)
    x=st(val, lo, hi)
    rgba=cm(x)
    rgb=to_u8(rgba[...,:3])
    rgb[~np.isfinite(val)]=(0,0,0)
    return rgb

# crop arrays
sl=(slice(None), CROP)
# (a) true colour B5/B3/B1 (0.65/0.54/0.46 µm)
tc=to_u8(np.dstack([st(r65[sl],0,0.40), st(r54[sl],0,0.40), st(r46[sl],0,0.40)]))
# (b) SWIR false colour B22 2.21 / B12 1.60 / B9 0.866
sw=to_u8(np.dstack([st(r221[sl],0,0.40), st(r160[sl],0,0.40), st(r87[sl],0,0.40)]))
# (c) thermal: R = BT39 (B31 3.91 µm), G = BT11 (B48 11.22 µm), B = BT11
#    fire is hot in MWIR (red/yellow); the cold column is dark in 11 µm
th=to_u8(np.dstack([st(bt39[sl],280,380), st(bt[sl],260,310), st(bt[sl],260,310)]))
# (d) 1.9 µm index: nd19_16 = (B12 1.60 − mean(B17 1.876, B18 1.928)) / sum
#     high (yellow) = 1.9 µm absorption relative to 1.6 µm
widx=colorize(nd19_16[sl], 0.0, 1.0, 'inferno')
widx[~ok[sl]]=(0,0,0)

class_panels={
    'v0': paint(ARR['v0'][sl]),
    'v9': paint(ARR['v9'][sl]),
    'v9b': paint(ARR['v9b'][sl]),
    'v9c labels': paint(ARR['v9c labels'][sl]),
    'U-Net': paint(ARR['U-Net'][sl]),
}

# font
def font(size):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
              '/usr/share/fonts/truetype/freefont/FreeSans.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()
F_TITLE=font(16)
F_SMALL=font(13)
F_TINY=font(11)
F_BIG=font(18)
F_TAB=font(15)
F_TABB=font(15)

def try_bold(size):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
              '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return font(size)
F_BOLD=try_bold(16)
F_HBOLD=try_bold(20)
F_TBOLD=try_bold(15)

def label_bar(img, text, w=None):
    """Black title bar on top of a panel."""
    im=Image.fromarray(img)
    if w is None: w=im.size[0]
    bar_h=22
    canvas=Image.new('RGB', (w, im.size[1]+bar_h), (10,10,10))
    canvas.paste(im, (0, bar_h))
    d=ImageDraw.Draw(canvas)
    d.rectangle([0,0,w,bar_h], fill=(10,10,10))
    d.text((6,3), text, fill=(255,255,255), font=F_TITLE)
    return canvas

def draw_clicks(im, arr, crop_c0=2500, is_class=True, q=1):
    """arr is the FULL map if is_class else None. im is already cropped (and maybe scaled by q)."""
    d=ImageDraw.Draw(im)
    r=5 if q>=2 else 6
    for c in in_crop:
        code=truth_of(c)
        fill=COL[code]
        # crop-relative, then scaled
        x=int(round((int(c['col'])-crop_c0)/q))
        y=int(round(int(c['row'])/q))
        # agreement
        if is_class:
            pred=int(arr[int(c['row']), int(c['col'])])
            agree=(pred==code)
            ring=(20,210,70) if agree else (230,30,30)
        else:
            ring=(255,255,255)  # instrument panels: white ring only, no agree/disagree
        # outer ring
        d.ellipse([x-r-2, y-r-2, x+r+2, y+r+2], outline=ring, width=2)
        # inner fill with thin dark edge so the class colour reads on any background
        d.ellipse([x-r, y-r, x+r, y+r], fill=fill, outline=(20,20,20))
    return im

# downsample factor for the poster (keep clicks crisp by drawing after)
Q=2
def down(rgb):
    return np.ascontiguousarray(rgb[::Q, ::Q])

# build 3x3
specs=[
    ('(a)  True colour   B5 0.65 / B3 0.54 / B1 0.46 µm', tc, None, False),
    ('(b)  SWIR false colour   B22 2.21 / B12 1.60 / B9 0.866 µm', sw, None, False),
    ('(c)  Thermal BT   B31 3.91 µm MWIR (red) + B48 11.22 µm TIR (cyan)', th, None, False),
    ('(d)  1.9 µm water index   (B12 1.60 − mean(B17 1.876, B18 1.928)) / sum', widx, None, False),
    ('(e)  v0  (fire is the frozen source for every later product)', class_panels['v0'], ARR['v0'], True),
    ('(f)  v9  (plume-connectivity rule, official)', class_panels['v9'], ARR['v9'], True),
    ('(g)  v9b  (faint detached puff → CLOUD; BL veil → UNSURE)', class_panels['v9b'], ARR['v9b'], True),
    ('(h)  v9c labels  (grown puff + veil; training labels, not the model)', class_panels['v9c labels'], ARR['v9c labels'], True),
    ('(i)  v9c CPU U-Net  (held-out track 09; no post-hoc grow)', class_panels['U-Net'], ARR['U-Net'], True),
]
panels=[]
for title, rgb, arr, is_class in specs:
    small=down(rgb)
    im=Image.fromarray(small)
    draw_clicks(im, arr, 2500, is_class=is_class, q=Q)
    panels.append(label_bar(np.asarray(im), title))

# 3 columns
assert len(panels)==9
pw, ph = panels[0].size
rows=[]
for i in range(0,9,3):
    row=Image.new('RGB', (pw*3, ph), (10,10,10))
    for j in range(3):
        row.paste(panels[i+j], (j*pw, 0))
    rows.append(row)

# legend + caption
leg_h=168
W=pw*3
H=ph*3+leg_h+28
poster=Image.new('RGB', (W, H), (12,12,12))
# header
hd=ImageDraw.Draw(poster)
hd.text((10,5), 'MASTER flight 26-681-00   track 09   11 Aug 2026  22:39–22:49 UTC  (3:39–3:49 PM PT)   crop columns 2500–3900  ·  same pixel grid in every panel',
        fill=(255,255,255), font=F_HBOLD)
y=28
for r in rows:
    poster.paste(r, (0,y)); y+=ph

# legend
d=ImageDraw.Draw(poster)
d.rectangle([0,y,W,H], fill=(18,18,18))
x=12; yy=y+8
d.text((x,yy), 'Classes', fill=(255,255,255), font=F_BOLD)
x=90
for name,code in [('LAND',10),('BURN',11),('WATER',15),('FIRE',20),('SMOKE',30),('CLOUD',40),('UNSURE',45),('unlabeled',0)]:
    d.rectangle([x, yy+2, x+14, yy+16], fill=COL[code], outline=(255,255,255))
    d.text((x+18, yy), name, fill=(255,255,255), font=F_SMALL)
    x+=18+len(name)*8+16

yy=y+34
d.text((12,yy), 'Clicks  (official 52; only the 20 that fall in this crop are drawn — the scoreboard uses all 52)', fill=(255,255,255), font=F_BOLD)
def demo_marker(x0, y0, fill, ring, text):
    r=6
    d.ellipse([x0-r-2, y0-r-2, x0+r+2, y0+r+2], outline=ring, width=2)
    d.ellipse([x0-r, y0-r, x0+r, y0+r], fill=fill, outline=(20,20,20))
    d.text((x0+14, y0-8), text, fill=(255,255,255), font=F_SMALL)

cy=yy+28
demo_marker(22, cy, COL[30], (20,210,70), 'dot = Hades’s label colour;   green ring = this panel’s product agrees')
demo_marker(520, cy, COL[40], (230,30,30), 'red ring = this panel’s product disagrees')
d.text((900, cy-8), 'On (a–d) the ring is white (those panels have no class to score).', fill=(200,200,200), font=F_SMALL)

yy=y+90
caption=(
    f'{len(in_crop)} of the 52 clicks fall in this crop; the scoreboard uses all 52.  '
    'Fire in (e–i) is frozen to v0.  '
    'How to read the instruments: (c) hot fire is bright red in 3.91 µm MWIR; the thick column is darker at 11.22 µm.  '
    '(b) thin smoke is darker at 2.21 µm than in true colour (the surface can show through); thick turret tops stay bright.  '
    '(d) yellow/white = stronger 1.9 µm absorption relative to 1.6 µm (vapour or condensate, not a clean cloud/smoke split).'
)
# wrap caption
def wrap(text, width_px, font):
    words=text.split()
    lines=[]; cur=''
    for w in words:
        trial=(cur+' '+w).strip()
        if d.textlength(trial, font=font)<=width_px:
            cur=trial
        else:
            if cur: lines.append(cur)
            cur=w
    if cur: lines.append(cur)
    return lines
for i,line in enumerate(wrap(caption, W-24, F_TINY)):
    d.text((12, yy+i*14), line, fill=(220,220,220), font=F_TINY)

path_poster=f'{O}/track09_one_view.png'
poster.save(path_poster, optimize=True)
print('wrote', path_poster, poster.size, os.path.getsize(path_poster), flush=True)

# ---------- scoreboard PNG ----------
# order of rows
order=['v0','v5','v6','v7','v9','v9b','v9c labels','U-Net']
headers=['Product','Overall (52)','LAND (17)','BURN (5)','SMOKE (22)','CLOUD (8)','Bright-column % smoke']
# column widths
cW=[150, 160, 140, 130, 150, 140, 260]
row_h=36; head_h=44
pad=16
TW=sum(cW)+pad*2
# title + note + table + footnote
title_h=70; note_h=78; foot_h=130
TH=title_h+note_h+head_h+row_h*len(order)+foot_h+pad
board=Image.new('RGB', (TW, TH), (16,16,16))
d=ImageDraw.Draw(board)
d.text((pad, 12), 'Track 09 scoreboard   ·   official 52 clicks + bright-column smoke', fill=(255,255,255), font=F_HBOLD)
d.text((pad, 40), 'MASTER flight 26-681-00 only.  Fire is frozen to v0 on v9 and later.  Clicks are not a training set for v9/v9b/v9c.', fill=(200,200,200), font=F_SMALL)

note=(
    'Overall is agreement with Hades’s 52 clicks on track 09 (LAND 17, BURN 5, SMOKE 22, CLOUD 8, WATER 0).  '
    'Per-class columns are hits / clicks of that class (recall).  '
    'Bright-column % smoke is the share of pixels with r65 ≥ 0.40 in columns 2500–3900 that are labelled SMOKE.  '
    'Unlabeled or UNSURE predictions count as misses.  The 8 CLOUD clicks sit on the fire-connected column that Hades later called smoke, so a product that keeps that column as smoke will score 0/8 on those clicks.'
)
ny=title_h-4
for i,line in enumerate(wrap(note, TW-2*pad, F_TINY)):
    d.text((pad, ny+i*14), line, fill=(200,200,200), font=F_TINY)

# table
ty=title_h+note_h
# header bg
d.rectangle([pad, ty, TW-pad, ty+head_h], fill=(40,40,48))
x=pad
for i,h in enumerate(headers):
    d.text((x+8, ty+12), h, fill=(255,255,255), font=F_TBOLD)
    x+=cW[i]
# rows
# highlight official / later products slightly
for ri,name in enumerate(order):
    y=ty+head_h+ri*row_h
    bg=(28,28,30) if ri%2==0 else (22,22,24)
    if name in ('v9','v9b','v9c labels','U-Net'):
        bg=(28,32,40) if ri%2==0 else (22,26,32)
    d.rectangle([pad, y, TW-pad, y+row_h], fill=bg)
    sc=SCORES[name]
    acc=f"{sc['overall_hit']}/52   ({100*sc['accuracy']:.1f}%)"
    def pc(n):
        h=sc['per_class'][n]['hit']; n0=sc['per_class'][n]['n']
        return f"{h}/{n0}"
    bsm=f"{100*sc['bright_smoke']:.1f}%"
    # also mention leftover fire in bright column if any, only in footnote later
    vals=[name, acc, pc('LAND'), pc('BURN'), pc('SMOKE'), pc('CLOUD'), bsm]
    x=pad
    for i,val in enumerate(vals):
        d.text((x+8, y+9), val, fill=(255,255,255), font=F_TABB if i==0 else F_TAB)
        x+=cW[i]
    # grid line
    d.line([pad, y+row_h-1, TW-pad, y+row_h-1], fill=(50,50,50))

# footnote / how we check
fy=ty+head_h+len(order)*row_h+10
d.text((pad, fy), 'How we check it is working — and the limits', fill=(255,255,255), font=F_BOLD)
foot=(
    'Physical evidence in the one-view figure: the 3.91 µm band lights up the fire; 11.22 µm is colder over the thick column; '
    '2.21 µm SWIR is darker through thin smoke (ground texture can show) but stays bright on the dense turret tops; '
    'the 1.9 µm index (B17/B18 vs B12) is a water-vapour / condensate clue, not a hard cloud-vs-smoke rule (Hook et al. 2001).  '
    'Agreement with Hades’s 52 clicks is the only labelled check we have.  Limits: all 52 clicks are on this one track; '
    'the 8 cloud clicks sit on the column he now calls smoke, so they conflict with that later call; there is no independent ground truth.  '
    'What would make it more convincing (suggestion only): more clicks from Hades on other held-out tracks, especially on detached bright puffs and faint veils like the two 10:43 / 10:55 AM patches, and a few clear land/burn points away from the plume.'
)
for i,line in enumerate(wrap(foot, TW-2*pad, F_TINY)):
    d.text((pad, fy+22+i*14), line, fill=(210,210,210), font=F_TINY)

path_board=f'{O}/track09_scoreboard.png'
board.save(path_board, optimize=True)
print('wrote', path_board, board.size, os.path.getsize(path_board), flush=True)

# also a plain-text scoreboard
lines=[]
lines.append('Track 09 scoreboard  —  official 52 clicks + bright-column % smoke')
lines.append('MASTER flight 26-681-00 only. Fire frozen to v0 on v9 and later.')
lines.append('')
hdr=f"{'Product':<14} {'Overall':<18} {'LAND 17':<10} {'BURN 5':<10} {'SMOKE 22':<10} {'CLOUD 8':<10} {'Bright-col % smoke'}"
lines.append(hdr)
lines.append('-'*len(hdr))
for name in order:
    sc=SCORES[name]
    def pc(n):
        return f"{sc['per_class'][n]['hit']}/{sc['per_class'][n]['n']}"
    lines.append(f"{name:<14} {sc['overall_hit']}/52 ({100*sc['accuracy']:5.1f}%)     "
                 f"{pc('LAND'):<10} {pc('BURN'):<10} {pc('SMOKE'):<10} {pc('CLOUD'):<10} "
                 f"{100*sc['bright_smoke']:.1f}%")
lines.append('')
lines.append(f'Bright column = track 09 cols 2500–3900, r65≥0.40, n={SCORES["v9"]["bright_n"]} pixels.')
lines.append(f'Clicks inside the crop figure: {len(in_crop)} / 52 (scoreboard uses all 52).')
text='\n'.join(lines)+'\n'
open(f'{O}/track09_scoreboard.txt','w').write(text)
print(text, flush=True)
print('DONE', flush=True)
