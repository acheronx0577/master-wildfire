"""Build out/clicktool/index.html: a blind labelling page for Hades on the raw swath grid of 26-681-00.

Each click stores {track, line, px, cls, note} in full-resolution swath coordinates, which is the model's own grid,
so scoring needs no georeference. code/score_clicks.py adds lat/lon from the L1B geolocation and scores the model.
The page never shows the model output (blind). Views per track: true colour, SWIR false colour
(2.16 / 0.87 / 0.65 um: smoke is see-through, cloud stays bright) and 11 um thermal (cold tops dark).
Clicks live in the browser (localStorage) until "Export JSON" downloads them. Labels never go in git.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import keep_pictures  # archive pictures before overwriting (Hades: lose none)
import glob, json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import selflearn as S

OUT = "out/clicktool"; os.makedirs(f"{OUT}/img", exist_ok=True)

def stretch(a, lo=2, hi=98):
    v = np.nanpercentile(a, [lo, hi]); return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)

tracks = []
for f in sorted(glob.glob("l1b/MASTERL1B_2668100_*.hdf")):
    t = os.path.basename(f).split("_")[2]; b, mu, lat, lon = S.load(f)
    views = {"true": np.dstack([stretch(b[i]) for i in (4, 2, 0)]) ** 0.8,
             "swir": np.dstack([stretch(b[i]) for i in (20, 8, 4)]),
             "thermal": np.repeat(stretch(b[47], 1, 99)[..., None], 3, -1)}
    for k, v in views.items():
        Image.fromarray((v * 255).astype(np.uint8)).save(f"{OUT}/img/t{t}_{k}.jpg", quality=88)
    tracks.append({"t": t, "H": int(b.shape[1]), "W": int(b.shape[2])}); print(t, flush=True)

html = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>MASTER 26-681-00 click labeller</title>
<style>
body{margin:0;font:14px system-ui,sans-serif;background:#111;color:#eee;display:flex;height:100vh}
#side{width:270px;padding:10px;overflow:auto;border-right:1px solid #333;flex:none}
#wrap{flex:1;overflow:auto;position:relative}
#stage{position:relative;transform-origin:0 0}
#stage img{display:block;image-rendering:pixelated}
.dot{position:absolute;width:9px;height:9px;margin:-5px 0 0 -5px;border:2px solid #fff;border-radius:50%;pointer-events:none}
button{margin:2px 0;padding:5px 8px;background:#222;color:#eee;border:1px solid #444;border-radius:4px;cursor:pointer;width:100%;text-align:left}
button.on{outline:2px solid #fff}
select,input{width:100%;margin:3px 0 8px;background:#222;color:#eee;border:1px solid #444;padding:4px}
small{color:#999}#list{font:12px monospace;max-height:220px;overflow:auto}
</style></head><body>
<div id="side">
<b>Track</b><select id="trk"></select>
<b>View</b><select id="view"><option value="true">true colour</option><option value="swir">SWIR false colour</option><option value="thermal">11 µm thermal</option></select>
<b>Zoom</b><input id="zoom" type="range" min="0.5" max="4" step="0.25" value="1">
<b>Class</b> <small>(keys 1-9)</small><div id="cls"></div>
<b>Note</b><input id="note" placeholder="optional">
<button id="undo">Undo last click</button>
<button id="exp">Export JSON</button>
<small id="count"></small><div id="list"></div>
<p><small>Click a pixel you are sure of. Leave edges you are unsure about. The model output is not shown on purpose.
Clicks stay in this browser until you export.</small></p>
</div>
<div id="wrap"><div id="stage"><img id="im"></div></div>
<script>
const TRACKS=__TRACKS__;
const CLS=[["FIRE","#ff2222"],["COLUMN_SMOKE","#ff9900"],["SMOKE","#d9b26f"],["THIN_SMOKE","#f5deb3"],["VEIL","#ffee55"],
["CLOUD","#33ddff"],["LAND","#2e9e3c"],["BURN_SCAR","#6b3d1f"],["WATER","#1e5aff"]];
const KEY="master_26-681-00_clicks";
let clicks=JSON.parse(localStorage.getItem(KEY)||"[]"),cur=2;
const $=id=>document.getElementById(id);
TRACKS.forEach(o=>$("trk").add(new Option("track "+o.t,o.t)));
CLS.forEach(([n,c],i)=>{const b=document.createElement("button");b.textContent=(i+1)+"  "+n;b.style.borderLeft="10px solid "+c;
 b.onclick=()=>{cur=i;paintCls()};$("cls").appendChild(b)});
function paintCls(){[...$("cls").children].forEach((b,i)=>b.classList.toggle("on",i==cur))}
function save(){localStorage.setItem(KEY,JSON.stringify(clicks));draw()}
function trk(){return TRACKS.find(o=>o.t==$("trk").value)}
function load(){$("im").src="img/t"+trk().t+"_"+$("view").value+".jpg";draw()}
function zoom(){$("stage").style.transform="scale("+$("zoom").value+")"}
function draw(){
 document.querySelectorAll(".dot").forEach(d=>d.remove());
 clicks.filter(c=>c.track==trk().t).forEach(c=>{const d=document.createElement("div");d.className="dot";
  d.style.left=(c.px+.5)+"px";d.style.top=(c.line+.5)+"px";d.style.background=CLS.find(k=>k[0]==c.cls)[1];$("stage").appendChild(d)});
 $("count").textContent=clicks.length+" clicks total, "+clicks.filter(c=>c.track==trk().t).length+" on this track";
 $("list").innerHTML=clicks.slice(-30).reverse().map(c=>c.track+" L"+c.line+" P"+c.px+" "+c.cls).join("<br>");
}
$("im").onclick=e=>{const r=$("im").getBoundingClientRect(),s=+$("zoom").value;
 const px=Math.floor((e.clientX-r.left)/s),line=Math.floor((e.clientY-r.top)/s),T=trk();
 if(px<0||line<0||px>=T.W||line>=T.H)return;
 clicks.push({id:"t"+T.t+"-"+String(clicks.length+1).padStart(4,"0"),track:T.t,line,px,cls:CLS[cur][0],
  view:$("view").value,note:$("note").value,time:new Date().toISOString()});save()};
$("undo").onclick=()=>{clicks.pop();save()};
$("exp").onclick=()=>{const blob=new Blob([JSON.stringify({flight:"26-681-00",grid:"raw L1B swath (line, px), 0-based",
 labeller:"Hades",exported:new Date().toISOString(),clicks},null,1)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="hades_swath_clicks_"+new Date().toISOString().slice(0,10)+".json";a.click()};
document.onkeydown=e=>{if(e.target.tagName=="INPUT"&&e.target.type!="range")return;const k=+e.key;if(k>=1&&k<=CLS.length){cur=k-1;paintCls()}};
$("trk").onchange=load;$("view").onchange=load;$("zoom").oninput=zoom;paintCls();load();zoom();
</script></body></html>"""
open(f"{OUT}/index.html", "w", encoding="utf-8").write(html.replace("__TRACKS__", json.dumps(tracks)))
print("wrote", f"{OUT}/index.html")
