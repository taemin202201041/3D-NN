"""12/08 deck: side-by-side 3D viewer of two runs (E5 distance power 1 vs power 3), dark theme, drag to rotate
(both panels together), wheel to zoom, hover for node info. Node size and colour = mean |activity| on the test set,
grey = dead node (max over the 4 question types < 0.01). Per-cluster activity bars under each panel.

    python make_power_viewer.py --a <run_id> --b <run_id> [--la "E5 · 거리 1제곱"] [--lb "P3 · 거리 3제곱"]
           [--out ../seRNN_E5_1vs3_viewer.html]

Needs results/activity/<run_id>.npz and results/runs/<run_id>.json for both runs."""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
from pathlib import Path

import numpy as np

HERE = _ROOT  # sernn/
TYPES = ["서술", "설명", "예측", "반사실"]
ROWS = [("mean4", "4유형 평균", "pct"), ("descriptive_per_option", "서술", "pct"), ("desc_count", "개수", "pct"),
        ("desc_exist", "존재", "pct"), ("desc_query_color", "색", "pct"), ("desc_query_shape", "모양", "pct"),
        ("desc_query_material", "재질", "pct"), ("explanatory_per_question", "설명", "pct"),
        ("predictive_per_question", "예측", "pct"), ("counterfactual_per_question", "반사실", "pct")]


def load(rid):
    a = np.load(HERE / "results" / "activity" / f"{rid}.npz")
    r = json.loads((HERE / "results" / "runs" / f"{rid}.json").read_text(encoding="utf-8"))
    act4, n = a["mean_abs"], a["n"].astype(float)
    act = (act4 * n[:, None]).sum(0) / n.sum()
    dead = act4.max(0) < 0.01
    W = np.abs(a["w_eff"])
    alive = ~dead
    Wa = W[np.ix_(alive, alive)]
    self_share = float(np.trace(Wa) / max(Wa.sum(), 1e-12))
    top10 = float(np.sort(act)[::-1][:10].sum() / max(act.sum(), 1e-12))
    lab = a["regions"].astype(int)
    clusters = []
    for c in sorted(set(lab.tolist())):
        m = lab == c
        clusters.append({"c": c, "n": int(m.sum()), "dead": int((dead & m).sum()), "act": float(act[m].mean())})
    flow = W * act[:, None]
    np.fill_diagonal(flow, 0)
    idx = np.argsort(flow.ravel())[::-1][:160]
    edges = [[int(k // 100), int(k % 100), float(flow.ravel()[k])] for k in idx if flow.ravel()[k] > 0]
    t = r["metrics"]["test"]
    return {"coords": np.round(a["coords"], 3).tolist(), "lab": lab.tolist(), "act": np.round(act, 5).tolist(),
            "dead": dead.astype(int).tolist(), "clusters": clusters, "edges": edges,
            "metrics": {k: t.get(k) for k, _, _ in ROWS},
            "n_dead": int(dead.sum()), "self_share": self_share, "top10": top10,
            "Q": (r.get("structure") or {}).get("Q"), "seed": rid.split("__s")[-1].split("__")[0]}


ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--la", default="E5 · 거리 1제곱"); ap.add_argument("--lb", default="P3 · 거리 3제곱")
ap.add_argument("--out", default=str(HERE.parent / "seRNN_E5_1vs3_viewer.html"))
args = ap.parse_args()
A, B = load(args.a), load(args.b)
A["label"], B["label"] = args.la, args.lb
data = json.dumps({"models": [A, B], "rows": ROWS}, ensure_ascii=False)

HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>거리 1제곱 vs 3제곱 · 노드 활동</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#11131a;--panel:#181b23;--line:#2a2f3a;--ink:#e8ebf1;--muted:#8a93a6;--good:#7fd8a8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif}
header{padding:18px 24px 6px}h1{font-size:20px;margin:0 0 4px}header p{margin:0;color:var(--muted);font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:12px 24px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;position:relative}
.panel h2{font-size:17px;margin:0}.sub{color:var(--muted);font-size:13px;margin-top:3px}.sub b{color:var(--ink)}
canvas{width:100%;height:430px;display:block;cursor:grab}canvas:active{cursor:grabbing}
.bars{display:grid;grid-template-columns:repeat(8,1fr);gap:6px;margin-top:6px;align-items:end;height:92px}
.bar{display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%;font-size:11px;color:var(--muted)}
.bar i{display:block;width:70%;border-radius:3px 3px 0 0}.bar span{margin-top:3px}
.barlbl{font-size:12px;color:var(--muted);margin-top:8px}
.tip{position:fixed;pointer-events:none;background:#0b0d12ee;border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;display:none}
table{width:calc(100% - 48px);margin:6px 24px 10px;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:14px}
th,td{padding:9px 16px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
th{font-weight:bold}td.best{color:var(--good);font-weight:bold}
.ctrl{padding:0 24px;color:var(--muted);font-size:13px;display:flex;gap:18px;align-items:center}
.legend{display:flex;align-items:center;gap:6px}.legend .grad{width:140px;height:10px;border-radius:5px}
footer{color:var(--muted);font-size:12px;padding:0 24px 20px}
</style></head><body>
<header><h1>거리 비용 1제곱 → 3제곱: 잘 안 쓰이던 군집이 깨어남</h1>
<p>노드 크기·색 = 시험 데이터에서 잰 평균 활동 · 회색 = 꺼진 노드 · 끌기: 두 그림이 함께 회전 · 휠: 확대 · 노드에 올리면 정보</p></header>
<div class="ctrl"><label><input type="checkbox" id="edges"> 강한 연결 (상위 160개)</label>
<label><input type="checkbox" id="spin"> 자동 회전</label>
<span class="legend">활동 낮음 <span class="grad" id="grad"></span> 높음</span></div>
<div class="grid" id="grid"></div>
<table id="tbl"></table>
<footer>시험 영상 12500-14999. 꺼진 노드 = 네 질문 유형 모두에서 평균 |활동| 0.01 미만. 자기연결 비중 = 살아 있는 노드 사이 연결 가중치 중 자기 자신으로 가는 몫. 상위 10개 노드의 활동 비중 = 활동이 큰 노드 10개가 전체 활동에서 차지하는 몫. 모듈성 Q는 학습 기록 값.</footer>
<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
function turbo(x){x=Math.max(0,Math.min(1,x));const r=34.61+x*(1172.33-x*(10793.56-x*(33300.12-x*(38394.49-x*14825.05))));
const g=23.31+x*(557.33+x*(1225.33-x*(3574.96-x*(1073.77+x*707.56))));const b=27.2+x*(3211.1-x*(15327.97-x*(27814-x*(22569.18-x*6838.66))));
return `rgb(${Math.round(Math.max(0,Math.min(255,r)))},${Math.round(Math.max(0,Math.min(255,g)))},${Math.round(Math.max(0,Math.min(255,b)))})`}
document.getElementById('grad').style.background=`linear-gradient(90deg,${[0,.25,.5,.75,1].map(turbo).join(',')})`;
const amax=Math.max(...D.models.flatMap(m=>m.act));
let yaw=-0.75,pitch=0.45,zoom=1,spin=false,showEdges=false;
const views=[];
D.models.forEach((M,mi)=>{
  const p=document.createElement('div');p.className='panel';
  p.innerHTML=`<h2>${M.label}</h2><div class="sub">꺼진 노드 <b>${M.n_dead}개</b> · 4유형 평균 <b>${(M.metrics.mean4*100).toFixed(1)}</b> · 시드 ${M.seed}</div>
  <canvas></canvas><div class="barlbl">군집별 평균 활동 (막대 위: 꺼진 노드 / 전체)</div><div class="bars"></div>`;
  document.getElementById('grid').appendChild(p);
  const cv=p.querySelector('canvas'),bars=p.querySelector('.bars');
  const cmax=Math.max(...D.models.flatMap(m=>m.clusters.map(c=>c.act)));
  bars.innerHTML=M.clusters.map(c=>`<div class="bar"><span>${c.dead}/${c.n}</span><i style="height:${Math.max(2,70*c.act/cmax)}px;background:${turbo(c.act/amax)}"></i><span>군집 ${c.c+1}</span></div>`).join('');
  const P=M.coords, cen=[0,1,2].map(k=>P.reduce((s,q)=>s+q[k],0)/P.length);
  const ext=Math.max(...P.map(q=>Math.hypot(q[0]-cen[0],q[1]-cen[1],q[2]-cen[2])));
  views.push({M,cv,cen,ext,proj:[]});
});
function draw(){
  views.forEach(V=>{
    const {cv,M,cen,ext}=V,dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
    if(cv.width!==W*dpr){cv.width=W*dpr;cv.height=H*dpr}
    const g=cv.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
    const s=Math.min(W,H)*0.42/ext*zoom,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
    const pr=q=>{const x=q[0]-cen[0],y=q[1]-cen[1],z=q[2]-cen[2];const x1=cy*x-sy*y,y1=sy*x+cy*y;const y2=cp*y1-sp*z,z2=sp*y1+cp*z;
      return [W/2+s*x1,H/2-s*z2,y2]};
    // box
    const mn=[0,1,2].map(k=>Math.min(...M.coords.map(q=>q[k]))),mx=[0,1,2].map(k=>Math.max(...M.coords.map(q=>q[k])));
    const C=[];for(const a of [mn[0],mx[0]])for(const b of [mn[1],mx[1]])for(const c of [mn[2],mx[2]])C.push(pr([a,b,c]));
    g.strokeStyle='#2c3240';g.lineWidth=1;[[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]].forEach(([i,j])=>{g.beginPath();g.moveTo(C[i][0],C[i][1]);g.lineTo(C[j][0],C[j][1]);g.stroke()});
    V.proj=M.coords.map(pr);
    if(showEdges){const fm=Math.max(...M.edges.map(e=>e[2]));M.edges.forEach(([i,j,f])=>{const a=V.proj[i],b=V.proj[j];g.strokeStyle=`rgba(180,200,255,${0.08+0.5*f/fm})`;g.lineWidth=0.5+1.5*f/fm;g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke()})}
    const order=M.coords.map((_,i)=>i).sort((i,j)=>V.proj[i][2]-V.proj[j][2]);
    order.forEach(i=>{const [x,y]=V.proj[i],d=M.dead[i],a=M.act[i];const r=d?3.2:3.5+11*Math.sqrt(a/amax);
      g.beginPath();g.arc(x,y,r,0,7);g.fillStyle=d?'#5b6170':turbo(a/amax);g.globalAlpha=d?0.75:0.9;g.fill();g.globalAlpha=1;
      if(!d){g.strokeStyle='rgba(0,0,0,.35)';g.lineWidth=0.8;g.stroke()}});
  });
}
let drag=null;
views.forEach((V,vi)=>{
  V.cv.addEventListener('mousedown',e=>{drag=[e.clientX,e.clientY]});
  V.cv.addEventListener('wheel',e=>{e.preventDefault();zoom*=e.deltaY<0?1.1:1/1.1;zoom=Math.max(.4,Math.min(5,zoom));draw()},{passive:false});
  V.cv.addEventListener('mousemove',e=>{const tip=document.getElementById('tip');if(drag)return;
    const r=V.cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;let best=-1,bd=12;
    V.proj.forEach((p,i)=>{const d=Math.hypot(p[0]-mx,p[1]-my);if(d<bd){bd=d;best=i}});
    if(best<0){tip.style.display='none';return}
    const M=V.M;tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';
    tip.innerHTML=`노드 ${best} · 군집 ${M.lab[best]+1}<br>평균 활동 ${M.act[best].toFixed(3)}${M.dead[best]?' · <b>꺼짐</b>':''}`});
  V.cv.addEventListener('mouseleave',()=>{document.getElementById('tip').style.display='none'});
});
window.addEventListener('mousemove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*0.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*0.008));drag=[e.clientX,e.clientY];draw()});
window.addEventListener('mouseup',()=>{drag=null});
window.addEventListener('resize',draw);
document.getElementById('edges').onchange=e=>{showEdges=e.target.checked;draw()};
document.getElementById('spin').onchange=e=>{spin=e.target.checked;if(spin)tick()};
function tick(){if(!spin)return;yaw+=0.006;draw();requestAnimationFrame(tick)}
// table
const [A,B]=D.models;const pct=v=>v==null?'-':v.toFixed(3);
let h=`<tr><th>지표</th><th>${A.label}</th><th>${B.label}</th></tr>`;
D.rows.forEach(([k,l])=>{const a=A.metrics[k],b=B.metrics[k];h+=`<tr><td>${l}</td><td class="${a>b?'best':''}">${pct(a)}</td><td class="${b>a?'best':''}">${pct(b)}</td></tr>`});
const extra=[['꺼진 노드',A.n_dead+'개',B.n_dead+'개',A.n_dead<B.n_dead?0:1],['자기연결 비중',Math.round(A.self_share*100)+'%',Math.round(B.self_share*100)+'%',-1],
 ['상위 10개 노드의 활동 비중',Math.round(A.top10*100)+'%',Math.round(B.top10*100)+'%',A.top10<B.top10?0:1],['모듈성 Q',A.Q==null?'-':A.Q.toFixed(2),B.Q==null?'-':B.Q.toFixed(2),(A.Q||0)>(B.Q||0)?0:1]];
extra.forEach(([l,a,b,w])=>{h+=`<tr><td>${l}</td><td class="${w===0?'best':''}">${a}</td><td class="${w===1?'best':''}">${b}</td></tr>`});
document.getElementById('tbl').innerHTML=h;
draw();
</script></body></html>"""
Path(args.out).write_text(HTML.replace("__DATA__", data), encoding="utf-8")
print("wrote", args.out, "dead", A["n_dead"], B["n_dead"])
