"""12/09 deck slide 10: 3D viewer of the 9 models (seed 42) - E5 1제곱 plus the slide-8 rows except
'노드 하나씩 옮기기'. Two panels side by side, pick any model for each; drag rotates both, wheel zooms,
hover shows node info. Node size/colour = mean |activity| on the test set, grey = dead node.
Models whose run has not finished yet are listed as '학습 중' and filled in when this script is run again.

    python make_multi_viewer.py [--out ../viewer/seRNN_3D_viewer.html]
"""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import glob
import json
from pathlib import Path

import numpy as np

HERE = _ROOT  # sernn/
SEED = 42
# (key, label, run-id pattern without seed, kind note, has real clusters)
MODELS = [
    ("e5", "거리 1제곱", "v2_24_obj_improve__E5_pairs", "정적", True),
    ("lstm", "LSTM", "v2_32_e5_arch__F1_E5_lstm", "기준 · 공간 없음", False),
    ("rnn", "일반 RNN", "v2_32_e5_arch__F2_E5_rnn_g0", "기준 · 거리 비용 없음", False),
    ("grid", "seRNN 격자 5×5×4", "v2_32_e5_arch__F3_E5_sernn_grid_d3", "정적 · 군집 = 위치로 나눈 4구역", True),
    ("p3", "거리 3제곱", "v2_27_e5_power__P3_E5_dist_pow3", "정적", True),
    ("tetra", "정사면체 + 좌표 학습", "v2_39_p3_dynamic__N1_tetra_position_p3", "동적 · 노드", True),
    ("cube", "정육면체 + 좌표 학습", "v2_39_p3_dynamic__N4_cube8_position_p3", "동적 · 노드", True),
    ("swap", "스왑", "v2_39_p3_dynamic__N3_vector_swap_p3", "동적 · 노드", True),
    ("final", "최종 (군집 합치기)", "v2_37_unified__U6_merge_only", "동적 · 군집", True),
]
ROWS = [("mean4", "4유형 평균"), ("descriptive_per_option", "서술"), ("explanatory_per_question", "설명"),
        ("predictive_per_question", "예측"), ("counterfactual_per_question", "반사실")]


def find(pat):
    a = sorted(glob.glob(str(HERE / "results" / "activity" / f"{pat}__s{SEED}__*.npz")))
    for f in a[::-1]:
        rid = Path(f).stem
        if (HERE / "results" / "runs" / f"{rid}.json").exists():
            return rid
    return None


def load(rid, clustered):
    a = np.load(HERE / "results" / "activity" / f"{rid}.npz")
    r = json.loads((HERE / "results" / "runs" / f"{rid}.json").read_text(encoding="utf-8"))
    act4, n = a["mean_abs"], a["n"].astype(float)
    act = act4.mean(0)                                  # same as the slide-10 images
    dead = act4.max(0) < 0.01
    top10 = float(np.sort(act)[::-1][:10].sum() / max(act.sum(), 1e-12))
    lab = a["regions"].astype(int)
    wf = HERE / "results" / "weights" / f"{rid}.pt"
    if clustered and wf.exists():                       # true clusters (merged ones for the final model)
        import torch
        sd = torch.load(wf, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) else sd
        if "core.lab_t" in sd:
            lab = sd["core.lab_t"].cpu().numpy().astype(int)
    lab = np.unique(lab, return_inverse=True)[1].reshape(-1)  # renumber 0..k-1
    out = {"rid": rid, "coords": np.round(a["coords"], 3).tolist(), "lab": lab.tolist(),
           "act": np.round(act, 5).tolist(), "dead": dead.astype(int).tolist(), "n_dead": int(dead.sum()),
           "top10": top10, "Q": (r.get("structure") or {}).get("Q"), "edges": [], "within": None,
           "clusters": [], "metrics": {k: r["metrics"]["test"].get(k) for k, _ in ROWS}}
    if "w_eff" in a.files:
        W = np.abs(a["w_eff"])
        off = ~np.eye(len(W), dtype=bool)
        if clustered:
            same = lab[:, None] == lab[None, :]
            out["within"] = float(W[off & same].sum() / W[off].sum())
        flow = W * act[:, None]
        np.fill_diagonal(flow, 0)
        idx = np.argsort(flow.ravel())[::-1][:160]
        out["edges"] = [[int(k // 100), int(k % 100), float(flow.ravel()[k])] for k in idx if flow.ravel()[k] > 0]
    if clustered:
        for c in sorted(set(lab.tolist())):
            m = lab == c
            out["clusters"].append({"c": c, "n": int(m.sum()), "dead": int((dead & m).sum()),
                                    "act": float(act[m].mean())})
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(HERE.parent / "viewer" / "seRNN_3D_viewer.html"))
ap.add_argument("--keys", default="e5,p3", help="models to include; exactly 2 = fixed left/right, no picker")
ap.add_argument("--eta", default="", help="text shown for models still training")
args = ap.parse_args()
KEYS = args.keys.split(",")
models = []
for key, label, pat, kind, clustered in sorted((m for m in MODELS if m[0] in KEYS), key=lambda m: KEYS.index(m[0])):
    rid = find(pat)
    m = load(rid, clustered) if rid else {"rid": None}
    m.update(key=key, label=label, kind=kind, clustered=clustered)
    models.append(m)
data = json.dumps({"models": models, "rows": ROWS, "seed": SEED, "fixed": len(models) == 2, "eta": args.eta}, ensure_ascii=False)

HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>seRNN 9개 모델 · 노드 활동 3D 뷰어</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#11131a;--panel:#181b23;--line:#2a2f3a;--ink:#e8ebf1;--muted:#8a93a6;--good:#7fd8a8;--sel:#3a4256}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:"Malgun Gothic","Apple SD Gothic Neo",sans-serif}
header{padding:18px 24px 6px}h1{font-size:20px;margin:0 0 4px}header p{margin:0;color:var(--muted);font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:12px 24px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;position:relative;min-width:0}
select{background:#0f1117;color:var(--ink);border:1px solid var(--line);border-radius:6px;font-size:16px;padding:5px 8px;font-family:inherit;max-width:100%}
.sub{color:var(--muted);font-size:13px;margin-top:6px;min-height:18px}.sub b{color:var(--ink)}
canvas{width:100%;height:430px;display:block;cursor:grab}canvas:active{cursor:grabbing}
.wait{height:430px;display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:15px}
.bars{display:flex;gap:6px;margin-top:6px;align-items:end;height:92px}
.bar{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%;font-size:11px;color:var(--muted)}
.bar i{display:block;width:70%;border-radius:3px 3px 0 0}.bar span{margin-top:3px}
.barlbl{font-size:12px;color:var(--muted);margin-top:8px}
.tip{position:fixed;pointer-events:none;background:#0b0d12ee;border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;display:none}
table{width:calc(100% - 48px);margin:6px 24px 10px;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);font-size:14px}
th,td{padding:8px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{font-weight:bold;color:var(--muted)}td.best{color:var(--good);font-weight:bold}
tr.row{cursor:pointer}tr.row:hover{background:#1f2330}tr.L td:first-child{box-shadow:inset 4px 0 0 #6fa8ff}tr.R td:first-child{box-shadow:inset 4px 0 0 #ffb86b}
tr.pending td{color:#5b6170}
.ctrl{padding:0 24px;color:var(--muted);font-size:13px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.legend{display:flex;align-items:center;gap:6px}.legend .grad{width:140px;height:10px;border-radius:5px}
.tag{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:middle}
footer{color:var(--muted);font-size:12px;padding:0 24px 20px;line-height:1.6}
</style></head><body>
<header><h1 id="ttl">seRNN 노드 배치와 활동 (시드 __SEED__)</h1>
<p>노드 크기·색 = 시험 데이터에서 잰 평균 활동 · 빈 원 = 꺼진 노드 · 끌기: 두 그림이 함께 회전 · 휠: 확대 · 노드에 올리면 정보 · 아래 표의 행을 누르면 오른쪽 그림이 바뀜 (Shift + 클릭: 왼쪽)</p></header>
<div class="ctrl"><label><input type="checkbox" id="edges"> 강한 연결 (상위 160개)</label>
<label><input type="checkbox" id="bycl"> 색을 군집으로</label>
<label><input type="checkbox" id="spin"> 자동 회전</label>
<span class="legend">활동 낮음 <span class="grad" id="grad"></span> 높음</span></div>
<div class="grid" id="grid"></div>
<table id="tbl"></table>
<footer>시험 영상 12500-14999, 시드 __SEED__. 꺼진 노드 = 네 질문 유형 모두에서 평균 |활동| 0.01 미만.
상위 10개 활동 비중 = 활동이 큰 노드 10개가 전체 활동에서 차지하는 몫(낮을수록 고르게 씀).
군집 안 연결 = 자기 연결을 뺀 연결 가중치 중 같은 군집 안에 있는 몫. 모듈성 Q는 학습 기록 값.
LSTM은 공간이 없어 격자 자리에 늘어놓기만 했고 연결 행렬이 없음. LSTM·일반 RNN은 군집을 나누지 않은 모델이라 군집 값이 없음. 격자의 군집은 노드 위치로 나눈 4구역(k-means). 최종 모델의 군집은 학습 중 합쳐진 뒤의 군집.</footer>
<div class="tip" id="tip"></div>
<script>
const D = __DATA__;
const M9=D.models, ready=M9.filter(m=>m.rid);
function turbo(x){x=Math.max(0,Math.min(1,x));const r=34.61+x*(1172.33-x*(10793.56-x*(33300.12-x*(38394.49-x*14825.05))));
const g=23.31+x*(557.33+x*(1225.33-x*(3574.96-x*(1073.77+x*707.56))));const b=27.2+x*(3211.1-x*(15327.97-x*(27814-x*(22569.18-x*6838.66))));
return `rgb(${Math.round(Math.max(0,Math.min(255,r)))},${Math.round(Math.max(0,Math.min(255,g)))},${Math.round(Math.max(0,Math.min(255,b)))})`}
const CL=['#6fa8ff','#ffb86b','#7fd8a8','#ff7a90','#c49bff','#ffe27a','#5fd3e0','#d6a77a'];
document.getElementById('grad').style.background=`linear-gradient(90deg,${[0,.25,.5,.75,1].map(x=>turbo(.15+.8*x)).join(',')})`;
const amax=Math.max(...ready.flatMap(m=>m.act));
const cmax=Math.max(...ready.flatMap(m=>m.clusters.map(c=>c.act)),1e-9);
let yaw=-0.663,pitch=0.35,zoom=1,spin=false,showEdges=false,byCl=false;
const pick=D.fixed?[0,1]:[M9.findIndex(m=>m.key==='e5'),(()=>{const i=M9.findIndex(m=>m.key==='p3'&&m.rid);return i>=0?i:M9.findIndex(m=>m.key==='final')})()];
const views=[];
for(let s=0;s<2;s++){
  const p=document.createElement('div');p.className='panel';
  p.innerHTML=`<select>${M9.map((m,i)=>`<option value="${i}">${m.label}${m.rid?'':' (학습 중)'}</option>`).join('')}</select>
  <div class="sub"></div><div class="body"></div><div class="barlbl"></div><div class="bars"></div>`;
  document.getElementById('grid').appendChild(p);
  const V={p,sel:p.querySelector('select'),proj:[]};
  if(D.fixed){V.sel.outerHTML=`<h2 style="font-size:18px;margin:2px 0">${M9[s].label}</h2>`}else V.sel.value=pick[s];V.sel.onchange=()=>{pick[s]=+V.sel.value;setup(s);table()};
  views.push(V);
}
function setup(s){
  const V=views[s],M=M9[pick[s]];V.M=M;if(!D.fixed)V.sel.value=pick[s];
  const sub=V.p.querySelector('.sub'),body=V.p.querySelector('.body'),bars=V.p.querySelector('.bars'),bl=V.p.querySelector('.barlbl');
  if(!M.rid){sub.innerHTML=`${M.kind}`;body.innerHTML=`<div class="wait">아직 학습 중${D.eta?' · '+D.eta:''} · 끝나면 자동으로 채워짐</div>`;bars.innerHTML='';bl.textContent='';V.cv=null;return}
  sub.innerHTML=`${M.kind} · 꺼진 노드 <b>${M.n_dead}개</b> · 상위 10개 노드가 활동의 <b>${Math.round(M.top10*100)}%</b> · 4유형 평균 <b>${(M.metrics.mean4*100).toFixed(1)}</b>`+(M.Q!=null?` · Q <b>${M.Q.toFixed(2)}</b>`:'');
  body.innerHTML='<canvas></canvas>';V.cv=body.querySelector('canvas');
  if(M.clusters.length){bl.textContent='군집별 평균 활동 (막대 위: 꺼진 노드 / 전체)';
    bars.innerHTML=M.clusters.map(c=>`<div class="bar"><span>${c.dead}/${c.n}</span><i style="height:${Math.max(2,70*c.act/cmax)}px;background:${byCl?CL[c.c%8]:turbo(.15+.8*Math.sqrt(c.act/amax))}"></i><span>군집 ${c.c+1}</span></div>`).join('')}
  else{bl.textContent='군집 없음 (나누지 않은 모델)';bars.innerHTML=''}
  const P=M.coords;V.cen=[0,1,2].map(k=>P.reduce((a,q)=>a+q[k],0)/P.length);
  V.ext=Math.max(...P.map(q=>Math.hypot(q[0]-V.cen[0],q[1]-V.cen[1],q[2]-V.cen[2])));
  bind(V);draw();
}
function draw(){
  views.forEach(V=>{
    if(!V.cv)return;const {cv,M,cen,ext}=V,dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
    if(cv.width!==W*dpr){cv.width=W*dpr;cv.height=H*dpr}
    const g=cv.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
    const sc=Math.min(W,H)*0.42/ext*zoom,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
    const pr=q=>{const x=q[0]-cen[0],y=q[1]-cen[1],z=q[2]-cen[2];const x1=cy*x-sy*y,y1=sy*x+cy*y;const y2=cp*y1-sp*z,z2=sp*y1+cp*z;return [W/2+sc*x1,H/2-sc*z2,y2]};
    const mn=[0,1,2].map(k=>Math.min(...M.coords.map(q=>q[k]))),mx=[0,1,2].map(k=>Math.max(...M.coords.map(q=>q[k])));
    const C=[];for(const a of [mn[0],mx[0]])for(const b of [mn[1],mx[1]])for(const c of [mn[2],mx[2]])C.push(pr([a,b,c]));
    g.strokeStyle='#2c3240';g.lineWidth=1;[[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]].forEach(([i,j])=>{g.beginPath();g.moveTo(C[i][0],C[i][1]);g.lineTo(C[j][0],C[j][1]);g.stroke()});
    V.proj=M.coords.map(pr);
    if(showEdges&&M.edges.length){const fm=Math.max(...M.edges.map(e=>e[2]));M.edges.forEach(([i,j,f])=>{const a=V.proj[i],b=V.proj[j];g.strokeStyle=`rgba(180,200,255,${0.08+0.5*f/fm})`;g.lineWidth=0.5+1.5*f/fm;g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke()})}
    const order=M.coords.map((_,i)=>i).sort((i,j)=>V.proj[i][2]-V.proj[j][2]);
    order.forEach(i=>{const [x,y]=V.proj[i],d=M.dead[i],a=M.act[i];const q=Math.sqrt(a/amax),r=d?3:3.5+9*q;
      g.beginPath();g.arc(x,y,r,0,7);
      if(d){g.strokeStyle='rgba(90,96,112,.8)';g.lineWidth=1;g.stroke();return}
      g.fillStyle=byCl&&M.clusters.length?CL[M.lab[i]%8]:turbo(.15+.8*q);g.globalAlpha=.95;g.fill();g.globalAlpha=1;
      g.strokeStyle='rgba(255,255,255,.85)';g.lineWidth=0.7;g.stroke()});
  });
}
let drag=null;
function bind(V){
  const cv=V.cv;
  cv.addEventListener('mousedown',e=>{drag=[e.clientX,e.clientY]});
  cv.addEventListener('wheel',e=>{e.preventDefault();zoom*=e.deltaY<0?1.1:1/1.1;zoom=Math.max(.4,Math.min(5,zoom));draw()},{passive:false});
  cv.addEventListener('mousemove',e=>{const tip=document.getElementById('tip');if(drag)return;
    const r=cv.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;let best=-1,bd=12;
    V.proj.forEach((p,i)=>{const d=Math.hypot(p[0]-mx,p[1]-my);if(d<bd){bd=d;best=i}});
    if(best<0){tip.style.display='none';return}
    const M=V.M;tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';
    tip.innerHTML=`노드 ${best}${M.clusters.length?' · 군집 '+(M.lab[best]+1):''}<br>평균 활동 ${M.act[best].toFixed(3)}${M.dead[best]?' · <b>꺼짐</b>':''}`});
  cv.addEventListener('mouseleave',()=>{document.getElementById('tip').style.display='none'});
}
window.addEventListener('mousemove',e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*0.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag[1])*0.008));drag=[e.clientX,e.clientY];draw()});
window.addEventListener('mouseup',()=>{drag=null});
window.addEventListener('resize',draw);
document.getElementById('edges').onchange=e=>{showEdges=e.target.checked;draw()};
document.getElementById('bycl').onchange=e=>{byCl=e.target.checked;setup(0);setup(1)};
document.getElementById('spin').onchange=e=>{spin=e.target.checked;if(spin)tick()};
function tick(){if(!spin)return;yaw+=0.006;draw();requestAnimationFrame(tick)}
function table(){
  const cols=[...D.rows.map(([k,l])=>[l,m=>m.metrics[k],v=>(v*100).toFixed(1),1]),
    ['꺼진 노드',m=>m.n_dead,v=>v+'개',-1],['상위 10개 활동 비중',m=>m.top10,v=>Math.round(v*100)+'%',-1],
    ['군집 안 연결',m=>m.within,v=>Math.round(v*100)+'%',1],['모듈성 Q',m=>m.Q,v=>v.toFixed(2),1]];
  let h='<tr><th>모델</th><th>종류</th>'+cols.map(c=>`<th>${c[0]}</th>`).join('')+'</tr>';
  const best=cols.map(([,f,,dir])=>{const v=ready.map(f).filter(x=>x!=null);return v.length?(dir>0?Math.max(...v):Math.min(...v)):null});
  M9.forEach((m,i)=>{const cls=['row',m.rid?'':'pending',pick[0]===i?'L':'',pick[1]===i?'R':''].join(' ');
    h+=`<tr class="${cls}" data-i="${i}"><td><span class="tag" style="background:${pick[0]===i?'#6fa8ff':pick[1]===i?'#ffb86b':'transparent'}"></span>${m.label}</td><td>${m.kind}</td>`+
      cols.map(([,f,fmt],ci)=>{if(!m.rid)return ci===0?'<td>학습 중</td>':'<td></td>';const v=f(m);return v==null?'<td>-</td>':`<td class="${v===best[ci]?'best':''}">${fmt(v)}</td>`}).join('')+'</tr>'});
  const t=document.getElementById('tbl');t.innerHTML=h;
  if(!D.fixed)t.querySelectorAll('tr.row').forEach(tr=>tr.onclick=e=>{const i=+tr.dataset.i,s=e.shiftKey?0:1;pick[s]=i;setup(s);table()});
}
if(D.fixed){document.getElementById('ttl').textContent='거리 비용 1제곱 → 3제곱: 잘 안 쓰이던 군집이 깨어남 (시드 '+D.seed+')';document.querySelector('header p').textContent='노드 크기·색 = 시험 데이터에서 잰 평균 활동 · 빈 원 = 꺼진 노드 · 끌기: 두 그림이 함께 회전 · 휠: 확대 · 노드에 올리면 정보'}
setup(0);setup(1);table();
</script></body></html>"""
Path(args.out).write_text(HTML.replace("__DATA__", data).replace("__SEED__", str(SEED)), encoding="utf-8")
print("wrote", args.out, "| ready:", ", ".join(m["key"] for m in models if m["rid"]),
      "| pending:", ", ".join(m["key"] for m in models if not m["rid"]))
