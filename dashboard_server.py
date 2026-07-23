"""
EEG Recording Dashboard — Local HTTP server

Serves the dashboard HTML and exposes data/metadata/ JSON files
so the browser can read them without CORS issues.

Usage:
    python dashboard_server.py          # opens on http://localhost:8765
    python dashboard_server.py --port 9000

Then open http://localhost:8765 in your browser.
The page auto-refreshes every 15 seconds, or click Refresh manually.
"""

import argparse
import http.server
import json
import os
import shutil
import socketserver
import sys
import threading
import webbrowser
from pathlib import Path

# ---------------------------------------------------------------------------
# Inline dashboard HTML (self-contained, no external files needed)
# ---------------------------------------------------------------------------

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Stimulus Recording Progress</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Inter:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:#0f1117;--bg2:#161b25;--bg3:#1e2535;
    --border:rgba(255,255,255,.08);--border2:rgba(255,255,255,.14);
    --text:#e8eaf0;--muted:#8891a8;--hint:#4e5670;
    --green:#4ade80;--green-bg:#0d2e1a;--green-bd:#166534;
    --teal:#2dd4bf;--teal-bg:#0a2724;
    --amber:#fbbf24;--amber-bg:#2a1e06;
    --blue:#60a5fa;--blue-bg:#0a1929;
    --pink:#f472b6;--pink-bg:#2a0a1a;
    --mono:'JetBrains Mono',monospace;--sans:'Inter',sans-serif;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:var(--sans);min-height:100vh;padding:2rem}
  .shell{max-width:1100px;margin:0 auto;display:flex;flex-direction:column;gap:1.5rem}
  .topbar{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem}
  .topbar-title{font-family:var(--mono);font-size:13px;color:var(--muted);letter-spacing:.05em;display:flex;align-items:center;gap:8px}
  .topbar-title strong{color:var(--text);font-weight:500}
  .topbar-right{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  .pill{font-family:var(--mono);font-size:10px;padding:3px 9px;border-radius:4px;background:var(--bg3);border:0.5px solid var(--border2);color:var(--muted)}
  .pill.live{border-color:var(--green);color:var(--green);background:var(--green-bg)}
  .pill.session-active{border-color:var(--amber);color:var(--amber);background:var(--amber-bg);animation:blink 2s ease-in-out infinite}
  @keyframes blink{0%,100%{opacity:1}50%{opacity:.55}}
  .btn{font-family:var(--mono);font-size:11px;background:var(--bg3);border:0.5px solid var(--border2);color:var(--muted);padding:5px 12px;border-radius:6px;cursor:pointer;display:flex;align-items:center;gap:5px}
  .btn:hover{background:var(--bg2);color:var(--text)}
  .btn.csv{border-color:var(--teal);color:var(--teal)}
  .btn.csv:hover{background:var(--teal-bg)}
  .stats-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
  .stat{background:var(--bg2);border:0.5px solid var(--border);border-radius:10px;padding:16px 18px}
  .stat-lbl{font-family:var(--mono);font-size:10px;color:var(--hint);text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px}
  .stat-val{font-family:var(--mono);font-size:28px;font-weight:500;line-height:1;color:var(--text)}
  .stat-val span{font-size:14px;color:var(--muted)}
  .stat-sub{font-family:var(--mono);font-size:10px;color:var(--hint);margin-top:5px}
  .panel{background:var(--bg2);border:0.5px solid var(--border);border-radius:12px;padding:1.125rem 1.25rem}
  .sec-title{font-family:var(--mono);font-size:10px;color:var(--hint);text-transform:uppercase;letter-spacing:.08em;margin-bottom:14px;display:flex;align-items:center;justify-content:space-between}
  /* Active banner */
  .active-banner{background:var(--amber-bg);border:0.5px solid var(--amber);border-radius:10px;padding:12px 18px;display:flex;align-items:center;gap:12px}
  .active-dot{width:8px;height:8px;border-radius:50%;background:var(--amber);flex-shrink:0;animation:blink 1.5s ease-in-out infinite}
  .active-text{font-family:var(--mono);font-size:11px;color:var(--amber)}
  .active-text strong{color:var(--text)}
  .active-ago{font-family:var(--mono);font-size:10px;color:var(--hint);margin-left:auto;white-space:nowrap}
  /* Matrix */
  .mx-grid{display:grid;grid-template-columns:64px repeat(6,1fr);gap:3px}
  .mx-head{font-family:var(--mono);font-size:9px;color:var(--hint);text-align:center;padding:4px 1px}
  .mx-ses-label{font-family:var(--mono);font-size:11px;color:var(--muted);display:flex;align-items:center}
  .mx-cell{border-radius:6px;min-height:52px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:3px;border:0.5px solid var(--border);background:var(--bg3)}
  .mx-cell.n1{background:var(--teal-bg);border-color:var(--teal)}
  .mx-cell.n2{background:#0d2e1a;border-color:var(--green)}
  .mx-n{font-family:var(--mono);font-size:18px;font-weight:500;color:var(--hint)}
  .mx-cell.n1 .mx-n{color:var(--teal)}
  .mx-cell.n2 .mx-n{color:var(--green)}
  .mx-spk{font-family:var(--mono);font-size:8px;color:var(--muted);max-width:56px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  /* Heatmap */
  .hm-header{display:grid;gap:3px;margin-bottom:3px}
  .hm-row{display:grid;gap:3px;align-items:center}
  .hm-lbl{font-family:var(--mono);font-size:10px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .hm-txt-lbl{font-family:var(--mono);font-size:9px;color:var(--hint);text-align:center}
  .hm-cell{height:26px;border-radius:4px;border:0.5px solid transparent;display:flex;align-items:center;justify-content:center}
  .hm-done{background:var(--green-bg);border-color:var(--green-bd)}
  .hm-pending{background:var(--bg3);border-color:var(--border)}
  .hm-na{background:transparent}
  .hm-dot{width:6px;height:6px;border-radius:50%;background:var(--green)}
  /* Avg duration per text table */
  .tdur-table{width:100%;border-collapse:collapse}
  .tdur-table th{font-family:var(--mono);font-size:9px;color:var(--hint);text-transform:uppercase;letter-spacing:.06em;padding:4px 8px;text-align:left;border-bottom:0.5px solid var(--border)}
  .tdur-table td{font-family:var(--mono);font-size:10px;padding:6px 8px;border-bottom:0.5px solid var(--border)}
  .tdur-table tr:last-child td{border-bottom:none}
  .tdur-table .c-id{color:var(--muted)}
  .tdur-table .c-fr{color:var(--teal)}
  .tdur-table .c-be{color:var(--amber)}
  .tdur-table .c-for{color:var(--blue)}
  .tdur-table .c-pos{color:var(--green)}
  .tdur-table .c-neg{color:var(--pink)}
  .tdur-table .c-neu{color:var(--hint)}
  .badge-fr{display:inline-block;font-family:var(--mono);font-size:8px;padding:1px 5px;border-radius:3px;background:var(--teal-bg);border:0.5px solid var(--teal);color:var(--teal)}
  .badge-be{display:inline-block;font-family:var(--mono);font-size:8px;padding:1px 5px;border-radius:3px;background:var(--amber-bg);border:0.5px solid var(--amber);color:var(--amber)}
  .badge-for{display:inline-block;font-family:var(--mono);font-size:8px;padding:1px 5px;border-radius:3px;background:var(--blue-bg);border:0.5px solid var(--blue);color:var(--blue)}
  .mbar{display:flex;align-items:center;gap:4px}
  .mbar-track{flex:1;height:4px;background:var(--bg3);border-radius:2px;overflow:hidden;min-width:36px}
  .mbar-fr{height:100%;border-radius:2px;background:var(--teal)}
  .mbar-be{height:100%;border-radius:2px;background:var(--amber)}
  .mbar-for{height:100%;border-radius:2px;background:var(--blue)}
  /* Duration bars */
  .dur-list{display:flex;flex-direction:column;gap:7px}
  .dur-row{display:flex;align-items:center;gap:8px}
  .dur-id{font-family:var(--mono);font-size:10px;color:var(--muted);width:50px;flex-shrink:0}
  .dur-txt{font-family:var(--mono);font-size:9px;color:var(--hint);width:38px;flex-shrink:0}
  .dur-bar-wrap{flex:1;height:5px;background:var(--bg3);border-radius:3px;overflow:hidden}
  .dur-bar{height:100%;border-radius:3px}
  .dur-val{font-family:var(--mono);font-size:10px;color:var(--hint);width:38px;text-align:right;flex-shrink:0}
  /* Speaker list */
  .spk-list{display:flex;flex-direction:column;gap:5px}
  .spk-row{display:flex;align-items:center;gap:8px;padding:7px 10px;border-radius:8px;background:var(--bg3)}
  .spk-num{font-family:var(--mono);font-size:11px;font-weight:500;color:var(--text);width:48px;flex-shrink:0}
  .spk-ses{font-family:var(--mono);font-size:10px;color:var(--hint);width:36px;flex-shrink:0}
  .tag{font-family:var(--mono);font-size:9px;padding:2px 7px;border-radius:4px}
  .tag-m{background:var(--blue-bg);color:var(--blue);border:0.5px solid var(--blue)}
  .tag-f{background:var(--pink-bg);color:var(--pink);border:0.5px solid var(--pink)}
  .tag-fr{background:var(--teal-bg);color:var(--teal);border:0.5px solid var(--teal)}
  .tag-be{background:var(--amber-bg);color:var(--amber);border:0.5px solid var(--amber)}
  .tag-for{background:var(--blue-bg);color:var(--blue);border:0.5px solid var(--blue)}
  .spk-dur{font-family:var(--mono);font-size:10px;color:var(--muted)}
  .spk-cnt{font-family:var(--mono);font-size:10px;color:var(--hint);margin-left:auto;white-space:nowrap}
  /* Progress bar */
  .prog-wrap{height:5px;background:var(--bg3);border-radius:3px;overflow:hidden;margin-top:8px}
  .prog-fill{height:100%;border-radius:3px}
  .two-col{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
  .no-data{text-align:center;padding:2.5rem 1rem;color:var(--hint);font-family:var(--mono);font-size:12px;line-height:1.8}
  .timestamp{font-family:var(--mono);font-size:10px;color:var(--hint)}
  @media(max-width:680px){.two-col{grid-template-columns:1fr}body{padding:1rem}}
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="topbar-title">&#9673; <strong>Phonolyze</strong> &mdash; recording progress</div>
    <div class="topbar-right">
      <span class="pill live" id="live-pill">&#9679; live</span>
      <span id="session-pill"></span>
      <span class="timestamp" id="last-update"></span>
      <button class="btn csv" onclick="exportCSV()">&#8659; CSV</button>
      <button class="btn" onclick="loadData()">&#8635; refresh</button>
    </div>
  </div>
  <div id="content"><div class="no-data">Loading metadata files&hellip;</div></div>
</div>
<script>
const SESSION_MAPPING = {
  1:['TXT_001','TXT_007','TXT_010','TXT_015'],
  2:['TXT_002','TXT_005','TXT_009','TXT_014'],
  3:['TXT_003','TXT_006','TXT_012','TXT_016'],
  4:['TXT_004','TXT_008','TXT_011','TXT_013'],
};
const SLOT_KEYS=['M-fr','M-be','M-for','F-fr','F-be','F-for'];
const SLOT_LABEL={'M-fr':'M FR','M-be':'M BE','M-for':'M FOR','F-fr':'F FR','F-be':'F BE','F-for':'F FOR'};
const ALL_TEXTS=[...new Set(Object.values(SESSION_MAPPING).flat())].sort();
let _utts=[];

// Accent categorization: raw 'region' value (from speaker_registry.json) -> 'fr' | 'be' | 'for'
function accentCat(region){
  const r=(region||'').toString().trim().toLowerCase();
  if(r==='france')return 'fr';
  if(r==='belgium')return 'be';
  return 'for';
}
const ACCENT_LABEL={fr:'Français',be:'Belge',for:'Foreign'};

function slotKey(g,region){return g+'-'+accentCat(region)}
function fmt(s){const m=Math.floor(s/60),sec=Math.round(s%60);return `${m}m${sec<10?'0'+sec:sec}s`}

// ── CSV export ───────────────────────────────────────────────────────────────
function exportCSV(){
  if(!_utts.length){alert('No data to export.');return}
  const cols=['utterance_id','speaker_id','text_id','session_id','gender','accent',
              'duration_seconds','sample_rate','bit_depth','channels','recording_timestamp'];
  const rows=[cols.join(',')];
  _utts.forEach(u=>{
    rows.push(cols.map(c=>{
      const v=u[c]??'';
      return String(v).includes(',')?`"${v}"`:v;
    }).join(','));
  });
  const blob=new Blob([rows.join('\n')],{type:'text/csv'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download='phonolyze_'+new Date().toISOString().slice(0,10)+'.csv';
  a.click();
}

// ── Load data ────────────────────────────────────────────────────────────────
async function loadData(){
  try{
    const index=await fetch('/api/metadata').then(r=>{if(!r.ok)throw 0;return r.json()});
    const uttFiles=index.filter(f=>f!=='speaker_registry.json');
    const [utterances,registry]=await Promise.all([
      Promise.all(uttFiles.map(f=>fetch('/data/metadata/'+f).then(r=>r.json()).catch(()=>null)))
        .then(a=>a.filter(Boolean)),
      fetch('/data/metadata/speaker_registry.json').then(r=>r.json()).catch(()=>({}))
    ]);
    _utts=utterances;
    render(utterances,registry);
    document.getElementById('last-update').textContent='updated '+new Date().toLocaleTimeString();
    document.getElementById('live-pill').className='pill live';
  }catch(e){
    document.getElementById('content').innerHTML=
      '<div class="no-data">Could not reach /api/metadata.<br>Make sure dashboard_server.py is running from your project root.<br><small style="color:#2a3050">python dashboard_server.py</small></div>';
    document.getElementById('live-pill').className='pill';
  }
}

// ── Render ───────────────────────────────────────────────────────────────────
function render(utterances,registry){
  // Region lookup — always from speaker_registry.json, cross-referenced by speaker_id
  function regionOf(speakerId){
    return (registry[speakerId]&&registry[speakerId].region)||'';
  }

  // Speaker map — seed from registry first
  const spkMap={};
  Object.entries(registry).forEach(([id,reg])=>{
    spkMap[id]={id,gender:reg.gender,region:reg.region,session_id:reg.session_id,
                texts:new Set(),totalDur:0,lastTs:null};
  });
  utterances.forEach(u=>{
    if(!u.speaker_id)return;
    if(!spkMap[u.speaker_id])
      spkMap[u.speaker_id]={id:u.speaker_id,gender:u.gender,region:regionOf(u.speaker_id),
        session_id:u.session_id,texts:new Set(),totalDur:0,lastTs:null};
    spkMap[u.speaker_id].texts.add(u.text_id);
    spkMap[u.speaker_id].totalDur+=(u.duration_seconds||0);
    if(u.recording_timestamp&&(!spkMap[u.speaker_id].lastTs||u.recording_timestamp>spkMap[u.speaker_id].lastTs))
      spkMap[u.speaker_id].lastTs=u.recording_timestamp;
  });
  const speakers=Object.values(spkMap).sort((a,b)=>a.id.localeCompare(b.id));

  // Active session — most recent speaker within last 2h
  let activeSpk=null,latestTs=null;
  speakers.forEach(sp=>{
    if(sp.lastTs&&(!latestTs||sp.lastTs>latestTs)){latestTs=sp.lastTs;activeSpk=sp;}
  });
  const isRecent=latestTs&&(Date.now()-new Date(latestTs).getTime())<2*3600*1000;
  const sessionPill=document.getElementById('session-pill');
  if(activeSpk&&isRecent){
    const ago=Math.round((Date.now()-new Date(latestTs).getTime())/60000);
    sessionPill.innerHTML=`<span class="pill session-active">&#9679; ${activeSpk.id.replace('SPK_','#')} &mdash; ${activeSpk.session_id} &mdash; ${ago}min ago</span>`;
  }else{sessionPill.innerHTML='';}

  // Matrix
  const matrix={};
  for(let s=1;s<=4;s++){matrix[s]={};SLOT_KEYS.forEach(k=>matrix[s][k]=[])}
  const seen=new Set();
  utterances.forEach(u=>{
    if(!u.speaker_id||!u.session_id)return;
    const m=u.session_id.match(/ses-0?(\d)/);if(!m)return;
    const ses=parseInt(m[1]);if(ses<1||ses>4)return;
    const k=slotKey(u.gender,regionOf(u.speaker_id));
    const uid=u.speaker_id+'|'+ses+'|'+k;
    if(!seen.has(uid)&&matrix[ses][k]){seen.add(uid);matrix[ses][k].push(u.speaker_id);}
  });

  // heatmap recmap
  const recMap={};
  utterances.forEach(u=>{if(u.speaker_id&&u.text_id)recMap[u.speaker_id+'|'+u.text_id]=u;});

  // Stats
  const totalRec=Object.keys(recMap).length;
  const totalSlts=24;
  const filledSlt=SLOT_KEYS.reduce((acc,k)=>acc+[1,2,3,4].filter(s=>matrix[s][k].length>0).length,0);
  const allDurs=utterances.map(u=>u.duration_seconds||0).filter(d=>d>0);
  const avgDur=allDurs.length?allDurs.reduce((a,b)=>a+b,0)/allDurs.length:0;
  const maxDur=Math.max(...allDurs,1);
  const numSpeakers=speakers.length;

  // Avg duration per text, per accent category (fr / be / for)
  const txtDurMap={};
  utterances.forEach(u=>{
    if(!u.text_id||!(u.duration_seconds>0))return;
    if(!txtDurMap[u.text_id])txtDurMap[u.text_id]={fr:[],be:[],for:[]};
    txtDurMap[u.text_id][accentCat(regionOf(u.speaker_id))].push(u.duration_seconds);
  });
  const avg=arr=>arr.length?arr.reduce((a,b)=>a+b,0)/arr.length:null;
  const txtRows=ALL_TEXTS.map(tid=>{
    const d=txtDurMap[tid]||{fr:[],be:[],for:[]};
    return{tid,frAvg:avg(d.fr),beAvg:avg(d.be),forAvg:avg(d.for),nFr:d.fr.length,nBe:d.be.length,nFor:d.for.length};
  }).filter(r=>r.frAvg!==null||r.beAvg!==null||r.forAvg!==null);
  const maxTxtDur=Math.max(...txtRows.flatMap(r=>[r.frAvg||0,r.beAvg||0,r.forAvg||0]),1);

  const recList=Object.values(recMap).sort((a,b)=>(b.duration_seconds||0)-(a.duration_seconds||0)).slice(0,20);
  function spkTexts(sp){
    const m=(sp.session_id||'').match(/ses-0?(\d)/);
    if(!m)return new Set();
    return new Set(SESSION_MAPPING[parseInt(m[1])]||[]);
  }

  const html=`
    ${activeSpk&&isRecent?`
    <div class="active-banner">
      <div class="active-dot"></div>
      <div class="active-text">Session en cours &mdash; <strong>${activeSpk.id}</strong> &middot; <strong>${activeSpk.session_id}</strong> &middot; ${activeSpk.texts.size}/4 textes</div>
      <div class="active-ago">dernière rec. ${Math.round((Date.now()-new Date(latestTs).getTime())/60000)}min ago</div>
    </div>`:''}

    <div class="stats-row">
      <div class="stat"><div class="stat-lbl">speakers</div><div class="stat-val">${numSpeakers}</div>
        <div class="stat-sub">${speakers.filter(s=>s.gender==='M').length} M &middot; ${speakers.filter(s=>s.gender==='F').length} F</div></div>
      <div class="stat"><div class="stat-lbl">recordings</div><div class="stat-val">${totalRec}</div>
        <div class="stat-sub">of ${numSpeakers*4} expected</div>
        <div class="prog-wrap"><div class="prog-fill" style="width:${numSpeakers>0?Math.min(100,Math.round(totalRec/(numSpeakers*4)*100)):0}%;background:var(--teal)"></div></div></div>
      <div class="stat"><div class="stat-lbl">slots filled</div><div class="stat-val">${filledSlt}<span>/${totalSlts}</span></div>
        <div class="stat-sub">${Math.round(filledSlt/totalSlts*100)}% of matrix</div>
        <div class="prog-wrap"><div class="prog-fill" style="width:${Math.round(filledSlt/totalSlts*100)}%;background:var(--green)"></div></div></div>
      <div class="stat"><div class="stat-lbl">avg duration</div>
        <div class="stat-val">${Math.floor(avgDur/60)}<span>m</span>${Math.round(avgDur%60)}<span>s</span></div>
        <div class="stat-sub">per recording</div></div>
    </div>

    <div class="panel">
      <div class="sec-title">session &times; slot matrix — speakers per cell</div>
      <div class="mx-grid">
        <div></div>
        ${SLOT_KEYS.map(k=>`<div class="mx-head">${SLOT_LABEL[k]}</div>`).join('')}
        ${[1,2,3,4].map(s=>`
          <div class="mx-ses-label">ses-0${s}</div>
          ${SLOT_KEYS.map(k=>{
            const occ=matrix[s][k],n=occ.length,cls=n===0?'':n===1?'n1':'n2';
            const last=n>0?occ[occ.length-1].replace('SPK_','#'):'';
            return `<div class="mx-cell ${cls}"><div class="mx-n">${n===0?'&mdash;':n}</div>${n>0?`<div class="mx-spk">${last}${n>1?` +${n-1}`:''}</div>`:''}</div>`;
          }).join('')}`).join('')}
      </div>
    </div>

    <div class="panel">
      <div class="sec-title">corpus coverage — recorded texts per speaker</div>
      ${speakers.length===0?`<div class="no-data" style="padding:.75rem">No recordings yet.</div>`:`
        <div class="hm-header" style="grid-template-columns:64px repeat(${ALL_TEXTS.length},1fr)">
          <div></div>${ALL_TEXTS.map(t=>`<div class="hm-txt-lbl">${t.replace('TXT_0','')}</div>`).join('')}
        </div>
        <div style="display:flex;flex-direction:column;gap:3px">
          ${speakers.map(sp=>{
            const assigned=spkTexts(sp);
            return `<div class="hm-row" style="grid-template-columns:64px repeat(${ALL_TEXTS.length},1fr)">
              <div class="hm-lbl" title="${sp.id}">${sp.id.replace('SPK_','#')}</div>
              ${ALL_TEXTS.map(t=>{
                if(!assigned.has(t))return`<div class="hm-cell hm-na"></div>`;
                if(sp.texts.has(t))return`<div class="hm-cell hm-done" title="${t} ✓"><div class="hm-dot"></div></div>`;
                return`<div class="hm-cell hm-pending" title="${t} pending"></div>`;
              }).join('')}
            </div>`;
          }).join('')}
        </div>`}
    </div>

    <div class="panel">
      <div class="sec-title">
        <span>avg duration per text &mdash; <span class="badge-fr">Français</span> vs <span class="badge-be">Belge</span> vs <span class="badge-for">Foreign</span></span>
      </div>
      ${txtRows.length===0?`<div class="no-data" style="padding:.75rem">Not enough data yet.</div>`:`
        <table class="tdur-table">
          <thead><tr>
            <th>text</th>
            <th><span class="badge-fr">FR</span></th><th></th>
            <th><span class="badge-be">BE</span></th><th></th>
            <th><span class="badge-for">FOR</span></th><th></th>
          </tr></thead>
          <tbody>
            ${txtRows.map(r=>{
              const frPct=r.frAvg?Math.round(r.frAvg/maxTxtDur*100):0;
              const bePct=r.beAvg?Math.round(r.beAvg/maxTxtDur*100):0;
              const forPct=r.forAvg?Math.round(r.forAvg/maxTxtDur*100):0;
              return `<tr>
                <td class="c-id">${r.tid.replace('TXT_0','T')}</td>
                <td class="c-fr"><div class="mbar"><div class="mbar-track"><div class="mbar-fr" style="width:${frPct}%"></div></div>${r.frAvg!==null?fmt(r.frAvg):'—'}</div></td>
                <td style="color:var(--hint);font-size:9px">${r.nFr}&times;</td>
                <td class="c-be"><div class="mbar"><div class="mbar-track"><div class="mbar-be" style="width:${bePct}%"></div></div>${r.beAvg!==null?fmt(r.beAvg):'—'}</div></td>
                <td style="color:var(--hint);font-size:9px">${r.nBe}&times;</td>
                <td class="c-for"><div class="mbar"><div class="mbar-track"><div class="mbar-for" style="width:${forPct}%"></div></div>${r.forAvg!==null?fmt(r.forAvg):'—'}</div></td>
                <td style="color:var(--hint);font-size:9px">${r.nFor}&times;</td>
              </tr>`;
            }).join('')}
          </tbody>
        </table>`}
    </div>

    <div class="two-col">
      <div class="panel">
        <div class="sec-title">recording durations (top ${recList.length})</div>
        ${recList.length===0?`<div class="no-data" style="padding:.75rem">No data yet.</div>`:`
          <div class="dur-list">
            ${recList.map(r=>{
              const d=r.duration_seconds||0,pct=Math.round(d/maxDur*100);
              const cat=accentCat(regionOf(r.speaker_id));
              const color=cat==='fr'?'var(--teal)':cat==='be'?'var(--amber)':'var(--blue)';
              return `<div class="dur-row">
                <div class="dur-id">${r.speaker_id.replace('SPK_','#')}</div>
                <div class="dur-txt">${r.text_id.replace('TXT_','T')}</div>
                <div class="dur-bar-wrap"><div class="dur-bar" style="width:${pct}%;background:${color}"></div></div>
                <div class="dur-val">${fmt(d)}</div>
              </div>`;
            }).join('')}
          </div>`}
      </div>
      <div class="panel">
        <div class="sec-title">registered speakers</div>
        ${speakers.length===0?`<div class="no-data" style="padding:.75rem">No speakers yet.</div>`:`
          <div class="spk-list">
            ${speakers.map(sp=>`
              <div class="spk-row">
                <div class="spk-num">${sp.id.replace('SPK_','#')}</div>
                <div class="spk-ses">${(sp.session_id||'?').replace('ses-','s')}</div>
                <span class="tag tag-${sp.gender==='M'?'m':'f'}">${sp.gender}</span>
                <span class="tag tag-${accentCat(sp.region)}">${accentCat(sp.region).toUpperCase()}</span>
                <div class="spk-dur">${sp.totalDur>0?fmt(sp.totalDur):'—'}</div>
                <div class="spk-cnt">${sp.texts.size}/4</div>
              </div>`).join('')}
          </div>`}
      </div>
    </div>`;

  document.getElementById('content').innerHTML=html;
}

loadData();
setInterval(loadData,15000);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# HTTP request handler
# ---------------------------------------------------------------------------

class Handler(http.server.SimpleHTTPRequestHandler):

    def log_message(self, fmt, *args):
        # Suppress per-request logs (keep terminal clean during recording)
        pass

    def do_GET(self):
        # --- Dashboard HTML ---
        if self.path in ('/', '/index.html'):
            self._send_html(DASHBOARD_HTML.encode('utf-8'))
            return

        # --- API: list metadata JSON files ---
        if self.path == '/api/metadata':
            meta_dir = Path('data/metadata')
            if not meta_dir.exists():
                self._send_json([])
                return
            files = sorted(f.name for f in meta_dir.glob('*.json'))
            self._send_json(files)
            return

        # --- Static file serving (data/metadata/*.json, etc.) ---
        if self.path.startswith('/data/'):
            rel = self.path.lstrip('/')
            fp  = Path(rel)
            if fp.exists() and fp.is_file():
                ctype = 'application/json' if rel.endswith('.json') else 'application/octet-stream'
                data  = fp.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', len(data))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)
            return

        self.send_error(404)

    def _send_html(self, data: bytes):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', len(data))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj):
        data = json.dumps(obj).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(data))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(data)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='EEG Recording Dashboard server')
    parser.add_argument('--port', type=int, default=8765, help='Port (default: 8765)')
    parser.add_argument('--no-browser', action='store_true', help='Do not open browser automatically')
    args = parser.parse_args()

    # Must be run from project root (where data/ lives)
    if not Path('data').exists():
        print('[!] Warning: no data/ directory found in current folder.')
        print('    Run this script from your project root.')
        print()

    url = f'http://localhost:{args.port}'

    with socketserver.TCPServer(('', args.port), Handler) as httpd:
        httpd.allow_reuse_address = True
        print(f'  Dashboard running at {url}')
        print(f'  Serving from : {Path.cwd()}')
        print(f'  Auto-refresh : every 15 seconds')
        print(f'  Stop         : Ctrl+C')
        print()

        if not args.no_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\n  Server stopped.')


if __name__ == '__main__':
    main()