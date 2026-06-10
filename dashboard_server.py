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
    --bg:       #0f1117;
    --bg2:      #161b25;
    --bg3:      #1e2535;
    --border:   rgba(255,255,255,.08);
    --border2:  rgba(255,255,255,.14);
    --text:     #e8eaf0;
    --muted:    #8891a8;
    --hint:     #4e5670;
    --green:    #4ade80;
    --green-bg: #0d2e1a;
    --green-bd: #166534;
    --teal:     #2dd4bf;
    --teal-bg:  #0a2724;
    --amber:    #fbbf24;
    --amber-bg: #2a1e06;
    --blue:     #60a5fa;
    --blue-bg:  #0a1929;
    --pink:     #f472b6;
    --pink-bg:  #2a0a1a;
    --mono:     'JetBrains Mono', monospace;
    --sans:     'Inter', sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: var(--sans); min-height: 100vh; padding: 2rem; }

  .shell { max-width: 1100px; margin: 0 auto; display: flex; flex-direction: column; gap: 1.5rem; }

  .topbar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem; }
  .topbar-title { font-family: var(--mono); font-size: 13px; color: var(--muted); letter-spacing: .05em; display: flex; align-items: center; gap: 8px; }
  .topbar-title strong { color: var(--text); font-weight: 500; }
  .topbar-right { display: flex; align-items: center; gap: 10px; }
  .pill { font-family: var(--mono); font-size: 10px; padding: 3px 9px; border-radius: 4px; background: var(--bg3); border: 0.5px solid var(--border2); color: var(--muted); }
  .pill.live { border-color: var(--green); color: var(--green); background: var(--green-bg); }
  .btn { font-family: var(--mono); font-size: 11px; background: var(--bg3); border: 0.5px solid var(--border2); color: var(--muted); padding: 5px 12px; border-radius: 6px; cursor: pointer; display: flex; align-items: center; gap: 5px; }
  .btn:hover { background: var(--bg2); color: var(--text); }

  .stats-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; }
  .stat { background: var(--bg2); border: 0.5px solid var(--border); border-radius: 10px; padding: 16px 18px; }
  .stat-lbl { font-family: var(--mono); font-size: 10px; color: var(--hint); text-transform: uppercase; letter-spacing: .08em; margin-bottom: 8px; }
  .stat-val { font-family: var(--mono); font-size: 28px; font-weight: 500; line-height: 1; color: var(--text); }
  .stat-val span { font-size: 14px; color: var(--muted); }
  .stat-sub { font-family: var(--mono); font-size: 10px; color: var(--hint); margin-top: 5px; }

  .panel { background: var(--bg2); border: 0.5px solid var(--border); border-radius: 12px; padding: 1.125rem 1.25rem; }
  .sec-title { font-family: var(--mono); font-size: 10px; color: var(--hint); text-transform: uppercase; letter-spacing: .08em; margin-bottom: 14px; }

  /* Matrix */
  .mx-grid { display: grid; grid-template-columns: 72px repeat(4, 1fr); gap: 4px; }
  .mx-head { font-family: var(--mono); font-size: 10px; color: var(--hint); text-align: center; padding: 4px 2px; }
  .mx-ses-label { font-family: var(--mono); font-size: 11px; color: var(--muted); display: flex; align-items: center; }
  .mx-cell { border-radius: 6px; min-height: 56px; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px; border: 0.5px solid var(--border); background: var(--bg3); }
  .mx-cell.n1 { background: var(--teal-bg); border-color: var(--teal); }
  .mx-cell.n2 { background: #0d2e1a; border-color: var(--green); }
  .mx-n { font-family: var(--mono); font-size: 20px; font-weight: 500; color: var(--hint); }
  .mx-cell.n1 .mx-n { color: var(--teal); }
  .mx-cell.n2 .mx-n { color: var(--green); }
  .mx-spk { font-family: var(--mono); font-size: 9px; color: var(--muted); max-width: 72px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

  /* Heatmap */
  .hm-header { display: grid; gap: 3px; margin-bottom: 3px; }
  .hm-row { display: grid; gap: 3px; align-items: center; }
  .hm-lbl { font-family: var(--mono); font-size: 10px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .hm-txt-lbl { font-family: var(--mono); font-size: 9px; color: var(--hint); text-align: center; }
  .hm-cell { height: 26px; border-radius: 4px; border: 0.5px solid transparent; display: flex; align-items: center; justify-content: center; }
  .hm-done { background: var(--green-bg); border-color: var(--green-bd); }
  .hm-pending { background: var(--bg3); border-color: var(--border); }
  .hm-na { background: transparent; }
  .hm-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--green); }

  /* Duration bars */
  .dur-list { display: flex; flex-direction: column; gap: 7px; }
  .dur-row { display: flex; align-items: center; gap: 8px; }
  .dur-id { font-family: var(--mono); font-size: 10px; color: var(--muted); width: 50px; flex-shrink: 0; }
  .dur-txt { font-family: var(--mono); font-size: 9px; color: var(--hint); width: 38px; flex-shrink: 0; }
  .dur-bar-wrap { flex: 1; height: 5px; background: var(--bg3); border-radius: 3px; overflow: hidden; }
  .dur-bar { height: 100%; border-radius: 3px; background: var(--teal); }
  .dur-val { font-family: var(--mono); font-size: 10px; color: var(--hint); width: 38px; text-align: right; flex-shrink: 0; }

  /* Speaker list */
  .spk-list { display: flex; flex-direction: column; gap: 5px; }
  .spk-row { display: flex; align-items: center; gap: 8px; padding: 7px 10px; border-radius: 8px; background: var(--bg3); }
  .spk-num { font-family: var(--mono); font-size: 11px; font-weight: 500; color: var(--text); width: 48px; flex-shrink: 0; }
  .spk-ses { font-family: var(--mono); font-size: 10px; color: var(--hint); width: 36px; flex-shrink: 0; }
  .tag { font-family: var(--mono); font-size: 9px; padding: 2px 7px; border-radius: 4px; }
  .tag-m  { background: var(--blue-bg);  color: var(--blue);  border: 0.5px solid var(--blue); }
  .tag-f  { background: var(--pink-bg);  color: var(--pink);  border: 0.5px solid var(--pink); }
  .tag-acc { background: var(--amber-bg); color: var(--amber); border: 0.5px solid var(--amber); }
  .tag-nat { background: var(--green-bg); color: var(--green); border: 0.5px solid var(--green-bd); }
  .spk-cnt { font-family: var(--mono); font-size: 10px; color: var(--hint); margin-left: auto; }

  /* Progress bar */
  .prog-wrap { height: 5px; background: var(--bg3); border-radius: 3px; overflow: hidden; margin-top: 8px; }
  .prog-fill { height: 100%; border-radius: 3px; }

  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }

  .no-data { text-align: center; padding: 2.5rem 1rem; color: var(--hint); font-family: var(--mono); font-size: 12px; line-height: 1.8; }
  .timestamp { font-family: var(--mono); font-size: 10px; color: var(--hint); }

  @media (max-width: 680px) { .two-col { grid-template-columns: 1fr; } body { padding: 1rem; } }
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="topbar-title">
      &#9673; <strong>Phonolyze</strong> &mdash; recording progress
    </div>
    <div class="topbar-right">
      <span class="pill live" id="live-pill">&#9679; live</span>
      <span class="timestamp" id="last-update"></span>
      <button class="btn" onclick="loadData()">&#8635; refresh</button>
    </div>
  </div>
  <div id="content"><div class="no-data">Loading metadata files&hellip;</div></div>
</div>

<script>
const SESSION_MAPPING = {
  1: ['TXT_001','TXT_005','TXT_009','TXT_013'],
  2: ['TXT_002','TXT_006','TXT_010','TXT_014'],
  3: ['TXT_003','TXT_007','TXT_011','TXT_015'],
  4: ['TXT_004','TXT_008','TXT_012','TXT_016'],
};
const SLOT_KEYS  = ['M-no','M-yes','F-no','F-yes'];
const SLOT_LABEL = {'M-no':'M natif','M-yes':'M acc','F-no':'F native','F-yes':'F acc'};
const ALL_TEXTS  = Object.values(SESSION_MAPPING).flat().sort();

function slotKey(g, a) { return g + '-' + a; }

async function loadData() {
  try {
    const index = await fetch('/api/metadata').then(r => { if (!r.ok) throw 0; return r.json(); });
    const files  = index.filter(f => f !== 'speaker_registry.json');
    const utterances = await Promise.all(
      files.map(f => fetch('/data/metadata/' + f).then(r => r.json()).catch(() => null))
    ).then(a => a.filter(Boolean));
    render(utterances);
    document.getElementById('last-update').textContent =
      'updated ' + new Date().toLocaleTimeString();
    document.getElementById('live-pill').className = 'pill live';
  } catch(e) {
    document.getElementById('content').innerHTML =
      '<div class="no-data">Could not reach /api/metadata.<br>Make sure dashboard_server.py is running from your project root.<br><small style="color:#2a3050">python dashboard_server.py</small></div>';
    document.getElementById('live-pill').className = 'pill';
  }
}

function render(utterances) {
  // Build structures
  const spkMap = {};
  utterances.forEach(u => {
    if (!u.speaker_id) return;
    if (!spkMap[u.speaker_id]) spkMap[u.speaker_id] = {
      id: u.speaker_id, gender: u.gender, accent: u.accent,
      session_id: u.session_id, texts: new Set(), totalDur: 0,
    };
    spkMap[u.speaker_id].texts.add(u.text_id);
    spkMap[u.speaker_id].totalDur += (u.duration_seconds||0);
  });
  const speakers = Object.values(spkMap).sort((a,b) => a.id.localeCompare(b.id));

  // Matrix
  const matrix = {};
  for (let s = 1; s <= 4; s++) { matrix[s] = {}; SLOT_KEYS.forEach(k => matrix[s][k] = []); }
  const seen = new Set();
  utterances.forEach(u => {
    if (!u.speaker_id || !u.session_id) return;
    const m = u.session_id.match(/ses-0?(\d)/);
    if (!m) return;
    const ses = parseInt(m[1]);
    if (ses < 1 || ses > 4) return;
    const k = slotKey(u.gender, u.accent);
    const uid = u.speaker_id + '|' + ses + '|' + k;
    if (!seen.has(uid) && matrix[ses][k]) { seen.add(uid); matrix[ses][k].push(u.speaker_id); }
  });

  // Heatmap records
  const recMap = {};
  utterances.forEach(u => {
    if (!u.speaker_id || !u.text_id) return;
    recMap[u.speaker_id + '|' + u.text_id] = u;
  });

  // Stats
  const totalRec  = Object.keys(recMap).length;
  const totalSlts = 16;
  const filledSlt = SLOT_KEYS.reduce((acc,k) => acc + [1,2,3,4].filter(s => matrix[s][k].length > 0).length, 0);
  const allDurs   = utterances.map(u => u.duration_seconds||0).filter(d => d > 0);
  const avgDur    = allDurs.length ? allDurs.reduce((a,b)=>a+b,0)/allDurs.length : 0;
  const maxDur    = Math.max(...allDurs, 1);
  const numSpeakers = speakers.length;

  // Sorted recordings for duration chart
  const recList = Object.values(recMap).sort((a,b) => (b.duration_seconds||0)-(a.duration_seconds||0)).slice(0,16);

  // Heatmap cols: texts assigned to each speaker's session
  function spkTexts(sp) {
    const m = (sp.session_id||'').match(/ses-0?(\d)/);
    if (!m) return new Set();
    return new Set(SESSION_MAPPING[parseInt(m[1])] || []);
  }

  const content = `
    <div class="stats-row">
      <div class="stat">
        <div class="stat-lbl">speakers</div>
        <div class="stat-val">${numSpeakers}</div>
        <div class="stat-sub">${speakers.filter(s=>s.gender==='M').length} M &middot; ${speakers.filter(s=>s.gender==='F').length} F</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">recordings</div>
        <div class="stat-val">${totalRec}</div>
        <div class="stat-sub">of ${numSpeakers*4} expected</div>
        <div class="prog-wrap"><div class="prog-fill" style="width:${numSpeakers>0?Math.min(100,Math.round(totalRec/(numSpeakers*4)*100)):0}%;background:var(--teal)"></div></div>
      </div>
      <div class="stat">
        <div class="stat-lbl">slots filled</div>
        <div class="stat-val">${filledSlt}<span>/${totalSlts}</span></div>
        <div class="stat-sub">${Math.round(filledSlt/totalSlts*100)}% of matrix</div>
        <div class="prog-wrap"><div class="prog-fill" style="width:${Math.round(filledSlt/totalSlts*100)}%;background:var(--green)"></div></div>
      </div>
      <div class="stat">
        <div class="stat-lbl">avg duration</div>
        <div class="stat-val">${Math.floor(avgDur/60)}<span>m</span>${Math.round(avgDur%60)}<span>s</span></div>
        <div class="stat-sub">per recording</div>
      </div>
    </div>

    <div class="panel">
      <div class="sec-title">session &times; slot matrix — speakers per cell (round-robin)</div>
      <div class="mx-grid">
        <div></div>
        ${SLOT_KEYS.map(k=>`<div class="mx-head">${SLOT_LABEL[k]}</div>`).join('')}
        ${[1,2,3,4].map(s=>`
          <div class="mx-ses-label">ses-0${s}</div>
          ${SLOT_KEYS.map(k=>{
            const occ = matrix[s][k];
            const n = occ.length;
            const cls = n===0?'':n===1?'n1':'n2';
            const last = n>0 ? occ[occ.length-1].replace('SPK_','#') : '';
            return `<div class="mx-cell ${cls}">
              <div class="mx-n">${n===0?'&mdash;':n}</div>
              ${n>0?`<div class="mx-spk">${last}${n>1?` +${n-1}`:''}</div>`:''}
            </div>`;
          }).join('')}
        `).join('')}
      </div>
    </div>

    <div class="panel">
      <div class="sec-title">corpus coverage — recorded texts per speaker</div>
      ${speakers.length === 0
        ? `<div class="no-data" style="padding:.75rem">No recordings yet.</div>`
        : `<div class="hm-header" style="grid-template-columns:64px repeat(${ALL_TEXTS.length},1fr)">
            <div></div>
            ${ALL_TEXTS.map(t=>`<div class="hm-txt-lbl">${t.replace('TXT_0','')}</div>`).join('')}
          </div>
          <div style="display:flex;flex-direction:column;gap:3px">
            ${speakers.map(sp=>{
              const assigned = spkTexts(sp);
              return `<div class="hm-row" style="grid-template-columns:64px repeat(${ALL_TEXTS.length},1fr)">
                <div class="hm-lbl" title="${sp.id}">${sp.id.replace('SPK_','#')}</div>
                ${ALL_TEXTS.map(t=>{
                  if (!assigned.has(t)) return `<div class="hm-cell hm-na"></div>`;
                  if (sp.texts.has(t)) return `<div class="hm-cell hm-done" title="${t} done"><div class="hm-dot"></div></div>`;
                  return `<div class="hm-cell hm-pending" title="${t} pending"></div>`;
                }).join('')}
              </div>`;
            }).join('')}
          </div>`
      }
    </div>

    <div class="two-col">
      <div class="panel">
        <div class="sec-title">recording durations</div>
        ${recList.length === 0
          ? `<div class="no-data" style="padding:.75rem">No data yet.</div>`
          : `<div class="dur-list">
              ${recList.map(r=>{
                const d = r.duration_seconds||0;
                const pct = Math.round(d/maxDur*100);
                const m = Math.floor(d/60), s = Math.round(d%60);
                return `<div class="dur-row">
                  <div class="dur-id">${r.speaker_id.replace('SPK_','#')}</div>
                  <div class="dur-txt">${r.text_id.replace('TXT_','T')}</div>
                  <div class="dur-bar-wrap"><div class="dur-bar" style="width:${pct}%"></div></div>
                  <div class="dur-val">${m}m${s}s</div>
                </div>`;
              }).join('')}
            </div>`
        }
      </div>

      <div class="panel">
        <div class="sec-title">registered speakers</div>
        ${speakers.length === 0
          ? `<div class="no-data" style="padding:.75rem">No speakers yet.</div>`
          : `<div class="spk-list">
              ${speakers.map(sp=>`
                <div class="spk-row">
                  <div class="spk-num">${sp.id.replace('SPK_','#')}</div>
                  <div class="spk-ses">${(sp.session_id||'?').replace('ses-','s')}</div>
                  <span class="tag tag-${sp.gender==='M'?'m':'f'}">${sp.gender}</span>
                  <span class="tag tag-${sp.accent==='yes'?'acc':'nat'}">${sp.accent==='yes'?'acc':'nat'}</span>
                  <div class="spk-cnt">${sp.texts.size}/4 rec</div>
                </div>
              `).join('')}
            </div>`
        }
      </div>
    </div>
  `;
  document.getElementById('content').innerHTML = content;
}

loadData();
setInterval(loadData, 15000);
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
