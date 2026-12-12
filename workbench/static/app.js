// CDI Workbench: tabs, API calls and the per-tab logic. See workbench/app.py for the server side.
'use strict';
let P = null, SCHEMA = [], OPTS = {};
// the units of the run log's fluence and delay columns (from their names, e.g. "Delay (ps)"; none if not given)
const unitOf = (col) => { const m = String(col || '').match(/\(([^)]{1,12})\)\s*$/); return m ? m[1] : ''; };
const FU = () => unitOf(P?.config?.log_col_fluence), DU = () => unitOf(P?.config?.log_col_delay) || 'ps';
// the data-consistency metrics as in the paper (HTML; tooltips and plain text keep ⟨RF⟩q, ⟨D⟩q)
const RFq = '⟨<i>R</i><sub>F</sub>⟩<sub><i>q</i></sub>', Dq = '⟨<i>D</i>⟩<sub><i>q</i></sub>';
const withU = (v, u) => u ? `${v} ${u}` : `${v}`;
const $ = (id) => document.getElementById(id);
const get = (u) => fetch(u).then(r => r.json());
const post = (u, b) => fetch(u, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(b)}).then(r => r.json());
const act = (a) => post('/api/action', a);
const jsq = (s) => esc(JSON.stringify(String(s)));  // a string argument inside an inline handler (quotes, <, & safe)
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
function toast(m, ms = 3000) { const t = $('toast'); t.textContent = m; t.classList.add('on'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), ms); }
async function runTask(url, body, onTick) {  // post a task and wait for it; a refused request comes back as a failed task with its message
  const r = await post(url, body);
  if (r.error || !r.task) return {status: 'failed', error: r.error || 'the server started no task'};
  return waitTask(r.task, onTick);
}
async function waitTask(id, onTick) {  // a failed request (e.g. a hiccup of the connection) is retried
  for (;;) {
    let t; try { t = await get('/api/task?id=' + encodeURIComponent(id)); } catch (e) { await sleep(1500); continue; }
    if (t.status !== 'running') return t; onTick && onTick(t); await sleep(400);
  }
}
const fmtDur = (s) => s == null ? '' : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;
const BINCACHE = new Map();  // url -> {arr, w, h, meta}: recent previews and images (prefetch)
async function getBinCached(url, signal) {
  if (BINCACHE.has(url)) return BINCACHE.get(url);
  const r = await getBin(url, signal); BINCACHE.set(url, r);
  if (BINCACHE.size > 60) BINCACHE.delete(BINCACHE.keys().next().value);
  return r;
}

const fx = (x, d) => Number.isFinite(x) ? x.toFixed(d) : '–';
const ISO_COL = '#0f766e';  // the isotropic class when it is the parent class (mostly isotropic baseline); else grey, TCOL[0]
const TCOL = ['#94a3b8', '#2563eb', '#16a34a', '#d97706', '#9333ea', '#dc2626', '#0891b2', '#be185d', '#4d7c0f', '#a16207'];  // per class (round first), as the bar chart
const VLM_NAME = 'Qwen3.5-9B';  // the assistant's and the comments' model
// ---------------- tabs
const TABS = {pipeline: () => { loadSubjects(); nameCases(); loadChat(); }, groups: initGroups, hits: initHits, refine: initRefine, tree: treeTab, viewer: initViewer};
function showTab(t) {
  document.querySelectorAll('header button, section').forEach(x => x.classList.remove('on'));
  document.querySelector(`header button[data-t=${t}]`).classList.add('on'); $(t).classList.add('on');
  TABS[t]?.();
  setTimeout(alignTiles, 50);
}

// ---------------- Pipeline: configuration
async function loadProject() {
  [P, SCHEMA, OPTS] = await Promise.all([get('/api/project'), get('/api/schema'), get('/api/options')]);
  if (P.versions) $('ver').textContent = `${P.versions.workbench} · k2rNN ${P.versions.k2rnn}`;
  const secs = [...new Set(SCHEMA.map(s => s.section))].filter(s => s !== 'Resources' && s !== GSEC);  // GSEC: in the run-log dialog
  $('cfg').innerHTML = secs.map((sec, i) => `<details class="cfg-sec" ${i < 2 ? 'open' : ''}><summary>${sec}</summary><div class="cfg-grid">` +
    SCHEMA.filter(s => s.section === sec).map(field).join('') + '</div></details>').join('');
  $('rescfg').innerHTML = SCHEMA.filter(s => s.section === 'Resources').map(field).join('');  // next to the monitor
  loadSubjects();
}
function optList(o) { return (typeof o === 'string' && o.startsWith('@') ? (OPTS[o.slice(1)] || []) : (o || [])).map(x => (x !== null && typeof x === 'object') ? x : {value: x, text: x === null ? '(none)' : String(x)}); }
const browseBtn = (target, mode) => `<button class="b sm" type="button" onclick="openBrowser('${mode}', '${target}')">Browse…</button>`;
function listRow(key, kind, v) {
  const id = `c_${key}_${Math.random().toString(36).slice(2, 8)}`;
  return `<div class="lrow"><input type="text" id="${id}" value="${esc(v)}">${kind !== 'texts' ? browseBtn(id, kind === 'dirs' ? 'dir' : 'file') : ''}<button class="b sm danger" type="button" title="remove this row" onclick="this.parentNode.remove()${key === 'run_log' ? ';refreshLogColumns()' : ''}">×</button></div>`;
}
function comboNew(el, prev) {  // a combo's "(type a new name …)": the typed name as a new option (text, not HTML)
  if (el.value !== '__new') return;
  const n = prompt('New name:');
  if (!n) { el.value = prev; return; }
  const o = document.createElement('option'); o.value = n; o.textContent = n; el.prepend(o); el.value = n;
}
function addRow(key, kind) { $('c_' + key).querySelector('.rows').insertAdjacentHTML('beforeend', listRow(key, kind, '')); }
async function refreshLogColumns() {  // the log-column drop-downs follow the (unsaved) run logs
  const paths = [...document.querySelectorAll('#c_run_log .rows input')].map(x => x.value.trim()).filter(x => x);
  const cols = await get('/api/log_columns?paths=' + encodeURIComponent(JSON.stringify(paths)));
  for (const k of ['log_col_series', 'log_col_run', 'log_col_fluence', 'log_col_delay']) {
    const el = $('c_' + k); if (!el) continue; const cur = el.value;
    el.innerHTML = cols.map(c => `<option ${c === cur ? 'selected' : ''}>${esc(c)}</option>`).join('') || `<option>${esc(cur)}</option>`;
    if (!cols.includes(cur) && cols.length) el.insertAdjacentHTML('afterbegin', `<option selected>${esc(cur)}</option>`);
  }
}
function field(s) {
  let v = P.config[s.key];
  const id = 'c_' + s.key, t = esc(s.help);
  let inp;
  if (s.kind === 'select' || s.kind === 'combo') {
    let ops = optList(s.options); if (!ops.some(x => String(x.value ?? '') === String(v ?? ''))) ops = [{value: v, text: v === null ? '(none)' : String(v)}, ...ops];
    inp = `<select id="${id}" title="${t}" ${s.kind === 'combo' ? `onchange="comboNew(this, ${jsq(v ?? '')})"` : ''}>` +
      ops.map(x => `<option value="${esc(x.value ?? '')}" ${String(x.value ?? '') === String(v ?? '') ? 'selected' : ''} ${x.disabled ? 'disabled' : ''}${x.title ? ` title="${esc(x.title)}"` : ''}>${esc(x.text)}</option>`).join('') +
      (s.kind === 'combo' ? '<option value="__new">(type a new name …)</option>' : '') + '</select>';
  } else if (s.kind === 'gpus') {
    const sel = String(v ?? '').split(',').map(x => x.trim());
    inp = `<span id="${id}">` + (OPTS.gpus || []).map(g => `<label class="gpu-box" title="${esc(g.name)}"><input type="checkbox" value="${g.index}" ${sel.includes(String(g.index)) ? 'checked' : ''}>GPU ${g.index}</label>`).join('') + '</span>';
  } else if (['texts', 'dirs', 'files'].includes(s.kind)) {
    inp = `<div id="${id}" title="${t}" ${s.key === 'run_log' ? 'onchange="refreshLogColumns()"' : ''}><div class="rows">${(v || []).map(x => listRow(s.key, s.kind, x)).join('')}</div><button class="b sm" type="button" onclick="addRow('${s.key}','${s.kind}')">+ add</button></div>`;
  } else if (s.kind === 'dir' || s.kind === 'file') {
    inp = `<div class="lrow"><input type="text" id="${id}" value="${esc(v ?? '')}" title="${t}" placeholder="(empty: see the tooltip)">${browseBtn(id, s.kind)}${s.key === 'detector_code' ? '<button class="b sm" type="button" onclick="openDetCheck()" title="check this detector code (also before saving): its interface, its geometry on synthetic modules and one real run of the raw-data directories (read only, on the CPU)">Check</button>' : ''}</div>`;
  } else {
    inp = `<input type="text" id="${id}" value="${esc(v ?? '')}" title="${t}" placeholder="${s.kind === 'float' ? '(empty: none)' : ''}">`;
  }
  return `<label class="lbl" for="${id}" title="${t}">${esc(s.label)}<span class="hint" title="${t}">ⓘ</span></label><div>${inp}</div>`;
}
function cfgValues(keys) {
  const b = {};
  for (const s of SCHEMA) {
    if (keys && !keys.includes(s.key)) continue;
    const el = $('c_' + s.key); if (!el) continue;
    let v;
    if (s.kind === 'gpus') v = [...el.querySelectorAll('input:checked')].map(x => x.value).join(',');
    else if (['texts', 'dirs', 'files'].includes(s.kind)) v = [...el.querySelectorAll('.rows input')].map(x => x.value.trim()).filter(x => x);
    else v = el.value;
    if (!Array.isArray(v)) {
      if (v === '' || v === 'null') v = null;
      else if (['int', 'float'].includes(s.kind) || (s.kind === 'select' && !isNaN(+v) && typeof s.default !== 'string')) v = +v;
    }
    b[s.key] = v;
  }
  return b;
}
async function saveResCfg() {  // the resource settings are saved on every change
  P = await post('/api/config', cfgValues(SCHEMA.filter(s => s.section === 'Resources').map(s => s.key)));
  $('resmsg').textContent = 'resource settings saved ' + new Date().toLocaleTimeString();
}
async function saveCfg() {  // then: which steps the change makes necessary
  const before = Object.fromEntries((STATUS?.steps || []).map(x => [x.step, x.state])), g0 = P.config.grouping;
  // only the fields changed on the page: a value a step set meanwhile (e.g. the grouping of step 7a) stays
  const changed = Object.fromEntries(Object.entries(cfgValues()).filter(([k, v]) => JSON.stringify(v) !== JSON.stringify(P.config[k])));
  const r = await post('/api/config', changed);
  if (r.error) { $('cfgmsg').textContent = 'not saved: ' + r.error; toast(r.error, 8000); return; }  // e.g. a value out of range
  P = r; $('cfgmsg').textContent = `saved ${new Date().toLocaleTimeString()} (${Object.keys(changed).length} setting(s) changed)`;
  CASES = []; HL = []; HLALL = []; HTICK.clear(); dropThumbs(); BINCACHE.clear(); await loadProject(); await loadStatus();
  const now = (STATUS?.steps || []).filter(x => ['run', 'outdated', 'update'].includes(x.state) && before[x.step] !== x.state && !(x.state === 'run' && x.step === 'recommend'));
  let gn = '';  // the grouping in use follows the pattern-embedding weight of step 7
  if (P.config.grouping !== g0) gn = ` · grouping in use: ${esc(P.config.grouping)} (${(OPTS.groupings || []).some(g => (g.value ?? g) === P.config.grouping) ? 'made earlier: its results are shown' : 'not made yet: run step 7a'})`;
  $('cfgmsg').innerHTML += gn;
  if (now.length) $('cfgmsg').innerHTML = `saved ${new Date().toLocaleTimeString()}${gn} · <b>to run now:</b> ` + now.map(x => `${esc(x.number)} (${esc(x.reasons.join(', '))})`).join('; ') + ' — see Steps';
}
// server-side file / directory browser (the GUI runs on the server)
let BR = null, BRS = [];  // the open browser (a stack: one can open on top of another, e.g. the key file in the run-log dialog)
async function openBrowser(mode, target) {
  const sfx = BRS.length ? String(BRS.length + 1) : '', start = $(target)?.value || P.config.data_dir;
  const isLog = !sfx && mode === 'file' && !!$(target)?.closest('#c_run_log');  // a run log: + the Google Sheet tab
  BR = {mode, target, sfx}; BRS.push(BR);
  document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="brbg${sfx}" style="${sfx ? 'z-index:40' : ''}"><div class="modal${isLog ? ' scroll' : ''}" style="${isLog ? 'width:min(1100px,96vw);max-height:94vh' : ''}">
    <div class="row"><b>${mode === 'dir' ? 'Choose a directory' : isLog ? 'Run log' : 'Choose a file'}</b>${isLog ? `<span class="seg"><button class="b sm br-tab on" data-t="files" onclick="brTab('files')">Files</button><button class="b sm br-tab" data-t="gs" onclick="brTab('gs')">Google Sheet</button></span><button class="b sm" id="gshelpbtn" style="display:none" onclick="gsHelp()">Help</button>` : ''}<span class="mute">(on the server)</span></div>
    <div id="br_files${sfx}" class="brf"><div class="row"><button class="b sm" onclick="brGo(BR.parent)">↑ up</button><button class="b sm" onclick="brMkdir()" title="make a new folder here (only inside the home directory, the directory the server was started from, or the configured data, cache, run-viewer cache, CSV, state or log directories)">+ new folder</button><input id="brpath${sfx}" style="flex:1" onkeydown="if(event.key==='Enter')brGo(this.value)"></div>
    <div class="list" id="brlist${sfx}"></div></div>
    ${isLog ? gsPanel() : ''}
    <div class="row" style="justify-content:flex-end">${mode === 'dir' ? '<button class="b p" onclick="brPick(BR.path)">Select this directory</button>' : ''}${isLog ? '<button class="b p" id="gssavebtn" style="display:none" onclick="gsWrite()" title="write the shown sheet\'s CSV with your choices (and add it to the run logs if it is not there)">Save this sheet\'s CSV</button>' : ''}<button class="b" onclick="brClose()">${isLog ? 'Close' : 'Cancel'}</button></div></div></div>`);
  brGo(start);
}
function brClose() { $('brbg' + BR.sfx)?.remove(); BRS.pop(); BR = BRS[BRS.length - 1] || null; }
async function brGo(path) {
  const b = BR, r = await get(`/api/browse?path=${encodeURIComponent(path || '~')}&files=${b.mode === 'file' ? 1 : 0}`);
  if (r.error) { toast(r.error, 6000); return; }
  b.path = r.path; b.parent = r.parent; $('brpath' + b.sfx).value = r.path;
  $('brlist' + b.sfx).innerHTML = r.dirs.map(d => `<div class="it" onclick="brGo(${jsq(r.path.replace(/\/$/, '') + '/' + d)})">📁 ${esc(d)}</div>`).join('') +
    r.files.map(f => `<div class="it f" onclick="brPick(${jsq(r.path.replace(/\/$/, '') + '/' + f)})">📄 ${esc(f)}</div>`).join('') || '<div class="it mute">(empty)</div>';
}
function brPick(p) {
  const t = $(BR.target); brClose(); if (!t) return;  // the field was re-rendered meanwhile
  t.value = p;
  if (t.closest('#c_run_log')) refreshLogColumns();
  if (t.id.startsWith('c_gs_')) gsSave();  // a setting of the run-log dialog: saved at once
}
async function brMkdir() {  // a new folder in the shown one, then open it
  const name = prompt(`New folder in ${BR.path}:`); if (!name) return;
  const r = await post('/api/mkdir', {path: BR.path, name});
  if (r.error) { toast(r.error, 6000); return; }
  toast('folder made: ' + r.path); brGo(r.path);
}
function brTab(t) {
  document.querySelectorAll('.br-tab').forEach(x => x.classList.toggle('on', x.dataset.t === t));
  $('br_files').style.display = t === 'files' ? '' : 'none'; $('br_gs').style.display = t === 'gs' ? '' : 'none';
  if ($('gshelpbtn')) $('gshelpbtn').style.display = t === 'gs' ? '' : 'none';
  if ($('gssavebtn')) $('gssavebtn').style.display = t === 'gs' ? '' : 'none';  // beside Close, on the Google Sheet tab
  if (t === 'gs' && !GSL) gsTracked();
}

// ---- the detector-code checker (workbench/detectors/check.py): interface, geometry on synthetic modules, one real run
function openDetCheck() {
  const code = ($('c_detector_code')?.value || '').trim() || P.config.detector_code || '';
  $('dcbg')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="dcbg"><div class="modal scroll" style="width:min(1100px,96vw);max-height:94vh">
    <div class="row"><b>Check the detector code</b><span class="hint" title="three layers: the interface (every name the steps use, the calls they make), the geometry on synthetic modules (every valid module pixel in exactly one frame pixel, the no-data flag, CROP, crop_for_centre, crop_module_map) and one real run (read only): the shots, pulse ids, raw values, and the beam centre and the Friedel symmetry as in step 2b. Runs on the CPU. See the README, Detector codes.">ⓘ</span></div>
    <div class="row mute" style="word-break:break-all">${esc(code)}</div>
    <div class="row">Real run: prefix <input id="dcseries" size="22" placeholder="(the run log's first run)"> run <input id="dcrun" size="5"> shots <input id="dcshots" size="3" value="8">
      <button class="b p" id="dcgo" onclick="runDetCheck(${jsq(code)})">Check again</button><span class="mute" id="dcmsg"></span></div>
    <div id="dcrep"></div><div class="row" id="dcimg" style="flex-wrap:wrap;align-items:flex-start"></div>
    <div class="row" style="justify-content:flex-end"><button class="b" onclick="$('dcbg').remove()">Close</button></div></div></div>`);
  runDetCheck(code);
}
async function runDetCheck(code) {
  const body = {code, series: $('dcseries').value.trim(), run: $('dcrun').value.trim(), shots: +$('dcshots').value || 8};
  $('dcgo').disabled = true; $('dcmsg').textContent = 'checking on the CPU … (a real run takes a minute or two)';
  const t = await runTask('/api/detector/check', body, x => { if ($('dcmsg')) $('dcmsg').textContent = x.msg || 'checking …'; });
  if (!$('dcbg')) return;  // closed meanwhile
  $('dcgo').disabled = false;
  if (t.status !== 'done') { $('dcmsg').textContent = 'the check did not run: ' + (t.error || t.status); return; }
  const r = t.result, n = r.counts || {};
  if (r.series) $('dcseries').value = r.series; if (r.run != null) $('dcrun').value = r.run;
  const col = {PASS: 'var(--good)', FAIL: 'var(--bad)', WARN: 'var(--warn)', SKIP: 'var(--mute)'};
  const lay = {interface: 'Interface', geometry: 'Geometry (synthetic modules)', run: 'Real run' + (r.series ? ` (${r.series} run ${r.run}, read only)` : '')};
  $('dcmsg').innerHTML = `<b style="color:${r.ok ? 'var(--good)' : 'var(--bad)'}">${r.ok ? 'OK' : 'NOT OK'}</b>: ${n.PASS || 0} passed, ${n.FAIL || 0} failed, ${n.WARN || 0} warning(s), ${n.SKIP || 0} skipped` +
    (!r.raw ? ' · no raw-data directory configured: the real run is not checked' : '');
  $('dcrep').innerHTML = '<table>' + Object.keys(lay).map(L => {
    const cs = (r.checks || []).filter(c => c.layer === L); if (!cs.length) return '';
    return `<tr><th colspan="3">${esc(lay[L])}</th></tr>` + cs.map(c => `<tr><td style="color:${col[c.status]};font-weight:600;width:44px">${c.status}</td><td style="white-space:nowrap">${esc(c.name)}</td><td style="word-break:break-word">${esc(c.message)}</td></tr>`).join('');
  }).join('') + '</table>';
  const cap = {layout: 'Module layout (dot: raw pixel (0, 0); arrow: raw columns; dashed: CROP)', mean_frame: 'Mean of the shots read, log scale (+: beam centre; x: CROP centre)'};
  $('dcimg').innerHTML = Object.entries(r.images || {}).map(([k, u]) => `<figure style="margin:0;flex:1 1 420px;max-width:520px"><a href="${esc(u)}" target="_blank"><img src="${esc(u)}" style="width:100%;border:1px solid var(--line);border-radius:6px"></a><figcaption class="mute" style="font-size:11px">${esc(cap[k] || k)}</figcaption></figure>`).join('');
}

// ---- the run log from Google Sheets: the document's sheets kept as run logs (one CSV each), per run Cached and Log
const GSEC = 'Run log from Google Sheets';
let GS = null, GSL = null, GSSHEET = null;  // the shown sheet's table; the lists (documents, sheets); the shown sheet
function gsPanel() {
  GS = null; GSL = null; GSSHEET = null;
  const inp = (k, ph) => `<input type="text" id="c_${k}" value="${esc(P.config[k] ?? '')}" placeholder="${ph || ''}" onchange="gsSave()">`;
  return `<div id="br_gs" style="display:none">
    <div class="mute" style="margin:4px 0">The spreadsheet is read only; each tracked sheet has its own CSV with Cached and Log columns (Help: the Log codes, the key file and the steps).</div>
    <div class="cfg-grid"><label>Service-account key (JSON)</label><span class="row" style="gap:4px">${inp('gs_key')}<button class="b sm" type="button" onclick="openBrowser('file', 'c_gs_key')">Browse…</button></span>
      <label>Spreadsheet (document)</label><span class="row" style="gap:4px"><select id="c_gs_document" style="flex:1" onchange="gsSave().then(gsLists)"><option value="${esc(P.config.gs_document || '')}">${esc(P.config.gs_document || '(connect to list the documents)')}</option></select><button class="b sm" onclick="gsLists()" title="list the spreadsheets shared with the account and the document's sheets">Connect</button></span>
      <label>CSV directory</label><span class="row" style="gap:4px">${inp('gs_csv_dir', '(empty: <data directory>/run_logs)')}<button class="b sm" type="button" onclick="openBrowser('dir', 'c_gs_csv_dir')">Browse…</button></span></div>
    <div class="row" style="margin-top:6px"><b style="font-size:13px">Sheets</b><select id="gsnew" style="min-width:160px"><option value="">(connect to list the sheets)</option></select>
      <button class="b sm" onclick="gsAdd()" title="track the sheet and read it (nothing is written until you save)">Add</button>
      <button class="b sm p" onclick="gsUpdate(null)" title="read every sheet below again; nothing is written: the sheets whose CSV would change are marked 'save needed'">Update all</button><span class="mute" id="gsdocinfo"></span></div>
    <div class="list" style="max-height:20vh"><table id="gstracked"></table></div>
    <div class="row" style="margin-top:6px"><b style="font-size:13px" id="gstitle">Runs</b><input id="gsfilter" placeholder="filter …" size="16" oninput="gsFill()"><label class="mute"><input type="checkbox" id="gsonlylog" onchange="gsFill()"> only rows to check (new, corrected, Log, removals, unsaved)</label><span class="mute" id="gsinfo"></span></div>
    <div class="row"><span class="mute">write:</span><button class="b sm" onclick="gsTick('w', 'all')">all</button><button class="b sm" onclick="gsTick('w', 'ok')" title="all but the runs with DIR_NOT_EXIST or RAW_CORRUPTED">all without failures</button>
      <span class="mute" style="margin-left:10px">clear Log (verified):</span><button class="b sm" onclick="gsTick('c', 'all')">all shown with Log</button><button class="b sm" onclick="gsTick('c', 'none')">none</button></div>
    <div class="list" style="max-height:38vh"><table id="gstab"></table></div>
    <div class="row" style="justify-content:flex-end"><span class="mute" id="gsmsg"></span></div></div>`;
}
function gsHelp() {  // a guide to the Google Sheet tab
  const acct = GSL?.account || '(Connect shows it: the client_email of the key file)';
  $('gshelp')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="gshelp" style="z-index:50" onclick="if(event.target===this)this.remove()"><div class="modal" style="width:min(820px,96vw)">
    <div class="row"><b>The run log from Google Sheets: how to use it</b></div>
    <div style="overflow:auto;flex:1;min-height:0;font-size:13px;line-height:1.5">
    <p style="margin:4px 0"><b>First: the key file (once per Google account or beamtime; skip it if your group already has one).</b> The key belongs to a Google Cloud <i>service account</i>, a robot user that the GUI signs in as.</p>
    <ol style="padding-left:18px;margin:2px 0 8px">
      <li>Open <code>console.cloud.google.com</code> with your Google account and create a project (project selector at the top &gt; <i>New project</i>), or choose an existing one.</li>
      <li><i>APIs &amp; Services &gt; Library</i>: enable the <b>Google Sheets API</b> and the <b>Google Drive API</b> (Drive is needed to find a spreadsheet by its name).</li>
      <li><i>IAM &amp; Admin &gt; Service Accounts &gt; Create service account</i>: a name (e.g. <code>cdi-runlog</code>), <i>Create and continue</i>; no role is needed; <i>Done</i>.</li>
      <li>Open the new account &gt; tab <i>Keys</i> &gt; <i>Add key &gt; Create new key</i> &gt; <b>JSON</b> &gt; <i>Create</i>: the key file downloads. It is a password: keep it private; it cannot be downloaded again (make a new key if it is lost, and delete keys you no longer use).</li>
      <li>Copy it to the server, e.g. <code>scp key.json &lt;user&gt;@&lt;server&gt;:&lt;folder&gt;/</code>, then on the server <code>chmod 600 &lt;folder&gt;/key.json</code> (only you can read it), and choose it here with <i>Browse…</i>.</li>
      <li>In Google Sheets, <i>Share</i> the spreadsheet with the account's e-mail (<code>client_email</code> in the key file, ending in <code>iam.gserviceaccount.com</code>) as <b>Viewer</b>.</li>
    </ol>
    <p style="margin:2px 0 6px" class="mute">If the console refuses to create a key, an organisation policy forbids it: ask the account administrator.</p>
    <p style="margin:4px 0"><b>Then, in this tab:</b></p>
    <ol style="padding-left:18px;margin:4px 0">
      <li><b>Access.</b> The GUI reads the spreadsheet with a Google service account (read only, nothing is written to Google). Choose its key file (JSON) and share the spreadsheet in Google Sheets with the account's e-mail: <code>${esc(acct)}</code>.</li>
      <li><b>Connect</b> lists the spreadsheets shared with the account; choose the beamtime's document (e.g. <code>logbook</code>). Its sheets (tabs) then fill the drop-down: usually one per day, to keep each sheet short.</li>
      <li><b>Add</b> a sheet: it is read and kept in the list. Each sheet has its own CSV, <code>&lt;CSV directory&gt;/&lt;sheet&gt;.csv</code> (in a folder you can write; the beamtime's data folders are never written). Only the four run-log columns named in the Data settings are used (default Prefix, Run #, Fluence, Delay; the delay in ps); a prefix written once above its runs is carried down; rows with an empty cell are skipped.</li>
      <li><b>Update</b> (one sheet) or <b>Update all</b> reads the sheets again. Nothing is written: a sheet whose CSV would change is marked <b>save needed</b>, with what changed (new runs, corrections, Log entries, removals, Cached). The list shows when each sheet was read and saved here, and when the document was last edited.</li>
      <li><b>Show</b> a sheet to review its runs (● = not saved yet; "only rows to check" hides the rest):
        <ul style="margin:2px 0">
          <li><b>status</b>: new, corrected (the sheet changed its fluence or delay), not in the sheet, to remove, duplicate;</li>
          <li><b>Cached</b>: the run's photon cache exists (step 3a / 3b);</li>
          <li><b>Log</b>, newest first: <code>;P=..,D=..</code> the earlier values of a corrected run (data processed with them may need cleaning), <code>;DIR_NOT_EXIST</code> no raw directory, <code>;RAW_CORRUPTED</code> raw files that could not be read (steps 1 / 3a), <code>;DUPLICATE</code> a run listed twice, <code>;NOT_IN_SHEET</code> a run that left the sheet without being marked (kept, in case the sheet was trimmed by mistake).</li>
        </ul></li>
      <li><b>Check and decide.</b> Tick <b>clear Log</b> for the entries you have verified. Untick <b>write</b> for a run to remove (a failed run, a wrong row): it is left out of the CSV and shown struck through until it is removed from the Google Sheet too, then forgotten.</li>
      <li><b>Save</b> (in the list, with the current choices) or <b>Save this sheet's CSV</b> (after reviewing) writes the CSV and adds it to the run logs.</li>
      <li>Then <b>Run the needed steps</b> (Pipeline): step 1 indexes the new runs and takes corrected fluences / delays, and the steps that use them (per-case groups, delay tree) update.</li>
    </ol></div>
    <div class="row" style="justify-content:flex-end"><button class="b" onclick="$('gshelp').remove()">Close</button></div></div></div>`);
}
async function gsSave() { P = await post('/api/config', cfgValues(['gs_key', 'gs_document', 'gs_csv_dir'])); }
async function gsTask(url, body, msg) {
  $('gsinfo').textContent = msg || '...';
  const r = await post(url, body);
  if (r.error) { $('gsinfo').textContent = ''; toast(r.error, 8000); return null; }
  const t = await waitTask(r.task);
  if (t.status !== 'done') { $('gsinfo').textContent = 'failed: ' + (t.error || ''); toast(t.error || 'failed', 10000); return null; }
  $('gsinfo').textContent = ''; return t.result;
}
async function gsLists() {
  await gsSave();
  const r = await gsTask('/api/runlog/lists', {}, 'connecting …'); if (!r) return;
  GSL = r; const cur = P.config.gs_document || '';
  $('c_gs_document').innerHTML = (cur && !r.documents.some(d => d.name === cur) ? `<option value="${esc(cur)}">${esc(cur)} (not shared with the account)</option>` : '') +
    (cur ? '' : '<option value="">(choose)</option>') + r.documents.map(d => `<option value="${esc(d.name)}" ${d.name === cur ? 'selected' : ''}>${esc(d.name)}${d.modified ? ' · edited ' + esc(d.modified.slice(0, 16).replace('T', ' ')) : ''}</option>`).join('');
  gsTracked();
}
async function gsTracked() {
  const r = await post('/api/runlog/tracked', {}); const tr = r.tracked || [];
  const tracked = new Set(tr.map(x => x.sheet)), lu = GSL?.last_update;
  $('gsnew').innerHTML = GSL ? (GSL.sheets.filter(x => !tracked.has(x.title)).map(x => `<option value="${esc(x.title)}">${esc(x.title)} (${x.rows} rows)</option>`).join('') || '<option value="">(all sheets added)</option>') : '<option value="">(connect to list the sheets)</option>';
  const last = tr.map(x => x.updated).filter(Boolean).sort().pop();
  $('gsdocinfo').textContent = `${GSL ? `${P.config.gs_document || ''}: last edited ${lu ? lu.slice(0, 19).replace('T', ' ') : '?'} (UTC) · ` : ''}last saved here: ${last || 'never'}`;
  const PKIND = {add: 'new', remove: 'to remove', correct: 'corrected', log: 'Log', cached: 'Cached'};
  const pend = (x) => !x.pending ? '<span class="mute">not read in this session (Update)</span>' : x.pending.error ? `<span class="st-run">${esc(x.pending.error)}</span>`
    : x.pending.total ? `<span class="st-old" style="font-weight:600">save needed</span> <span class="mute">(${Object.entries(x.pending.by_kind).map(([k, n]) => `${n} ${PKIND[k] || k}`).join(', ')})</span>`
    : '<span class="ok">saved, no changes</span>';
  $('gstracked').innerHTML = tr.length ? '<tr><th>sheet</th><th>CSV</th><th>runs</th><th>read here</th><th>saved here</th><th>document edited (UTC)</th><th>since the last save</th><th></th></tr>' + tr.map(x => {
    const stale = lu && x.doc_update && lu > x.doc_update;
    return `<tr class="${x.sheet === GSSHEET ? 'sel' : ''}"><td><b>${esc(x.sheet)}</b></td><td class="mute" style="font-size:11px">${esc(x.csv)}${x.in_run_logs ? '' : ' <span class="st-run">(not in the run logs)</span>'}</td><td>${x.runs ?? '-'}</td>
      <td>${esc(x.read || 'never')}</td><td>${esc(x.updated || 'never')}</td><td>${esc((x.doc_update || '-').slice(0, 19).replace('T', ' '))}${stale ? ' <span class="st-old">edited since</span>' : ''}</td><td>${pend(x)}</td>
      <td style="white-space:nowrap"><button class="b sm" onclick="gsUpdate([${jsq(x.sheet)}])" title="read the sheet again (nothing is written)">Update</button><button class="b sm" onclick="gsShow(${jsq(x.sheet)}, false)" title="the runs, to review">Show</button>${x.pending?.total ? `<button class="b sm p" onclick="gsSaveSheet(${jsq(x.sheet)})" title="write the CSV with the current choices (new runs written, corrections noted in Log, runs marked for removal left out)">Save</button>` : ''}<button class="b sm danger" onclick="gsUntrack(${jsq(x.sheet)})" title="stop updating it; its CSV and run-log entry stay">×</button></td></tr>`; }).join('')
    : '<tr><td class="mute">no sheet added yet: connect, choose a sheet above and Add</td></tr>';
}
async function gsAdd() { const sh = $('gsnew').value; if (!sh) { toast('connect and choose a sheet first'); return; } await gsUpdate([sh]); }
async function gsUpdate(sheets) {  // read only: the sheets whose CSV would change are marked 'save needed'
  await gsSave();
  const r = await gsTask('/api/runlog/update', {sheets}, 'reading the sheet(s) …'); if (!r) return;
  $('gsmsg').innerHTML = 'read (nothing written): ' + r.map(x => `${esc(x.sheet)}: ${x.pending.total ? `<span class="st-old">save needed</span> (${x.pending.total} change(s)${x.flagged ? `, <span class="st-run">${x.flagged} with failures</span>` : ''})` : 'no changes'}`).join(' · ');
  await loadProject(); if (r.length === 1) await gsShow(r[0].sheet, false); else gsTracked();
}
async function gsSaveSheet(sh) {  // the CSV with the current choices (from the tracked list)
  const r = await post('/api/runlog/write', {sheet: sh, write: {}, clear: []});
  if (r.error) { toast(r.error, 8000); return; }
  $('gsmsg').innerHTML = `${esc(sh)}: CSV saved, ${r.written} runs (${r.left_out} to remove from the sheet)${r.added_to_run_logs ? '; added to the run logs' : ''}` +
    (r.changed_values ? ' · <b>corrected fluence / delay: run the needed steps (step 1, then 7b and the delay tree, which use the cases)</b>' : '');
  await loadProject(); if (GSSHEET === sh) gsShow(sh, false); else gsTracked(); loadStatus();
}
async function gsUntrack(sh) {
  if (!confirm(`Stop updating sheet ${sh}? Its CSV and its run-log entry stay.`)) return;
  await post('/api/runlog/untrack', {sheet: sh}); if (GSSHEET === sh) { GS = null; GSSHEET = null; $('gstab').innerHTML = ''; } await loadProject(); gsTracked();
}
async function gsShow(sh, read) {
  GSSHEET = sh; const r = await gsTask('/api/runlog/table', {sheet: sh, read_sheet: read}, 'reading …'); if (!r) return;
  GS = r; GS.rows.forEach(x => { x.clear = false; }); $('gstitle').textContent = `Runs of ${sh}`; gsFill(); gsTracked();
}
const GS_ST = {new: ['new', 'st-new'], changed: ['corrected', 'st-old'], same: ['', ''], 'not in the sheet': ['not in the sheet', 'st-run'], 'to remove': ['to remove from the sheet', 'st-opt'], duplicate: ['duplicate', 'st-run']};
function gsShown() {
  const f = ($('gsfilter')?.value || '').toLowerCase(), only = $('gsonlylog')?.checked;
  return GS.rows.filter(x => (!f || `${x.series} ${x.run} ${x.fluence} ${x.delay} ${x.Log} ${x.status}`.toLowerCase().includes(f))
    && (!only || x.Log !== ';' || x.status !== 'same' || !x.write || x.pending));
}
function gsFill() {
  if (!GS) return;
  const rows = gsShown(), n = (p) => GS.rows.filter(p).length;
  $('gsinfo').innerHTML = `${esc(GS.csv)}${GS.exists ? '' : ' (not saved yet)'} · ${GS.from_sheet ? `read ${esc(GS.info.read_at || '')}` : 'the CSV (Update to read the sheet)'}${GS.pending?.total ? ` · <span class="st-old">● ${GS.pending.total} unsaved change(s)</span>` : ''}` +
    ` · ${GS.rows.length} runs: ${n(x => x.write)} to write, ${n(x => x.Cached)} cached, ${n(x => x.Log !== ';')} with Log, ${n(x => x.status === 'new')} new, ${n(x => x.status === 'changed')} corrected, ${n(x => !x.write && x.status !== 'duplicate')} to remove` + (GS.info.dropped_incomplete ? `, ${GS.info.dropped_incomplete} incomplete row(s) in the sheet skipped` : '');
  $('gstab').innerHTML = `<tr><th title="written to the CSV; untick to remove the run">write</th><th></th><th>${esc(P.config.log_col_series || 'Prefix')}</th><th>${esc(P.config.log_col_run || 'Run #')}</th><th>${esc(P.config.log_col_fluence || 'Fluence')}</th><th>${esc(P.config.log_col_delay || 'Delay')}</th><th>Cached</th><th>Log</th><th title="clear the Log when saved (verified)">clear Log</th></tr>` +
    rows.map(x => { const st = GS_ST[x.status] || [x.status, '']; const gone = !x.write;
      return `<tr style="${gone ? 'color:#98a2b3;text-decoration:line-through' : ''}"><td style="text-decoration:none"><input type="checkbox" ${x.write ? 'checked' : ''} onchange="gsSet(${jsq(x.key)}, 'write', this.checked)"></td>
        <td style="white-space:nowrap">${x.pending ? '<span class="st-old" title="not saved yet">●</span> ' : ''}<span class="${st[1]}" style="font-size:11px">${gone && x.status !== 'duplicate' && x.status !== 'not in the sheet' ? 'to remove from the sheet' : st[0]}</span></td><td>${esc(x.series)}</td><td>${x.run}</td>
        <td>${x.fluence}</td><td>${x.delay}</td><td class="${x.Cached ? 'ok' : 'mute'}">${x.Cached ? '✓' : '–'}</td>
        <td style="color:${gone ? 'inherit' : x.flags.length ? '#b42318' : x.Log !== ';' ? '#b54708' : 'inherit'};font-family:monospace;font-size:11px">${esc(x.Log)}</td>
        <td>${x.Log !== ';' && x.write ? `<input type="checkbox" ${x.clear ? 'checked' : ''} onchange="gsSet(${jsq(x.key)}, 'clear', this.checked)">` : ''}</td></tr>`; }).join('');
}
function gsSet(key, what, v) { const x = GS.rows.find(y => y.key === key); x[what] = v; gsFill(); }
function gsTick(what, how) {
  const shown = new Set(gsShown().map(x => x.key));
  GS.rows.forEach(x => {
    if (what === 'w') x.write = how === 'all' ? x.status !== 'duplicate' : x.status !== 'duplicate' && !x.flags.some(f => ['DIR_NOT_EXIST', 'RAW_CORRUPTED'].includes(f));
    else x.clear = how === 'all' ? (shown.has(x.key) && x.Log !== ';' && x.write) || x.clear : false;
  });
  gsFill();
}
async function gsWrite() {
  if (!GS) { toast('show or update a sheet first'); return; }
  const write = Object.fromEntries(GS.rows.map(x => [x.key, !!x.write])), clear = GS.rows.filter(x => x.clear).map(x => x.key);
  const r = await post('/api/runlog/write', {sheet: GSSHEET, write, clear});
  if (r.error) { toast(r.error, 8000); return; }
  $('gsmsg').innerHTML = `${esc(GSSHEET)}: ${r.written} runs written (${r.cleared} Log(s) cleared, ${r.with_log} with Log), ${r.left_out} to remove from the sheet${r.added_to_run_logs ? '; added to the run logs' : ''}` +
    (r.changed_values ? ' · <b>corrected fluence / delay: run the needed steps (step 1, then 7b and the delay tree, which use the cases)</b>' : '');
  toast(`${GSSHEET}: CSV saved`, 5000); await loadProject(); gsShow(GSSHEET, false); loadStatus();
}

// ---------------- Pipeline: steps, jobs, resources
// the steps with their state: done / to run / outdated (why) / new data (update only the new runs) / after an
// earlier step; "Run the needed steps" runs them in order (the server finds the state again after each step)
let STEPS = [], STATUS = null;
const STATE_TXT = {done: ['✓ done', 'st-ok'], run: ['● to run', 'st-run'], outdated: ['↻ outdated', 'st-old'], update: ['+ new data', 'st-new'],
  running: ['… running', 'st-busy'], optional: ['○ optional', 'st-opt'], skip: ['– not used', 'st-opt'], blocked: ['✕ blocked', 'st-run']};
async function loadSteps() { STEPS = await get('/api/steps'); await loadStatus(); }
async function loadStatus() {
  const r = await get('/api/status'); if (r.error) { $('stepsum').textContent = r.error; return; }
  STATUS = r; const help = Object.fromEntries(STEPS.map(s => [s.step, s.help]));
  const by = Object.fromEntries(r.steps.map(x => [x.step, x]));
  const i3 = r.steps.findIndex(x => x.step === 's3a_cache') + 1 || 4;  // step 3b after 3a
  const rows = [...r.steps.slice(0, i3), {step: 's3b_cache_runs', number: '3b', title: 'Cache chosen runs', state: 'manual', reasons: [], notes: []}, ...r.steps.slice(i3)];
  $('steps').innerHTML = '<tr><th>#</th><th>step</th><th>state</th><th></th></tr>' + rows.map(x => {
    const [txt, cls] = STATE_TXT[x.state] || ['', 'st-opt'];
    const why = [...x.reasons, ...(x.blocked_by ? [x.blocked_by] : [])].map(esc).join('; ');
    const after = x.after?.length && !['running', 'skip'].includes(x.state) ? `<span class="st-after" title="an earlier step has to run first; this one may then have to run too">after ${x.after.map(esc).join(', ')}</span>` : '';
    return `<tr><td style="width:30px;color:var(--mute)"><b>${esc(x.number)}</b></td><td><b>${esc(x.title)}</b><div class="mute" style="font-size:11px">${esc(help[x.step] || '')}</div></td>
      <td style="min-width:170px">${txt ? `<span class="st ${cls}">${txt}</span>` : ''}${after}${why ? `<div class="st-why">${why}</div>` : ''}${x.notes?.length ? `<div class="mute" style="font-size:11px">${x.notes.map(esc).join('; ')}</div>` : ''}</td>
      <td style="white-space:nowrap">${stepButtons(x)}</td></tr>`;
  }).join('');
  const ch = r.chain || {};
  $('chainbar').innerHTML = ch.active ? `<span class="st st-busy">Running the needed steps${ch.target ? ' up to ' + esc(by[ch.target]?.number || '') : ''}</span> ${esc(ch.msg || '')} <button class="b sm danger" onclick="chainStop()">stop after this step</button>`
    : (ch.msg ? `<span class="mute">last run of the needed steps: ${esc(ch.msg)}</span>` : '');
  $('runneeded').disabled = !!ch.active || !r.plan.length;
  $('stepsum').innerHTML = r.plan.length ? `to run now: ${r.plan.map(p => `<b>${esc(p.number)}</b>${p.mode === 'add' ? ' (new data)' : ''}`).join(', ')}` +
    (r.likely.length ? ` · then probably ${r.likely.map(p => esc(p.number)).join(', ')}` : '') : (r.steps.some(x => x.state === 'running') ? 'steps running' : '<span class="ok">all steps up to date</span>');
}
function stepButtons(x) {
  const b = (label, js, cls = '', title = '') => `<button class="b sm ${cls}" onclick="${js}" title="${esc(title)}">${label}</button>`;
  if (x.step === 's3b_cache_runs') return b('choose runs…', 'openCacheRuns()');
  if (x.state === 'running') return '<span class="mute">running</span>';
  if (x.state === 'skip') return '';
  if (x.blocked_by) return b('run', `runStep('${x.step}')`, '', x.blocked_by);
  if (x.state === 'update' && x.mode === 'add') return b('update the new data', `runStep('${x.step}', {mode: 'add'})`, 'p', 'only the new or changed runs; the earlier runs are kept as they are') +
    ' ' + b('all again', `runStep('${x.step}', {mode: 'full'})`, '', 'everything again (the global parameters fitted again; the later steps then run on everything)');
  if (['run', 'outdated', 'update'].includes(x.state)) return b('run', `runStep('${x.step}', {mode: '${x.mode || 'full'}'})`, 'p');
  if (x.step === 's7b_group_cases') return b('run (all cases)', `runStep('${x.step}')`, '', 'the per-case grouping of every case (one case: the Groups tab)');
  return b(x.state === 'optional' ? 'run' : 'run again', `runStep('${x.step}', {again: true})`, '', x.state === 'done' ? 'up to date: run it again anyway' : '');
}
async function runStep(s, extra) {
  extra = extra || {};
  const st_ = STATUS?.steps.find(x => x.step === s);  // optional (+ steps before their first run) or up to date
  if (extra.again && !confirm(st_?.state === 'optional' ? `Step ${st_?.number || ''} is optional. Run it now?` : `Step ${st_?.number || ''} is up to date. Run it again anyway?\n(The later steps may then have to run again too.)`)) return;
  const r = await post('/api/run', {step: s, ...extra});
  if (r.kind === 'vlm') { const c = await vlmAsk(r.info); if (c) runStep(s, {...extra, vlm: c, again: false}); return; }
  if (r.kind === 'outdated' || r.kind === 'missing') { stepChoice(s, r, extra); return; }
  if (r.error) toast(r.error, 7000); else toast(`started: ${r.job}`);
  loadJobs(); loadStatus();
}
function stepChoice(s, r, extra) {  // the steps before are not up to date: run them first, or (if only outdated) this one anyway
  const n = STATUS?.steps.find(x => x.step === s)?.number || s;
  $('scbg')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="scbg"><div class="modal" style="width:min(620px,94vw)">
    <b>Step ${esc(n)}: ${r.kind === 'missing' ? 'an earlier step has to run first' : 'the earlier steps are not up to date'}</b>
    <div>${esc(r.error)}</div>
    <div class="mute" style="font-size:12px">${r.kind === 'missing' ? 'This step needs their results.' : 'Running this step now uses the earlier results as they are; it then has to run again after them.'}</div>
    <div class="row" style="justify-content:flex-end"><button class="b p" onclick="$('scbg').remove();chainStart('${s}')">Run the needed steps up to ${esc(n)}</button>
      ${r.kind === 'outdated' ? `<button class="b" onclick="$('scbg').remove();runStep('${s}', ${esc(JSON.stringify({...extra, force: true, again: false}))})">Run only step ${esc(n)} now</button>` : ''}
      <button class="b" onclick="$('scbg').remove()">Cancel</button></div></div></div>`);
}
async function chainStart(target, vlm) {
  const r = await post('/api/chain', {action: 'start', target: target || null, vlm: vlm || null});
  if (r.kind === 'vlm') { const c = await vlmAsk(r.info); if (c) chainStart(target, c); return; }
  if (r.error) toast(r.error, 7000); else toast(r.chain?.msg || 'started');
  loadJobs(); loadStatus();
}
function runNeeded() {
  const pl = STATUS?.plan || []; if (!pl.length) { toast('all steps are up to date'); return; }
  if (!confirm('Run these steps in order?\n' + pl.map(p => `${p.number} ${p.title}${p.mode === 'add' ? ' (new data only)' : ''}`).join('\n') +
    (STATUS.likely.length ? `\nthen, if needed, ${STATUS.likely.map(p => p.number).join(', ')}` : '') + '\n\nEach step starts after the one before has finished; a failed step stops the run.')) return;
  chainStart(null);
}
// the VLM is never unloaded without asking: a step that may use its GPU asks first (run alongside, the
// default while the GPU has room; unload the assistant and run; cancel) -> 'alongside' | 'unload' | null
const VLM_ROOM_GB = 8;
function vlmAsk(q) {
  return new Promise(res => {
    const room = Object.values(q.free_gb || {}).every(x => x >= VLM_ROOM_GB);
    const done = (c) => { $('vqbg').remove(); res(c); };
    $('vqbg')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="vqbg"><div class="modal" style="width:min(560px,94vw)">
      <b>Start ${esc(q.title || q.step)}?</b>
      <div>The assistant (VLM) is loaded on GPU ${esc((q.vlm_gpus?.length ? q.vlm_gpus : q.shared).join(', '))}${q.busy ? ' and is answering now' : ''}; this step may use GPU ${esc(q.shared.join(', '))}.</div>
      <div class="mute" style="font-size:12px">Free GPU memory now: ${Object.entries(q.free_gb || {}).map(([g, x]) => `GPU ${g} ${x} GB`).join(', ') || 'unknown'}. Running alongside keeps the assistant; the step may then run short of memory${room ? '' : ' (little room now)'}. Unloading ${q.busy ? 'stops its answer and ' : ''}frees its memory (Load brings it back).</div>
      <div class="row" style="justify-content:flex-end"><button class="b ${room ? 'p' : ''}" id="vqa">Run alongside</button>
        <button class="b ${room ? '' : 'p'}" id="vqu">Unload the assistant and run</button><button class="b" id="vqc">Cancel</button></div></div></div>`);
    $('vqa').onclick = () => done('alongside'); $('vqu').onclick = () => done('unload'); $('vqc').onclick = () => done(null);
  });
}
async function chainStop() { await post('/api/chain', {action: 'stop'}); loadStatus(); }

// ---- the files made by the GUI and its steps: inspect and delete (the steps' state then shows what to run again)
let FILES = [];
const fmtB = (n) => n >= 1e12 ? (n / 1e12).toFixed(2) + ' TB' : n >= 1e9 ? (n / 1e9).toFixed(2) + ' GB' : n >= 1e6 ? (n / 1e6).toFixed(1) + ' MB' : n >= 1e3 ? (n / 1e3).toFixed(0) + ' kB' : n + ' B';
const KIND = {regen: ['', 'made again by its step'], temp: ['', 'made again when needed'], user: ['your work', 'your own work: NOT made again'], input: ['🔒', 'an input or the configuration: not deletable here']};
async function openFiles() {
  $('flbg')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="flbg"><div class="modal" style="width:min(1100px,97vw);max-height:90vh">
    <div class="row"><b>Files of the CDI Workbench</b> <span class="hint" title="Everything the steps and the GUI wrote, by kind; tick and delete what you no longer need — the Steps table then shows which steps make it again. 🔒 inputs are listed only.">ⓘ</span></div>
    <div class="list" id="fllist" style="min-height:360px"><div class="mute" style="padding:8px">reading the directories …</div></div>
    <div class="row"><span id="flsel" class="mute"></span><span style="flex:1"></span>
      <button class="b danger" onclick="deleteFiles()">Delete the ticked</button><button class="b" onclick="loadFiles()">Refresh</button><button class="b" onclick="$('flbg').remove()">Close</button></div></div></div>`);
  loadFiles();
}
async function loadFiles() {
  const keep = new Set([...document.querySelectorAll('.flsel:checked')].map(x => x.value));
  FILES = await get('/api/files'); if (FILES.error) { $('fllist').innerHTML = esc(FILES.error); return; }
  $('fllist').innerHTML = FILES.map((c, ci) => {
    const tot = c.size ?? c.items.reduce((a, x) => a + x.size, 0), big = c.items.length > 25;
    const rows = c.items.map(x => { const [tag, tip] = KIND[x.kind] || ['', ''];
      return `<tr class="flrow" data-t="${esc((x.label + ' ' + x.note).toLowerCase())}"><td>${x.kind === 'input' ? '🔒' : `<input type="checkbox" class="flsel" value="${esc(x.id)}" data-size="${x.size}" data-kind="${x.kind}" data-label="${esc(x.label)}" ${keep.has(x.id) ? 'checked' : ''} onchange="flCount()">`}</td>
        <td title="${esc(x.paths.join('\n'))}">${esc(x.label)}${tag && x.kind !== 'input' ? ` <span class="st st-old" title="${esc(tip)}">${tag}</span>` : ''}</td><td style="text-align:right">${fmtB(x.size)}</td><td class="mute">${x.files}</td>
        <td class="mute">${x.mtime ? new Date(x.mtime * 1000).toLocaleString() : ''}</td><td class="mute" title="${esc(tip)}">${x.step ? (/^[0-9+]/.test(x.step) ? 'step ' : '') + esc(x.step) : esc(tip)}</td><td class="mute" style="font-size:11px">${esc(x.note)}</td></tr>`; }).join('');
    return `<details class="cfg-sec" ${big ? '' : 'open'}><summary>${esc(c.category)} <span class="mute">· ${c.items.length} item(s), ${fmtB(tot)}${c.note ? ' · ' + esc(c.note) : ''}</span></summary>
      ${big ? `<div class="row" style="padding:4px 8px"><input placeholder="filter …" size="18" oninput="flFilter(this, ${ci})"><button class="b sm" onclick="flTick(${ci}, true)">tick all shown</button><button class="b sm" onclick="flTick(${ci}, false)">untick all</button></div>` : ''}
      <table id="flcat${ci}"><tr><th></th><th>item</th><th style="text-align:right">size</th><th>files</th><th>modified</th><th>made by</th><th></th></tr>${rows}</table></details>`;
  }).join('');
  flCount();
}
function flFilter(inp, ci) { const f = inp.value.toLowerCase(); document.querySelectorAll(`#flcat${ci} .flrow`).forEach(r => { r.style.display = !f || r.dataset.t.includes(f) ? '' : 'none'; }); }
function flTick(ci, on) { document.querySelectorAll(`#flcat${ci} .flrow`).forEach(r => { const c = r.querySelector('.flsel'); if (c && (!on || r.style.display !== 'none')) c.checked = on; }); flCount(); }
function flCount() { const t = [...document.querySelectorAll('.flsel:checked')]; $('flsel').textContent = t.length ? `${t.length} ticked, ${fmtB(t.reduce((a, x) => a + +x.dataset.size, 0))}` : ''; }
async function deleteFiles() {
  const t = [...document.querySelectorAll('.flsel:checked')]; if (!t.length) { toast('tick items first'); return; }
  const user = t.filter(x => x.dataset.kind === 'user').map(x => x.dataset.label);
  if (!confirm(`Delete ${t.length} item(s), ${fmtB(t.reduce((a, x) => a + +x.dataset.size, 0))}?` + (user.length ? `\n\nYOUR OWN WORK among them (not made again by any step):\n- ${user.join('\n- ')}` : '') + '\n\nThis cannot be undone.')) return;
  if (user.length && !confirm(`Really delete your own work (${user.length} item(s))?`)) return;
  const r = await post('/api/files/delete', {ids: t.map(x => x.value)});
  if (r.error) { toast(r.error, 7000); return; }
  BINCACHE.clear(); dropThumbs(); toast(`deleted ${r.deleted.length} item(s), ${fmtB(r.freed)}` + (r.refused.length ? ' · not deleted: ' + r.refused.join('; ') : ''), 7000);
  await loadFiles(); loadStatus(); CASES = []; HL = []; HLALL = []; HTICK.clear(); RK = null; TREE_STAMP = null;  // the tabs load again
}
let shownLog = null;
let JOBSIG = '';
async function loadJobs() {
  const js = await get('/api/jobs');
  const sig = js.map(j => j.id + j.running).join(); if (sig !== JOBSIG) { JOBSIG = sig; loadStatus(); }  // a job started or ended
  $('jobs').innerHTML = js.length ? '<tr><th>job</th><th>progress</th><th>status</th><th>time</th><th></th></tr>' + js.slice(0, 15).map(j => {
    const pr = j.progress == null ? null : Math.round(100 * j.progress);
    const st = j.waiting ? '<span class="mute" title="the long one-GPU steps run one per GPU, in the order started">waiting for a GPU</span>' : j.running ? 'running' + (j.gpu != null ? ` <span class="mute">(GPU ${j.gpu})</span>` : '') : (j.stopped ? 'stopped' : (j.returncode === 0 ? '<span class="ok">done</span>' : `<span class="excl">failed (exit code ${j.returncode})</span>`));
    return `<tr title="${esc(j.cmd)}"><td>${esc(j.title || j.step)}<div class="mute" style="font-size:10px;max-width:260px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis">${esc(j.last)}</div></td>
      <td style="width:150px"><div class="bar ${j.running ? '' : 'g'}"><i style="width:${pr ?? (j.running ? 3 : 0)}%"></i></div><span class="mute">${pr == null ? '' : pr + ' %'}${j.running && j.eta != null ? ' · ETA ' + fmtDur(j.eta) : ''}</span></td>
      <td>${st}</td><td>${fmtDur(j.seconds)}</td><td><button class="b sm" onclick="showLog('${j.id}')">log</button>
      ${j.running ? `<button class="b sm danger" onclick="stopJob('${j.id}')">stop</button>` : ''}</td></tr>`;
  }).join('') : '<tr><td class="mute">no jobs</td></tr>';
  if (shownLog) showLog(shownLog, true);
}
async function clearJobs() { await post('/api/jobs/clear', {}); closeLog(); loadJobs(); }
function closeLog() { shownLog = null; $('log').style.display = 'none'; $('logbar').style.display = 'none'; }
async function stopJob(id) { if (!confirm('Stop ' + id + '?')) return; const r = await post('/api/stop', {id}); toast(r.stopped ? 'stopped' : 'not running'); loadJobs(); }
async function showLog(id, quiet) {
  shownLog = id; const l = $('log'); l.style.display = ''; $('logbar').style.display = ''; $('logname').textContent = id;
  const atEnd = l.scrollTop + l.clientHeight >= l.scrollHeight - 20; l.textContent = (await get('/api/log?id=' + id)).log; if (!quiet || atEnd) l.scrollTop = 1e9;
}
async function loadRes() {
  const r = await get('/api/resources');
  const bar = (f, cls) => `<div class="bar ${f > 0.9 ? 'r' : f > 0.7 ? 'w' : cls || ''}"><i style="width:${Math.round(100 * Math.min(1, f))}%"></i></div>`;
  $('res').innerHTML = '<table>' + r.gpus.map(g => `<tr><td>GPU ${g.index}</td><td class="mute">${esc(g.name)}</td>
    <td class="mute" title="${esc(g.precision)}">${g.bf16 ? 'BF16' : 'no BF16'}</td><td style="width:120px">${bar(g.util / 100)}<span class="mute">${g.util} %</span></td><td style="width:140px">${bar(g.mem_used / g.mem_total)}<span class="mute">${(g.mem_used / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(0)} GB</span></td><td class="mute">${g.temp} °C</td></tr>`).join('') +
    `<tr><td>CPU</td><td class="mute">${r.cpus} threads</td><td>${bar(r.load[0] / r.cpus)}<span class="mute">load ${r.load[0].toFixed(1)}</span></td><td></td><td></td></tr>
     <tr><td>RAM</td><td></td><td colspan="2">${bar(r.ram_used / r.ram_total)}<span class="mute">${r.ram_used.toFixed(0)} / ${r.ram_total.toFixed(0)} GB</span></td><td></td></tr>
     <tr><td>disk</td><td class="mute">data directory</td><td colspan="2">${r.disk_total ? bar(1 - r.disk_free / r.disk_total) + `<span class="mute">${r.disk_free.toFixed(1)} TB free of ${r.disk_total.toFixed(1)} TB</span>` : ''}</td><td></td></tr></table>`;
  $('resmini').innerHTML = r.gpus.map(g => `GPU${g.index} ${g.util}% ${(g.mem_used / 1024).toFixed(0)}G`).join(' · ') + ` · load ${r.load[0].toFixed(0)}`;
}

// ---------------- Pipeline: assistant (chat bubbles; Load / Unload at the top; the prompt only while
// the VLM is loaded; a spinner while it loads, then its greeting; every VLM task here: questions, comments, group names).
// The conversation and the running task live on the server (a reload shows both, as Refine): the page draws them
// from /api/assistant/log and follows the task until it ends
const bubble = (who, html, id) => `<div class="msg ${who}"${id ? ` id="${id}"` : ''}>${html}</div>`;
const txtHtml = (t) => esc(t).replace(/\n/g, '<br>');
let VLMST = {loaded: false, loading: false}, ABUSY = false, CHAT = [], FOLLOW = null;
const VLM_TITLES = {};  // the controls' own titles, restored once the VLM is available
function vlmUI(st) {
  if (st) VLMST = st;
  const off = VLMST.available === false;  // no VLM configured or installed: the assistant and the naming are disabled
  const busy = VLMST.loading || VLMST.freeing, on = VLMST.loaded && !busy && !off;
  ABUSY = !!VLMST.busy || FOLLOW !== null;
  $('vlmst').textContent = off ? 'not available' : VLMST.loading ? 'loading …' : VLMST.freeing ? 'freeing GPU memory …' : VLMST.loaded ? `loaded${VLMST.precision && VLMST.precision !== 'auto' ? ' · ' + VLMST.precision : ''}${VLMST.engine === 'vllm' ? ' · vLLM' : ''}` : 'not loaded';
  $('vlmst').style.color = on ? '#15803d' : off ? '#b45309' : '';
  $('vlmst').title = off ? (VLMST.reason || 'VLM not configured') : '';
  $('vlmload').disabled = off || VLMST.loaded || busy || ABUSY; $('vlmunload').disabled = !(VLMST.loaded || ABUSY) || VLMST.freeing;
  ['msg', 'sendb', 'ataskb', 'anameb'].forEach(id => { $(id).disabled = !on || ABUSY; });
  ['vlmload', 'sendb', 'ataskb', 'anameb'].forEach(id => {
    if (!(id in VLM_TITLES)) VLM_TITLES[id] = $(id).title;
    if (off) $(id).title = VLMST.reason || 'VLM not configured'; else if (id !== 'ataskb') $(id).title = VLM_TITLES[id];
  });
  $('sendb').style.display = ABUSY && !VLMST.loading ? 'none' : ''; $('stopb').style.display = ABUSY && !VLMST.loading ? '' : 'none';
  $('msg').placeholder = off ? (VLMST.reason || 'VLM not configured') : on ? 'Ask the assistant … (Enter: send · Shift+Enter: new line)' : busy ? $('vlmst').textContent : 'Load the assistant (top right) to chat';
  $('vlmspin').style.display = VLMST.loading ? '' : 'none';
  const note = $('vlmoff');
  if (off && !note) $('chat').insertAdjacentHTML('beforebegin', `<div id="vlmoff" class="mute" style="font-size:12px;margin:4px 0">${esc(VLMST.reason || 'VLM not configured')}</div>`);
  else if (off) note.textContent = VLMST.reason || 'VLM not configured';
  else if (note) note.remove();
}
async function vlmPoll() { try { vlmUI(await get('/api/vlm/status')); } catch (e) { /* the next poll */ } }
// an action the assistant proposes, in words (the exact form in the tooltip); an unknown or malformed one: the raw form
function actionText(a) {
  try {
    const hit = (k) => String(k).replaceAll('|', ' · '), arr = (x) => (Array.isArray(x) ? x : []);
    const n = (hs) => `${arr(hs).length} hit${arr(hs).length === 1 ? '' : 's'}`, eg = (hs) => ` (${hit(arr(hs)[0])}${arr(hs).length > 1 ? ', …' : ''})`;
    const step = (id) => { const x = (STEPS || []).find(y => y.step === id); return x ? `step ${x.number} · ${x.title}` : null; };
    const groups = (g) => { g = arr(g); return g.length ? `group${g.length === 1 ? '' : 's'} ${g.join(', ')}` : null; };
    switch (a?.type) {
      case 'set_config': {
        const sc = SCHEMA.find(x => x.key === a.key); if (!sc) break;
        const o = optList(sc.options).find(x => String(x.value ?? '') === String(a.value ?? ''));
        const v = o ? o.text : Array.isArray(a.value) ? a.value.join(', ') || '(none)' : a.value == null || a.value === '' ? '(empty)' : String(a.value);
        return `set ${sc.label} = ${v}`;
      }
      case 'run_step': {
        const st = step(a.step); if (!st) break;
        const [f, d] = String(a.case || '').split(',');
        return `run ${st}` + (a.case ? ` for fluence ${withU(f, FU())}, delay ${withU(d, DU())}` : '') + (a.runs ? ` for ${String(a.runs).split(',').map(r => r.trim().replace(/:([^:]*)$/, ' run $1')).join(', ')}` : '');
      }
      case 'run_needed': { if (!a.up_to) return 'run the needed steps'; const st = step(a.up_to); if (st) return `run the needed steps up to ${st}`; break; }
      case 'stop_job': if (a.id != null) return `stop job ${a.id}`; break;
      case 'keep_groups': { const g = groups(a.groups); if (g) return `keep ${g}`; break; }
      case 'exclude_groups': { const g = groups(a.groups); if (g) return `exclude ${g}`; break; }
      case 'reset_selection': return 'back to the default exclusion of groups';
      case 'label_hits': { const L = {'1': 'Single', '0': 'Multiple', '-1': 'Non-hit'}[String(a.label)]; if (L && arr(a.hits).length) return `label ${n(a.hits)} ${L}${eg(a.hits)}`; break; }
      case 'show_group': if (a.group != null) return `open group ${a.group} in Hits`; break;
      case 'refine_hits': if (arr(a.hits).length) return `send ${n(a.hits)} to Refine${eg(a.hits)}`; break;
      case 'view_run': { const rs = arr(a.runs); if (rs.length) return `open ${rs.length} run${rs.length === 1 ? '' : 's'} in the Run viewer (${rs.slice(0, 2).map(r => `${r.series} run ${r.run}`).join(', ')}${rs.length > 2 ? ', …' : ''})`; break; }
    }
  } catch (err) { /* the raw form below */ }
  return JSON.stringify(a);
}
function chatEntry(e) {  // one entry of the conversation as a bubble (its Apply buttons until applied)
  const d = e.data || {}, ap = d.applied || {};
  const applyBtn = (k, label, tip) => { const t = tip ? ` title="${esc(tip)}"` : '';
    return ap[String(k)] ? `<span class="act"${t}>${esc(label)} · applied</span>`
      : `<span class="act"${t}>${esc(label)} <button class="b sm" onclick="applyEntry(${e.id}, ${k === null ? 'null' : k})">Apply</button></span>`; };
  if (e.role === 'user') return bubble('u', txtHtml(e.text));
  if (e.role === 'system') return bubble('s', esc(e.text));
  if (e.kind === 'comment') return bubble('a', fmtComment(e.text) + applyBtn(null, 'save to the Delay tree'));
  if (e.kind === 'names') {
    const pc = d.mode && d.mode !== 'groups', rows = d.names || [];
    return bubble('a', `<div class="dtable"><table class="mdt"><tr>${pc ? '<th>case</th>' : ''}<th>group</th><th>hits</th><th>name</th><th>category</th><th>description</th></tr>${rows.map(x => `<tr>${pc ? `<td>${esc(x.case)}</td>` : ''}<td>${x.group}</td><td>${x.n}</td><td>${esc(x.name || '–')}</td><td>${esc(x.category || '–')}</td><td>${esc(x.description || x.raw || '')}</td></tr>`).join('')}</table></div>` + applyBtn(null, 'use these names'));
  }
  const acts = (d.actions || []).map((a, k) => applyBtn(k, actionText(a), 'the action exactly: ' + JSON.stringify(a))).join('');
  const th = d.thinking ? `<details class="mute" style="margin-top:4px"><summary>reasoning (${d.thinking_tokens} tokens, ${d.thinking_seconds} s${d.budget_reached ? ', budget reached' : ''})</summary><div style="white-space:pre-wrap">${esc(d.think || '')}</div></details>` : '';
  return bubble('a', fmtComment(e.text) + (acts ? `<div>${acts}</div>` : '') + th);
}
async function loadChat() {  // the conversation from the server; a running task followed until it ends
  let r; try { r = await get('/api/assistant/log'); } catch (e) { return; }
  CHAT = r.log || [];
  const atEnd = $('chat').scrollTop + $('chat').clientHeight >= $('chat').scrollHeight - 30;
  $('chat').innerHTML = CHAT.map(chatEntry).join('');
  const t = r.task && r.task.status === 'running' ? r.task : null;
  if (t && t.kind !== 'vlm_load') $('chat').insertAdjacentHTML('beforeend', bubble('w', `${esc(t.msg || 'working')} … ${Math.round(Date.now() / 1000 - t.start)} s`, 'wait'));
  if (atEnd || t) $('chat').scrollTop = 1e9;
  vlmUI(r);
  if (t && FOLLOW !== t.id) follow(t.id);
}
async function follow(id) {  // waits for the assistant's task (also one started before a reload), then redraws
  FOLLOW = id; vlmUI();
  await waitTask(id, tt => { const w = $('wait'); if (w) w.textContent = `${tt.msg || 'working'} … ${Math.round(Date.now() / 1000 - tt.start)} s`;
    if (tt.kind === 'vlm_load') $('vlmspinmsg').textContent = `${tt.msg || 'loading'} … ${Math.round(Date.now() / 1000 - tt.start)} s`; });
  FOLLOW = null; await loadChat();
}
async function startAssist(url, body) {  // a VLM task of the tile (logged on the server)
  const r = await post(url, body).catch(e => ({error: String(e)}));
  if (r.error || !r.task) { toast((r.error || 'not started').replace(/^\w+Error: /, ''), 6000); return; }
  await loadChat();
}
async function vlmLoad() { $('vlmspinmsg').textContent = `loading ${VLM_NAME} …`; VLMST.loading = true; vlmUI(); await startAssist('/api/vlm/load', {}); }
async function vlmUnload() { await post('/api/unload', {}); vlmPoll(); setTimeout(loadChat, 500); }
async function vlmStop() { $('stopb').disabled = true; $('stopb').textContent = 'stopping …'; await post('/api/vlm/stop', {}).catch(() => {}); setTimeout(() => { $('stopb').disabled = false; $('stopb').textContent = 'Stop'; }, 1500); }
async function clearChat() {
  if (ABUSY) { toast('the assistant is working: stop it first'); return; }
  if (!confirm('Clear the conversation? Comments and names not yet applied, and the experiment facts you gave, are cleared too (the last conversation is kept as assistant.json.bak).')) return;
  await post('/api/assistant/clear', {}); loadChat();
}
function growMsg() { const m = $('msg'); m.style.height = 'auto'; m.style.height = Math.min(m.scrollHeight + 2, 220) + 'px'; }
async function send() {
  const m = $('msg').value.trim(); if (!m || $('sendb').disabled) return;
  const subject = curSubject(); if (subject === false) return;
  $('msg').value = ''; growMsg();
  await startAssist('/api/chat', {message: m, subject, subject_text: subject ? SUBJ[+$('asubj').value]?.text : '', thinking: $('athink').checked, effort: $('aeffort').value});
}
// what the assistant is shown (a group, all groups, the hit in Hits, a delay-tree panel), and the
// tasks of a subject: the comment on a delay-tree panel, the names of the groups (both with your messages as
// their information; saved on Apply)
let SUBJ = [];
async function loadSubjects() {
  const keep = $('asubj').value; SUBJ = await get('/api/assistant/subjects').catch(() => []);
  $('asubj').innerHTML = '<option value="">nothing</option>' + (SUBJ || []).map((x, i) => `<option value="${i}">${esc(x.text)}</option>`).join('');
  if ([...$('asubj').options].some(o => o.value === keep)) $('asubj').value = keep;
  subjChanged();
}
function curSubject() {  // the chosen subject (null: none; false: not available)
  const i = $('asubj').value; if (i === '') return null;
  const s_ = {...SUBJ[+i].subject};
  if (s_.kind === 'hit') { s_.key = curKey(); if (!s_.key) { toast('no hit shown in Hits'); return false; } }
  return s_;
}
function subjChanged() {
  const s_ = $('asubj').value === '' ? null : SUBJ[+$('asubj').value]?.subject, b = $('ataskb');
  b.style.display = s_?.kind === 'tree' ? '' : 'none';
  b.textContent = 'Write comment';
  b.title = VLMST.available === false ? (VLMST.reason || 'VLM not configured') : `${VLM_NAME} writes the comment on this delay-tree panel from its image and numbers, with what you wrote in this conversation (e.g. the photon energy, the sample–detector distance, the pixel size and the binning for sizes in nm); your message, if any, is added. Saved to the Delay tree on Apply.`;
}
async function assistTask() {  // the comment on the delay-tree panel shown (saved on Apply)
  const s_ = curSubject(); if (!s_ || s_.kind !== 'tree' || $('ataskb').disabled) return;
  const m = $('msg').value.trim(); $('msg').value = ''; growMsg();
  await startAssist('/api/assistant/comment', {subject: s_, subject_text: SUBJ[+$('asubj').value].text, message: m});
}
async function nameCases() {  // the cases with per-case groups (step 7b) for "Name groups"
  const cs = await get('/api/cases').catch(() => []);
  $('anamecase').innerHTML = (cs || []).map(c => `<option value="${esc(c.case)}">fluence ${esc(withU(c.fluence, FU()))}, delay ${esc(dlab(c.delay))}</option>`).join('');
}
async function nameGroups() {  // the names of the groups, or of the per-case groups of one case or of every case
  if ($('anameb').disabled) return;
  const mode = $('anames').value, cs = $('anamecase').value;
  if (mode === 'case' && !cs) { toast('choose a case'); return; }
  const m = $('msg').value.trim(); $('msg').value = ''; growMsg();
  await startAssist('/api/assistant/names', {mode, case: cs, case_text: $('anamecase').selectedOptions[0]?.textContent, message: m});
}
async function applyEntry(id, k) {  // an action of the conversation's entry id (k: the chat answer's action k)
  const e = CHAT.find(x => x.id === id); if (!e) return;
  const a = k === null ? e.data.action : e.data.actions[k]; if (!a) return;
  let r = await act({...a, _entry: id, _k: k});
  if (r.kind === 'vlm') { const c = await vlmAsk(r.info); if (!c) return; r = await act({...a, vlm: c, _entry: id, _k: k}); }
  if (r.error) { toast(r.error, 6000); return; }
  if (r.show_group !== undefined) openGroup(r.show_group, '', 'full');
  if (r.view_run) { showTab('viewer'); await initViewer(); loadRuns(r.view_run); }
  if (r.job) loadJobs();
  if (a.type === 'set_config') loadProject();
  if (r.saved && TREE) { TREE.comments = TREE.comments || {}; const c = TREE.comments[r.saved.fluence]?.tiles ? TREE.comments[r.saved.fluence] : {tiles: {}};
    c.tiles[r.saved.tile] = r.saved; TREE.comments[r.saved.fluence] = c; if ($('tree')?.classList.contains('on')) loadTree(); }
  if (r.named != null) { loadSubjects(); if ($('groups')?.classList.contains('on')) initGroups(); }
  loadChat();
}

// ---------------- Groups
let CASES = [];
async function loadCases() { const r = await get('/api/cases'); CASES = Array.isArray(r) ? r : []; return CASES; }
function caseOptions(withAll) { return (withAll ? '<option value="">all cases</option>' : '') + CASES.map(c => `<option value="${c.case}">fluence ${withU(c.fluence, FU())}, delay ${withU(c.delay, DU())} (${c.hits} hits)</option>`).join(''); }
async function initGroups() { if (!CASES.length) await loadCases(); const v = $('gcase').value; $('gcase').innerHTML = caseOptions(true); $('gcase').value = v; loadGroups(); }
const gname = (g) => g.group === -1 ? 'empty reconstruction' : g.group === -2 ? 'no excess photons' : `${esc(g.name || '-')} (${esc(g.category || '-')})`;
async function loadGroups() {
  const cs = $('gcase').value, mode = $('gmode').value;
  const r = await get(`/api/groups?case=${encodeURIComponent(cs)}&mode=${mode}`);
  $('ginfo').textContent = r.groups.length ? `${r.hits} hits${cs ? ' (' + r.hits_case + ' in this case)' : ''}, ${r.k} groups (k tried: ${Array.isArray(r.k_range) ? r.k_range.join('–') : r.k_range})` : (r.note || '');
  const full = mode === 'full';
  $('gtab').innerHTML = `<tr><th>${full ? 'keep' : ''}</th><th>group</th><th>hits${cs ? ' (case)' : ''}</th><th>median ${RFq}</th><th>median ${Dq}</th><th>median photons</th><th>name (VLM)</th><th>100 hits (${$('gorder').value === 'rq' ? 'lowest fitted ' + RFq + ' first' : 'most typical first'}; scroll; click one to open it)</th></tr>` +
    r.groups.sort((a, b) => (a.group < 0) - (b.group < 0) || a.rq_fit_median - b.rq_fit_median).map(g => `<tr class="${g.kept ? '' : 'excl'}">
      <td>${full ? `<input type="checkbox" ${g.kept ? 'checked' : ''} onchange="act({type:this.checked?'keep_groups':'exclude_groups',groups:[${g.group}]}).then(loadGroups)">` : ''}</td>
      <td><a href="#" onclick="openGroup(${g.group}, ${jsq(cs)}, ${jsq(mode)});return false" title="open the group in Hits">${g.group}</a>${g.default_exclude ? ' *' : ''}</td><td>${g.n}${cs && full ? ` (${g.n_case})` : ''}</td><td>${g.rq_fit_median?.toFixed(3) ?? ''}</td><td>${g.dq_fit_median?.toFixed(2) ?? ''}</td>
      <td>${g.median_photons?.toExponential(1) ?? ''}</td><td title="${esc(g.description)}">${gname(g)}</td>
      <td><div class="gstrip" data-g="${g.group}"></div></td></tr>`).join('') +
    '<tr><td colspan="8" class="mute">* default exclusion: the groups above the largest gap in median ' + RFq + ', the empty reconstructions (-1) and the hits without excess photons over their run template (-2); per-case groups are for inspection (keep / exclude acts on the full-data groups)</td></tr>';
  document.querySelectorAll('#gtab .gstrip').forEach(async el => {
    const ord = $('gorder').value;
    const k = await get(`/api/groupkeys?group=${el.dataset.g}&case=${encodeURIComponent(cs)}&mode=${mode}&n=100&order=${ord}`);
    el.innerHTML = k.keys.map((x, j) => `<img data-src="${tURL(x, 56)}" title="${j + 1}. ${esc(x)} (ordered: ${ord === 'rq' ? 'lowest fitted ⟨RF⟩q first' : 'most typical first'})" onclick="openHit(${jsq(x)})">`).join('');
    lazyThumbs(el);
  });
}
async function openGroup(g, cs, mode) {
  showTab('hits'); await initHits(); $('hcase').value = cs || ''; await fillHitGroups(); setHitFilter();
  if (mode === 'cases') $('hgroup').insertAdjacentHTML('beforeend', `<option value="${g}" data-mode="cases">per-case group ${g} (${esc((([f, d]) => `fluence ${withU(f, FU())}, delay ${withU(d, DU())}`)(String(cs).split(',')))})</option>`);
  if (mode === 'cases') $('hgroup').lastElementChild.selected = true; else $('hgroup').value = g;
  loadHitList(null, mode || 'full');
}
async function openHit(key) {  // a single hit in the Hits tab (its group, all cases, stored order)
  showTab('hits'); await initHits();
  const info = await get('/api/hitinfo?key=' + encodeURIComponent(key));
  $('hcase').value = ''; $('horder').value = 'group'; $('hgroup').value = String(info.group); setHitFilter();
  if ($('hgroup').value !== String(info.group)) $('hgroup').value = 'all';
  await loadHitList(key);
}

// ---------------- Hits (with the recommendations): previews first, the full pattern after a short stay
let rv = null, pv = null, HL = [], HI = 0, hitsReady = false, HCTRL = null, HTIMER = null, HBIN = null;
async function initHits() {
  if (!hitsReady) {
    rv = new ImageView($('iv_recon'), {title: 'reconstruction', cmap: 'bone', height: 400});
    pv = new ImageView($('iv_pat'), {title: 'pattern', cmap: 'turbo', log: true, height: 400});
    hitsReady = true;
    document.addEventListener('keydown', hitKeys);
  }
  if (!CASES.length) await loadCases();
  const cv = $('hcase').value; $('hcase').innerHTML = caseOptions(true); $('hcase').value = cv;
  await fillHitGroups();
  if (!HL.length) loadHitList(); else showHit();  // e.g. a new final image chosen in Refine
}
const hitSetOptions = (groups) =>  // the hit sets and the groups (Hits; Refine's "Add hits")
  '<option value="kept">all kept groups</option><option value="all">all hits</option>' +
  '<option value="labelled">labelled hits (yours + reference)</option><option value="labelled_user">labelled hits (yours only)</option>' +
  '<option value="singles">labelled singles (yours + reference)</option><option value="multiples">labelled multiples (yours + reference)</option>' +
  (groups || []).sort((a, b) => a.rq_fit_median - b.rq_fit_median).map(g => { const nm = g.group < 0 ? gname(g) : esc(g.name || '');
    return `<option value="${g.group}">group ${g.group}${nm ? ': ' + nm : ''} (${g.n} hits${g.kept ? '' : ', excluded'})</option>`; }).join('');
async function fillHitGroups() {
  const r = await get('/api/groups'); const cur = $('hgroup').value;
  $('hgroup').innerHTML = hitSetOptions(r.groups);
  if (cur) $('hgroup').value = cur;
}
const rcls = (h) => {  // reference labels dashed
  if (h.label != null || !h.ref) return '';
  const t = String(h.ref).split(': ').pop();
  return t.startsWith('Single') ? 'r1' : /^(Non-hit|Background)/i.test(t) ? 'rx' : 'r0';
};
const lcls = (l) => l === 1 ? 'l1' : l === 0 ? 'l0' : l === -1 ? 'lx' : '';  // Single / Multiple / Non-hit
const ltext = (l) => l === 1 ? 'single' : l === 0 ? 'multiple' : l === -1 ? 'non-hit' : 'not labelled';
let HLSEQ = 0, HSTAT = null;
function hitStat() {
  const r = HSTAT; if (!r) return;
  $('hstat').textContent = `${HL.length < HLALL.length ? `${HL.length} of ${HLALL.length}` : HL.length} hits · ${r.n_labels} labelled by you in all, ${r.n_ref} hits with reference labels (dashed)` + (r.has_p ? '' : ' · no recommendations yet (label some singles and some multiples, then "Update recommendations")');
}
async function loadHitList(selectKey, mode) {  // only the latest request fills the list (an earlier, slower one is dropped)
  const seq = ++HLSEQ;
  mode = mode || $('hgroup').selectedOptions[0]?.dataset.mode || 'full';  // a per-case group keeps its mode
  const r = await get(`/api/hitlist?group=${$('hgroup').value}&case=${encodeURIComponent($('hcase').value)}&order=${$('horder').value}&mode=${mode}`);
  if (seq !== HLSEQ) return;
  if (r.error) { HL = []; HLALL = []; tickInfo(); $('hstat').textContent = r.error.replace(/^\w+Error: /, ''); $('hstrip').innerHTML = ''; $('hkey').textContent = 'no hits'; return; }
  HLALL = r.rows.map(x => Object.fromEntries(r.cols.map((c, i) => [c, x[i]]))); HBIN = r.binning; hitCountsSoon();
  HSTAT = {n_labels: r.n_labels, n_ref: r.n_ref, has_p: r.has_p};
  applyHitFilter(selectKey, true);
}
// ---- the filters (Hits; Refine's queue): each list offers what the hits before it leave, in ascending order
// names in ascending order, numbers as numbers: the server's rule (app.natural_key), so every list agrees with Hits'
// order "name": "Au" < "Au1" < "Au2" < "Au10" < "Au_1" (text in lower case by code point, a name before its longer versions)
const natParts = (s) => String(s).split(/([0-9]+)/).map((t, i) => i % 2 ? Number(t) : t.toLowerCase());
function NAT(a, b) {
  const x = natParts(a), y = natParts(b);
  for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] !== y[i]) return i % 2 ? x[i] - y[i] : x[i] < y[i] ? -1 : 1;
  return x.length - y.length;
}
const keyPart = (j) => (k) => String(k).split('|')[j];
function cascade(items, levels) {  // the items the lists' choices leave; a choice no longer offered falls back to all
  let sub = items;
  for (const L of levels) {
    const el = $(L.id), cur = el.value, cnt = new Map();
    for (const x of sub) { const v = L.get(x); cnt.set(v, (cnt.get(v) || 0) + 1); }
    const vals = [...cnt.keys()].sort(L.cmp || NAT);
    el.innerHTML = `<option value="">${L.all}</option>` + vals.map(v => `<option value="${esc(v)}">${esc(L.text ? L.text(v) : v)} (${cnt.get(v)})</option>`).join('');
    el.value = cnt.has(cur) ? cur : '';
    el.classList.toggle('on', el.value !== '');
    el.title = el.value !== '' ? el.selectedOptions[0].text : L.tip;
    if (el.value !== '') sub = sub.filter(x => L.get(x) === el.value);
  }
  return sub;
}
const HLEVELS = [{id: 'hfpre', all: 'all', tip: 'every prefix', get: (h) => keyPart(0)(h.key)},
  {id: 'hfrun', all: 'all', tip: 'every run', get: (h) => keyPart(1)(h.key)}, {id: 'hfshot', all: 'all', tip: 'every shot', get: (h) => keyPart(2)(h.key)}];
let HLALL = [];  // the hits of the group and case; HL: those the filter leaves (the strip)
function setHitFilter(pre = '', run = '', shot = '') { $('hfpre').value = pre; $('hfrun').value = run; $('hfshot').value = shot; }
function applyHitFilter(selectKey, show) {  // show: the filter gives way if it would hide selectKey
  HL = cascade(HLALL, HLEVELS);
  if (show && selectKey && !HL.some(h => h.key === selectKey) && HLALL.some(h => h.key === selectKey)) { setHitFilter(); HL = cascade(HLALL, HLEVELS); }
  $('hfclear').disabled = !HLEVELS.some(L => $(L.id).value !== '');
  hitStat();
  const strip = $('hstrip');
  strip.innerHTML = HL.map((h, i) => `<div class="th ${lcls(h.label) || rcls(h)}${HTICK.has(h.key) ? ' ticked' : ''}" id="th${i}" onclick="selHit(${i})" title="${esc(h.key)}">
    <input type="checkbox" class="tk" ${HTICK.has(h.key) ? 'checked' : ''} onclick="event.stopPropagation()" onchange="tickHit(${i}, this.checked)" title="tick (key T); Send the ticked to Refine above">
    <img data-src="${tURL(h.key, 76)}"><div>${i + 1} · g${h.group}${h.final != null ? ' · refined' : ''}${h.fbin !== HBIN ? ` · <b class="excl">b${h.fbin}</b>` : ''}</div><div class="pbar"><i style="width:${h.p == null ? 0 : Math.round(100 * h.p)}%"></i></div></div>`).join('');
  lazyThumbs(strip);
  tickInfo();
  const j = selectKey ? HL.findIndex(h => h.key === selectKey) : 0;
  selHit(Math.max(0, j));
}
function hitFilterChanged() { applyHitFilter(curKey(), false); }  // the shown hit stays shown if the filter keeps it
function clearHitFilter() { setHitFilter(); applyHitFilter(curKey(), false); }
// ---- ticks on the thumbnails: the ticked hits go to Refine together (they stay ticked across groups and filters)
const HTICK = new Set();
const sortKeys = (ks) => [...ks].sort((a, b) => { const x = a.split('|'), y = b.split('|'); return NAT(x[0], y[0]) || NAT(x[1], y[1]) || NAT(x[2], y[2]); });
function tickHit(i, on) {
  const h = HL[i]; if (!h) return;
  if (on) HTICK.add(h.key); else HTICK.delete(h.key);
  const th = $('th' + i); if (th) { th.classList.toggle('ticked', on); const cb = th.querySelector('.tk'); if (cb) cb.checked = on; }
  tickInfo();
}
function hitTick(what) {  // shown: every hit in the strip; none: every tick, shown or not
  if (what === 'none') HTICK.clear(); else HL.forEach(h => HTICK.add(h.key));
  document.querySelectorAll('#hstrip .th').forEach((th, i) => { const on = HTICK.has(HL[i]?.key); th.classList.toggle('ticked', on); th.querySelector('.tk').checked = on; });
  tickInfo();
}
function tickInfo() {
  const n = HTICK.size, shown = HL.filter(h => HTICK.has(h.key)).length;
  $('htickinfo').textContent = n ? `${n} ticked${n > shown ? ` (${n - shown} not shown here)` : ''}` : '';
  $('htsend').disabled = !n;
}
async function sendTicked() {
  const keys = sortKeys(HTICK); if (!keys.length) return;
  const r = await post('/api/refine/queue', {keys});
  if (r.error) { toast(r.error, 6000); return; }
  hitTick('none'); toast(`${keys.length} ticked hit(s) sent to Refine (${r.refine.length} in the queue); the ticks are cleared`, 4000);
}
function lazyThumbs(strip, margin = '0px 600px') {
  strip._io?.disconnect();  // the observer of the strip's earlier content
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { const im = e.target; queueThumb(im); io.unobserve(im); } }), {root: strip, rootMargin: margin});
  strip._io = io;
  strip.querySelectorAll('img[data-src]').forEach(im => io.observe(im));
}
// the hits' thumbnails come in batches (one sprite image per request, split here) and are kept on the page
const THUMBS = new Map();  // "key@size@version" -> data URL
const FINALV = {};  // hit -> version of its shown image (a new final image: a new version, so every view fetches it again)
const tURL = (key, size) => `/img/thumb?key=${encodeURIComponent(key)}&size=${size}&v=${FINALV[key] || 0}`;
const tURLt = (key, size) => tURL(key, size) + '&tree=1';  // the Delay tree's images: a final at the processing's binning, min-cut placed (as the tree uses it)
let TQ = new Map(), TQT = null;
function queueThumb(im) {
  const u = new URL(im.dataset.src, location.origin);
  if (u.pathname !== '/img/thumb') { im.src = im.dataset.src; return; }
  const key = u.searchParams.get('key'), size = u.searchParams.get('size') || '64', tree = u.searchParams.get('tree') ? 't' : '';
  const ck = key + '@' + size + '@' + (FINALV[key] || 0) + tree, g = size + '|' + tree;  // the tree's images apart
  if (THUMBS.has(ck)) { im.src = THUMBS.get(ck); return; }
  if (!TQ.has(g)) TQ.set(g, new Map());
  const m = TQ.get(g); if (!m.has(key)) m.set(key, []); m.get(key).push(im);
  clearTimeout(TQT); TQT = setTimeout(flushThumbs, 20);
}
function flushThumbs() {
  const q = TQ; TQ = new Map();
  for (const [g0, m] of q) {
    const [size, tree] = g0.split('|'), keys = [...m.keys()], S = +size;
    for (let i = 0; i < keys.length; i += 48) {
      const part = keys.slice(i, i + 48), vers = part.map(k => FINALV[k] || 0);  // the versions asked for
      fetch('/img/thumbs', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({keys: part, size: S, tree: !!tree})})
        .then(r => { if (!r.ok) throw new Error(r.status); return r.blob(); }).then(b => createImageBitmap(b)).then(bm => {
          const c = document.createElement('canvas'); c.width = S; c.height = S; const g = c.getContext('2d');
          part.forEach((k, j) => {
            if ((FINALV[k] || 0) !== vers[j]) return;  // the hit's image changed meanwhile: a newer request draws it
            g.clearRect(0, 0, S, S); g.drawImage(bm, 0, j * S, S, S, 0, 0, S, S);
            const url = c.toDataURL(); THUMBS.set(k + '@' + size + '@' + vers[j] + tree, url); m.get(k).forEach(im => { im.src = url; });
          });
          while (THUMBS.size > 4000) THUMBS.delete(THUMBS.keys().next().value);
        }).catch(() => part.forEach(k => m.get(k).forEach(im => { im.src = (tree ? tURLt : tURL)(k, size); })));
    }
  }
}
function dropThumbs(key) { for (const k of [...THUMBS.keys()]) if (!key || k.startsWith(key + '@')) THUMBS.delete(k); }
function refreshShown(key, n, fbin) {  // a hit's shown image changed (final choice): every thumbnail of it and the hit lists
  FINALV[key] = (FINALV[key] || 0) + 1; dropThumbs(key);
  [...BINCACHE.keys()].filter(k => k.includes(encodeURIComponent(key))).forEach(k => BINCACHE.delete(k));
  const enc = encodeURIComponent(key) + '&';
  document.querySelectorAll('img').forEach(im => {
    const ds = im.getAttribute('data-src') || '', sr = im.getAttribute('src') || '';
    if (ds.includes('key=' + enc)) { im.dataset.src = ds.replace(/&v=\d+/, '') + '&v=' + FINALV[key]; queueThumb(im); }
    else if (sr.startsWith('/img/thumb') && sr.includes('key=' + enc)) im.src = sr.replace(/&v=\d+/, '') + '&v=' + FINALV[key];
  });
  const h = HLALL.find(x => x.key === key); if (h) { h.final = n; h.fbin = fbin; }  // (HL holds the same rows)
}
const curKey = () => HL[HI]?.key;
async function selHit(i) {
  if (!HL.length) { $('hkey').textContent = 'no hits'; return; }
  HI = Math.max(0, Math.min(HL.length - 1, i));
  document.querySelectorAll('#hstrip .th.sel').forEach(x => x.classList.remove('sel'));
  const th = $('th' + HI); if (th) { th.classList.add('sel'); th.scrollIntoView({block: 'nearest', inline: 'center'}); }
  showHit();
}
const hitUrl = (key, kind, ds, b) => // kind final: the chosen refinement, else the k2rNN output; b: the patterns' binning
  `/bin/hit?key=${encodeURIComponent(key)}&kind=${kind}&ds=${ds}${b ? '&binning=' + b : ''}&v=${FINALV[key] || 0}`;
async function showHit() {
  const h = HL[HI]; if (!h) return;
  $('hkey').textContent = `${HI + 1} / ${HL.length}: ${h.key.replaceAll('|', ' · ')}`;
  const p = h.p;
  $('bS').className = 'b labbtn' + (p != null && p >= 0.5 ? ' rec1' : '') + (h.label === 1 ? ' cur1' : '');
  $('bN').className = 'b labbtn' + (p != null && p < 0.5 ? ' rec0' : '') + (h.label === 0 ? ' cur0' : '');
  $('bX').className = 'b labbtn' + (h.label === -1 ? ' curx' : '');
  $('hrec').innerHTML = p == null ? 'no recommendation' : `recommendation: <b>${p >= 0.5 ? 'single' : 'multiple'}</b>, p(single) = ${p.toFixed(2)}` + (Math.abs(p - 0.5) < 0.15 ? ' (uncertain: worth a look)' : '');
  $('hinfo').innerHTML = [['group', h.group], ['fluence / delay', `${withU(h.fluence, FU())} / ${withU(h.delay, DU())}`], ['fitted ' + RFq, h.rq], ['fitted ' + Dq, h.dq], ['photons', h.photons?.toExponential(2)], ['your label', h.label == null ? '-' : ltext(h.label)], ['final image', h.final != null ? `refinement trial #${h.final}` : 'k2rNN output'], ['binning', h.fbin != null && h.fbin !== HBIN ? `<b class="excl">${h.fbin} × ${h.fbin}</b> (the final image's; the processing: ${HBIN} × ${HBIN})` : `${HBIN} × ${HBIN}`], ['reference label', esc(h.ref ?? '-')]]
    .map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join('');
  HCTRL?.abort(); HCTRL = new AbortController(); clearTimeout(HTIMER);
  const sig = HCTRL.signal, pk = $('hpkind').value;
  // a final image at another binning: its pattern at that binning too, both highlighted
  const fb = $('hkind').value === 'final' && h.fbin != null && h.fbin !== HBIN ? h.fbin : null;
  rv.setTitle(fb ? `reconstruction · binning ${fb} × ${fb} (refined; the processing: ${HBIN} × ${HBIN})` : 'reconstruction', !!fb);
  pv.setTitle(fb ? `pattern · binning ${fb} × ${fb}` : 'pattern', !!fb);
  try {
    const [a, b] = await Promise.all([getBinCached(hitUrl(h.key, $('hkind').value, 1), sig), getBinCached(hitUrl(h.key, pk, 4, fb), sig)]);
    if (HL[HI] !== h) return;
    rv.setData(a.arr, a.w, a.h, {keepView: true});
    pv.setData(b.arr, b.w, b.h, {keepView: true, ds: 4});
    HTIMER = setTimeout(async () => {  // still on this hit: the full pattern
      try { const f = await getBinCached(hitUrl(h.key, pk, 1, fb), sig); if (HL[HI] === h) pv.setData(f.arr, f.w, f.h, {keepView: true}); } catch (e) { /* moved on */ }
    }, 350);
    for (const j of [HI + 1, HI + 2, HI - 1]) if (HL[j]) { getBinCached(hitUrl(HL[j].key, pk, 4)).catch(() => {}); getBinCached(hitUrl(HL[j].key, $('hkind').value, 1)).catch(() => {}); }
  } catch (e) { if (e.name !== 'AbortError') toast(String(e), 5000); }
}
async function labelCur(l) {
  const h = HL[HI]; if (!h) return;
  const r = await post('/api/label', {key: h.key, label: l}); h.label = l; hitCountsSoon();
  if (HSTAT && r.n_labels != null) { HSTAT.n_labels = r.n_labels; hitStat(); }
  const th = $('th' + HI); th.classList.remove('l0', 'l1', 'lx', 'r0', 'r1', 'rx'); const c = l !== null ? lcls(l) : rcls(h); if (c) th.classList.add(c);
  if (l !== null) selHit(HI + 1); else showHit();
}
function hitKeys(e) {
  if (!$('hits').classList.contains('on') || e.ctrlKey || e.metaKey || e.altKey || ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === 'arrowright') { selHit(HI + 1); e.preventDefault(); } else if (k === 'arrowleft') { selHit(HI - 1); e.preventDefault(); }
  else if (k === 's') labelCur(1); else if (k === 'm' || k === 'n') labelCur(0); else if (k === 'h') labelCur(-1); else if (k === 'c') labelCur(null); else if (k === 'r') queueRefine([curKey()]);
  else if (k === 't' && HL[HI]) tickHit(HI, !HTICK.has(HL[HI].key));
}
async function queueRefine(keys) {
  keys = keys.filter(Boolean); if (!keys.length) return;
  const r = await post('/api/refine/queue', {keys}); if (r.error) { toast(r.error, 6000); return; } toast(`sent to Refine (${r.refine.length} in the queue)`); }

// ---------------- Refine
let rfft = null, FFTT = null, RVIEW = 'object';
let rpat = null, rsup = null, RK = null, RS = null, RSHOW = 'model', ALGS = null, TRIALS = [], RFINAL = null;
let RINIT = null;  // the Refine set-up runs once; every caller waits for it
async function initRefine() {
  RINIT ??= setupRefine();
  await RINIT;
  get('/api/refine/gpus').then(g => { if (!g.error) { Object.assign(ALGS, g); renderParams(); } }).catch(() => {});  // the batch note as of now
  await fillRefineQueue();
  pollJobs();
}
async function setupRefine() {
  rpat = new ImageView($('iv_rpat'), {title: 'pattern with your mask', cmap: 'turbo', log: true, height: 430, brush: 3});
  rpat.enableEditing([{name: 'user_mask', label: 'the pattern mask (bins treated as unknown)'}]);
  rsup = new ImageView($('iv_rsup'), {title: 'k2rNN output with the support', cmap: 'bone', height: 430, brush: 1});
  rsup.enableEditing([{name: 'support', label: 'the support'}]);
  rsup.on('edit', () => { saveRefineArrays(); maskInfo(); });  // (a shifted window is not editable: setFrame)
  rfft = new ImageView($('iv_rfft'), {title: "the shown result's diffraction pattern", cmap: 'turbo', log: true, height: 430});
  rpat.on('transform', () => rfft.copyView(rpat)); rfft.on('transform', () => rpat.copyView(rfft));  // linked zoom
  rfft.enableEditing([{name: 'user_mask', label: 'the pattern mask (the same as on the input)'}]);
  rpat.on('edit', () => { rfft.renderOverlays(); maskChanged(); });
  rfft.on('edit', () => { rpat.renderOverlays(); maskChanged(); });
  ALGS = await get('/api/refine/algorithms');
  RPV = Object.fromEntries(Object.entries(ALGS.params).map(([k, v]) => [k, SCHED.has(k) ? toPairs(v) : v]));
  RPV.algorithm = 'GPS-R'; RPV.n_iter = 50; RPV.init = 'shown'; RPV.n_seed = 8;  // the defaults of a new trial
  RPV.phase_ratio = 1; RPV.best_n = 5; RPV.combine = 'best'; RPV.save_best = true;
  renderParams();
}
let QINFO = {}, QKEYS = [];  // the queue's hits: trials, final, fluence, delay, group, labels
const qcase = (k) => { const i = QINFO[k] || {}; return i.fluence == null || i.delay == null ? 'none' : `${i.fluence},${i.delay}`; };
const QLEVELS = [
  {id: 'qfcase', all: 'all cases', tip: 'every case (fluence, delay)', get: qcase,
   text: (v) => { if (v === 'none') return 'no case'; const [f, d] = v.split(','); return `fluence ${withU(f, FU())}, delay ${withU(d, DU())}`; },
   cmp: (a, b) => { const x = a.split(',').map(Number), y = b.split(',').map(Number); return (a === 'none') - (b === 'none') || x[0] - y[0] || x[1] - y[1]; }},
  {id: 'qfpre', all: 'all prefixes', tip: 'every prefix', get: keyPart(0)}, {id: 'qfrun', all: 'all runs', tip: 'every run', get: keyPart(1)},
  {id: 'qfshot', all: 'all shots', tip: 'every shot', get: keyPart(2)}];
async function fillRefineQueue() {
  const qq = await get('/api/refine/queue'), q = qq.refine;
  QINFO = qq.info || {}; QKEYS = q;
  const was = new Set([...document.querySelectorAll('.qsel:checked')].map(x => x.value));  // the ticks survive a refresh
  const top = $('rqueue').scrollTop;  // a redraw keeps the scroll position
  $('rqueue').innerHTML = q.length ?
    q.map(k => { const inf = QINFO[k] || {}; return `<div class="qitem ${k === RK ? 'sel' : ''}${was.has(k) ? ' ticked' : ''}" data-k="${esc(k)}" title="${esc(qcase(k) === 'none' ? 'no case' : `fluence ${withU(inf.fluence, FU())}, delay ${withU(inf.delay, DU())}`)}"><input type="checkbox" class="qsel" value="${esc(k)}" data-trials="${inf.trials || 0}" ${was.has(k) ? 'checked' : ''} onclick="event.stopPropagation();this.parentNode.classList.toggle('ticked', this.checked);qCount()"> <span onclick="openRefine(${jsq(k)})">${esc(k.replaceAll('|', ' · '))}
      <span class="mute">· ${inf.trials || 0} trial${inf.trials === 1 ? '' : 's'}${inf.final != null ? ` · final #${inf.final}` : ''}</span></span></div>`; }).join('')
    : '<span class="mute">empty: send hits from Hits ("Send to Refine", key R, or tick them and "Send the ticked to Refine"), or use "+ Add hits…"</span>';
  applyQueueFilter();
  $('rqueue').scrollTop = top;
  if (!$('xdir').value) $('xdir').value = (P?.config?.data_dir || '') + '/exports';
  showRefineHit();
  if (!RK && q.length) openRefine(q[0]);
}
function applyQueueFilter() {  // the queue's hits the filter leaves are shown; the ticks of the others stay
  const shown = new Set(cascade(QKEYS, QLEVELS));
  document.querySelectorAll('#rqueue .qitem').forEach(x => { x.style.display = shown.has(x.dataset.k) ? '' : 'none'; });
  $('qfclear').disabled = !QLEVELS.some(L => $(L.id).value !== '');
  qCount();
}
function queueFilterChanged() { applyQueueFilter(); }
function clearQueueFilter() { QLEVELS.forEach(L => { $(L.id).value = ''; }); applyQueueFilter(); }
const qShown = (x) => x.closest('.qitem').style.display !== 'none';
function qCount() {  // the queue's size, the shown and the ticked hits (saving and removing take every ticked hit)
  const all = [...document.querySelectorAll('.qsel')], n = all.length, sh = all.filter(qShown).length;
  const c = all.filter(x => x.checked).length, ch = all.filter(x => x.checked && !qShown(x)).length;
  $('rqcount').textContent = n ? `${n} in the queue${sh < n ? ` · ${sh} shown` : ''}${c ? ` · ${c} ticked${ch ? ` (${ch} not shown)` : ''}` : ''}` : '';
}
function qCheck(what) {  // all / the ones with at least one trial: among the shown hits; none: every hit
  document.querySelectorAll('.qsel').forEach(x => {
    if (what === 'none') x.checked = false; else if (qShown(x)) x.checked = what === 'all' || +x.dataset.trials > 0;
    x.parentNode.classList.toggle('ticked', x.checked);
  });
  qCount();
}
function showRefineHit() {  // the hit on display: its case, group and label (Refine's New trial card)
  const k = RK, el = $('rhit'); if (!k) { el.innerHTML = ''; return; }
  const i = QINFO[k] || {}, ref = i.ref ? String(i.ref).split(': ') : null;
  const lab = i.label != null ? `${ltext(i.label)} (yours)` : ref ? `${esc(ref.pop().toLowerCase())} (reference: ${esc(ref.join(': '))})` : 'not labelled';
  el.innerHTML = `<b>${esc(k.replaceAll('|', ' · '))}</b><br>` + (i.fluence == null ? '<span class="mute">no fluence / delay</span>' :
    `<span class="mute">fluence</span> ${withU(i.fluence, FU())} · <span class="mute">delay</span> ${withU(i.delay, DU())}`) +
    `<br><span class="mute">group</span> ${i.group ?? '-'} · <span class="mute">label</span> ${lab}`;
}
async function unqueueChecked() {
  const keys = [...document.querySelectorAll('.qsel:checked')].map(x => x.value);
  if (!keys.length) { toast('tick the hits to remove first'); return; }
  const hid = [...document.querySelectorAll('.qsel:checked')].filter(x => !qShown(x)).length;
  if (!confirm(`Remove ${keys.length} hit(s) from the queue${hid ? ` (${hid} of them not shown by the filter)` : ''}? Their trials, final images, supports and masks stay (adding a hit again shows them).`)) return;
  await post('/api/refine/queue', {keys, remove: true});
  if (keys.includes(RK)) RK = null;
  toast(`${keys.length} hit(s) removed from the queue (trials kept)`); initRefine();
}
// ---- "+ Add hits…": the hits of a selection as Hits lists them (set or group, case), with or without trials
let IMSEQ = 0;
async function openImporter() {
  if (!CASES.length) await loadCases();
  const r = await get('/api/groups');
  $('imbg')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="imbg" onclick="if(event.target===this)this.remove()"><div class="modal" style="width:min(560px,94vw)">
    <h3 style="margin:0 0 4px">Add hits to the Refine queue</h3>
    <div class="mute" style="font-size:12px;margin-bottom:10px">The hits of a selection, as Hits lists them, join the end of the queue in ascending order (prefix, run, shot); hits already queued keep their place.</div>
    <div class="imgrid">
      <span>hits</span><select id="imgroup" onchange="importerCount()">${hitSetOptions(r.groups)}</select>
      <span>case</span><select id="imcase" onchange="importerCount()">${caseOptions(true)}</select>
      <span>refinement trials</span><select id="imtrials" onchange="importerCount()"><option value="any">all</option><option value="with" title="at least one refinement trial">with trials</option><option value="without">without trials</option></select></div>
    <div class="row" style="margin-top:8px"><span class="mute">quick:</span>
      <button class="b sm" onclick="importerPreset('singles', 'any')" title="every labelled single (yours + reference), e.g. to save them">labelled singles</button>
      <button class="b sm" onclick="importerPreset('all', 'with')" title="every hit with at least one refinement trial, e.g. to look at the results">every hit with trials</button></div>
    <div id="imcount" style="margin-top:12px;min-height:1.4em"></div>
    <div class="row" style="margin-top:12px;justify-content:flex-end"><button class="b" onclick="$('imbg').remove()">Cancel</button><button class="b p" id="imadd" onclick="importerAdd()" disabled>Add</button></div>
  </div></div>`);
  $('imgroup').value = 'singles';
  importerCount();
}
const importerBody = () => ({group: $('imgroup').value, case: $('imcase').value, trials: $('imtrials').value});
function importerPreset(g, t) { $('imgroup').value = g; $('imcase').value = ''; $('imtrials').value = t; importerCount(); }
async function importerCount() {
  const seq = ++IMSEQ; $('imadd').disabled = true; $('imcount').innerHTML = '<span class="mute">counting …</span>';
  const r = await post('/api/refine/queue_select', {...importerBody(), dry: true});
  if (seq !== IMSEQ || !$('imbg')) return;
  if (r.error) { $('imcount').innerHTML = `<span class="excl">${esc(r.error)}</span>`; return; }
  $('imcount').innerHTML = `${r.match} hit(s) match · ${r.in_queue} already in the queue · <b>${r.new} to add</b>`;
  $('imadd').disabled = !r.new; $('imadd').textContent = r.new ? `Add ${r.new}` : 'Add';
}
async function importerAdd() {
  $('imadd').disabled = true;
  const r = await post('/api/refine/queue_select', importerBody());
  if (r.error) { toast(r.error, 6000); importerCount(); return; }
  $('imbg')?.remove(); toast(`${r.added} hit(s) added; ${r.refine.length} in the queue`); initRefine();
}
async function openRefine(k) {
  RINIT ??= setupRefine(); await RINIT;
  await flushSave();
  RK = k; RSHOW = 'model'; showRefineHit();
  document.querySelectorAll('#rqueue .qitem').forEach(x => { x.classList.toggle('sel', x.dataset.k === k); if (x.dataset.k === k) x.scrollIntoView({block: 'nearest'}); });
  await loadShot(k, null, 'final');
}
// the hit at a binning (default the processing's): pattern, k2rNN output, working support and mask of that binning;
// a trial of another binning switches to it; another binning is made on request (its template from step 5's pool)
let RBIN = null;
const trialBin = (t) => t?.binning ?? RS?.binning_processing;
let SHOTSEQ = 0, RSKEY = null;  // RSKEY: the hit on display
async function loadShot(k, b, show) {
  await flushSave();  // a pending edit goes to the hit and binning it was made on
  const seq = ++SHOTSEQ;
  const s = await get('/api/refine/shot?key=' + encodeURIComponent(k) + (b ? '&binning=' + b : ''));
  if (seq !== SHOTSEQ || RK !== k) return;  // a newer request (another hit or binning) is on its way
  if (s.error) {  // the hit on display stays the open one (its edits are not saved under the other key)
    toast(s.error, 6000); RK = RSKEY; document.querySelectorAll('#rqueue .qitem').forEach(x => x.classList.toggle('sel', x.dataset.k === RK)); return;
  }
  rpat.undo = []; rsup.undo = []; rfft.undo = [];  // an undo never writes another hit's or binning's mask
  RS = s; RSKEY = k; RBIN = s.binning; [...BINCACHE.keys()].filter(x => x.startsWith('/api/refine')).forEach(x => BINCACHE.delete(x));
  rpat.setData(b64ToF32(s.pattern), 512, 512, {keepView: false});
  rpat.setOverlay('user_mask', b64ToU8(s.user_mask), {color: [255, 40, 40], alpha: 0.45, visible: maskOn()});
  rsup.setData(b64ToF32(s.view), 64, 64, {keepView: false});
  rsup.setOverlay('support', b64ToU8(s.support), {color: [0, 200, 255], alpha: 0.25});
  DRAFT = {mask: b64ToU8(s.user_mask), support: b64ToU8(s.support)}; RINPUT = null;
  $('rbin').innerHTML = [1, 2, 3, 4].map(x => `<option value="${x}" ${x === RBIN ? 'selected' : ''}>${x} × ${x}${x === s.binning_processing ? ' (processing)' : ''}</option>`).join('');
  $('rbininfo').textContent = RBIN === s.binning_processing ? '' : s.info?.no_template ? `binning ${RBIN}: no background template (step 5 found no background for this run: nothing subtracted, as in step 6); its own working support and mask`
    : `binning ${RBIN}: template from step 5's background pool of ${s.info?.pool ?? '?'} shots (${(s.info?.shots_from || []).join(', ')}); its own working support and mask`;
  maskInfo(); TRIALS = s.trials; RFINAL = s.final;
  if (show === 'final') show = RFINAL ?? 'model';  // a final image at another binning: opens there
  if (show == null) {  // a binning opens on its own model result: the processing's k2rNN output, else its "k2rNN" trial
    const own = TRIALS.filter(t => t.algorithm === 'model' && trialBin(t) === RBIN).sort((a, b) => (a.masked_px || 0) - (b.masked_px || 0) || a.n - b.n)[0];
    show = RBIN === s.binning_processing ? 'model' : own ? own.n : 'view';
  }
  showTrials(); showResult(show);
}
async function setBinning(b) {
  if (!RK || b === RBIN) return;
  if (RS.binnings.includes(b)) { await loadShot(RK, b); return; }
  if (!confirm(`Make this hit at binning ${b} × ${b}?\nThe run's template at this binning comes from step 5's background pool (read from the photon cache if it holds this binning, else from the raw files: ~10–60 s), then k2rNN reconstructs the hit; the result is added as a trial.`)) { $('rbin').value = RBIN; return; }
  const key = RK;
  const r = await post('/api/refine/binning', {key, binning: b});
  if (r.error) { toast(r.error, 8000); $('rbin').value = RBIN; return; }
  const t = await waitTask(r.task, tt => { if (RK === key) $('rstat').textContent = `binning ${b}: ${tt.msg || '...'} (${Math.round(Date.now() / 1000 - tt.start)} s)`; });
  if (RK !== key) { toast(`${key.replaceAll('|', ' · ')}: binning ${b} ${t.status === 'done' ? 'made (a new trial)' : 'failed'}`, 6000); fillRefineQueue(); return; }
  if (t.status !== 'done') { $('rstat').textContent = 'failed'; toast(t.error || 'failed', 10000); $('rbin').value = RBIN; return; }
  const inf = t.result.info;
  $('rstat').textContent = `binning ${b} made in ${t.seconds.toFixed(0)} s` + (inf.source === 'derived' ? ` (step 5's pool of ${inf.pool_stored} shots derived again; largest relative difference from step 5's template ${inf.template_rel_diff?.toExponential(1)})` : '');
  await loadShot(key, b, t.result.trial.n); fillRefineQueue();
}
function maskInfo() {
  const um = rpat.overlays.user_mask?.mask, sp = rsup.overlays.support?.mask;
  const whose = RINPUT ? `trial #${RINPUT.n}'s` : 'your working';
  $('rmaskinfo').textContent = um ? `${um.reduce((a, b) => a + b, 0)} bins masked (${RINPUT?.mask === false ? 'not stored for this trial: your working mask' : whose + ' mask'})` : '';
  $('rsupinfo').textContent = sp ? `support: ${sp.reduce((a, b) => a + b, 0)} px (${RINPUT?.support === false ? (RINPUT.model ? 'k2rNN uses none: your working support' : 'not stored for this trial: your working support') : RINPUT ? whose + ' starting support' : 'your working support'})` : '';
}
// the pattern mask and support shown and edited: those the shown trial started from (when stored), else your
// working ones (the k2rNN output); an edit becomes your working mask / support, and the next trial uses what is shown
let DRAFT = null, RINPUT = null;  // RINPUT: {n, mask, support} of the shown trial (false: not stored), null: the working ones
function setInputs(mask, support, inp) {
  RINPUT = inp; rpat.undo = []; rsup.undo = []; rfft.undo = [];  // an undo never brings back another result's mask
  rpat.overlays.user_mask.mask.set(mask); rsup.overlays.support.mask.set(support);
  rpat.renderOverlays(); shareMask(); rsup.renderOverlays();
  if (rsup.tool === 'contour') rsup.loadContours();
  maskInfo();
}
const maskOn = () => $('rmaskshow')?.checked ?? true;
function maskVisible() { rpat.overlayVisible('user_mask', maskOn()); rfft.overlayVisible('user_mask', maskOn()); }
let saveT = null, SAVEP = null;
function saveRefineArrays() {  // the arrays, hit and binning of the edit, saved shortly after (or at once before a switch)
  clearTimeout(saveT);
  SAVEP = {key: RSKEY, binning: RBIN, support: u8ToB64(rsup.overlays.support.mask, [64, 64]), user_mask: u8ToB64(rpat.overlays.user_mask.mask, [512, 512])};
  DRAFT = {mask: rpat.overlays.user_mask.mask.slice(), support: rsup.overlays.support.mask.slice()};
  if (RINPUT) { RINPUT = null; maskInfo(); }  // edited: your working mask / support now
  saveT = setTimeout(flushSave, 400);
}
async function flushSave() {
  clearTimeout(saveT);
  if (!SAVEP) return;
  const b = SAVEP; SAVEP = null;
  await post('/api/refine/save', b);
}
function resetMask() { rpat.pushUndo(); rpat.overlays.user_mask.mask.fill(0); rpat.renderOverlays(); maskChanged(); }
function maskChanged() {  // every change of the pattern mask: save, count, and redraw the pattern / residual view
  saveRefineArrays(); maskInfo(); clearTimeout(FFTT); FFTT = setTimeout(showFFT, 250);
}
async function autoSupport(method) {
  if (!RK) return;
  const src = $('supsrc').value === 'shown' && !modelShown() ? 'trial:' + RSHOW : 'model';
  const r = await post('/api/support/auto', {key: RK, binning: RBIN, method, frac: +$('supfrac').value, from: src});
  if (r.error) { toast(r.error, 6000); return; }
  rsup.undo.push(['support', rsup.overlays.support.mask.slice()]); rsup.overlays.support.mask.set(b64ToU8(r.support)); setFrame(RFRAME); rsup.renderOverlays(); saveRefineArrays(); maskInfo();
  if (rsup.tool === 'contour') rsup.loadContours();
  toast(`support (in the model's frame) from ${src === 'model' ? 'the k2rNN output' : 'trial #' + RSHOW}: ${method === 'li' ? 'Li threshold' : 'threshold ' + $('supfrac').value + ' × max'}`);
}
// ---- the trial's parameters: only those of the chosen algorithm (and ShrinkWrap's when it is on); the parameters that
// may vary over the iterations as rows (from a fraction of the iterations on, the value) with + / x
const SCHED = new Set(['beta', 'sigma', 't', 's']);
const RAAR_LIKE = ['HIO', 'RAAR'], GPS = ['GPS-R', 'GPS-F'];
let RPV = {};
const PSPEC = [
  {k: 'error', label: 'internal error', type: 'select', opts: [['R', 'R: amplitude R-factor'], ['NLL', 'NLL: Poisson negative log-likelihood'], ['RQ', 'fitted ⟨RF⟩q'], ['DQ', 'fitted ⟨D⟩q']],
   help: 'the metric that picks each seed\'s kept iterate (its lowest value) and ranks the seeds. R and NLL: every iteration. Fitted ⟨RF⟩q / ⟨D⟩q (as step 6, with the partial coherence fitted): the algorithm runs with R, its iterate is sampled every "coherence fit every" iterations and the samples are fitted after the run (~0.3 s per fit and seed)'},
  {k: 'fit_every', label: 'coherence fit every', type: 'int', unit: 'iterations', when: () => ['RQ', 'DQ'].includes(RPV.error), help: 'how often the iterate is sampled for the fitted error (the samples are fitted after the run): 1 = every iteration (slow: ~0.3 s per iteration and seed)'},
  {k: 'beta', label: 'beta (relaxation)', type: 'sched', algs: RAAR_LIKE},
  {k: 'beta_type', label: 'beta evolves', type: 'select', opts: [['const', 'constant / as scheduled'], ['linear', 'linearly to beta_lim'], ['step', 'smooth early rise to beta_lim (RAAR paper)']], algs: RAAR_LIKE},
  {k: 'beta_lim', label: 'final beta (beta_lim)', type: 'float', algs: RAAR_LIKE, when: () => RPV.beta_type !== 'const',
   help: 'the value beta moves to when "beta evolves" is not constant (only with a single beta row: a schedule of several rows is followed as it is)'},
  {k: 'boundary_push', label: 'boundary push', type: 'float', unit: 'fraction (at the end)', algs: RAAR_LIKE,
   help: 'the final fraction of the iterations in which beta decreases linearly from 1 to 0'},
  {k: 'sigma', label: 'sigma (magnitude relaxation)', type: 'sched', algs: GPS},
  {k: 'alpha_count', label: 'filter stages', type: 'int', algs: GPS, help: 'stages of the frequency filter on the support constraint'},
  {k: 't', label: 't (magnitude step)', type: 'sched', algs: GPS},
  {k: 's', label: 's (support step)', type: 'sched', algs: GPS},
  {k: 'shrinkwrap', label: 'ShrinkWrap', type: 'bool', help: 'update the support during the iterations'},
  {k: 'sigma_initial', label: 'ShrinkWrap: initial blur (px)', type: 'float', when: () => RPV.shrinkwrap},
  {k: 'sigma_limit', label: 'ShrinkWrap: final blur (px)', type: 'float', when: () => RPV.shrinkwrap},
  {k: 'ratio_update', label: 'ShrinkWrap: blur step ratio', help: 'the relative decrease of the blur per update (0.01 = 1 %)', type: 'float', when: () => RPV.shrinkwrap},
  {k: 'threshold', label: 'ShrinkWrap: threshold', type: 'float', when: () => RPV.shrinkwrap, help: 'fraction of the blurred maximum'},
  {k: 'interval', label: 'ShrinkWrap: every', type: 'int', unit: 'iterations', when: () => RPV.shrinkwrap},
];
function toPairs(v) { if (!Array.isArray(v)) return [[0, v]]; const r = []; for (let i = 0; i + 1 < v.length; i += 2) r.push([v[i], v[i + 1]]); return r; }
function fromPairs(r) { r = r.filter(x => Number.isFinite(x[0]) && Number.isFinite(x[1])).sort((a, b) => a[0] - b[0]); return r.length <= 1 ? (r[0]?.[1] ?? 0) : r.flat(); }
function renderParams() {
  const v = RPV, opt = (o, cur) => o.map(([a, b]) => `<option value="${a}" ${String(a) === String(cur) ? 'selected' : ''}>${b}</option>`).join('');
  let h = `<label>algorithm</label><select onchange="RPV.algorithm=this.value;renderParams()">${opt([['model', 'k2rNN (with your mask)'], ['cut', 'support cut (zero outside, no iterations)'], ...ALGS.algorithms.map(a => [a, a])], v.algorithm)}</select>`;
  if (v.algorithm === 'cut') {  // the shown output with every pixel outside the support set to 0 (no iterations)
    $('rparams').innerHTML = h + `<span></span><div class="mute" style="font-size:11px">the shown output with every pixel outside your support (cyan) set to 0, e.g. to drop small residues around the object; no iterations and no parameters. Its fitted ${Dq} / ${RFq} tell whether the cut stays consistent with the pattern (residues that carried signal raise them)</div>`;
    return;
  }
  if (v.algorithm === 'model') {  // the model on the pattern with the pattern mask (masked bins unmeasured)
    $('rparams').innerHTML = h + `<span></span><div class="mute" style="font-size:11px">k2rNN on the pattern of binning ${RBIN} with your pattern mask (the masked bins count as unmeasured), in the min-cut placement as step 6 (as itself or its twin, whichever is closer to the k2rNN output of this binning); no parameters</div>`;
    return;
  }
  h += `<label>iterations</label><input value="${v.n_iter}" onchange="RPV.n_iter=+this.value">
    <label>start from</label><select id="rinit" onchange="RPV.init=this.value;renderParams()">${opt([['shown', "the shown output's phases"], ['random', 'random phases']], v.init)}</select>`;
  if (v.init === 'random') {  // the shown output's phases plus random phases in +- ratio pi (1: fully random)
    h += `<label title="the starting phases: the shown output's phases plus uniform random phases in ± ratio × π; 1 (the default) = fully random">random phase addition range</label><div class="lrow"><span class="mute">±</span><input value="${v.phase_ratio}" onchange="RPV.phase_ratio=Math.max(0,Math.min(1,+this.value));renderParams()"><span class="mute">× π (0–1)</span></div>
      ${v.phase_ratio > 0 ? `<label>number of random seeds</label><input value="${v.n_seed}" onchange="RPV.n_seed=Math.max(1,+this.value||1);renderParams()">` : '<span></span><span class="mute">range 0: the shown output\'s phases only (one seed)</span>'}`;
    if (v.n_seed > 1 && v.phase_ratio > 0) {  // where the seeds run (the selected GPUs no long one-GPU step holds; the auto batch)
      const gs = ALGS.gpus || [], nd = Math.max(1, gs.length), fit = ['RQ', 'DQ'].includes(v.error);
      const cap = fit ? ALGS.vram_cap_fitted : ALGS.vram_cap, ab = ALGS.auto_batch ?? v.n_seed;  // cap: the roomiest GPU (a full one is left out)
      const tip = `the seeds run in batches dealt out in turn over the GPUs checked under Resources (those no long one-GPU step holds); the batch size is chosen for speed, at most what fits in each GPU's free memory when the trial starts (measured again then; a GPU without room for one seed is left out), and balanced so that every GPU gets as many batches; on identical GPUs the result does not depend on the batch size`;
      if (cap === 0) h += `<span></span><span style="color:#b45309" title="${esc(tip)}">none of the checked GPUs has room for one seed now (${Object.entries(ALGS.vram_free_gib || {}).map(([g, f]) => `GPU ${g}: ${f} GiB free`).join(', ')}): free memory (e.g. Unload the assistant) or check other GPUs under Resources</span>`;
      else {
        const b0 = Math.max(1, Math.min(ab, cap ?? Infinity, v.n_seed));
        const nb = Math.max(nd, Math.ceil(Math.ceil(v.n_seed / b0) / nd) * nd), b = Math.max(1, Math.ceil(v.n_seed / nb));  // balanced, as the server
        h += `<span></span><span class="mute" title="${esc(tip)}">on GPU${gs.length > 1 ? 's' : ''} ${gs.join(', ') || '–'} (the selected GPUs)${(ALGS.gpus_full || []).length ? `, GPU ${ALGS.gpus_full.join(', ')} full now` : ''}, ${b} seed${b > 1 ? 's' : ''} per batch${cap != null && cap < Math.min(ab, v.n_seed) ? ' (free memory)' : ''}</span>`;
      }
    }
    if (v.n_seed > 1 && v.phase_ratio > 0) h += `<label title="each seed keeps its own best iterate by the internal error; the trial's image: the best of them, or a combination of the best N (aligned to the best by shift and twin; support: Li threshold)">final object</label><select onchange="RPV.combine=this.value;renderParams()">${opt([['best', 'the best seed\'s object'], ['mean', 'arithmetic mean of the best N'], ['geo', 'geometric mean of the best N'], ['lowrank', 'rank-1 approximation of the best N']], v.combine)}</select>` +
      (v.combine !== 'best' ? `<label title="the best seeds (by the internal error) that are combined">best N</label><input value="${v.best_n}" onchange="RPV.best_n=Math.max(2,Math.min(RPV.n_seed,+this.value||5));renderParams()">
        <label title="keep the N aligned objects with the trial (shown in its details)">save the N objects</label><select onchange="RPV.save_best=this.value==='true'">${opt([['true', 'yes'], ['false', 'no']], v.save_best)}</select>` : '');
  }
  for (const p of PSPEC) {
    if (p.algs && !p.algs.includes(v.algorithm)) continue;
    if (p.when && !p.when()) continue;
    const t = esc(p.help || ''), lab = `<label title="${t}">${p.label}</label>`;
    if (p.type === 'select') h += lab + `<select onchange="RPV['${p.k}']=this.value;renderParams()">${opt(p.opts, v[p.k])}</select>`;
    else if (p.type === 'bool') h += lab + `<select onchange="RPV['${p.k}']=this.value==='true';renderParams()">${opt([['false', 'off'], ['true', 'on']], v[p.k])}</select>`;
    else if (p.type === 'sched') h += lab + `<div title="from a fraction of the iterations on (0 = start), the value; one row = constant">` +
      v[p.k].map((r, i) => `<div class="lrow sched"><span class="mute">from</span><input value="${r[0]}" onchange="RPV['${p.k}'][${i}][0]=+this.value">
        <span class="mute">value</span><input value="${r[1]}" onchange="RPV['${p.k}'][${i}][1]=+this.value">
        ${v[p.k].length > 1 ? `<button class="b sm danger" onclick="RPV['${p.k}'].splice(${i},1);renderParams()">×</button>` : ''}</div>`).join('') +
      `<button class="b sm" onclick="const r=RPV['${p.k}'];r.push([Math.min(1,(r[r.length-1][0]||0)+0.25), r[r.length-1][1]]);renderParams()">+ step</button></div>`;
    else h += lab + `<div class="lrow"><input value="${v[p.k]}" onchange="RPV['${p.k}']=+this.value">${p.unit ? `<span class="mute">${p.unit}</span>` : ''}</div>`;
  }
  $('rparams').innerHTML = h;
}
function trialParams() {
  const out = {};
  for (const p of PSPEC) out[p.k] = p.type === 'sched' ? fromPairs(RPV[p.k]) : RPV[p.k];
  return out;
}
function loadTrialParams(n) {  // a trial's cached parameters back into the panel
  const t = TRIALS.find(x => x.n === n); if (!t) return;
  for (const p of PSPEC) if (t.params && t.params[p.k] !== undefined) RPV[p.k] = p.type === 'sched' ? toPairs(t.params[p.k]) : t.params[p.k];
  if (t.algorithm === 'model' || t.algorithm === 'cut') { RPV.algorithm = t.algorithm; renderParams(); toast(`trial #${n}: ${t.algorithm === 'cut' ? 'support cut' : 'k2rNN'} (no parameters)`); return; }
  Object.assign(RPV, {algorithm: t.algorithm, n_iter: t.n_iter, init: t.init === 'random' ? 'random' : 'shown', n_seed: t.n_seed,
    phase_ratio: t.phase_ratio ?? 1, best_n: t.best_n > 1 ? t.best_n : RPV.best_n, combine: t.combine || 'best', save_best: t.best_saved ?? true});
  renderParams(); toast(`parameters of trial #${n} loaded`);
}
async function runRefine() {
  if (!RK) return;
  const params = trialParams();
  $('rstat').textContent = 'running …';
  const rnd = RPV.init === 'random' && RPV.phase_ratio > 0, comb = rnd && RPV.n_seed > 1 ? RPV.combine : 'best';  // range 0: the shown output's phases
  const body = {key: RK, binning: RBIN, algorithm: RPV.algorithm, n_iter: RPV.n_iter, init: modelShown() ? 'model' : 'trial:' + RSHOW, random: rnd,
    phase_ratio: rnd ? RPV.phase_ratio : 0, n_seed: rnd ? RPV.n_seed : 1, combine: comb, best_n: comb !== 'best' ? RPV.best_n : 1, save_best: comb !== 'best' && RPV.save_best, params,
    support: u8ToB64(rsup.overlays.support.mask, [64, 64]), user_mask: u8ToB64(rpat.overlays.user_mask.mask, [512, 512])};
  DRAFT = {mask: rpat.overlays.user_mask.mask.slice(), support: rsup.overlays.support.mask.slice()};  // saved so by the run
  const key = body.key;  // the trial belongs to this hit, whatever is open when it ends
  const r0 = await post('/api/refine/run', body).catch(e => ({error: String(e)}));  // into the Refine queue (the table below)
  if (r0.error || !r0.task) { $('rstat').textContent = 'failed'; toast(r0.error || 'the server started no task', 8000); return; }
  MYTASKS.add(r0.task); pollJobs();
  const t = await waitTask(r0.task, tt => { if (RK === key) $('rstat').textContent = String(tt.msg || '').startsWith('waiting') ? tt.msg : `running … ${((Date.now() / 1000 - tt.start)).toFixed(0)} s${tt.msg ? ' · ' + tt.msg : ''}`; });
  if (t.cancelled) { if (RK === key) $('rstat').textContent = 'cancelled'; return; }
  if (RK !== key) { toast(`${key.replaceAll('|', ' · ')}: trial ${t.status === 'done' ? '#' + t.result.n + ' done' : 'failed'}`, 6000); fillRefineQueue(); return; }
  if (t.status !== 'done') { $('rstat').textContent = 'failed'; toast(t.error || 'failed', 8000); return; }
  $('rstat').textContent = `trial #${t.result.n} done in ${t.seconds.toFixed(1)} s`;
  const r = await get('/api/refine/trials?key=' + encodeURIComponent(key));  // the list only, not the hit's arrays
  if (RK !== key) return;
  TRIALS = r.trials; showTrials(); showResult(t.result.n); fillRefineQueue();  // the queue's trial counts
}
// the Refine queue's table: the waiting and running trials (in order), then the finished ones (newest first)
// polled while Refine is open (every 1.5 s with trials waiting or running, else every 6 s; a failed request is retried),
// at once when the page becomes visible again (browsers slow the timers of a hidden page); a trial that finishes
// refreshes the queue's counts and, for the open hit, its results (also one started elsewhere or before a reload)
let JOBST = null, JOBSEEN = null;
const MYTASKS = new Set();  // trials this page waits for (runRefine shows them itself)
async function pollJobs() {
  clearTimeout(JOBST); JOBST = null;
  const again = (ms) => { if ($('refine').classList.contains('on') && !document.hidden) { clearTimeout(JOBST); JOBST = setTimeout(pollJobs, ms); } };
  let r = null; try { r = await get('/api/refine/jobs'); } catch (e) { r = null; }
  if (!r?.jobs) { again(3000); return; }
  const fresh = r.jobs.filter(j => ['done', 'error'].includes(j.state) && JOBSEEN && JOBSEEN.get(j.task) !== j.state);
  JOBSEEN = new Map(r.jobs.map(j => [j.task, j.state]));
  if (fresh.length) {
    fillRefineQueue();
    if (RK && fresh.some(j => j.key === RK && !MYTASKS.has(j.task))) {
      const k = RK, b = RBIN, s = await get('/api/refine/trials?key=' + encodeURIComponent(k)).catch(() => null);
      if (s && !s.error && RK === k && RBIN === b) { TRIALS = s.trials; RFINAL = s.final; showTrials(); }
    }
  }
  const js = r.jobs, act = js.filter(j => j.state === 'waiting' || j.state === 'running'), fin = js.filter(j => !act.includes(j)).reverse();
  const what = (j) => j.algorithm === 'model' ? 'k2rNN' : j.algorithm === 'cut' ? 'support cut' : `${esc(j.algorithm)} ${j.n_seed > 1 ? j.n_seed + ' × ' : ''}${j.n_iter}`;
  const st = (j) => j.state === 'waiting' ? `waiting${j.ahead ? ` · ${j.ahead} ahead` : ' · next'}` : j.state === 'running' ? `running ${fmtDur(j.seconds)}${j.msg ? ' · ' + esc(j.msg) : ''}`
    : j.state === 'done' ? `<span class="ok">#${j.n}</span> · ${fmtDur(j.seconds)}` : j.state === 'cancelled' ? 'cancelled' : `<span style="color:#b91c1c" title="${esc(j.error || '')}">failed</span>`;
  $('rjobs').innerHTML = js.length ? '<table>' + [...act, ...fin].map(j => `<tr class="${j.key === RK ? 'cur' : ''}" onclick="openJob(${jsq(j.key)}, ${j.n ?? 'null'})" title="${esc(j.key.replaceAll('|', ' · '))}${j.binning ? ', binning ' + j.binning : ''}">
    <td>${j.state === 'waiting' ? `<button class="b sm danger" title="cancel this waiting trial" onclick="event.stopPropagation();cancelJob(${jsq(j.task)})">✕</button>` : ''}</td>
    <td>${esc(j.key.split('|').slice(1).join(' · '))}</td><td>${what(j)}</td><td>${st(j)}</td></tr>`).join('') + '</table>'
    : '<span class="mute" style="font-size:11px">no trials yet</span>';
  again(act.length ? 1500 : 6000);
}
document.addEventListener('visibilitychange', () => { if (!document.hidden && $('refine').classList.contains('on')) pollJobs(); });
async function cancelJob(task) { const r = await post('/api/refine/cancel', {task}); if (r.error) toast(r.error, 5000); pollJobs(); }
async function openJob(k, n) {  // a row: its hit (and its trial, when done)
  if (k !== RK) { const qq = await get('/api/refine/queue'); if (!qq.refine.includes(k)) { toast('this hit is no longer in the queue', 5000); return; } await openRefine(k); }
  if (n != null && TRIALS.some(t => t.n === n)) showResult(n);
}
const TIMG = new Map();  // "hit#n#time" -> a trial's image (kept: the cards are drawn again without fetching)
function trialImage(t, el) {
  const k = `${RK}#${t.n}#${t.time}`, draw = (a) => el.appendChild(thumbCanvas(a, 64, 64, 140, 'bone'));
  if (TIMG.has(k)) { draw(TIMG.get(k)); return; }
  get(`/api/refine/trial?key=${encodeURIComponent(RK)}&n=${t.n}`).then(o => { const a = b64ToF32(o); TIMG.set(k, a); if (TIMG.size > 400) TIMG.delete(TIMG.keys().next().value); draw(a); });
}
function showTrials() {
  const box = $('rtrials'); box.innerHTML = '';
  const q = RS.quality_processing;  // the processing's k2rNN output: always the first card (back to the original data)
  const m = document.createElement('div'); m.className = 'trial' + (RSHOW === 'model' ? ' sel' : ''); m.id = 'trmodel';
  m.innerHTML = `<div class="trh"><b>k2rNN output</b>${RFINAL == null ? ' <span class="ok">· final</span>' : ''}</div><div class="tc"></div><div>fitted ${Dq} <b>${fx(q.dq, 3)}</b> · ${RFq} <b>${fx(q.rq, 3)}</b></div><div class="mute">${q.placement} placement</div>`;
  m.querySelector('.tc').appendChild(thumbCanvas(b64ToF32(RS.view_processing), 64, 64, 140, 'bone')); m.onclick = () => showResult('model'); box.appendChild(m);
  const par = (t) => t.parent ?? (String(t.init || '').startsWith('trial:') ? +t.init.split(':')[1] : null);  // the trial it started from
  const known = new Set(TRIALS.map(t => t.n)), kids = {}, order = [];
  TRIALS.forEach(t => { const p_ = par(t); if (p_ != null && known.has(p_)) (kids[p_] ||= []).push(t); });
  const walk = (t, depth) => { order.push([t, depth]); (kids[t.n] || []).slice().reverse().forEach(c => walk(c, depth + 1)); };
  TRIALS.filter(t => { const p_ = par(t); return p_ == null || !known.has(p_); }).reverse().forEach(t => walk(t, 0));
  for (const [t, depth] of order) {
    const d = document.createElement('div'); d.className = 'trial' + (t.n === RSHOW ? ' sel' : ''); d.id = 'tr' + t.n;
    const tb = trialBin(t), mdl = t.algorithm === 'model', cut = t.algorithm === 'cut';
    const ch = (kids[t.n] || []).map(c => '#' + c.n), p_ = par(t);
    if (depth) d.style.borderLeft = `${Math.min(depth, 4) * 4}px solid #c7d2fe`;
    d.innerHTML = `<div class="trh"><b>#${t.n} ${mdl ? 'k2rNN' : cut ? 'support cut' : esc(t.algorithm)}</b>${tb !== RS.binning_processing ? ` <span class="st st-new" title="binning ${tb} × ${tb}">b${tb}</span>` : ''}${RFINAL === t.n ? ' <span class="ok">· final</span>' : ''}</div><button class="b sm danger trx" title="${ch.length ? `${ch.join(', ')} started from this trial: remove them first` : 'remove this trial'}" ${ch.length ? 'style="opacity:.4"' : ''}>✕</button>
      <div class="tc${tb !== RS.binning_processing ? ' tri' : ''}" ${tb !== RS.binning_processing ? `title="binning ${tb} × ${tb}"` : ''}></div><div>fitted ${Dq} <b>${fx(t.dq, 3)}</b> · ${RFq} <b>${fx(t.rq, 3)}</b>${t.sigma != null ? ` · σ ${fmtSigma(t.sigma)}` : ''}</div>
      <div class="mute">${mdl ? (t.masked_px ? `with your mask (${t.masked_px} bins)` : 'no pattern mask') + (t.twin ? ' · twin' : '') : cut ? `${trialStart(t)} · ${t.support_px} px kept` : `${t.n_iter} it. · ${trialStart(t)}`}${ch.length ? ` · → ${ch.join(', ')}` : ''}</div>`;
    d.querySelector('button').onclick = (e) => { e.stopPropagation(); deleteTrial(t.n); };
    d.onclick = () => showResult(t.n);
    box.appendChild(d);
    trialImage(t, d.querySelector('.tc'));
  }
}
async function showResult(n) {  // the k2rNN output or a trial in the support view, with its details and error plot
  if (n === 'model' && RBIN !== RS.binning_processing) { await loadShot(RK, RS.binning_processing, 'model'); return; }
  if (n === 'view' && RBIN === RS.binning_processing) n = 'model';  // 'view': this binning's k2rNN output without a trial
  if (n !== 'model') { const t = TRIALS.find(x => x.n === n); if (t && trialBin(t) !== RBIN) { await loadShot(RK, trialBin(t), n); return; } }
  RSHOW = n; document.querySelectorAll('#rtrials .trial').forEach(x => x.classList.toggle('sel', x.id === (n === 'model' ? 'trmodel' : 'tr' + n)));
  renderParams();
  rsup.setOverlay('trial_support', null); TSUP = null;
  if (modelShown()) { setInputs(DRAFT.mask, DRAFT.support, null); showFFT(); }
  setFrame([0, 0]);
  if (n === 'model') {
    rsup.setData(b64ToF32(RS.view), 64, 64, {keepView: true}); rsup.setTitle('k2rNN output · support');
    $('rdetail').innerHTML = (RFINAL != null ? '<button class="b sm p" onclick="setFinal(null)">use as the final image</button> ' : '<span class="ok">the final image of this hit</span> ') +
      `<b>k2rNN output</b> (step 6, binning ${RBIN} × ${RBIN}; ${RS.quality_model.placement} placement): fitted ${Dq} ${fx(RS.quality_model.dq, 3)}, ${RFq} ${fx(RS.quality_model.rq, 3)}. Pick a trial to see its error curve.`;
    return;
  }
  if (n === 'view') {  // this binning's k2rNN output whose trial was removed
    rsup.setData(b64ToF32(RS.view), 64, 64, {keepView: true}); rsup.setTitle(`k2rNN at binning ${RBIN} · support`);
    $('rdetail').innerHTML = `<b>k2rNN at binning ${RBIN} × ${RBIN}</b>: fitted ${Dq} ${fx(RS.quality_model.dq, 3)}, ${RFq} ${fx(RS.quality_model.rq, 3)} (its trial was removed: run a trial with "k2rNN" to keep it as a trial again, e.g. to make it the final image)`;
    return;
  }
  const key0 = RK;
  const enc = encodeURIComponent(key0);
  const [o, ts, ti] = await Promise.all([get(`/api/refine/trial?key=${enc}&n=${n}`), get(`/api/refine/trial_support?key=${enc}&n=${n}`), get(`/api/refine/trial_inputs?key=${enc}&n=${n}`)]);
  if (RSHOW !== n || RK !== key0) return;
  rsup.setData(b64ToF32(o), 64, 64, {keepView: true}); rsup.setTitle(`trial #${n} · support`);
  const t = TRIALS.find(x => x.n === n); if (!t) return;
  // the pattern mask and support it started from (a trial without a stored mask and no masked bins: none masked)
  const mk = ti.mask ? b64ToU8(ti.mask) : !t.masked_px ? new Uint8Array(DRAFT.mask.length) : null, sp0 = ti.support ? b64ToU8(ti.support) : null;
  setInputs(mk ?? DRAFT.mask, sp0 ?? DRAFT.support, {n, mask: !!mk, support: !!sp0, model: t.algorithm === 'model'});
  showFFT();
  const ps = t.params || {};
  // the trial's own support (with ShrinkWrap the one of its kept iterate) in yellow, beside the one it started from (cyan)
  TSUP = ts.support ? b64ToU8(ts.support) : null;
  const own = TSUP && ps.shrinkwrap;
  setFrame(t.shift || [0, 0]);
  if (own) rsup.setOverlay('trial_support', TSUP, {color: [250, 204, 21], alpha: 0.4, outline: true, z: -1, visible: supOn()});
  const sh = t.shift || [0, 0], moved = sh[0] || sh[1];
  const supTxt = own ? `its own support (ShrinkWrap, yellow) ${t.support_px} px, from ${t.support_initial_px ?? '?'} px${moved ? `; shown in a window shifted by (${sh[0]}, ${sh[1]}) px from the model's frame, as its support left that frame (the support it started from, cyan, drawn in this window; edit it on the k2rNN output or an unshifted trial)` : ''}${t.support_outside_px ? `; ${t.support_outside_px} px of it lay outside the 64 × 64 window (cut)` : ''}
      <button class="b sm" onclick="useTrialSupport()" title="copy this trial's support into your working support (cyan) for the next trial">use as the working support</button>` : `support ${t.support_px} px`;
  const fin = RFINAL === t.n ? '<span class="ok">the final image of this hit</span> ' : `<button class="b sm p" onclick="setFinal(${t.n})">use as the final image</button> `;
  if (t.algorithm === 'cut') {  // the shown output zeroed outside the support
    $('rdetail').innerHTML = fin + `<b>trial #${t.n}: support cut</b> (zero outside the support), ${esc(trialStart(t))}${trialBin(t) !== RS.binning_processing ? ` at binning ${trialBin(t)} × ${trialBin(t)}` : ''}: ${t.support_px} px kept${t.support_outside_px ? ` (${t.support_outside_px} px of the support lay outside the shifted window)` : ''}<br>
      fitted ${Dq} <b>${fx(t.dq, 3)}</b>, ${RFq} <b>${fx(t.rq, 3)}</b>${t.sigma != null ? `, σ <b>${fmtSigma(t.sigma)}</b>` : ''} (k2rNN output: ${fx(RS.quality_model.dq, 3)}, ${fx(RS.quality_model.rq, 3)}${t.parent != null ? `; trial #${t.parent}: ${fx(TRIALS.find(x => x.n === t.parent)?.dq, 3)}, ${fx(TRIALS.find(x => x.n === t.parent)?.rq, 3)}` : ''}) · masked bins ${t.masked_px}
      <div class="mute" style="margin-top:3px">${esc(t.note || '')}</div>`;
    RPATH = []; return;
  }
  if (t.algorithm === 'model') {  // k2rNN at this binning (with the pattern mask, if any)
    if (TSUP) rsup.setOverlay('trial_support', TSUP, {color: [250, 204, 21], alpha: 0.4, outline: true, z: -1, visible: supOn()});
    $('rdetail').innerHTML = fin + `<b>trial #${t.n}: k2rNN</b> at binning ${trialBin(t)} × ${trialBin(t)}${t.masked_px ? `, with your pattern mask (${t.masked_px} bins unmeasured)` : ''}${t.twin ? ', shown as its twin' : ''}<br>
      fitted ${Dq} <b>${fx(t.dq, 3)}</b>, ${RFq} <b>${fx(t.rq, 3)}</b> (k2rNN output of this binning: ${fx(RS.quality_model.dq, 3)}, ${fx(RS.quality_model.rq, 3)}) · its Li support (yellow) ${t.support_px} px
      <button class="b sm" onclick="useTrialSupport()" title="copy it into your working support (cyan) for the next trial">use as the working support</button>
      <div class="mute" style="margin-top:3px">${esc(t.note || '')}</div>`;
    RPATH = []; return;
  }
  $('rdetail').innerHTML = fin + `<b>trial #${t.n}: ${esc(t.algorithm)}</b>${trialBin(t) !== RS.binning_processing ? ` at binning ${trialBin(t)} × ${trialBin(t)}` : ''}, ${t.n_iter} iterations, ${esc(trialStart(t))}${t.n_seed > 1 && t.gpus?.length ? ` · on GPU${t.gpus.length > 1 ? 's' : ''} ${t.gpus.join(', ')}, ${t.batch_size} per batch${t.batch_limited ? ` (auto ${t.batch_asked}; limited by the free GPU memory)` : ''}${t.gpus_left_out?.length ? ` · GPU ${t.gpus_left_out.join(', ')} left out (full)` : ''}` : ''}<br>
    fitted ${Dq} <b>${fx(t.dq, 3)}</b>, ${RFq} <b>${fx(t.rq, 3)}</b>${t.sigma != null ? `, σ <b>${fmtSigma(t.sigma)}</b>` : ''} (k2rNN output: ${fx(RS.quality_model.dq, 3)}, ${fx(RS.quality_model.rq, 3)}) · internal error (${ps.error}) at the kept iterate${t.n_seed > 1 ? ' of the best seed' : ''} ${t.error != null ? t.error.toFixed(4) : '–'} · ${supTxt} · masked bins ${t.masked_px}
    ${t.best_n > 1 && t.best_saved !== false ? `<div class="mute" style="margin-top:3px">the best ${t.best_n} seeds (aligned to the best; internal error under each)</div><div class="row" id="rbest" style="gap:4px;flex-wrap:wrap"></div>` : ''}
    <div class="mute" style="margin-top:3px">parameters: ${esc(Object.entries(ps).filter(([k]) => PSPEC.some(p => p.k === k && (!p.algs || p.algs.includes(t.algorithm)) && (!k.startsWith('sigma_') && !['ratio_update', 'threshold', 'interval'].includes(k) || ps.shrinkwrap))).map(([k, v]) => `${k} ${Array.isArray(v) ? '[' + v.join(', ') + ']' : v}`).join(' · '))}
      <button class="b sm" onclick="loadTrialParams(${t.n})">use these parameters</button></div>
    <div class="row" style="margin-top:4px"><span class="mute">${t.best_n > 1 && t.best_paths?.length > 1 ? `internal error per iteration of the ${t.best_paths.length} combined seeds: the best in blue, the others grey (the combined image has no history of its own: its fitted ${Dq} / ${RFq} above)` : t.n_seed > 1 ? 'internal error per iteration of the best seed' : 'internal error per iteration'}</span><label class="mute"><input type="checkbox" id="rlog" onchange="plotPath()"> log</label></div><svg class="plot" id="rplot"></svg>`;
  RPATH = t.path; RPATHS = t.best_n > 1 && t.best_paths?.length > 1 ? t.best_paths : null; RNITER = t.n_iter; plotPath();
  if (t.best_n > 1 && t.best_saved !== false) get(`/api/refine/trial_best?key=${encodeURIComponent(key0)}&n=${n}`).then(r => {  // the kept best N images
    const el = $('rbest'); if (!el || RSHOW !== n || RK !== key0 || !r.images) { if (el && !r.images) el.innerHTML = '<span class="mute">not kept</span>'; return; }
    const a = b64ToF32(r.images), N = r.images.shape[0];
    for (let i = 0; i < N; i++) { const box = document.createElement('div'); box.style.cssText = 'text-align:center;font-size:10px;color:#64748b';
      box.appendChild(thumbCanvas(a.subarray(i * 4096, (i + 1) * 4096), 64, 64, 76, 'bone'));
      box.insertAdjacentHTML('beforeend', `<div>${i ? '' : 'best · '}${t.best_scores?.[i] != null ? (+t.best_scores[i]).toPrecision(3) : ''}${t.best_align?.[i]?.twin ? ' · twin' : ''}</div>`); el.appendChild(box); }
  });
}
let RPATH = [], RPATHS = null, TSUP = null, RNITER = 0;  // RPATHS: a combined trial's seeds' histories (the best first)
// the shown result's window: the model's frame, or a trial's window shifted by (dy, dx) (its ShrinkWrap support left the
// frame); in a shifted window the working support (kept in the model's frame) is drawn shifted and is not editable
let RFRAME = [0, 0];
function shiftMask(m, dy, dx) {  // out[y][x] = m[y + dy][x + dx] (64 x 64; outside: 0)
  const out = new Uint8Array(64 * 64);
  for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) { const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < 64 && xx >= 0 && xx < 64) out[y * 64 + x] = m[yy * 64 + xx]; }
  return out;
}
function setFrame(sh) {
  RFRAME = sh; const moved = sh[0] || sh[1];
  rsup.setOverlay('support_view', moved ? shiftMask(rsup.overlays.support.mask, sh[0], sh[1]) : null, {color: [0, 200, 255], alpha: 0.25});
  rsup.target = moved ? null : 'support'; if (moved) rsup.setTool('pan');
  supVisible();
}
const supOn = () => $('supshow')?.checked ?? true;
function supVisible() {  // "show": every support overlay (yours in cyan, the trial's own in yellow)
  const on = supOn(), moved = RFRAME[0] || RFRAME[1];
  rsup.overlayVisible('support', on && !moved); rsup.overlayVisible('support_view', on); rsup.overlayVisible('trial_support', on);
}
function useTrialSupport() {  // a ShrinkWrap trial's own support as the working support of the next trial (in the model's frame)
  if (!TSUP) return;
  const [dy, dx] = RFRAME, m = shiftMask(TSUP, -dy, -dx), lost = TSUP.reduce((a, b) => a + b, 0) - m.reduce((a, b) => a + b, 0);
  const ov = rsup.overlays.support; rsup.undo.push(['support', ov.mask.slice()]);
  ov.mask.set(m); setFrame(RFRAME); rsup.renderOverlays(); saveRefineArrays(); maskInfo();
  if (rsup.tool === 'contour') rsup.loadContours();
  toast(`working support = trial #${RSHOW}'s own support${dy || dx ? ` (moved into the model's frame; ${lost} px outside it dropped; start the next trial from this trial to keep its window)` : ''} (undo: Ctrl+Z in the support view)`, 7000);
}
function plotPath() {  // the shown trial's internal error per iteration; a combined image: its seeds' (the best in blue)
  const svg = $('rplot'); if (!svg) return;
  const W = svg.clientWidth || 300, H = 150, pad = {l: 46, r: 8, t: 6, b: 22}, lg = $('rlog')?.checked;
  const curves = (RPATHS?.length > 1 ? RPATHS : [RPATH]).map(p => p.map(v => (v == null || !Number.isFinite(v)) ? NaN : (lg ? Math.log10(Math.max(v, 1e-12)) : v)));
  const ys = curves[0], fin = curves.flat().filter(Number.isFinite), f0 = ys.filter(Number.isFinite);
  if (!fin.length || !f0.length) { svg.innerHTML = ''; return; }
  const lo = Math.min(...fin), hi = Math.max(...fin), n = ys.length;
  const X = (i, m) => pad.l + i / Math.max(1, m - 1) * (W - pad.l - pad.r), Y = (v) => pad.t + (1 - (v - lo) / ((hi - lo) || 1)) * (H - pad.t - pad.b);
  const line = (c) => { let d = ''; c.forEach((v, i) => { if (Number.isFinite(v)) d += (d ? 'L' : 'M') + X(i, c.length).toFixed(1) + ',' + Y(v).toFixed(1); }); return d; };
  const ib = ys.indexOf(Math.min(...f0));
  const lab = (v) => lg ? (10 ** v).toPrecision(3) : (+v.toPrecision(4));
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = `<line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#999"/><line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#999"/>
    <text x="${pad.l - 4}" y="${pad.t + 8}" font-size="10" text-anchor="end">${lab(hi)}</text><text x="${pad.l - 4}" y="${H - pad.b}" font-size="10" text-anchor="end">${lab(lo)}</text>
    <text x="${pad.l}" y="${H - 6}" font-size="10">1</text><text x="${W - pad.r}" y="${H - 6}" font-size="10" text-anchor="end">${RNITER || n} iterations</text>` +
    curves.slice(1).map((c, k) => `<path d="${line(c)}" fill="none" stroke="#94a3b8" stroke-width="1"><title>combined seed ${k + 2} of ${curves.length} (by its internal error)</title></path>`).join('') +
    `<path d="${line(ys)}" fill="none" stroke="#2563eb" stroke-width="1.5"><title>${curves.length > 1 ? 'the best seed' : 'internal error'}</title></path><circle cx="${X(ib, n)}" cy="${Y(ys[ib])}" r="3.5" fill="#dc2626"><title>the best seed's kept (lowest) iterate</title></circle>`;
}
const fmtSigma = (s) => s == null ? '–' : s <= 0 ? '∞' : (+s).toPrecision(3);  // the fitted coherence length (px); stored 0 = fully coherent (σ → ∞)
function trialStart(t) {  // how a trial started, in short
  const src = (x) => String(x || '').startsWith('trial') ? x.replace('trial:', 'trial #') : 'the k2rNN output';
  const from = t.init === 'random' ? `${t.n_seed} random seed${t.n_seed > 1 ? 's' : ''}${t.phase_ratio != null && t.phase_ratio < 1 ? ` (± ${t.phase_ratio} π on ${src(t.from)})` : ''}`
    : 'from ' + src(t.init);
  const cb = t.combine && t.combine !== 'best' ? ` · ${{mean: 'mean', geo: 'geometric mean', lowrank: 'rank-1'}[t.combine] || t.combine} of the best ${t.best_n}` : '';
  return from + cb;
}
async function deleteTrial(n) {
  if (!RK || (n === null && !confirm('Remove all trials of this hit, at every binning? If one of them is the final image, the k2rNN output becomes final again.'))) return;
  const r = await post('/api/refine/delete', {key: RK, n});
  if (r.error) { toast(r.error, 7000); return; }  // a trial with descendants stays
  TRIALS = r.trials;
  if (RFINAL != null && (n === null || RFINAL === n)) { RFINAL = null; refreshShown(RK, null, RS.binning_processing); }  // the final trial removed: the k2rNN output again, everywhere
  if (RSHOW === n || n === null) showResult('model');
  showTrials(); fillRefineQueue();
}
async function unqueueCur() { if (!RK) return; await post('/api/refine/queue', {keys: [RK], remove: true}); RK = null; initRefine(); }

// ---------------- Delay tree: per fluence, the table of singles per delay and class (counts, examples), then the tree
let TREE = null, TREE_STAMP = null;
async function treeTab() {  // the tab reloads only when the tree, its comments, the node images or the final images changed
  const s = await get('/api/tree/stamp');
  if (!TREE || s.stamp !== TREE_STAMP) { TREE_STAMP = s.stamp; await loadTree(); }
}
async function loadTree() {
  TREE = await get('/api/tree/data');
  const fl = Object.keys(TREE.fluences || {}).sort((a, b) => parseFloat(a) - parseFloat(b));  // numeric (an integer-like key would come first)
  if (!fl.length) { $('treeview').innerHTML = '<div class="card">no tree yet: click "Build the delay tree" above</div>'; return; }
  $('treeview').innerHTML = intactBox(TREE.fluences[fl[0]]) + (fl.length > 1 ? fluenceBox(fl) : '') + fl.map(f => treeFluence(f, TREE.fluences[f])).join('');
  document.querySelectorAll('.cellimgs, .tmembers').forEach(el => lazyThumbs(el));
  fl.forEach(f => drawTree(f));
  if (location.hash === '#tree-open') document.querySelectorAll('#treeview details').forEach(d => { d.open = true; });  // e.g. for a screenshot
}
// the intact singles over the descriptors that define the classes: histogram stacked by class, the kernel density
// on top (scaled to the counts), the class boundaries dashed; once for the tree (the same intact singles in every fluence)
function intactBox(v0) {
  const it = TREE.intact; if (!it?.panels?.length) return '';
  const TICKS = {theta: [0, 15, 30, 45, 60, 75, 90], axis: [0, 15, 30, 45, 60, 75, 90]};  // the others: round ticks of the range
  const panel = (q) => {
    if (!q.n || q.lo == null) return `<div class="mute" style="font-size:11px;width:330px">${esc(q.label)}: no singles</div>`;
    const W = 330, H = 150, L = 34, Rr = 8, T = 14, B = 22, tf = (x) => x;  // every axis linear
    const a = tf(q.lo), b = tf(q.hi), X = (x) => L + (tf(x) - a) / ((b - a) || 1) * (W - L - Rr);
    const kb = q.key.replace(/\d+$/, ''), nb = ['theta', 'axis'].includes(kb) ? 18 : kb === 'orientation' ? 12 : 16, bw = (b - a) / nb;
    const cls = it.classes.filter(c => q.classes.includes(c)), cnt = cls.map(() => new Array(nb).fill(0));
    q.values.forEach((x, i) => { const j = Math.min(nb - 1, Math.max(0, Math.floor((tf(x) - a) / bw))); cnt[cls.indexOf(q.classes[i])][j]++; });
    const tot = new Array(nb).fill(0).map((_, j) => cls.reduce((s_, _c, ci) => s_ + cnt[ci][j], 0));
    const dens = linDens(q.grid, q.density, q.scale).map(d => d * q.n * bw), ymax = Math.max(1, ...tot, ...dens), Y = (y) => T + (1 - y / ymax) * (H - T - B);
    let g = `<line x1="${L}" y1="${H - B}" x2="${W - Rr}" y2="${H - B}" stroke="#999"/><text x="${L - 4}" y="${T + 4}" font-size="9" text-anchor="end">${Math.round(ymax)}</text><text x="${L - 4}" y="${H - B}" font-size="9" text-anchor="end">0</text>`;
    for (let j = 0; j < nb; j++) { let y0 = 0;
      cls.forEach((c, ci) => { const n = cnt[ci][j]; if (!n) return; const x0 = L + j * (W - L - Rr) / nb;
        g += `<rect x="${(x0 + 0.5).toFixed(1)}" y="${Y(y0 + n).toFixed(1)}" width="${((W - L - Rr) / nb - 1).toFixed(1)}" height="${(Y(y0) - Y(y0 + n)).toFixed(1)}" fill="${ccol(v0, c)}" fill-opacity=".75"><title>${esc(cname(c))}: ${n}</title></rect>`; y0 += n; }); }
    if (q.grid.length) g += `<path d="${q.grid.map((x, i) => (i ? 'L' : 'M') + X(x).toFixed(1) + ',' + Y(dens[i]).toFixed(1)).join('')}" fill="none" stroke="#0f172a" stroke-width="1.4"><title>kernel density (scaled to the counts)</title></path>`;
    q.marks.forEach(m => { if (m.x < q.lo || m.x > q.hi) return; const x = X(m.x).toFixed(1);
      g += `<line x1="${x}" x2="${x}" y1="${T - 4}" y2="${H - B}" stroke="#dc2626" stroke-dasharray="4,3"><title>${esc(m.label)}</title></line>`; });
    const tk = (TICKS[kb] || (kb === 'orientation' ? [0, q.hi / 3, 2 * q.hi / 3, q.hi].map(x => +x.toFixed(1)) : niceTicks(q.lo, q.hi))).filter(t => t >= q.lo && t <= q.hi);
    g += tk.map(t => `<text x="${X(t).toFixed(1)}" y="${H - B + 12}" font-size="9" text-anchor="middle">${t}</text>`).join('');
    return `<div><div style="font-size:11px;color:#475569;width:${W}px">${esc(q.label)} · n ${q.n}</div><svg width="${W}" height="${H}">${g}</svg></div>`;
  };
  const legend = it.classes.map(c => `<span style="display:inline-flex;align-items:center;gap:3px;margin-right:10px"><i style="width:10px;height:10px;background:${ccol(v0, c)};display:inline-block"></i>${esc(cname(c))} (${it.counts[c] || 0})</span>`).join('');
  return `<div class="card"><details open><summary><b>intact singles: shape and orientation</b> <span class="mute">(${it.n} singles, no pump; the same in every fluence's tree)</span>
    <span class="hint" title="The descriptors that define the classes, for the intact singles: a histogram stacked by class (the class colours of the tree), the kernel density on top (Gaussian, Scott's bandwidth; scaled to the counts; the aspect's and |s_k|'s estimated on the log values and back-transformed, p(v) = p(log v) / v, the aspect's reflected at 1; the angles' on the angles, reflected at the ends of their range), the class boundaries dashed red (the isotropic cut, the aspect-bin cuts, the orientation-sector boundaries; with a polygon order its cut and its orientation sectors). The long-axis angle counts the singles above the isotropic cut only. |s3| and |s4| (and |s5|, |s6|, plotted only: no order test) are shown always, for every single, with the level an order's upper mode needs (the lower quartile of half-rounded k-gons at radius 11 px: 0.31 / 0.19 / 0.12 / 0.09) and the found or the candidate cut: a minority of polygons, or two orders mixed, shows there. A rod has a low |s3| but, once unstretched, a square-like |s4| (~0.2-0.3), so a square order is decided and assigned from the singles below the isotropic cut only (rods stay elongated); where both orders pass, the higher fold wins.">ⓘ</span></summary>
    ${[...new Set(it.panels.map(q => q.row ?? 0))].sort((x, y) => x - y).map(r => `<div class="dtable"><div class="row" style="flex-wrap:nowrap;gap:12px;margin-top:6px;width:max-content">${it.panels.filter(q => (q.row ?? 0) === r).map(panel).join('')}</div></div>`).join('')}<div class="mute" style="font-size:11px;margin-top:2px">${legend}</div>
    ${intactComBox()}</details></div>`;
}
const dlab = (d) => typeof d === 'string' ? (d.startsWith('≤') && DU() ? `${d} ${DU()}` : d) : withU(d, DU());  // 'intact': no pump; '≤0': the delays <= 0 pooled
function cellKeys(cls, d) { return cls.nodes.filter(n => n.delay === d).flatMap(n => n.members); }
function treeFluence(f, v) {
  const cls = Object.entries(v.classes), del = v.delays, o = v.orientation || {};
  const cnt = (n) => `<span class="${n < 5 ? 'cnt-lo' : n < 10 ? 'cnt-mid' : ''}">${n}</span>`;
  const rows = cls.map(([c, x]) => `<tr><th>${esc(cname(c))}<div class="mute">${x.n} singles</div></th>` + del.map(d => {
    const ks = cellKeys(x, d);
    return `<td>${cnt(ks.length)}<div class="cellimgs">${ks.slice(0, 12).map(k => `<img data-src="${tURLt(k.join('|'), 40)}" title="${esc(k.join(' · '))}" onclick="openHit(${jsq(k.join('|'))})">`).join('')}</div></td>`;
  }).join('') + '</tr>').join('');
  const tot = del.map(d => cls.reduce((a, [, x]) => a + cellKeys(x, d).length, 0));
  // the counts as a stacked bar chart (a bar per delay, a colour per class)
  const BW = 46, BH = 150, mx = Math.max(1, ...tot), W = 60 + del.length * BW;
  let bars = '';
  del.forEach((d, xi) => {
    let y0 = BH;
    cls.forEach(([c, x], ci) => { const n = cellKeys(x, d).length; if (!n) return; const h = n / mx * (BH - 12);
      bars += `<rect x="${50 + xi * BW + 6}" y="${(y0 - h).toFixed(1)}" width="${BW - 12}" height="${h.toFixed(1)}" fill="${ccol(v, c)}"><title>${esc(cname(c))} · ${dlab(d)}: ${n}</title></rect>`; y0 -= h; });
    bars += `<text x="${50 + xi * BW + BW / 2}" y="${BH + 13}" font-size="10" text-anchor="middle">${esc(typeof d === 'string' ? d : String(d))}</text>
      <text x="${50 + xi * BW + BW / 2}" y="${(y0 - 3).toFixed(1)}" font-size="10" text-anchor="middle" fill="${tot[xi] < 10 ? '#b54708' : '#334155'}">${tot[xi]}</text>`;
  });
  const legend = cls.map(([c]) => `<span style="display:inline-flex;align-items:center;gap:3px;margin-right:10px"><i style="width:10px;height:10px;background:${ccol(v, c)};display:inline-block"></i>${esc(cname(c))}</span>`).join('');
  const chart = `<div class="dtable"><svg width="${W}" height="${BH + 20}"><line x1="48" y1="${BH}" x2="${W}" y2="${BH}" stroke="#999"/>
    <text x="44" y="12" font-size="10" text-anchor="end">${mx}</text><text x="44" y="${BH}" font-size="10" text-anchor="end">0</text>${bars}</svg></div>
    <div class="mute" style="font-size:11px">${legend}</div>`;
  const comBox = (tc) => comCard(f, tc, tc === 'population' ? 'Comment on the shape, size and flows' : 'Comment on this tile',
    tc === 'population' ? `delay tree ${f}: shape, size and flows` : `delay tree ${f}: ${cname(tc).split(' (')[0]}`);  // as the assistant's list names it
  const ab = v.aspect_bins, res = TREE.resolution;
  const pg = v.polygon, about = `Classes: isotropic (aspect < ${o.round_aspect ?? '–'}) and ${o.sectors ?? '–'} orientation sector(s) of the real-space long axis (the speckle is perpendicular). `
    + (pg?.order ? `Polygon order${(pg.orders || []).length > 1 ? 's' : ''} ${(pg.orders?.length ? pg.orders : [{k: pg.order, cut: pg.cut, how: pg.how}]).map(o => `${o.k} (|s${o.k}| ≥ ${o.cut}${o.how ? ', ' + o.how : ''})`).join(' and ')}${(pg.orders || []).length > 1 ? ', a single above two cuts taking the higher fold' : ''}: regular polygons in sectors of their orientation (folded by the twin image and the mirror about the horizontal), stretched ones by their stretch axis; tiles for the ${v.major_family} family. ` : '')
    + `Columns: intact (no pump), ≤0 (the pumped delays ≤ 0 pooled), then the delays. `
    + (ab ? `Nodes: aspect bins ${ab.names.join(' / ')} (${ab.how === 'given' ? 'your cuts' : ab.cuts.length ? `cut at the density valley ${ab.cuts.join(', ')} (in ${ab.valley_stability.filter(x => x >= 0.8).map(x => Math.round(100 * x) + ' %').join(', ')} of bootstrap resamples)` : 'one mode: no cut'}). ` : '')
    + `Similarity (cosine) of the delays' mean embeddings 1, 2, 3, … delays apart: ${(v.similarity_by_step || []).slice(0, 6).map(x => x.toFixed(2)).join(', ')} (falling with the distance: a gradual change). Counts: red < 5, orange < 10.`
    + (res ? ` Refined finals: ${Object.entries(res.finals_by_binning).map(([bb, c]) => `${c} at binning ${bb}`).join(', ')}, Fourier-resampled to binning ${res.processing_binning} and min-cut placed (a smaller binning, i.e. a smaller q range, keeps its lower real-space resolution).` : '');
  const le0 = !v.le0_singles && !TREE.intact_only && !del.every(d => d === 'intact') && v.hits_by_column?.['≤0'] ? ` · <span style="color:#b45309">≤0: no singles labelled yet (${v.hits_by_column['≤0']} hits)</span>` : '';
  const tiles = treeTileClasses(v), hasRound = !!v.classes.round;
  const io = TREE.intact_only || del.every(d => d === 'intact');  // only intact singles: no pumped delay to compare
  return `<div class="card"><h3>${io ? 'intact singles only' : `fluence ${esc(withU(f, FU()))}`} <span class="hint" title="${esc(about)}">ⓘ</span></h3>
    <div class="mute">intact ${v.intact_singles ?? 0} singles${le0}</div>
    ${io ? `<div style="color:#b45309;margin:4px 0">No pumped singles are labelled yet: the tree has the intact column only, so there are no changes, flows or tile comments (their shape and orientation: the card above, with its own comment). Label pumped singles in Hits, then build the tree again.</div>` : ''}
    ${chart}
    <div class="dtable" style="margin-top:8px"><table><tr><th>class</th>${del.map(d => `<th>${dlab(d)}</th>`).join('')}</tr>${rows}
      <tr><th>all classes</th>${tot.map(n => `<td>${cnt(n)}</td>`).join('')}</tr></table></div>
    ${io ? '' : treePopulation(v) + treeFlows(v) + (v.population?.classes ? comBox('population') : '')}
    <h3 style="margin-top:10px">tree <span class="hint" title="One tile per class of the major family (an orientation sector), with the isotropic lane below (aspect near 1: spheres, rods seen end-on and, without a polygon order, regular polygons). A box = one aspect bin at one delay (its representative: your choice, else the medoid). Click a box for its singles. Curves: the optimal transport between consecutive delays (≥ 20 % of the later node or ≥ 5 % of a delay's singles), width ~ the transported share, coloured by the class it comes from.">ⓘ</span></h3>
    ${tiles.map(tc => `<div style="margin-top:6px;font-size:12px"><b style="color:${ccol(v, tc)}">${esc(cname(tc))}</b>${tc !== 'round' && hasRound ? '<span class="mute"> + isotropic</span>' : ''}</div>
      <div class="tree" id="tree_${f}_${cidOf(tc)}"></div><div class="tmembers strip" id="tmem_${f}_${cidOf(tc)}"></div>${io ? '' : comBox(tc)}`).join('')}</div>`;
}
// the shape change per delay against the baseline: threshold-free (aspect and size distributions) and by the classes
const PCT = (s) => Number.isFinite(s) ? (100 * s).toFixed(0) + ' %' : '–';
// densities on linear axes; the aspect's, the area's and |s_k|'s estimated on the log
// values and stored back-transformed ("lin": a density of the values); an older tree stored the density of
// the log values per log unit ("log"): p(v) = p(log v) / v
const linDens = (grid, d, scale) => !d ? d : scale === 'lin' ? d : d.map((y, j) => y / grid[j]);
function niceTicks(lo, hi, n = 5) {  // round ticks over [lo, hi]
  const st0 = (hi - lo) / Math.max(1, n), p = 10 ** Math.floor(Math.log10(st0 || 1)), st = [1, 2, 2.5, 5, 10].map(m => m * p).find(m => m >= st0) || 10 * p;
  const out = []; for (let t = Math.ceil(lo / st) * st; t <= hi + 1e-9 * st; t += st) out.push(+t.toPrecision(6)); return out;
}
function kdeChart(k, rows, med, what, shift) {  // violins: the kernel density per delay (of the log values, back-transformed; linear axis), the baseline's dashed; red outline: shifted beyond the noise
  if (!k?.grid?.length) return '';
  const W = 60 + rows.length * 46, H = 170, lo = k.grid[0], hi = k.grid[k.grid.length - 1], ticks = niceTicks(lo, hi);
  k = {...k, baseline: linDens(k.grid, k.baseline, k.scale), by_delay: k.by_delay.map(d => linDens(k.grid, d, k.scale))};
  const y = (v) => 8 + (1 - (v - lo) / (hi - lo)) * (H - 16), x = (i) => 50 + i * 46 + 17, half = 21;
  const shape = (d, xc) => { const mx = Math.max(1e-9, ...d);  // each violin to its own maximum width (shapes compare)
    const pts = d.map((v, j) => [xc + half * v / mx, y(k.grid[j])]); return pts.concat(d.map((v, j) => [xc - half * v / mx, y(k.grid[j])]).reverse()).map(p => p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' '); };
  let g = `<text x="4" y="10" font-size="10" fill="#475569">${esc(what)}</text>` + ticks.filter(t => t >= k.grid[0] && t <= k.grid[k.grid.length - 1]).map(t => `<text x="44" y="${(y(t) + 3).toFixed(1)}" font-size="10" text-anchor="end">${t}</text><line x1="48" x2="${W}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}" stroke="#eef0f3"/>`).join('');
  rows.forEach((r, i) => { const d = k.by_delay[i];
    if (k.baseline && !r.in_baseline) g += `<polygon points="${shape(k.baseline, x(i))}" fill="none" stroke="#6366f1" stroke-dasharray="3,2" stroke-width="1"/>`;
    const sh = shift ? shift(r) : null, sig = sh && !r.in_baseline && !sh.few && sh.ks_significant, few = r.n < 10;
    if (d) g += `<polygon points="${shape(d, x(i))}" fill="${r.in_baseline ? '#c7d2fe' : '#cbd5e1'}" fill-opacity="${few ? '.35' : '.8'}" stroke="${sig ? '#dc2626' : '#64748b'}" stroke-width="${sig ? 1.6 : 1}"><title>${esc(dlab(r.delay))}: ${k.n[i]} singles${few ? ' (few: unreliable)' : ''}${sh?.ks != null && !r.in_baseline ? ` · shift from the baseline ${PCT(sh.ks)} ${esc(cword(sh.ks_direction))} (noise ${PCT(sh.ks_noise95)})` : ''}</title></polygon>`;
    else if (r.n) g += `<text x="${x(i)}" y="${H / 2}" font-size="9" text-anchor="middle" fill="#94a3b8">n ${r.n}</text>`;
    const m = med(r); if (Number.isFinite(m)) g += `<line x1="${x(i) - 8}" x2="${x(i) + 8}" y1="${y(m).toFixed(1)}" y2="${y(m).toFixed(1)}" stroke="#0f172a" stroke-width="2"><title>median ${m.toFixed(2)}</title></line>`;
    g += `<text x="${x(i)}" y="${H + 12}" font-size="10" text-anchor="middle">${esc(String(r.delay))}</text>`; });
  return `<svg width="${W}" height="${H + 18}">${g}</svg>`;
}
function treePopulation(v) {  // the violins only (with a polygon order also its symmetry |s_k|); the per-orientation medians collapsed below
  const p = v.population; if (!p || !p.classes) return '';
  const rows = p.by_delay, b = p.baseline, short = (c) => cname(c).split(' (')[0].replace(' axis', ''), bname = (p.baseline_columns || []).map(dlab).join(' + ') || '(none)';
  const secTable = (bs, what, b0, f) => !bs || !Object.keys(bs).length ? '' : `<div class="dtable" style="margin-top:4px"><table><tr><th>${what}</th><th>baseline</th>${rows.map(r => `<th>${esc(dlab(r.delay))}</th>`).join('')}</tr>` +
    Object.entries(bs).filter(([c]) => c in v.classes).map(([c, rs]) => { const b1 = rs.find(x => Number.isFinite(x.baseline_median))?.baseline_median ?? b0;  // the sector's own baseline
      return `<tr><th>${esc(short(c))}</th><td class="mute">${Number.isFinite(b1) ? f(b1) : '–'}</td>` + rs.map((s_, i) => { const r = rows[i];
      if (s_.median == null) return `<td class="mute">–</td>`;
      const sig = !r.in_baseline && !s_.few && s_.ks_significant, ps = s_.pooled;
      return `<td class="${s_.few ? 'mute' : ''}" style="${sig ? 'color:#dc2626;font-weight:600' : ''}" title="${s_.n} of the sector + ${s_.n_round} isotropic singles (effective n ${s_.n_eff}); shift ${PCT(s_.ks)} ${esc(cword(s_.ks_direction))}, noise ${PCT(s_.ks_noise95)}${ps ? `; pooled ${esc(ps.delays.join('+'))}: median ${f(ps.median)}, shift ${PCT(ps.ks)}` : ''}">${f(s_.median)}</td>`; }).join('') + '</tr>'; }).join('') + '</table></div>';
  const bk = {intact: 'intact', le0: 'delays ≤ 0', both: 'intact + delays ≤ 0'}[p.baseline_kind] || p.baseline_kind || 'intact';
  const warn = !b.n ? `<div style="color:#b45309">No baseline singles (the baseline: ${esc(bk)}): no comparison with it; label singles there (Hits) or change "Tree: population baseline" (Pipeline › Configuration), then build the tree again.</div>`
    : b.n < 30 ? `<div style="color:#b45309">Only ${b.n} baseline singles (${esc(bname)}): label more there (Hits) or change "Tree: population baseline" (Pipeline › Configuration).</div>` : '';
  return `<h3 style="margin-top:10px">shape and size per delay</h3>
    <div class="mute">baseline ${esc(b.n ? bname : bk)} (${b.n} singles) <span class="hint" title="Every shot is a different particle, so the change is read from the population. Violins: the kernel density of each delay (scaled to the same width; estimated on the log values and back-transformed, on a linear axis), the baseline's dashed, the median as a bar; red outline: the distribution differs from the baseline's beyond the noise level (Kolmogorov–Smirnov); greyed: fewer than 10 singles.">ⓘ</span></div>${warn}
    <div class="dtable">${kdeChart(p.kde_aspect, rows, r => r.median_aspect, 'aspect', r => r)}</div>
    <div class="dtable">${kdeChart(p.kde_area, rows, r => r.size?.median, 'area (px)', r => r.size)}</div>
    ${p.kde_symmetry ? `<div class="dtable">${kdeChart(p.kde_symmetry, rows, r => r.symmetry?.median, `|s${v.polygon?.order}| (${v.polygon?.order}-fold)`, r => r.symmetry)}</div>` : ''}
    ${p.by_sector ? `<details style="margin-top:6px"><summary><b>change by orientation</b> <span class="mute">(medians per sector; red: differs from the baseline)</span> <span class="hint" title="Per sector: its singles and the isotropic ones (orientation undefined, weighted by the sector's share), against the same sector's baseline (the baseline column); greyed: effective n &lt; 10. Does the change depend on the in-plane orientation, e.g. the pump polarisation?">ⓘ</span></summary>
      ${secTable(p.by_sector, 'median aspect', b.median_aspect, x => x.toFixed(2))}${secTable(p.by_sector_size, 'median area (px)', b.median_area, x => x.toFixed(0))}${p.by_sector_symmetry ? secTable(p.by_sector_symmetry, `median |s${v.polygon?.order}|`, b.median_symmetry, x => x.toFixed(2)) : ''}</details>` : ''}`;
}
function treeFlows(v) {  // a Sankey diagram of the class shares per delay and the optimal-transport flows between consecutive delays
  if (!v.flows?.length) return '';
  const cls = Object.keys(v.classes), short = (c) => cname(c).split(' (')[0].replace(' axis', ''), col = (c) => ccol(v, c);
  const del = v.delays, at = {}; del.forEach((d, i) => { at[String(d)] = i; });
  const CW = 78, BW = 14, H = 230, GAP = 5, X = (i) => 20 + i * CW, W = 40 + del.length * CW;
  const mass = del.map(() => ({}));  // per column the class shares of its singles
  const nAt = del.map(d => Object.values(v.classes).reduce((s_, x) => s_ + cellKeys(x, d).length, 0));  // the singles per delay
  v.flows.forEach(st => { Object.assign(mass[at[String(st.from)]], st.from_shares || {}); Object.assign(mass[at[String(st.to)]], st.to_shares || {}); });
  const usable = H - GAP * (cls.length - 1), top = {};  // block tops per column and class
  del.forEach((d, i) => { let y = 4; top[i] = {}; cls.forEach(c => { top[i][c] = y; y += (mass[i][c] || 0) * usable + GAP; }); });
  let g = '';
  v.flows.forEach(st => { const i = at[String(st.from)], j = at[String(st.to)], out = {}, inn = {};
    // a band for every class pair that carries at least one single (its share of the smaller delay's
    // singles), so the bands show the connections the tree draws
    const nOne = Math.min(nAt[i], nAt[j]);
    cls.forEach(c0 => cls.forEach(c1 => { const m = st.class_mass[c0]?.[c1] || 0; if (!(m > 0) || m * nOne < 1 - 1e-9) return;
      let h = Math.min(m * usable, (mass[i][c0] || 0) * usable - (out[c0] || 0), (mass[j][c1] || 0) * usable - (inn[c1] || 0)); if (h <= 0) return;  // within the bars (relaxed marginals)
      h = Math.max(h, 1);  // visible
      const y0 = top[i][c0] + (out[c0] || 0), y1 = top[j][c1] + (inn[c1] || 0); out[c0] = (out[c0] || 0) + h; inn[c1] = (inn[c1] || 0) + h;
      const x0 = X(i) + BW, x1 = X(j), xm = (x0 + x1) / 2;
      g += `<path d="M${x0},${y0.toFixed(1)} C${xm},${y0.toFixed(1)} ${xm},${y1.toFixed(1)} ${x1},${y1.toFixed(1)} L${x1},${(y1 + h).toFixed(1)} C${xm},${(y1 + h).toFixed(1)} ${xm},${(y0 + h).toFixed(1)} ${x0},${(y0 + h).toFixed(1)} Z" fill="${col(c0)}" fill-opacity="${c0 === c1 ? 0.28 : 0.55}"><title>${esc(dlab(st.from))} ${esc(short(c0))} → ${esc(dlab(st.to))} ${esc(short(c1))}: ${PCT(m)} of the singles, about ${(m * nOne).toFixed(1)} (${PCT(st.class_flow?.[c1]?.[c0])} of the ${esc(short(c1))} singles at ${esc(dlab(st.to))})</title></path>`; })); });
  del.forEach((d, i) => { cls.forEach(c => { const m = mass[i][c] || 0; if (m <= 0) return;
    g += `<rect x="${X(i)}" y="${top[i][c].toFixed(1)}" width="${BW}" height="${Math.max(1, m * usable).toFixed(1)}" fill="${col(c)}"><title>${esc(dlab(d))} · ${esc(short(c))}: ${PCT(m)} of the singles</title></rect>`; });
    g += `<text x="${X(i) + BW / 2}" y="${H + 18}" font-size="10" text-anchor="middle">${esc(String(d))}</text>`; });
  const legend = cls.map(c => `<span style="display:inline-flex;align-items:center;gap:3px;margin-right:10px"><i style="width:10px;height:10px;background:${col(c)};display:inline-block"></i>${esc(cname(c))}</span>`).join('');
  return `<details style="margin-top:8px"><summary><b>flows between delays</b> <span class="hint" title="Sankey diagram. Bars: each class's share of the singles at a delay. Bands: the optimal transport between consecutive delays, coloured by the source class (paler within a class), each band that carries at least one single (its share times the smaller delay's singles); the part of a bar without bands is not matched. No transport between orientation sectors (a particle keeps its in-plane angle), only to and from isotropic (and between regular and stretched polygons, or stretched and elongated ones of overlapping axes). Every shot is a different particle: population flows, not particle tracks.">ⓘ</span></summary>
    <div class="dtable"><svg width="${W}" height="${H + 24}">${g}</svg></div><div class="mute" style="font-size:11px">${legend}</div>
    <details style="margin-top:4px"><summary class="mute">as a table</summary><div class="dtable"><table><tr><th>step</th>${cls.map(c => `<th>to ${esc(short(c))}: from ${cls.map(x => esc(short(x))).join(' / ')}</th>`).join('')}</tr>` +
    v.flows.map(fw => `<tr><td>${esc(dlab(fw.from))} → ${esc(dlab(fw.to))}</td>` + cls.map(c => { const r = fw.class_flow[c];
      return `<td>${r ? cls.map(x => (r[x] != null ? Math.round(100 * r[x]) : 0) + ' %').join(' / ') : '–'}</td>`; }).join('') + '</tr>').join('') + '</table></div></details></details>';
}
const cidOf = (c) => c.replace(/[^a-z0-9]/gi, '_');
const cname = (c) => c === 'round' ? 'isotropic' : c;  // shown as 'isotropic' (regular polygons have aspect 1 too); the key stays 'round'
const ccol = (v, c) => c === 'round' && v.isotropic?.parent ? ISO_COL : TCOL[Math.max(0, (v.orientation?.classes || Object.keys(v.classes)).indexOf(c)) % TCOL.length];  // as the server's figures
const cword = (w) => w || '';
const treeTileClasses = (v) => { const t = (v.tiles || []).filter(c => v.classes[c]); if (t.length) return t;  // the major family's classes (polygon orders)
  const n = Object.keys(v.classes).filter(c => c !== 'round'); return n.length ? n : ['round']; };
const nodeRep = (n, c, tc) => (c === 'round' && tc !== 'round' ? n.rep_in?.[tc] || n.medoid : n.rep) || n.medoid;  // a round node's image per tile
const nodeChosen = (n, c, tc) => c === 'round' && tc !== 'round' ? !!n.rep_in_chosen?.[tc] : !!n.rep_chosen;
function drawTree(f) { treeTileClasses(TREE.fluences[f]).forEach(tc => drawTile(f, tc)); }
function drawTile(f, tc) {  // one tile per orientation class: its aspect lanes (elongated on top), the round lane below; curves: the optimal transport between consecutive delays within the tile
  const v = TREE.fluences[f], del = v.delays, el = $(`tree_${f}_${cidOf(tc)}`), cls = Object.keys(v.classes);
  if (!el) return;
  const bins = v.aspect_bins?.names || ['all'], ra = v.orientation?.round_aspect, inTile = new Set([tc, 'round']);
  const CW = 104, LW = 96, X0 = LW + 10, LB = 14, BH = 70;  // BH: a node's box (one image), LB: the count under it
  const lanes = [];
  const lb = v.classes[tc]?.lanes || bins.map(x => `aspect ${x}`);  // a regular polygon class has one lane
  if (tc !== 'round') for (let b = lb.length - 1; b >= 0; b--) lanes.push({c: tc, b, label: lb[b]});
  if (cls.includes('round')) lanes.push({c: 'round', b: 0, label: `isotropic (< ${ra})`});
  let yy = 4;
  lanes.forEach(L => { L.h = BH + LB + 4; L.y = yy; yy += L.h + 8; });
  const H = yy, W = X0 + del.length * CW + 10, pos = {};
  lanes.forEach(L => v.classes[L.c].nodes.filter(n => (n.bin ?? 0) === L.b).forEach(n => { pos[`${L.c}|${n.id}`] = [X0 + del.indexOf(n.delay) * CW, L.y + (L.h - BH - LB) / 2, 76, BH]; }));
  const back = lanes.map((L, i) => (i ? `<line x1="0" x2="${W}" y1="${L.y - 4}" y2="${L.y - 4}" stroke="#cbd5e1" stroke-dasharray="4,3"/>` : '') +
    `<text x="6" y="${L.y + L.h / 2 + 4}" font-size="10" fill="#475569">${esc(L.label)}</text>`).join('');
  const curves = (v.links || []).filter(l => inTile.has(l.from[0]) && inTile.has(l.to[0]) && (l.share_in >= 0.2 || l.mass >= 0.05) && pos[l.from.join('|')] && pos[l.to.join('|')]).sort((a, b) => b.mass - a.mass).map(l => {
    const [x0, y0, w0, h0] = pos[l.from.join('|')], [x1, y1, , h1] = pos[l.to.join('|')], ya = y0 + h0 / 2, yb = y1 + h1 / 2, xa = x0 + w0, xm = (xa + x1) / 2;
    return `<path d="M${xa},${ya} C${xm},${ya} ${xm},${yb} ${x1},${yb}" fill="none" stroke="${ccol(v, l.from[0])}" stroke-opacity=".45" stroke-width="${Math.min(40, 1.5 + 60 * l.mass).toFixed(1)}"><title>${PCT(l.mass)} of the singles move between these nodes: ${PCT(l.share_in)} of the later node, ${PCT(l.share_out)} of the earlier; similarity ${l.similarity.toFixed(2)}</title></path>`; }).join('');
  const nodeHtml = (c, n) => { const [l, t, w, h] = pos[`${c}|${n.id}`], id = `tn_${f}_${cidOf(tc)}_${cidOf(c)}_${n.id}`, ch = nodeChosen(n, c, tc);
    const tip = `${esc(short2(c))} · ${dlab(n.delay)}: ${n.n} singles, median aspect ${n.aspect?.toFixed(2)}`;
    const inner = `<div class="tnode" id="${id}_s0" style="position:relative;margin:0 auto 2px" onclick="event.stopPropagation();treeMembers(${jsq(f)},${jsq(c)},${n.id},this,${jsq(tc)})" title="${tip}"><img src="${tURLt(nodeRep(n, c, tc).join('|'), 58)}" style="margin:0 auto"></div>`;
    const bc = ccol(v, c);  // the class's colour (isotropic: grey for mostly elongated particles, else ISO_COL)
    return `<div id="${id}" style="position:absolute;left:${l}px;top:${t}px;width:${w}px;height:${h}px;border:3px solid ${bc};border-radius:6px;box-sizing:border-box;padding-top:2px;cursor:pointer;background:#fff" title="${tip}" onclick="treeMembers(${jsq(f)},${jsq(c)},${n.id},this,${jsq(tc)})">${inner}</div>
      <div style="position:absolute;left:${l}px;top:${t + h + 1}px;width:${w}px;text-align:center;font-size:10px;color:#475569">n ${n.n}${ch ? ' ★' : ''}</div>`; };
  el.style.height = H + 18 + 'px';
  el.innerHTML = `<svg width="${W}" height="${H}" style="position:absolute;left:0;top:0">${back}${curves}</svg>` +
    del.map((d, xi) => `<div style="position:absolute;left:${X0 + xi * CW}px;top:${H}px;width:76px;text-align:center;font-size:10px;color:#667085">${esc(dlab(d))}</div>`).join('') +
    lanes.map(L => v.classes[L.c].nodes.filter(n => (n.bin ?? 0) === L.b).map(n => nodeHtml(L.c, n)).join('')).join('') +
    `<div style="width:${W}px;height:1px"></div>`;  // the scroll width
}
const short2 = (c) => cname(c).split(' (')[0];
function closeMembers() { document.querySelectorAll('.tmembers').forEach(x => { x.innerHTML = ''; }); document.querySelectorAll('.tnode.sel, .tbsel').forEach(x => x.classList.remove('sel', 'tbsel')); }
function treeMembers(f, c, id, nodeEl, tc) {  // a node's singles in its tile
  if (nodeEl.classList.contains('sel') || nodeEl.classList.contains('tbsel')) { closeMembers(); return; }  // a second click closes
  closeMembers(); nodeEl.classList.add(nodeEl.classList.contains('tnode') ? 'sel' : 'tbsel');
  const n = TREE.fluences[f].classes[c].nodes.find(x => x.id === id), el = $(`tmem_${f}_${cidOf(tc)}`);
  const shown = nodeRep(n, c, tc).join('|');  // the image shown now
  el.innerHTML = `<div class="mute" style="flex:0 0 auto;width:170px"><button class="b sm" onclick="closeMembers()">× close</button><br>${esc(short2(c))} · ${dlab(n.delay)}: ${n.members.length} singles, lowest fitted ${RFq} first <span class="hint" title="click an image: open it in Hits; ★ image: show it as the node's image${c === 'round' && tc !== 'round' ? ' in this tile' : ''}">ⓘ</span>` +
    (nodeChosen(n, c, tc) ? `<br><button class="b sm" onclick="setTreeRep(${jsq(f)},${jsq(c)},${n.id},null,${jsq(tc)})">back to the medoid</button>` : '') + roundLinks(f, n, tc) + '</div>' +
    n.members.map((k, j) => { const key = k.join('|'), cur = key === shown;
      return `<div class="th ${cur ? 'sel' : ''}" onclick="openHit(${jsq(key)})"><img data-src="${tURLt(key, 76)}"><div>${esc(k[1])} · ${esc(k[2])}${n.members_rq?.[j] != null ? ` · ${RFq} ${n.members_rq[j].toFixed(3)}` : ''}${n.members_bin?.[j] != null ? ` · b${n.members_bin[j]}` : ''}</div>
        <button class="b sm" style="margin-top:2px" ${cur ? 'disabled' : ''} onclick="event.stopPropagation();setTreeRep(${jsq(f)},${jsq(c)},${n.id},${jsq(key)},${jsq(tc)})">${cur ? '★ shown' : '★ image'}</button></div>`; }).join('');
  lazyThumbs(el);
}
function roundLinks(f, n, tc) {  // a round node against the nodes of the non-round class(es) at the neighbouring delays (in a tile, its class)
  const links = (n.links || []).filter(l => !tc || tc === 'round' || l.class === tc);
  if (!links.length) return '';
  const v = TREE.fluences[f], img = (l) => { const m = v.classes[l.class]?.nodes.find(x => x.id === l.id); return m ? (m.rep || m.medoid).join('|') : null; };
  const row = (l) => { const k = img(l);
    return `<div style="display:flex;align-items:center;gap:4px;margin-top:2px;${l.connected ? '' : 'opacity:.55'}">${k ? `<img src="${tURLt(k, 40)}" style="width:28px;height:28px" onclick="event.stopPropagation();openHit(${jsq(k)})">` : ''}<span>${esc(l.class.split(' (')[0])} · ${esc(dlab(l.delay))}<br>${Math.round(100 * l.share)} % · sim ${l.similarity.toFixed(2)}${l.connected ? ' <b>linked</b>' : ''}</span></div>`; };
  const side = (s, t) => { const ls = links.filter(l => l.side === s).sort((a, b) => b.share - a.share); return ls.length ? `<div style="margin-top:4px"><b>${t}</b>${ls.map(row).join('')}</div>` : ''; };
  return `<div style="margin-top:6px;border-top:1px solid var(--line);padding-top:4px" title="every node of the other classes${tc && tc !== 'round' ? ' of this tile' : ''} at the previous and the next delay: the share of this isotropic node's singles that comes from it (previous) or goes to it (next) by the optimal transport, and the similarity; linked at ≥ 20 %">links to the other classes${side('previous', 'from the previous delay')}${side('next', 'to the next delay')}</div>`;
}
async function setTreeRep(f, c, id, key, tc) {  // a node's image: a member you chose (key null: the medoid); a round node's per tile
  const n = TREE.fluences[f].classes[c].nodes.find(x => x.id === id), inTile = c === 'round' && tc && tc !== 'round';
  const r = await post('/api/tree/rep', {sig: inTile ? `${n.sig}@${tc}` : n.sig, key});
  if (r.error) { toast(r.error, 6000); return; }
  const k = key ? key.split('|') : n.medoid, chg = !!key && key !== n.medoid.join('|');
  if (inTile) { n.rep_in = n.rep_in || {}; n.rep_in_chosen = n.rep_in_chosen || {}; n.rep_in[tc] = k; n.rep_in_chosen[tc] = chg; } else { n.rep = k; n.rep_chosen = chg; }
  drawTile(f, tc);
  const el = $(`tn_${f}_${cidOf(tc)}_${cidOf(c)}_${id}`);
  if (el) treeMembers(f, c, id, el, tc);
  toast(key ? 'node image changed' : 'node image: the medoid');
  TREE = await get('/api/tree/data'); const fv = TREE.fluences[f];
  treeTileClasses(fv).forEach(t => { const el = $(`tcs_${f}_${cidOf(t)}`); if (el) el.textContent = comStatus(f, t); });  // the comments' notes
}

// ---------------- Run viewer (one or several runs): previews first, full resolution after a short stay
const VREC_MAX = 2000;  // the run viewer's reconstructions kept (32 MB)
let vf = null, vc = null, vr = null, RUNS = [], VS = null, VCUR = 0, VCENTRE = null, VREC = new Map(), VCTRL = null, VTIMER = null, VSTRIP = null, VPOLL = null;
async function initViewer() {
  if (!vf) {
    vf = new ImageView($('iv_vframe'), {title: 'full frame (4 × 4 mean)', cmap: 'turbo', log: true, height: 420});
    vc = new ImageView($('iv_vcrop'), {title: 'model input', cmap: 'turbo', log: true, height: 420});
    vr = new ImageView($('iv_vrec'), {title: 'k2rNN output (not reconstructed yet)', cmap: 'bone', height: 420});
  }
  pollViewer();
}
const vrun = (i) => VS.runs[VS.run_of[i]];
const vkey = (i) => `${vrun(i).series}|${vrun(i).run}|${VS.shot_ids[i]}`;
function openViewerRuns() {
  $('vrbg')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="vrbg"><div class="modal" style="width:min(980px,96vw)">
    <div class="row"><b>Run viewer: choose runs</b> <span class="hint" title="Read from the main cache (beamtime calibration) if there, else from the run viewer cache, else from the raw files.">ⓘ</span></div>
    <div class="row"><input id="vrfilter" placeholder="filter …" size="20" oninput="fillViewerRuns()">
      <button class="b sm" onclick="tickViewerRuns(true)">tick all shown</button><button class="b sm" onclick="tickViewerRuns(false)">untick all</button>
      <span class="mute">label the ticked runs:</span><button class="b sm" onclick="labelTickedRuns('White')" title="X-rays without sample: never hits and never in a run's background pool; a run without background candidates takes the template of the White run nearest in time (step 5 also reports how well the nearest run's template fits the White run's shots)">White background</button><button class="b sm" onclick="labelTickedRuns('Dark')" title="no X-rays: left out of step 5 and everything after it">Dark background</button><button class="b sm" onclick="labelTickedRuns(null)">clear</button>
      <label class="mute"><input type="checkbox" id="vrraw"> read from the raw files (ignore the caches)</label>
      <label class="mute"><input type="checkbox" id="vrframes"> also the raw frames of cached runs (slow)</label>
      <span class="mute" id="vrinfo"></span></div>
    <div class="list"><table id="vrtab"></table></div>
    <div class="row" style="justify-content:flex-end"><button class="b p" onclick="loadRuns()">Load the ticked runs</button>
      <button class="b" onclick="$('vrbg').remove()">Close</button></div></div></div>`);
  loadViewerRuns();
}
async function loadViewerRuns() {
  const on = new Set((VS?.runs || []).map(r => `${r.series}|${r.run}`));
  const r = await get('/api/viewer/runs'); if (r.error) toast(r.error, 6000);
  RUNS = r.runs || []; VDARK = r.dark_level ?? null; RUNS.forEach(x => { x.tick = on.has(`${x.series}|${x.run}`); });
  fillViewerRuns();
}
function shownRuns() { const f = ($('vrfilter')?.value || '').toLowerCase(); return RUNS.filter(x => !f || `${x.series} ${x.run} ${x.fluence} ${x.delay} ${x.run_label || ''}`.toLowerCase().includes(f)); }
let VDARK = null;  // step 5's dark level (photons per shot), from step 4
const fmtPh = (v) => v == null ? '–' : v >= 1e6 ? (v / 1e6).toFixed(2) + ' M' : v >= 1e3 ? (v / 1e3).toFixed(1) + ' k' : v.toFixed(0);
async function setRunLabel(runs, label) {  // White / Dark background runs (run_labels.csv next to your labels)
  const r = await post('/api/run_label', {runs, label}); if (r.error) { toast(r.error, 6000); return; }
  runs.forEach(q => { const x = RUNS.find(y => y.series === q.series && y.run === q.run); if (x) x.run_label = label; });
  fillViewerRuns(); toast(`${runs.length} run${runs.length > 1 ? 's' : ''}: ${label ? label + ' background' : 'no run label'} (step 5 uses it when it next runs)`);
}
function labelTickedRuns(l) { const runs = RUNS.filter(x => x.tick).map(x => ({series: x.series, run: x.run})); if (!runs.length) { toast('tick runs first'); return; } setRunLabel(runs, l); }
function fillViewerRuns() {
  $('vrtab').innerHTML = '<tr><th></th><th>prefix</th><th>run</th><th>fluence</th><th>delay</th><th title="median photons per shot (step 4); marked below the dark level of step 5">photons / shot</th><th title="White: X-rays without sample (never a hit, never in a background pool; its template can stand in for a run without background candidates); Dark: no X-rays (left out of step 5)">run label</th><th>main cache</th><th>run viewer cache</th></tr>' + shownRuns().slice(0, 3000).map(x =>
    `<tr><td><input type="checkbox" ${x.tick ? 'checked' : ''} onchange="RUNS.find(y => y.series === ${jsq(x.series)} && y.run === ${x.run}).tick = this.checked; vrCount()"></td>
     <td>${esc(x.series)}</td><td>${x.run}</td><td>${esc(x.fluence)}</td><td>${esc(x.delay)}</td>
     <td class="${x.photons != null && VDARK != null && x.photons < VDARK && !x.run_label ? 'excl' : 'mute'}" title="${x.photons != null && VDARK != null && x.photons < VDARK ? 'below the dark level of step 5 (' + fmtPh(VDARK) + ' photons): a white or dark background run? Its shots are left out unless labelled White' : ''}">${fmtPh(x.photons)}</td>
     <td><select onchange="setRunLabel([{series: ${jsq(x.series)}, run: ${x.run}}], this.value || null)"><option value="">–</option>${['White', 'Dark'].map(l => `<option ${x.run_label === l ? 'selected' : ''}>${l}</option>`).join('')}</select></td>
     <td class="${x.cached ? 'ok' : 'mute'}">${x.cached ? 'cached' : '-'}</td><td class="${x.vcached ? 'ok' : 'mute'}">${x.vcached ? 'cached' : '-'}</td></tr>`).join('');
  vrCount();
}
function vrCount() { $('vrinfo').textContent = `${RUNS.filter(x => x.tick).length} ticked`; }
function tickViewerRuns(on) { (on ? shownRuns() : RUNS).forEach(x => { x.tick = on; }); fillViewerRuns(); }
async function loadRuns(runs) {
  runs = runs || RUNS.filter(x => x.tick).map(x => ({series: x.series, run: x.run}));
  if (!runs.length) { toast('tick runs first'); return; }
  const body = {runs, save: $('vsave').checked, binning: +$('vbin').value, source: $('vrraw')?.checked ? 'raw' : 'auto', frames: !!$('vrframes')?.checked};
  const cp = centreParams(); if (cp) { const m = cp.match(/row=([^&]+)&col=([^&]+)/); body.row = +m[1]; body.col = +m[2]; }
  $('vrbg')?.remove();
  VREC.clear(); VSTRIP = null; [...BINCACHE.keys()].filter(k => k.startsWith('/bin/viewer')).forEach(k => BINCACHE.delete(k));
  await post('/api/viewer/load', body); pollViewer();
}
async function pollViewer() {
  clearTimeout(VPOLL);
  const s = VS = await get('/api/viewer/state');
  if (s.status === 'reading') { $('vstat').textContent = `reading ${(s.runs || []).length + 1} of ${s.n_runs} run(s) … ${Math.round(100 * (s.progress || 0))} %`; VPOLL = setTimeout(pollViewer, 700); return; }
  if (s.status === 'error') { $('vstat').textContent = 'error: ' + s.error; return; }
  if (s.status !== 'ready') { $('vstat').textContent = 'no run loaded'; return; }
  const by = (src) => s.runs.filter(r => r.source === src).length;
  $('vstat').textContent = `${s.runs.length} run(s), ${s.shots} shots in ${s.seconds.toFixed(1)} s: ${by('cache')} from the main cache, ${by('viewer cache')} from the run viewer cache, ${by('raw')} from the raw files` +
    (s.runs.some(r => r.saved) ? ` · ${s.runs.filter(r => r.saved).length} saved to the run viewer cache` : '') + (s.errors?.length ? ' · not read: ' + s.errors.join('; ') : '');
  $('vlabfile').textContent = s.labels_in_use ? 'labels_viewer.csv, a reference label file' : 'labels_viewer.csv, not yet a reference label file';
  $('vuselab').style.display = s.labels_in_use ? 'none' : '';
  if (!VSTRIP || VSTRIP !== s.runs.map(r => `${r.series}|${r.run}`).join(',')) {  // the strip once per set of runs
    VSTRIP = s.runs.map(r => `${r.series}|${r.run}`).join(',');
    const box = $('vstrip');  // all runs in one scrolling row, each run opened by a header tile
    box.innerHTML = s.runs.map((r, ri) => `<div class="vrun-h" id="vrh${ri}"></div>` +
      s.lit.map((l, i) => s.run_of[i] !== ri ? '' : `<div class="th ${lcls(s.labels[i])}" id="vth${i}" onclick="viewerSel(${i})"><img data-src="${thumbUrl(i)}"><div>shot ${s.shot_ids[i]} · ${l} ${r.lit_unit} > 0.5 ph</div><div class="vq" id="vq${i}">${s.ref[i] ? 'ref: ' + esc(s.ref[i]) : ''}</div></div>`).join('')).join('');
    lazyThumbs(box);
    runHeads();
    if (s.shots) viewerSel(Math.max(0, s.lit.indexOf(Math.max(...s.lit))));
  } else { runHeads(); viewerRunInfo(); }
  if (s.runs.some(r => r.frames_loading)) VPOLL = setTimeout(pollViewer, 1500);
  const R = vrun(VCUR), fk = `${R.series}|${R.run}|${R.frames}`;
  if (R.frames && VFR !== fk) { VFR = fk; viewerShow(); }  // the shown run's raw frames arrived
  else if (!R.frames && R.source !== 'raw') frameButton(VCUR, {pending: true, loading: R.frames_loading, progress: R.frames_progress});
}
let VFR = null;
function viewerRunInfo() {  // the shown shot's run: source, calibration, raw frames
  if (!VS || VS.status !== 'ready') return;
  const R = vrun(VCUR);
  document.querySelectorAll('.vrun-h.cur').forEach(x => x.classList.remove('cur')); $('vrh' + VS.run_of[VCUR])?.classList.add('cur');
  const fr = R.source === 'raw' ? '' : R.frames ? ' · raw frames loaded' : R.frames_error ? ' · raw frames: ' + R.frames_error : R.frames_loading ? ` · raw frames loading ${Math.round(100 * (R.frames_progress || 0))} %` : ' · raw frames not loaded';
  $('vinfo2').textContent = `${R.series} run ${R.run}: ${R.shots} shots from ${R.source === 'cache' ? 'the main cache' : R.source === 'viewer cache' ? 'the run viewer cache (' + (R.written || '') + ')' : 'the raw files'} · gain ${R.gain.toFixed(3)} raw/photon (${R.gain_source}) · bad-value cut ${R.cut?.toFixed(2)} raw · main cache ${R.cached ? '✓' : '–'}, run viewer cache ${R.vcached ? '✓' : '–'}${R.save_error ? ' · saving failed: ' + R.save_error : ''}${fr}`;
}
function viewerStats() {  // the run viewer's labels as a bar chart per fluence: a bar per delay (Single, Multiple stacked)
  const el = $('vstats'); if (!VS || VS.status !== 'ready') { el.style.display = 'none'; return; }
  const by = new Map();  // fluence -> delay -> {s, n, shots, runs}
  VS.runs.forEach((r, ri) => {
    const f = String(r.fluence ?? '?'), d = r.delay ?? '?';
    if (!by.has(f)) by.set(f, new Map());
    const m = by.get(f); if (!m.has(d)) m.set(d, {s: 0, n: 0, shots: 0, runs: []});
    const c = m.get(d); c.runs.push(r.run);
    VS.labels.forEach((x, i) => { if (VS.run_of[i] !== ri) return; c.shots++; if (x === 1) c.s++; else if (x === 0) c.n++; });
  });
  el.style.display = '';
  el.innerHTML = `<div class="row"><b>Labelled singles</b><span class="mute" style="font-size:11px">${barsLegend('shots')} · per fluence, a bar per delay${DU() ? ' (' + esc(DU()) + ')' : ''} over the loaded runs; the run viewer's labels</span></div><div style="overflow-x:auto">${caseBars(by)}</div>`;
}
// the labelled singles per (fluence, delay) as bar charts: per fluence a bar per delay, Single and Multiple stacked,
// the singles above, labelled / all below (the run viewer: its shots; Hits: the hits); by: fluence -> delay -> {s, n, shots, runs}
const barsLegend = (all) => `<i style="width:10px;height:10px;background:#2563eb;display:inline-block"></i> single (count above the bar) · <i style="width:10px;height:10px;background:#cbd5e1;display:inline-block"></i> multiple · below: labelled / ${all}`;
function caseBars(by) {
  const BW = 46, BH = 120;
  return [...by.entries()].sort((a, b) => (+a[0]) - (+b[0])).map(([f, m]) => {
    const ds = [...m.keys()].sort((a, b) => (typeof a === 'number' && typeof b === 'number') ? a - b : String(a).localeCompare(String(b)));
    const mx = Math.max(1, ...ds.map(d => m.get(d).s + m.get(d).n)), W = 60 + ds.length * BW;
    let bars = '';
    ds.forEach((d, xi) => {
      const c = m.get(d), x0 = 50 + xi * BW + 6, hs = c.s / mx * (BH - 14), hn = c.n / mx * (BH - 14), rs = c.runs?.length ? ` (runs ${c.runs.join(', ')})` : '';
      bars += `<rect x="${x0}" y="${(BH - hs).toFixed(1)}" width="${BW - 12}" height="${hs.toFixed(1)}" fill="#2563eb"><title>delay ${esc(dlab(d))}${rs}: singles ${c.s}</title></rect>`;
      bars += `<rect x="${x0}" y="${(BH - hs - hn).toFixed(1)}" width="${BW - 12}" height="${hn.toFixed(1)}" fill="#cbd5e1"><title>delay ${esc(dlab(d))}: multiples ${c.n}</title></rect>`;
      bars += `<text x="${x0 + (BW - 12) / 2}" y="${BH + 13}" font-size="10" text-anchor="middle">${esc(String(d))}</text>
        <text x="${x0 + (BW - 12) / 2}" y="${(BH - hs - hn - 3).toFixed(1)}" font-size="10" text-anchor="middle" fill="${c.s < 10 ? '#b54708' : '#334155'}">${c.s}</text>
        <text x="${x0 + (BW - 12) / 2}" y="${BH + 25}" font-size="9" text-anchor="middle" fill="#64748b">${c.s + c.n}/${c.shots}</text>`;
    });
    return `<div style="display:inline-block;margin-right:18px;vertical-align:top"><div class="mute">fluence ${esc(withU(f, FU()))}</div>
      <svg width="${W}" height="${BH + 30}"><line x1="48" y1="${BH}" x2="${W}" y2="${BH}" stroke="#999"/><text x="44" y="12" font-size="10" text-anchor="end">${mx}</text><text x="44" y="${BH}" font-size="10" text-anchor="end">0</text>${bars}</svg></div>`;
  }).join('');
}
// Hits' labelled singles per (fluence, delay), below the strip (the labels the delay tree uses: your
// labels and the reference labels; the processing's hits); refreshed with the list and after a label (debounced)
let HCSEQ = 0, HCT = null;
async function hitCounts() {
  const seq = ++HCSEQ, r = await get('/api/case_counts'); if (seq !== HCSEQ) return;
  const el = $('hcounts'); if (!el) return;
  if (!Array.isArray(r) || !r.length) { el.style.display = 'none'; return; }
  const by = new Map();
  r.forEach(x => { const f = String(x.fluence); if (!by.has(f)) by.set(f, new Map()); by.get(f).set(x.delay, {s: x.singles, n: x.nonsingles, shots: x.hits}); });
  const tot = r.reduce((s_, x) => s_ + x.singles, 0);
  el.style.display = '';
  el.innerHTML = `<details open><summary><b>Singles per fluence and delay</b> <span class="mute">(${tot} singles)</span></summary><div class="mute" style="font-size:11px">${barsLegend('hits')} · per fluence, a bar per delay${DU() ? ' (' + esc(DU()) + ')' : ''}; your labels and the reference labels (yours first), as the delay tree counts them</div><div style="overflow-x:auto">${caseBars(by)}</div></details>`;
}
const hitCountsSoon = () => { clearTimeout(HCT); HCT = setTimeout(hitCounts, 400); };
function runHeads() {  // each run's header tile in the row: run, fluence, delay, source, shots, labels, raw frames (button)
  viewerStats();
  VS.runs.forEach((r, ri) => {
    const el = $('vrh' + ri); if (!el) return;
    const n1 = VS.labels.filter((x, i) => VS.run_of[i] === ri && x === 1).length, n0 = VS.labels.filter((x, i) => VS.run_of[i] === ri && x === 0).length;
    const fr = r.source === 'raw' ? '' : r.frames ? 'raw frames loaded' : r.frames_loading ? `raw frames loading ${Math.round(100 * (r.frames_progress || 0))} %` :
      `${r.frames_error ? 'raw frames: ' + esc(r.frames_error) + '<br>' : ''}<button class="b sm" onclick="loadFrames(${ri})" title="read this run's raw files: the full frame, other centres / binnings, the automatic centre">load the raw frames</button>`;
    el.innerHTML = `<b>${esc(r.series)}<br>run ${r.run}</b><div>fluence ${esc(withU(r.fluence ?? '?', FU()))}<br>delay ${esc(withU(r.delay ?? '?', DU()))}</div>
      <div>${r.shots} shots from ${r.source === 'cache' ? 'the main cache' : r.source === 'viewer cache' ? 'the run viewer cache' : 'the raw files'}</div><div>labels ${n1} S / ${n0} M</div><div>${fr}</div>`;
  });
}
function frameButton(i, meta) {  // one click in the middle of the full-frame plot reads the run's raw frames
  const el = $('vframebtn'), R = vrun(i), ri = VS.run_of[i];
  if (!meta.pending) { el.style.display = 'none'; return; }
  el.style.display = '';
  el.innerHTML = meta.loading || R.frames_loading ? `reading the raw frames of run ${esc(String(R.run))} … ${Math.round(100 * (meta.progress || R.frames_progress || 0))} %`
    : `${R.frames_error ? `<div style="margin-bottom:6px">${esc(R.frames_error)}</div>` : ''}<button class="b p" onclick="loadFrames(${ri})" title="read this run's raw files: the full frame, other centres / binnings, the automatic centre">Read the full frame</button><div style="margin-top:4px">${esc(R.series)} run ${esc(String(R.run))} (all its shots)</div>`;
}
async function loadFrames(ri) {
  if (!VS || VS.status !== 'ready') return;
  await post('/api/viewer/frames', {run: ri}); pollViewer();
}
async function useViewerLabels() {
  const r = await post('/api/viewer/use_labels', {});
  if (r.error) { toast(r.error, 6000); return; }
  toast(`${r.file} added to the reference label files (${r.reference_labels.length} in all)${r.exists ? '' : '; the file is created with the first label'}`, 6000);
  P = await get('/api/project'); loadProject(); pollViewer();
}
function centreParams() {
  const m = $('vcmode').value;
  if (m === 'config') return '';
  if (m === 'auto' && VCENTRE) return `&row=${VCENTRE[0]}&col=${VCENTRE[1]}`;
  if ($('vrow').value && $('vcol').value) return `&row=${$('vrow').value}&col=${$('vcol').value}`;
  return '';
}
function thumbUrl(i) { return `/img/viewer_thumb?i=${i}&binning=${$('vbin').value}${centreParams()}&size=76`; }
async function viewerSel(i) {
  VCUR = i; document.querySelectorAll('#vstrip .th.sel').forEach(x => x.classList.remove('sel'));
  const lb = VS.labels?.[i], us = VS.user?.[i];
  $('vS').className = 'b labbtn' + (lb === 1 ? ' cur1' : ''); $('vN').className = 'b labbtn' + (lb === 0 ? ' cur0' : '');
  $('vX').className = 'b labbtn' + (lb === -1 ? ' curx' : '');
  $('vlab').textContent = `${vrun(i).series} run ${vrun(i).run} shot ${VS.shot_ids[i]}: ${ltext(lb)}${us != null ? ' · Hits label: ' + ltext(us) : ''}${VS.ref?.[i] ? ' · reference: ' + VS.ref[i] : ''}`;
  const th = $('vth' + i); if (th) { th.classList.add('sel'); th.scrollIntoView({block: 'nearest', inline: 'center'}); }
  viewerRunInfo(); viewerShow();
}
async function viewerShow() {
  if (!VS || VS.status !== 'ready') return;
  const i = VCUR, b = $('vbin').value, cp = centreParams();
  VCTRL?.abort(); VCTRL = new AbortController(); clearTimeout(VTIMER); const sig = VCTRL.signal;
  const fu = (ds) => `/bin/viewer?what=frame&i=${i}&ds=${ds}`, cu = (ds) => `/bin/viewer?what=crop&i=${i}&binning=${b}&ds=${ds}${cp}`;
  try {
    const [f, c] = await Promise.all([getBinCached(fu(16), sig), getBinCached(cu(4), sig)]);
    if (VCUR !== i) return;
    if (f.meta.pending) {
      [...BINCACHE.keys()].filter(k => k.includes('what=frame')).forEach(k => BINCACHE.delete(k));  // ask again once loaded
      vf.setTitle(f.meta.loading ? `full frame: the raw files are loading ${Math.round(100 * (f.meta.progress || 0))} %` : 'full frame: not loaded');
      vf.setData(new Float32Array(64 * 64).fill(NaN), 64, 64, {keepView: true});
    } else { vf.setTitle('full frame (4 × 4 mean)'); vf.setData(f.arr, f.w, f.h, {keepView: true, ds: 4}); }
    frameButton(i, f.meta);
    vc.setData(c.arr, c.w, c.h, {keepView: true, ds: 4});
    const cen = c.meta.centre;
    vf.markers = f.meta.pending ? [] : [{x: cen[1] / 4, y: cen[0] / 4, r: 256 * (+b) / 4}]; vf.draw();
    if ($('vcmode').value !== 'manual') { $('vrow').value = cen[0]; $('vcol').value = cen[1]; }
    $('vinfo').textContent = `shot ${VS.shot_ids[i]}: ${VS.lit[i]} ${vrun(i).lit_unit} > 0.5 photon, ${VS.photons[i].toExponential(2)} photons; centre (${(+cen[0]).toFixed(1)}, ${(+cen[1]).toFixed(1)}); model input from ${c.meta.source === 'cache' ? 'the main cache (= step 3, the pipeline input)' : c.meta.source === 'viewer cache' ? 'the run viewer cache' : 'the raw files'}`;
    VTIMER = setTimeout(async () => {
      try {
        const [F, Cc] = await Promise.all([f.meta.pending ? Promise.resolve(null) : getBinCached(fu(4), sig), getBinCached(cu(1), sig)]);
        if (VCUR === i) { if (F && !F.meta.pending) { vf.setData(F.arr, F.w, F.h, {keepView: true}); vf.draw(); } vc.setData(Cc.arr, Cc.w, Cc.h, {keepView: true}); }
      } catch (e) { /* moved on */ }
    }, 350);
    for (const j of [i + 1, i - 1]) if (j >= 0 && j < VS.shots) { if (vrun(j).frames) getBinCached(`/bin/viewer?what=frame&i=${j}&ds=16`).catch(() => {}); getBinCached(`/bin/viewer?what=crop&i=${j}&binning=${b}&ds=4${cp}`).catch(() => {}); }
  } catch (e) { if (e.name !== 'AbortError') toast(String(e), 6000); }
  const rc = VREC.get(i);
  if (rc && rc.p === b + cp) {  // reconstructed at the shown binning and centre
    vr.setData(rc.img, 64, 64, {keepView: true}); vr.setTitle(`k2rNN · fitted ⟨D⟩q ${fx(rc.q.dq, 2)} · ⟨RF⟩q ${fx(rc.q.rq, 3)}`); }
  else { vr.setData(new Float32Array(64 * 64), 64, 64, {keepView: true}); vr.setTitle('k2rNN output (not reconstructed yet)'); }
}
async function autoCentre() {
  $('vinfo').textContent = 'automatic centre …';
  const r = await post('/api/viewer/autocentre', {top: 5, i: VCUR});
  if (r.error) { toast(r.error, 6000); return; }
  VCENTRE = r.centre; $('vcmode').value = 'auto'; $('vrow').value = r.centre[0]; $('vcol').value = r.centre[1];
  toast(`automatic centre (${r.centre[0]}, ${r.centre[1]}) from the ${r.shots.length} brightest shots of ${r.series} run ${r.run} (used for all runs)`); VREC.clear(); viewerShow();
  document.querySelectorAll('#vstrip [id^=vth]').forEach(th => {  // by shot index (reconstructed shots show canvases)
    const i = +th.id.slice(3), im = th.querySelector('img'); if (!im) return;
    im.dataset.src = thumbUrl(i); if (im.getAttribute('src')) im.src = thumbUrl(i);
  });
}
async function viewerRecon(all) {
  if (!VS || VS.status !== 'ready') return;
  const body = {i: VCUR, all, binning: +$('vbin').value};
  const cp = centreParams(); if (cp) { const m = cp.match(/row=([^&]+)&col=([^&]+)/); body.row = +m[1]; body.col = +m[2]; }
  $('vinfo').textContent = all ? 'reconstructing all shots …' : 'reconstructing …';
  const t = await runTask('/api/viewer/recon', body);
  if (t.status !== 'done') { toast(t.error || 'failed', 8000); return; }
  t.result.shots.forEach((s, j) => {
    VREC.delete(s); VREC.set(s, {img: b64ToF32(t.result.view[j]), q: t.result.quality[j], p: body.binning + cp});
    if (VREC.size > VREC_MAX) VREC.delete(VREC.keys().next().value);  // the oldest out (64 x 64 float32: 16 kB each)
    const q = $('vq' + s); if (q) q.textContent = `⟨RF⟩q ${fx(t.result.quality[j].rq, 2)}`;
    const im = $('vth' + s)?.querySelector('img');
    if (im) { const cv = thumbCanvas(VREC.get(s).img, 64, 64, 76, 'gray'); cv.title = 'reconstruction'; im.replaceWith(cv); }
  });
  toast(`${t.result.shots.length} reconstruction(s) in ${t.seconds.toFixed(1)} s`); viewerShow();
}

// ---------------- start
(async () => {
  const cm = await get('/api/colormaps'); for (const [k, v] of Object.entries(cm)) CMAPS[k] = Uint8Array.from(v);
  document.querySelectorAll('header button').forEach(b => b.onclick = () => showTab(b.dataset.t));  // after the colour maps (the image views need them)
  await loadProject(); loadSteps(); loadJobs(); loadRes();
  const h0 = location.hash.slice(1); if (h0 in TABS && h0 !== 'pipeline') showTab(h0); if (h0 === 'tree-open') showTab('tree');  // e.g. .../#viewer opens a tab
  if (h0 === 'runlog') { const el = document.querySelector('#c_run_log input[type=text]'); if (el) { if (!el.id) el.id = 'c_run_log_0'; openBrowser('file', el.id); brTab('gs'); } }  // the run-log dialog
  if (h0.startsWith('browse=')) { const [id, ...pp] = decodeURIComponent(h0.slice(7)).split(':'); if ($(id)) { openBrowser('dir', id); if (pp.length) brGo(pp.join(':')); } }  // e.g. #browse=c_data_dir:/some/dir
  // the polls pause while the browser tab is hidden and catch up when it is shown again
  setInterval(() => { if (FOLLOW === null && !document.hidden) vlmPoll(); }, 5000); loadChat(); nameCases();  // the assistant's state (a GPU step may have unloaded it)
  setInterval(() => { if (!document.hidden) loadJobs(); }, 3000); setInterval(() => { if (!document.hidden) loadRes(); }, 4000);
  setInterval(() => { if (!document.hidden && $('pipeline').classList.contains('on')) loadStatus(); }, 10000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) { loadJobs(); loadRes(); if (FOLLOW === null) vlmPoll(); } });
})();

// ---- saving the selected hits: metadata, patterns, model images, all trials with parameters and metrics (FP32)
async function exportShots() {
  const keys = [...document.querySelectorAll('.qsel:checked')].map(x => x.value);
  if (!keys.length) { toast('tick the hits to save in the queue'); return; }
  const body = {keys, fmt: $('xfmt').value, mode: $('xmode').value, outdir: $('xdir').value.trim(), name: $('xname').value.trim()};
  $('xstat').textContent = `saving ${keys.length} hit(s) …`;
  const r = await post('/api/export', body);
  if (r.error) { $('xstat').textContent = ''; toast(r.error, 6000); return; }
  const t = await waitTask(r.task);
  if (t.status !== 'done') { $('xstat').textContent = 'failed'; toast(t.error || 'failed', 8000); return; }
  $('xstat').innerHTML = `saved ${t.result.shots} hit(s) in ${t.seconds.toFixed(1)} s:<br>` + t.result.paths.map(esc).join('<br>');
}

// ---- a trial as the hit's final real-space image (shown in Hits, Groups, the delay tree; exported as final_image)
async function setFinal(n) {
  await post('/api/refine/final', {key: RK, n});
  RFINAL = n; refreshShown(RK, n, n == null ? RS.binning_processing : trialBin(TRIALS.find(t => t.n === n)));
  toast(n == null ? 'final image: the k2rNN output' : `final image: trial #${n}`);
  showTrials(); showResult(n ?? 'model'); initRefine();
}

// ---- labels and the cache from the run viewer
async function viewerLabel(l) {  // the run viewer's own labels (labels_viewer.csv in the run viewer cache directory)
  if (!VS || VS.status !== 'ready') return;
  await post('/api/label', {key: vkey(VCUR), label: l, source: 'viewer'});
  VS.labels[VCUR] = l; const th = $('vth' + VCUR); th.classList.remove('l0', 'l1', 'lx'); if (l !== null) th.classList.add(lcls(l));
  runHeads();
  viewerSel(l !== null && VCUR + 1 < VS.shots ? VCUR + 1 : VCUR);
}
document.addEventListener('keydown', (e) => {
  if (!$('viewer').classList.contains('on') || e.ctrlKey || e.metaKey || e.altKey || ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName) || !VS || VS.status !== 'ready') return;
  const k = e.key.toLowerCase();
  if (k === 'arrowright') { viewerSel(Math.min(VS.shots - 1, VCUR + 1)); e.preventDefault(); } else if (k === 'arrowleft') { viewerSel(Math.max(0, VCUR - 1)); e.preventDefault(); }
  else if (k === 's') viewerLabel(1); else if (k === 'm' || k === 'n') viewerLabel(0); else if (k === 'h') viewerLabel(-1); else if (k === 'c') viewerLabel(null);
});

// ---- the VLM's comments on a delay tree: written in the assistant (Pipeline), saved on Apply, shown here
function comCard(f, tc, title, subj) {  // a saved comment (read only), else where to write one
  const com = TREE.comments?.[f]?.tiles?.[tc];
  if (!com) return `<div class="mute" style="font-size:11px;margin:4px 0 8px">${esc(title)}: none yet; write one in the Assistant (Pipeline): show it “${esc(subj)}”, then Write comment.</div>`;
  return `<div class="card" style="background:#f8fafc;margin:6px 0 10px"><div class="row"><b>${esc(title)}</b><span class="mute" id="tcs_${f}_${cidOf(tc)}">${comStatus(f, tc)}</span> <span class="hint" title="Written by ${VLM_NAME} in the Assistant (Pipeline: show it “${esc(subj)}”, Write comment; saved on Apply), from the image and the numbers of this panel and what you told it. A suggestion to check against the images, not a result.">ⓘ</span></div>
    <div id="tc_${f}_${cidOf(tc)}" style="margin-top:4px">${fmtComment(com.text)}</div></div>`;
}
function comStatus(f, tc) {  // a tile comment's note: when, and whether the tree or the tile's node images changed since
  const com = TREE.comments?.[f]?.tiles?.[tc], v = TREE.fluences[f] || {};
  return com ? `${VLM_NAME}, ${com.time}` + (com.tree_time < TREE.tree_time ? ' (written for an earlier tree: write it again)' : !['population', 'fluences', 'intact'].includes(tc) && com.reps_sig !== v.reps_sig_tiles?.[tc] ? ' (the node images changed since: write it again)' : '') : '';
}
const FLU_KEY = '_fluences';  // app.py FLU_KEY: the comment on the fluence dependence
const INT_KEY = '_intact';  // app.py INTACT_KEY: the comment on the intact singles' shape and orientation
function intactComBox() { return comCard(INT_KEY, 'intact', 'Comment on the intact singles', 'delay tree: intact singles (shape and orientation)'); }
function fluenceBox(fl) {  // the comment on the fluence dependence (two fluences or more)
  return `<div class="card" style="background:#f8fafc"><b>Fluence dependence</b> <span class="mute">(${fl.map(f => esc(withU(f, FU()))).join(', ')})</span>${comCard(FLU_KEY, 'fluences', 'Comment on the fluence dependence', 'delay tree: the fluence dependence')}</div>`;
}

// a small Markdown subset for its texts: "Heading: text" lines
// as headed paragraphs, "- " bullets, "| a | b |" tables (the "|---|" row skipped), **bold**, "#" headings
function mdTidy(t) {  // the line breaks the model often leaves out: before an inline "- " item after a sentence, and
  // before a "Heading:" that follows a sentence (the greeting came as one paragraph)
  return String(t ?? '').replace(/\r/g, '')
    .replace(/([.:!?)])[ \t]+[-•][ \t]+(?=\S)/g, '$1\n- ')
    .replace(/([.!?])[ \t]+(?=(?:\*\*)?[A-Z][a-z]+(?: [a-z()]+){0,3}(?:\*\*)?:[ \t])/g, '$1\n');
}
function mdHtml(t) {
  const inl = (x) => esc(x).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  const lines = mdTidy(t).split('\n');
  let out = '', ul = false;
  const closeUl = () => { if (ul) { out += '</ul>'; ul = false; } };
  for (let i = 0; i < lines.length; i++) {
    const x = lines[i].trim();
    if (!x) { closeUl(); continue; }
    if (x.startsWith('|')) {  // a table: this and the following "|" lines
      closeUl();
      const rows = [];
      for (; i < lines.length && lines[i].trim().startsWith('|'); i++) {
        const r = lines[i].trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
        if (!r.every(c => /^:?-{2,}:?$/.test(c))) rows.push(r);
      }
      i--;
      out += '<div class="dtable"><table class="mdt">' + rows.map((r, k) => `<tr>${r.map(c => k ? `<td>${inl(c)}</td>` : `<th>${inl(c)}</th>`).join('')}</tr>`).join('') + '</table></div>';
      continue;
    }
    const b = x.match(/^[-*•]\s+(.*)$/);
    if (b) { if (!ul) { out += '<ul class="mdl">'; ul = true; } out += `<li>${inl(b[1])}</li>`; continue; }
    closeUl();
    const h = x.match(/^#{1,4}\s+(.*)$/);
    if (h) { out += `<div class="mdh">${inl(h[1])}</div>`; continue; }
    const m = x.match(/^\**([A-Z][^:*|]{0,40}?)\**:\s*(.*)$/);  // "Heading: text"
    out += m ? `<div class="mdp"><b>${esc(m[1])}</b>${m[2] ? ' ' + inl(m[2]) : ''}</div>` : `<div class="mdp">${inl(x)}</div>`;
  }
  closeUl();
  return out;
}
function fmtComment(t) { return `<div class="md">${mdHtml(t)}</div>`; }  // a VLM comment (the Delay tree, the assistant)

// ---- the shown result's diffraction pattern vs the input (the pattern mask editable on it as well)
const modelShown = () => RSHOW === 'model' || RSHOW === 'view' || RSHOW == null;  // a k2rNN output, not a trial
const fftSrc = () => modelShown() ? 'model' : 'trial:' + RSHOW;
let FFTSEQ = 0;
async function showFFT() {  // the request carries the page's current mask (no reliance on the saved one)
  if (!RK || !rfft || RVIEW === 'object') return;
  const kind = RVIEW, seq = ++FFTSEQ;
  const rq = await fetch('/api/refine/fft', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({key: RK, binning: RBIN, src: fftSrc(), kind, user_mask: u8ToB64(rpat.overlays.user_mask.mask, [512, 512])})});
  if (!rq.ok) { if (seq === FFTSEQ) toast((await rq.text()).slice(0, 300), 6000); return; }
  const sh = (rq.headers.get('X-Shape') || '').split(',').map(Number), meta = JSON.parse(rq.headers.get('X-Meta') || '{}');
  const arr = decodeBin(await rq.arrayBuffer(), rq.headers);
  if (seq !== FFTSEQ) return;  // a newer request is on its way
  const r = {arr, h: sh[0], w: sh[1], meta};
  const res = kind === 'residual';
  if (res !== rfft.symmetric) {  // switch the colour maps and the range rule
    rfft.symmetric = res; rfft.setCmaps(res ? CM_RES : CM_IMG, res ? 'twilight_shifted' : 'turbo');
    rfft.log = !res; rfft.$('.iv-log').checked = !res;
  }
  rfft.userRange = false; rfft.setData(r.arr, r.w, r.h, {keepView: true});
  rfft.copyView(rpat);
  shareMask();
  rfft.setTitle(`${modelShown() ? 'k2rNN output' : 'trial #' + RSHOW} · ${kind === 'fft' ? '|F x|² × ' + (+r.meta.scale.toPrecision(3)) : '(I − m) / √(m + 1)'}`);
}

// ---- the right-hand panel shows the object (with the support) or its diffraction pattern / the residual,
// next to the input pattern with the same zoom
function setRView(v) {
  RVIEW = v;
  document.querySelectorAll('.rv-btn').forEach(b => b.classList.toggle('on', b.dataset.v === v));
  const obj = v === 'object';
  $('iv_rsup').style.display = obj ? '' : 'none'; $('supctl').style.display = obj ? '' : 'none'; $('iv_rfft').style.display = obj ? 'none' : '';
  $('rfinfo').textContent = obj ? '' : v === 'fft' ? 'scaled to the input (masked bins left out); zoom linked' : 'range ±max; masked bins = 0; zoom linked';
  if (!obj) { rfft.resize(); showFFT(); }
  alignTiles();
}

// ---- step 3b: choose the runs to cache (a table of the log's runs with their cache status)
let CRUNS = [];
async function openCacheRuns() {
  $('crbg')?.remove(); document.body.insertAdjacentHTML('beforeend', `<div class="modal-bg" id="crbg"><div class="modal" style="width:min(900px,96vw)">
    <div class="row"><b>3b Cache chosen runs</b><span class="hint" title="the main photon cache with the beamtime calibration (step 2a) for the ticked runs; a run already cached with the same configuration is kept as it is. The run viewer's own caches are separate (shown for reference) and are not used here.">ⓘ</span></div>
    <div class="row"><input id="crfilter" placeholder="filter …" size="20" oninput="fillCacheRuns()">
      <button class="b sm" onclick="tickCacheRuns('all')">tick all shown</button><button class="b sm" onclick="tickCacheRuns('missing')">tick the shown runs not cached</button><button class="b sm" onclick="tickCacheRuns('none')">untick all</button>
      <button class="b sm" onclick="loadCacheRuns()">refresh</button><span class="mute" id="crinfo"></span></div>
    <div class="list"><table id="crtab"></table></div>
    <div class="row" style="justify-content:flex-end"><button class="b p" onclick="updateCacheRuns()">Update the cache for the ticked runs</button>
      <button class="b" onclick="$('crbg').remove()">Close</button></div></div></div>`);
  loadCacheRuns();
}
async function loadCacheRuns() {
  const keep = new Set([...document.querySelectorAll('.crsel:checked')].map(x => x.value));
  const r = await get('/api/cache_runs'); CRUNS = r.runs || []; CRUNS.forEach(x => { x.tick = keep.has(`${x.series}:${x.run}`); });
  fillCacheRuns();
}
function fillCacheRuns() {
  const f = ($('crfilter')?.value || '').toLowerCase();
  const rows = CRUNS.filter(x => !f || `${x.series} ${x.run} ${x.fluence} ${x.delay}`.toLowerCase().includes(f));
  $('crtab').innerHTML = '<tr><th></th><th>prefix</th><th>run</th><th>fluence</th><th>delay</th><th>shots (index)</th><th>main cache</th><th>run viewer cache</th></tr>' + rows.map(x =>
    `<tr><td><input type="checkbox" class="crsel" value="${esc(x.series)}:${x.run}" ${x.tick ? 'checked' : ''} onchange="CRUNS.find(y => y.series === ${jsq(x.series)} && y.run === ${x.run}).tick = this.checked; crCount()"></td>
     <td>${esc(x.series)}</td><td>${x.run}</td><td>${esc(x.fluence)}</td><td>${esc(x.delay)}</td><td>${x.shots ?? '-'}</td>
     <td class="${x.cached ? 'ok' : 'mute'}">${x.cached ? 'cached ' + esc(x.cache_time) : 'not cached'}</td><td class="mute">${x.vcache_time ? esc(x.vcache_time) : '-'}</td></tr>`).join('');
  crCount();
}
function crCount() { const n = CRUNS.filter(x => x.tick).length; $('crinfo').textContent = `${CRUNS.filter(x => x.cached).length} of ${CRUNS.length} runs cached · ${n} ticked`; }
function tickCacheRuns(how) {
  const f = ($('crfilter')?.value || '').toLowerCase(), shown = (x) => !f || `${x.series} ${x.run} ${x.fluence} ${x.delay}`.toLowerCase().includes(f);
  CRUNS.forEach(x => { x.tick = how === 'all' ? (shown(x) || x.tick) : how === 'missing' ? (shown(x) ? !x.cached : x.tick) : false; }); fillCacheRuns();
}
async function updateCacheRuns() {
  const runs = CRUNS.filter(x => x.tick).map(x => `${x.series}:${x.run}`);
  if (!runs.length) { toast('tick runs first'); return; }
  await runStep('s3b_cache_runs', {runs: runs.join(','), force: true});
  $('crbg').remove();
}

function shareMask() {  // the diffraction / residual view edits the very same mask array as the input pattern
  const m = rpat?.overlays.user_mask; if (!m || !rfft) return;
  if (rfft.overlays.user_mask?.mask !== m.mask) rfft.setOverlay('user_mask', m.mask, {color: [255, 40, 40], alpha: 0.45, visible: maskOn()});
  else rfft.renderOverlays();
}

// ---- the plot windows of a tile line up: the header row, the toolbar and the edit row of each column get the
// height of the tallest of their kind (measured, so nothing is clipped on narrow pages)
let ALIGN_RAF = null;
function alignTiles() {
  cancelAnimationFrame(ALIGN_RAF);
  ALIGN_RAF = requestAnimationFrame(() => {
    const tiles = new Set([...document.querySelectorAll('section.on .rcol')].map(c => c.parentElement));
    for (const t of tiles) {
      const cols = [...t.children].filter(c => c.classList.contains('rcol'));
      for (const sel of ['.rhead', '.iv-bar', '.iv-tools']) {
        const els = cols.map(c => [...c.querySelectorAll(sel)].find(e => e.offsetParent !== null && !e.closest('.iv-max'))).filter(Boolean);
        els.forEach(e => { e.style.minHeight = ''; });
        if (els.length < 2) continue;
        const h = Math.max(...els.map(e => e.getBoundingClientRect().height));
        els.forEach(e => { e.style.minHeight = h + 'px'; });
      }
    }
  });
}
window.addEventListener('resize', alignTiles);
let ALIGNQ = 0;
new MutationObserver(() => { if (!ALIGNQ) ALIGNQ = requestAnimationFrame(() => { ALIGNQ = 0; alignTiles(); }); }).observe(document.body, {subtree: true, childList: true, characterData: true});  // not "style": alignTiles sets it
