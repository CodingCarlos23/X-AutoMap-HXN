/* VLM feedback tool — review UI.
 *
 * Works fully in the browser on built-in DEMO data. Everything that needs the server (loading real runs, saving,
 * distilling lessons, scoring) goes through api() to the stub routes in ../server.py, which answer 501 for now.
 *
 * Coordinates are fractions of the image (0–1, top-left origin), same as the benchmark JSON.
 */
'use strict';

const $ = id => document.getElementById(id);
const ELEMENT_COLORS = {
  Fe: '#ff5a4d', Ca: '#46d96b', S: '#4da3ff', Ti: '#ffd84d', K: '#d36bff', Si: '#4de3e3',
  Al: '#ff9040', Ba: '#b8e840', Cl: '#ff40b8', Cr: '#40e8b8', Mg: '#ffa0c8',
  Mn: '#c040ff', Ni: '#40b0ff', P: '#e8c040', Zn: '#d44080', Cu: '#40d4a0',
};
const BAD_REASONS = ['noise / nothing there', 'two particles merged', 'too big', 'too small', 'misplaced', 'duplicate'];
const ZOOMS = [1, 1.5, 2, 3, 4];
const CONF_COLORS = { high: '#00dc3c', medium: '#ffd200', low: '#ff64a0' };

const S = {
  data: null,              // {sample, method, model, shape:[h,w], image, elements:[], boxes:[{id, element, x1,y1,x2,y2}]}
  marks: {},               // box id → {verdict:'good'|'bad', reasons:[], comment}
  missed: [],              // [{id:'M1', cx, cy, r, comment}]  particle VLM missed
  goodCircles: [],         // [{id:'G1', cx, cy, r, comment}]  confirmed real particle
  badCircles: [],          // [{id:'B1', cx, cy, r, comment}]  false positive / noise
  sel: null,               // selected box id or circle id
  mode: 'select',          // 'select' | 'good' | 'bad' | 'missed'
  boxes: 'on',
  list: 'all',
  zoom: 0,                 // index into ZOOMS; 0 = fit
  elementsOn: new Set(),
  nextMiss: 1,
  nextGood: 1,
  nextBad: 1,
  draft: null,             // circle being drawn
  drag: null,              // circle being moved: { id, origCx, origCy, startX, startY }
  vlmRun: null,            // {timestamp, model, raw_count, boxes} from last VLM run
  annotationRunTs: null,   // timestamp of the VLM run the saved annotation belongs to
};

/* ───────────────────────── API (server stubs) ───────────────────────── */
async function api(method, path, body) {
  try {
    const r = await fetch(path, { method, headers: { 'Content-Type': 'application/json' },
                                  body: body ? JSON.stringify(body) : undefined });
    const j = await r.json().catch(() => ({}));
    return { status: r.status, ...j };
  } catch (e) {
    return { status: 0, error: 'server not reachable — start it with: pixi run feedback' };
  }
}
function report(res, okMsg) {
  if (res.status === 200) toast(okMsg);
  else if (res.status === 501) toast(`Not built yet: ${res.todo}`, true);
  else toast(res.error || `Error ${res.status}`, true);
}

/* ───────────────────────── demo data ───────────────────────── */
function rng(seed) { return () => (seed = (seed * 16807) % 2147483647) / 2147483647; }
function makeDemo() {
  const N = 150, rand = rng(7);
  const els = ['Fe', 'Ca', 'S', 'Ti', 'K'];
  const blobs = [];
  for (let k = 0; k < 26; k++)
    blobs.push({ el: els[k % els.length], x: 8 + rand() * 134, y: 8 + rand() * 134, r: 1.6 + rand() * 3.6, a: .55 + rand() * .45 });
  // paint the composite
  const cv = document.createElement('canvas'); cv.width = cv.height = N;
  const ctx = cv.getContext('2d'), img = ctx.createImageData(N, N);
  const rgb = el => { const h = ELEMENT_COLORS[el]; return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255); };
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const c = [0, 0, 0];
    for (const b of blobs) {
      const d2 = ((x - b.x) ** 2 + (y - b.y) ** 2) / (2 * b.r * b.r);
      if (d2 < 9) { const v = b.a * Math.exp(-d2), col = rgb(b.el); c[0] += v * col[0]; c[1] += v * col[1]; c[2] += v * col[2]; }
    }
    const n = rand() * .09, i = (y * N + x) * 4;
    img.data[i] = Math.min(255, (c[0] + n) * 255); img.data[i + 1] = Math.min(255, (c[1] + n) * 255);
    img.data[i + 2] = Math.min(255, (c[2] + n) * 255); img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  // fake VLM boxes: most blobs boxed (with jitter), two left out (missed), one merged pair, two noise boxes
  const boxes = [], j = () => (rand() - .5) * 2.5;
  blobs.forEach((b, k) => {
    if (k === 4 || k === 17) return;
    const s = b.r * 1.9;
    boxes.push({ element: b.el, x1: (b.x - s + j()) / N, y1: (b.y - s + j()) / N, x2: (b.x + s + j()) / N, y2: (b.y + s + j()) / N });
  });
  const a = blobs[1], c = blobs[6];
  boxes.push({ element: 'Ca', x1: Math.min(a.x, c.x) / N - .03, y1: Math.min(a.y, c.y) / N - .03,
               x2: Math.max(a.x, c.x) / N + .03, y2: Math.max(a.y, c.y) / N + .03 });
  boxes.push({ element: 'S', x1: .44, y1: .08, x2: .52, y2: .15 }, { element: 'Ti', x1: .07, y1: .80, x2: .16, y2: .88 });
  boxes.forEach(b => { for (const k of ['x1', 'y1', 'x2', 'y2']) b[k] = Math.max(0, Math.min(1, b[k])); });
  boxes.sort((p, q) => p.y1 - q.y1 || p.x1 - q.x1).forEach((b, k) => b.id = 'B' + (k + 1));
  return { sample: 'demo_0', method: 'vlm:car_standalone', model: 'demo', shape: [N, N],
           image: cv.toDataURL('image/png'), elements: els, boxes };
}

/* ───────────────────────── helpers ───────────────────────── */
const byId = id => S.data.boxes.find(b => b.id === id);
const circleById = id => S.missed.find(m => m.id === id) || S.goodCircles.find(m => m.id === id) || S.badCircles.find(m => m.id === id);
const missById = circleById;  // alias used throughout
const circleType = id => S.goodCircles.find(m => m.id === id) ? 'good' : S.badCircles.find(m => m.id === id) ? 'bad' : 'missed';
const visible = b => S.elementsOn.has(b.element);
const verdict = id => (S.marks[id] || {}).verdict || '';
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const px = (b) => { const [h, w] = S.data.shape;
  return `x ${Math.round(b.x1 * w)}–${Math.round(b.x2 * w)}, y ${Math.round(b.y1 * h)}–${Math.round(b.y2 * h)} px`; };
function svgEl(tag, attrs) { const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); return e; }
let toastT;
function toast(msg, warn) {
  const t = $('toast'); t.textContent = msg; t.className = 'toast' + (warn ? ' warn' : ''); t.hidden = false;
  clearTimeout(toastT); toastT = setTimeout(() => t.hidden = true, 3200);
}

/* ───────────────────────── rendering ───────────────────────── */
function renderOverlay() {
  const svg = $('overlay'); svg.replaceChildren();
  svg.classList.toggle('hide-boxes', S.boxes === 'off');
  const pad = .006;
  for (const b of S.data.boxes) {
    if (!visible(b)) continue;
    const v = verdict(b.id);
    const boxStroke = b.confidence ? (CONF_COLORS[b.confidence] || '#fff') : (ELEMENT_COLORS[b.element] || '#fff');
    const scoredCls = b.scored ? b.scored : '';
    const isSel = S.sel === b.id;
    const r = svgEl('rect', { x: b.x1, y: b.y1, width: b.x2 - b.x1, height: b.y2 - b.y1, 'data-id': b.id,
                              class: `box ${v} ${scoredCls} ${isSel ? 'sel' : ''}`, stroke: boxStroke });
    svg.append(r);
    if (isSel) svg.append(svgEl('rect', { x: b.x1 - pad, y: b.y1 - pad, width: b.x2 - b.x1 + 2 * pad,
                                          height: b.y2 - b.y1 + 2 * pad, class: 'sel-ring' }));
    if (v) svg.append(svgEl('rect', { x: b.x1 - pad, y: b.y1 - pad, width: b.x2 - b.x1 + 2 * pad,
                                      height: b.y2 - b.y1 + 2 * pad, class: `ring ${v}` }));
  }
  const allCircles = [
    ...S.missed.map(m => ({...m, ctype: 'missed'})),
    ...S.goodCircles.map(m => ({...m, ctype: 'good'})),
    ...S.badCircles.map(m => ({...m, ctype: 'bad'})),
  ];
  for (const m of allCircles) {
    const x1 = Math.min(m.x1, m.x2), y1 = Math.min(m.y1, m.y2);
    svg.append(svgEl('rect', { x: x1, y: y1, width: Math.abs(m.x2 - m.x1), height: Math.abs(m.y2 - m.y1),
      'data-id': m.id,
      class: `miss ${m.ctype} ${S.sel === m.id ? 'sel' : ''} ${S.drag && S.drag.id === m.id ? 'dragging' : ''}` }));
  }
  if (S.draft) {
    const dx1 = Math.min(S.draft.x1, S.draft.x2), dy1 = Math.min(S.draft.y1, S.draft.y2);
    svg.append(svgEl('rect', { x: dx1, y: dy1, width: Math.abs(S.draft.x2 - S.draft.x1),
      height: Math.abs(S.draft.y2 - S.draft.y1),
      class: `draft ${S.mode !== 'select' ? S.mode : 'missed'}` }));
  }
}

function renderChips() {
  const box = $('element-chips'); box.replaceChildren();
  for (const el of S.data.elements) {
    const n = S.data.boxes.filter(b => b.element === el).length;
    const c = document.createElement('button');
    c.className = 'chip'; c.setAttribute('aria-pressed', S.elementsOn.has(el));
    c.innerHTML = `<i style="background:${ELEMENT_COLORS[el] || '#999'}"></i>${esc(el)} <span class="mut">${n}</span>`;
    c.title = 'Show / hide this element\'s boxes (shift-click: only this one)';
    c.onclick = ev => {
      if (ev.shiftKey) S.elementsOn = new Set([el]);
      else S.elementsOn.has(el) ? S.elementsOn.delete(el) : S.elementsOn.add(el);
      renderAll();
    };
    box.append(c);
  }
}

function renderStats() {
  const total = S.goodCircles.length + S.badCircles.length + S.missed.length;
  $('progress-fill').style.width = total ? '100%' : '0%';
  $('stats').innerHTML = `<div><b>${total}</b><span>circles</span></div>
    <div class="s-good"><b>${S.goodCircles.length}</b><span>good</span></div>
    <div class="s-bad"><b>${S.badCircles.length}</b><span>bad</span></div>
    <div class="s-miss"><b>${S.missed.length}</b><span>missed</span></div>`;
}

function renderDetail() {
  const id = S.sel, b = id && byId(id), m = id && missById(id);
  const idEl = $('detail-id');
  idEl.textContent = id || '—';
  idEl.className = id ? 'id-sel' : 'mut';
  $('detail-actions').hidden = !(b || m);
  if (!b && !m) {
    $('detail-body').innerHTML = 'Click a box on the image, or press <kbd>N</kbd> for the next unreviewed box.';
    $('detail-body').className = 'mut'; return;
  }
  $('detail-body').className = '';
  const mk = S.marks[id] || {};
  if (b) {
    const confColor = { high: 'var(--good)', medium: '#b08000', low: 'var(--bad)' }[b.confidence] || 'var(--gray-60)';
    const confLabel = b.confidence || '—';
    $('detail-body').innerHTML = `<div class="kv"><span>Element</span><span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;
      background:${ELEMENT_COLORS[b.element]}"></i> ${esc(b.element)}</span><span>Location</span><span>${px(b)}</span>
      <span>Confidence</span><span style="color:${confColor};font-weight:600">${esc(confLabel)}</span>
      <span>Source</span><span>${esc(S.data.model)} · ${esc(S.data.method)}</span></div>`;
  } else {
    const [h, w] = S.data.shape;
    const ct = circleType(id);
    const ctColor = ct === 'good' ? 'var(--good)' : ct === 'bad' ? 'var(--bad)' : 'var(--miss)';
    const ctLabel = ct === 'good' ? 'Good box' : ct === 'bad' ? 'Bad box' : 'Missed box';
    $('detail-body').innerHTML = `<div class="kv"><span>Type</span><span style="color:${ctColor};font-weight:600">${ctLabel}</span>
      <span>Location</span><span>x ${Math.round(Math.min(m.x1,m.x2)*w)}–${Math.round(Math.max(m.x1,m.x2)*w)}, y ${Math.round(Math.min(m.y1,m.y2)*h)}–${Math.round(Math.max(m.y1,m.y2)*h)} px</span></div>`;
  }
  const verdictRow = document.querySelector('.verdict');
  verdictRow.innerHTML = b
    ? `<button class="v-good" data-verdict="good" title="Correct box (G)">✓ Good <kbd>G</kbd></button>
       <button class="v-bad" data-verdict="bad" title="Wrong box (B)">✗ Bad <kbd>B</kbd></button>
       <button class="v-clear" data-verdict="" title="Remove the mark">Clear</button>`
    : `<button class="v-clear" data-act="delete-miss" title="Delete this circle (Del)">Delete circle <kbd>Del</kbd></button>`;
  verdictRow.querySelectorAll('[data-verdict]').forEach(x => x.setAttribute('aria-pressed', mk.verdict === x.dataset.verdict && !!mk.verdict));
  $('reasons').hidden = !(b && mk.verdict === 'bad');
  const rc = $('reasons').querySelector('.chips'); rc.replaceChildren();
  for (const r of BAD_REASONS) {
    const c = document.createElement('button'); c.className = 'chip reason'; c.textContent = r;
    c.setAttribute('aria-pressed', (mk.reasons || []).includes(r));
    c.onclick = () => { const cur = S.marks[id]; cur.reasons = cur.reasons || [];
      cur.reasons.includes(r) ? cur.reasons.splice(cur.reasons.indexOf(r), 1) : cur.reasons.push(r); renderAll(); };
    rc.append(c);
  }
  const ta = $('comment');
  if (document.activeElement !== ta) ta.value = b ? (mk.comment || '') : (m.comment || '');
  ta.placeholder = b ? 'e.g. faint halo next to bright Fe — it is a real particle'
                     : 'Why is this a real particle? e.g. clear Ca spot, no box from any element';
}

function renderList() {
  const ul = $('marks'); ul.replaceChildren();
  const items = [
    ...S.data.boxes.map(b => ({ id: b.id, el: b.element, st: verdict(b.id) || 'todo', note: (S.marks[b.id] || {}).comment
        || ((S.marks[b.id] || {}).reasons || []).join(', ') })),
    ...S.goodCircles.map(m => ({ id: m.id, el: null, st: 'good', note: m.comment || 'good circle' })),
    ...S.badCircles.map(m => ({ id: m.id, el: null, st: 'bad', note: m.comment || 'bad circle' })),
    ...S.missed.map(m => ({ id: m.id, el: null, st: 'missed', note: m.comment || 'missed particle' })),
  ].filter(x => S.list === 'all' || x.st === S.list);
  if (!items.length) { ul.innerHTML = '<li class="mut">Nothing here.</li>'; return; }
  for (const x of items) {
    const li = document.createElement('li'); li.className = S.sel === x.id ? 'sel' : '';
    const sym = { good: '✓', bad: '✗', missed: '◯', todo: '·' }[x.st];
    const dotColor = x.el ? ELEMENT_COLORS[x.el] : x.st === 'good' ? 'var(--good)' : x.st === 'bad' ? 'var(--bad)' : 'var(--miss)';
    li.innerHTML = `<span class="st ${x.st}">${sym}</span>` +
      `<i class="el" style="background:${dotColor}"></i>` +
      `<b>${esc(x.id)}</b><span class="note">${esc(x.note || (x.el || 'missed particle'))}</span>`;
    li.onclick = () => select(x.id, true);
    ul.append(li);
  }
  const selLi = ul.querySelector('li.sel');
  if (selLi) selLi.scrollIntoView({ block: 'nearest' });
}

function renderControls() {
  document.querySelectorAll('.seg[data-ctl] button[data-v]').forEach(b =>
    b.setAttribute('aria-pressed', S[b.parentNode.dataset.ctl] === b.dataset.v));
  $('tab-review').classList.toggle('mode-circle', S.mode !== 'select');
  const hints = {
    select: 'Select mode: click a box or circle. <kbd>N</kbd>/<kbd>P</kbd> next / previous · <kbd>G</kbd> good circle mode · <kbd>B</kbd> bad · <kbd>M</kbd> missed · <kbd>?</kbd> shortcuts.',
    good:   'Good circle mode: drag to draw a circle around a confirmed real particle. <kbd>Esc</kbd>/<kbd>S</kbd> to go back.',
    bad:    'Bad circle mode: drag to draw a circle around a false positive / noise region. <kbd>Esc</kbd>/<kbd>S</kbd> to go back.',
    missed: 'Missed circle mode: drag to draw a circle around a particle the detection missed. <kbd>Esc</kbd>/<kbd>S</kbd> to go back.',
  };
  $('mode-hint').innerHTML = hints[S.mode] || '';
  $('zoom-label').textContent = S.zoom ? `${ZOOMS[S.zoom]}×` : 'Fit';
}

function layoutStage() {
  const sc = $('stage-scroll'), st = $('stage');
  const fit = Math.max(200, Math.min(sc.clientWidth, sc.clientHeight) - 24);
  const size = fit * (S.zoom ? ZOOMS[S.zoom] : 1);
  st.style.width = st.style.height = `${size}px`;
}

/* ───────────────────────── scoring ───────────────────────── */
function computeScore() {
  // TP: drawn good circles + VLM boxes marked good (verdict)
  // FP: drawn bad circles  + VLM boxes marked bad  (verdict)
  // FN: drawn missed circles
  const allBoxes = S.data?.boxes || [];
  const tp = S.goodCircles.length + allBoxes.filter(b => verdict(b.id) === 'good').length;
  const fp = S.badCircles.length  + allBoxes.filter(b => verdict(b.id) === 'bad').length;
  const fn = S.missed.length;
  const precision = tp + fp > 0 ? tp / (tp + fp) : null;
  const recall    = tp + fn > 0 ? tp / (tp + fn) : null;
  const f1 = precision !== null && recall !== null && precision + recall > 0
    ? 2 * precision * recall / (precision + recall) : null;

  // Color VLM boxes by geometric overlap with GT boxes (for overlay visualization only)
  const boxes = S.data?.boxes || [];
  const inRect = (box, c) => {
    const cx = (box.x1 + box.x2) / 2, cy = (box.y1 + box.y2) / 2;
    return cx >= Math.min(c.x1,c.x2) && cx <= Math.max(c.x1,c.x2) &&
           cy >= Math.min(c.y1,c.y2) && cy <= Math.max(c.y1,c.y2);
  };
  for (const box of boxes) {
    const v = verdict(box.id);
    if (v === 'good' || S.goodCircles.some(c => inRect(box, c)))     box.scored = 'tp';
    else if (v === 'bad' || S.badCircles.some(c => inRect(box, c))) box.scored = 'fp';
    else                                                              box.scored = 'unscored';
  }

  return { tp, fp, fn, precision, recall, f1 };
}

function renderScore() {
  const hint   = $('score-hint');
  const stats  = $('score-stats');
  const table  = $('score-table');
  const expRow = $('export-row');

  const total = S.goodCircles.length + S.badCircles.length + S.missed.length;
  if (!total) {
    hint.hidden = false; stats.hidden = true; table.hidden = true; expRow.hidden = true;
    hint.textContent = S.vlmRun
      ? `VLM found ${(S.data?.boxes||[]).length} boxes. Draw Good / Bad / Missed boxes to score.`
      : 'Run VLM first, then draw Good / Bad / Missed boxes to score.';
    return;
  }

  const sc = computeScore();
  hint.hidden = true;
  stats.hidden = false;
  stats.innerHTML =
    `<div class="s-good"><b>${sc.tp}</b><span>TP</span></div>` +
    `<div class="s-bad"><b>${sc.fp}</b><span>FP</span></div>` +
    `<div class="s-miss"><b>${sc.fn}</b><span>FN</span></div>`;
  table.hidden = false;
  const fmt = v => v === null ? '—' : (v * 100).toFixed(1) + '%';
  $('sc-precision').textContent = fmt(sc.precision);
  $('sc-recall').textContent    = fmt(sc.recall);
  $('sc-f1').textContent        = fmt(sc.f1);
  expRow.hidden = !S.vlmRun;
}

function renderAll() {
  computeScore();  // always run before renderOverlay so scored classes stay current
  renderOverlay(); renderChips(); renderStats(); renderDetail(); renderList(); renderControls(); renderScore();
}

/* ───────────────────────── auto-save ───────────────────────── */
let _saving = false, _saveQueued = false;
async function autoSave() {
  if (!F.folderName || !F.element || !S.vlmRun) return;  // only save when a run is loaded
  if (_saving) { _saveQueued = true; return; }
  _saving = true; _saveQueued = false;
  try {
    await api('POST', '/api/annotations', annotationJSON());
  } finally {
    _saving = false;
    if (_saveQueued) autoSave();
  }
}

/* ───────────────────────── actions ───────────────────────── */
function select(id, scroll) {
  S.sel = S.sel === id ? null : id; renderAll();  // click same to deselect
  if (scroll) {
    const el = $('overlay').querySelector(`[data-id="${id}"]`);
    if (el && S.zoom) el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'smooth' });
  }
}
function order() { return S.data.boxes.filter(visible).map(b => b.id); }
function step(dir, onlyTodo) {
  const ids = order(); if (!ids.length) return;
  let i = ids.indexOf(S.sel);
  for (let k = 0; k < ids.length; k++) {
    i = (i + dir + ids.length) % ids.length;
    if (!onlyTodo || !verdict(ids[i])) return select(ids[i], true);
  }
  toast('Every visible box has a verdict.');
}
function setVerdict(v) {
  const id = S.sel; if (!id || !byId(id)) return;
  if (!v) delete S.marks[id];
  else S.marks[id] = { ...(S.marks[id] || {}), verdict: v, reasons: v === 'bad' ? ((S.marks[id] || {}).reasons || []) : [] };
  if (v === 'good' || v === 'bad') step(1, true);
  renderAll(); autoSave();
}
function deleteMiss() {
  const id = S.sel;
  for (const arr of [S.missed, S.goodCircles, S.badCircles]) {
    const i = arr.findIndex(m => m.id === id);
    if (i >= 0) { arr.splice(i, 1); S.sel = null; renderAll(); autoSave(); return; }
  }
}

/* ───────────────────────── VLM run helpers ───────────────────────── */
function loadVlmResult(result) {
  S.vlmRun = result;
  if (S.data) {
    S.data.boxes  = result.boxes  || [];
    S.data.model  = result.model  || 'vlm';
    S.data.method = result.method || 'vlm:5-pass';
    S.elementsOn  = new Set([F.element]);
  }
  // If loading a different run than the one that was annotated, clear all annotations.
  // If loading the annotated run, keep marks + circles as they were.
  const isAnnotatedRun = S.annotationRunTs && result.timestamp === S.annotationRunTs;
  if (!isAnnotatedRun) {
    S.marks = {}; S.missed = []; S.goodCircles = []; S.badCircles = [];
    S.nextMiss = 1; S.nextGood = 1; S.nextBad = 1;
  }
  S.sel = null;
  toast(`VLM: ${(result.boxes || []).length} boxes loaded (from ${result.raw_count} raw).`);
  renderAll(); layoutStage();
}

async function restoreAnnotationForRun(runTimestamp) {
  if (!F.folderName || !F.element) return;
  // Fetch annotation file for this specific run
  const saved = await api('GET',
    `/api/annotations?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(F.element)}&run=${encodeURIComponent(runTimestamp)}`);
  const toRect = m => m.x1 !== undefined ? m : { ...m, ...m.box };
  if (saved.status === 200 && saved.found) {
    S.missed      = (saved.missed       || []).map(toRect);
    S.goodCircles = (saved.good_circles || []).map(toRect);
    S.badCircles  = (saved.bad_circles  || []).map(toRect);
    S.nextMiss = S.missed.length + 1;
    S.nextGood = S.goodCircles.length + 1;
    S.nextBad  = S.badCircles.length + 1;
    S.marks = {};
    for (const item of (saved.items || []))
      S.marks[item.box_id] = { verdict: item.verdict, reasons: item.reasons || [], comment: item.comment || '' };
    S.annotationRunTs = runTimestamp;
    const total = S.missed.length + S.goodCircles.length + S.badCircles.length;
    if (total || Object.keys(S.marks).length) toast(`Restored ${Object.keys(S.marks).length} verdict(s) + ${total} circle(s).`);
  } else {
    S.marks = {}; S.missed = []; S.goodCircles = []; S.badCircles = [];
    S.nextMiss = 1; S.nextGood = 1; S.nextBad = 1;
    S.annotationRunTs = runTimestamp;  // remember which run we're on even if no saved data
  }
  renderAll();
}

let _vlmRunCache = [];   // last-fetched run list for the current element

async function loadVlmRunHistory(folder, element, prefetched) {
  const res = prefetched || await api('GET', `/api/vlm-runs?folder=${encodeURIComponent(folder)}&element=${encodeURIComponent(element)}`);
  _vlmRunCache = (res.status === 200 ? res.runs : []) || [];
  // Filter to runs for the current TIFF file; old runs (no tiff_name) show for all
  const currentTiff = F.tiffName || element;
  const visibleRuns = _vlmRunCache.filter(r => !r.tiff_name || r.tiff_name === currentTiff);
  const ul = $('run-history');
  $('run-history-label').textContent = element ? `for ${F.tiffName || element}` : '';
  ul.replaceChildren();
  if (!visibleRuns.length) {
    ul.innerHTML = '<li class="mut">No runs yet for this file.</li>'; return;
  }
  for (const run of visibleRuns) {
    const li = document.createElement('li');
    const ts = run.timestamp.replace('T', ' ').replace('Z', '');
    li.innerHTML = `<span class="st good">▶</span><b>${esc(ts)}</b>
      <span class="note">${esc(run.model)} · ${run.count} boxes</span>
      <button style="margin-left:auto;padding:2px 8px;font-size:12px" data-ts="${esc(run.timestamp)}">Load</button>`;
    li.querySelector('button').onclick = async () => {
      const res = await api('GET', `/api/vlm-run-load?folder=${encodeURIComponent(folder)}&element=${encodeURIComponent(element)}&file=${encodeURIComponent(run.file)}`);
      if (res.status === 200) {
        loadVlmResult(res);
        await restoreAnnotationForRun(res.timestamp);
        document.querySelector('.tabs button[data-tab="review"]').click();
      } else toast(res.error || 'Failed to load run', true);
    };
    ul.append(li);
  }
}

function modal(title, html) { $('modal-title').textContent = title; $('modal-body').innerHTML = html; $('modal').hidden = false; }
const SHORTCUTS = [['S', 'Select mode'], ['G', 'Good circle mode'], ['B', 'Bad circle mode'], ['M', 'Missed circle mode'],
  ['C', 'Focus the comment box'], ['N / P', 'Next / previous box'],
  ['Del', 'Delete selected circle'], ['Esc', 'Deselect / leave circle mode'], ['+ / − / 0', 'Zoom in / out / fit'],
  ['H', 'Boxes on / off'], ['Ctrl+S', 'Save session'], ['?', 'This help']];

const ACTIONS = {
  'zoom-in': () => { S.zoom = Math.min(ZOOMS.length - 1, S.zoom + 1); layoutStage(); renderControls(); },
  'zoom-out': () => { S.zoom = Math.max(0, S.zoom - 1); layoutStage(); renderControls(); },
  'zoom-fit': () => { S.zoom = 0; layoutStage(); renderControls(); },
  next: () => step(1, true), prev: () => step(-1, false),
  'delete-miss': deleteMiss,
  save: async () => {
    if (!F.folderName || !F.element) { toast('Open a folder and select an element first.', true); return; }
    const total = S.goodCircles.length + S.badCircles.length + S.missed.length;
    const res = await api('POST', '/api/annotations', annotationJSON());
    report(res, `Saved ${total} circle(s) for ${F.element}.`);
    if (res.status === 200) updateAnnotationStatus();
  },
  'reset-annotations': async () => {
    if (!F.folderName || !F.element) { toast('No element loaded.', true); return; }
    if (!confirm(`Delete saved annotations for ${F.element} in ${F.folderName}?`)) return;
    const res = await api('POST', '/api/annotations/delete', { folder_name: F.folderName, element: F.element });
    if (res.status === 200) {
      S.marks = {}; S.missed = []; S.goodCircles = []; S.badCircles = [];
      S.sel = null; S.nextMiss = 1; S.nextGood = 1; S.nextBad = 1;
      toast(`Annotations reset for ${F.element}.`); renderAll(); updateAnnotationStatus();
    } else {
      toast(res.error || 'Reset failed.', true);
    }
  },
  preview: () => modal('annotations.json (what Save will write)', `<pre>${esc(JSON.stringify(annotationJSON(), null, 2))}</pre>`),
  help: () => modal('Keyboard shortcuts', '<table>' + SHORTCUTS.map(([k, d]) =>
    `<tr><td>${k.split(' / ').map(x => `<kbd>${esc(x)}</kbd>`).join(' / ')}</td><td>${esc(d)}</td></tr>`).join('') + '</table>'),
  'modal-close': () => { $('modal').hidden = true; },
  refinement: async () => {
    const btn = document.querySelector('[data-act="refinement"]');
    if (btn) { btn.disabled = true; btn.textContent = 'Refining…'; }
    const res = await api('POST', '/api/lessons/refinement', {});
    if (btn) { btn.disabled = false; btn.textContent = 'Refine prompt'; }
    report(res, 'Prompt refined.');
    applyLessons(res);
  },
  'lessons-reload': async () => {
    const res = await api('GET', '/api/lessons');
    report(res, 'Reloaded.');
    applyLessons(res);
  },
  'memory-delete': async () => {
    if (!confirm('Delete all memory?\n\nThis removes lessons.md, all lesson versions, and the feedback log. This cannot be undone.')) return;
    const res = await api('POST', '/api/memory/delete', {});
    if (res.status === 200) {
      toast('Memory cleared.');
      applyLessons({ status: 200, found: false, content: null, versions: [], log_items: 0, log_sessions: 0 });
    } else {
      toast(res.error || 'Delete failed', true);
    }
  },
  evaluate: async () => report(await api('POST', '/api/evaluate', {}), 'Scored.'),
  'run-vlm': async () => {
    if (!F.folderName || !F.element) { toast('Open a folder and select an element first.', true); return; }
    const btn = $('btn-run-vlm');
    btn.disabled = true; btn.textContent = 'Running…';
    $('run-status').textContent = 'Running 5 passes (may take 30–90s)…';
    $('run-progress').hidden = false;
    $('run-progress-fill').style.width = '0%';
    // Animate progress bar: ~12s per pass estimate
    let pass = 0;
    const progInterval = setInterval(() => {
      pass = Math.min(pass + 1, 4);
      $('run-progress-fill').style.width = `${pass / 5 * 90}%`;
      $('run-progress-label').textContent = `Pass ${pass}/5 running…`;
    }, 12000);

    const res = await api('POST', '/api/vlm-run', { folder_name: F.folderName, element: F.element, tiff_name: F.tiffName || F.element });
    clearInterval(progInterval);
    $('run-progress-fill').style.width = '100%';
    $('run-progress-label').textContent = res.status === 200 ? 'Done.' : 'Failed.';
    btn.disabled = false; btn.textContent = 'Run VLM';

    if (res.status !== 200) {
      toast(res.error || 'VLM run failed', true);
      $('run-status').textContent = 'Failed — see terminal for details.';
      return;
    }
    $('run-status').textContent = `Done — ${res.boxes.length} boxes (${res.raw_count} raw, ${res.usage?.input_tokens ?? '?'} in-tokens)`;
    loadVlmResult(res);
    await loadVlmRunHistory(F.folderName, F.element);
    // Switch to Review tab to annotate
    document.querySelector('.tabs button[data-tab="review"]').click();
  },
  'load-session': () => $('load-session-input').click(),
  'export-comparison': async () => {
    if (!S.vlmRun || !F.folderName || !F.element) { toast('No VLM run loaded.', true); return; }
    const sc = computeScore();
    const res = await api('POST', '/api/export', {
      folder_name:    F.folderName,
      element:        F.element,
      timestamp:      S.vlmRun.timestamp,
      good_circles:   S.goodCircles,
      bad_circles:    S.badCircles,
      missed_circles: S.missed,
      vlm_boxes:      S.data.boxes,
      score:          sc,
    });
    if (res.status !== 200) { toast(res.error || 'Export failed', true); return; }
    const a = document.createElement('a');
    a.href = res.image;
    a.download = `${F.folderName}_${F.element}_comparison.png`;
    a.click();
    toast('Comparison PNG downloaded.');
  },
};

/* ───────────────────────── memory tab ───────────────────────── */
function set$(id, prop, val) { const el = $(id); if (el) el[prop] = val; }
function applyLessons(res) {
  if (!res || res.status === 0) return;
  if (res.content) {
    set$('lessons', 'textContent', res.content);
    const short = res.version ? res.version.slice(0, 13).replace('T', ' ') : 'loaded';
    set$('lessons-version', 'textContent', `— ${short}`);
  } else if (res.status === 200 && !res.found) {
    set$('lessons', 'textContent', 'No lessons yet. Save annotations and click "Refine prompt".');
    set$('lessons-version', 'textContent', '— no version yet');
  }
  if (res.log_items !== undefined) {
    set$('log-stats', 'innerHTML',
      `<div><b>${res.log_items}</b><span>items</span></div>` +
      `<div><b>${res.log_sessions}</b><span>sessions</span></div>`);
  }
  if (res.versions) {
    const ul = $('lesson-versions'); if (!ul) return; ul.replaceChildren();
    if (!res.versions.length) { ul.innerHTML = '<li class="mut">None yet.</li>'; }
    else for (const v of res.versions) {
      const li = document.createElement('li');
      const ts = v.timestamp.replace('T', ' ').replace('Z', '');
      li.innerHTML = `<span class="st good">▶</span><b>${esc(ts)}</b>`;
      ul.append(li);
    }
  }
  const hasLessons = !!(res.content);
  if ($('btn-run-with-memory'))  $('btn-run-with-memory').disabled  = !hasLessons;
  if ($('btn-run-baseline-mem')) $('btn-run-baseline-mem').disabled = !hasLessons;
  if ($('mem-lessons-status'))   $('mem-lessons-status').textContent = hasLessons
    ? (res.version ? res.version.slice(0, 13).replace('T', ' ') : 'loaded') : '— distill first';
}

function fillCmpPanel(panelId, score) {
  const panel = $(panelId); if (!panel) return;
  panel.querySelector('.cmp-empty').hidden = true;
  const bars = panel.querySelector('.cmp-bars');
  bars.hidden = false;
  panel.dataset.f1 = score.f1 != null ? (score.f1 * 100).toFixed(1) : '';
  const fmt = v => v == null ? '—' : (v * 100).toFixed(1) + '%';
  const bar = (label, val) => {
    const pct = val != null ? Math.round(val * 100) : 0;
    return `<div class="cmp-metric">
      <div class="cmp-label"><span>${label}</span><b>${fmt(val)}</b></div>
      <div class="cmp-bar-track"><div class="cmp-bar-fill" style="width:${pct}%"></div></div>
    </div>`;
  };
  bars.innerHTML =
    bar('Precision', score.precision) +
    bar('Recall',    score.recall) +
    bar('F1',        score.f1) +
    `<div class="cmp-counts">
      <span style="color:var(--good)">TP ${score.tp ?? '—'}</span>
      <span style="color:var(--bad)">FP ${score.fp ?? '—'}</span>
      <span style="color:var(--miss)">FN ${score.fn ?? '—'}</span>
      <span class="mut">${score.boxes ?? '—'} boxes</span>
    </div>`;
}

async function toggleCmpRunList(panelId) {
  if (!F.folderName || !F.element) { toast('Open a folder and select an element first.', true); return; }
  const listEl = $(panelId + '-list'); if (!listEl) return;
  if (!listEl.hidden) { listEl.hidden = true; return; }  // toggle off

  listEl.innerHTML = '<li class="mut" style="padding:6px 8px">Loading…</li>';
  listEl.hidden = false;

  const btn = document.querySelector(`.cmp-load-btn[data-panel="${panelId}"]`);
  const isMemory = btn?.dataset.type === 'memory';
  const runsUrl = isMemory
    ? `/api/vlm-runs-memory?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(F.element)}`
    : `/api/vlm-runs?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(F.element)}`;
  const res = await api('GET', runsUrl);
  if (res.status !== 200 || !res.runs?.length) {
    listEl.innerHTML = `<li class="mut" style="padding:6px 8px">No ${isMemory ? 'memory' : 'baseline'} runs found.</li>`; return;
  }

  listEl.replaceChildren();
  for (const run of res.runs) {
    const li = document.createElement('li');
    const ts = run.timestamp.replace('T', ' ').replace('Z', '');
    const isMem = (run.method || '').includes('memory');
    const f1 = run.score?.f1 != null ? ` · F1 ${(run.score.f1 * 100).toFixed(1)}%` : '';
    const tag = isMem ? 'mem' : 'base';
    li.innerHTML = `<span class="st good" style="font-size:10px">${esc(tag)}</span>`
      + `<span style="flex:1;font-size:12px">${esc(ts)}</span>`
      + `<span class="mut" style="font-size:11px">${run.count} boxes${esc(f1)}</span>`;
    li.style.cssText = 'cursor:pointer;display:flex;gap:6px;align-items:center;padding:4px 8px';
    li.onclick = () => { listEl.hidden = true; loadRunIntoPanel(panelId, run.file); };
    listEl.append(li);
  }
}

async function loadRunIntoPanel(panelId, file) {
  if (!F.folderName || !F.element) return;
  const res = await api('GET', `/api/vlm-run-load?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(F.element)}&file=${encodeURIComponent(file)}`);
  if (res.status !== 200) { toast(res.error || 'Failed to load run', true); return; }
  const boxes = res.boxes || [];
  if (res.score) fillCmpPanel(panelId, { ...res.score, boxes: boxes.length });
  else { const p = $(panelId); if (p) p.querySelector('.cmp-empty').textContent = `${boxes.length} boxes — no annotations to score against`; }
  renderCmpImage(panelId, boxes);
  comparePanels();
}

async function renderCmpImage(panelId, boxes) {
  const panel = $(panelId); if (!panel) return;

  // Find or create mini viewer
  let viewer = panel.querySelector('.cmp-viewer');
  if (!viewer) {
    viewer = document.createElement('div'); viewer.className = 'cmp-viewer';

    const toggleRow = document.createElement('div'); toggleRow.className = 'cmp-toggle-row';
    const toggleBtn = document.createElement('button');
    toggleBtn.className = 'cmp-ann-toggle'; toggleBtn.dataset.on = '0';
    toggleBtn.textContent = 'Show annotations';
    toggleRow.append(toggleBtn); viewer.append(toggleRow);

    const stage = document.createElement('div'); stage.className = 'cmp-stage';
    stage.style.cursor = 'pointer';
    const img = document.createElement('img'); img.className = 'cmp-img'; img.alt = '';
    const svgBoxes = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svgBoxes.setAttribute('class', 'cmp-svg cmp-box-layer');
    svgBoxes.setAttribute('viewBox', '0 0 1 1');
    svgBoxes.setAttribute('preserveAspectRatio', 'none');
    const svgAnn = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svgAnn.setAttribute('class', 'cmp-svg cmp-ann-layer');
    svgAnn.setAttribute('viewBox', '0 0 1 1');
    svgAnn.setAttribute('preserveAspectRatio', 'none');
    svgAnn.style.display = 'none';
    stage.append(img, svgBoxes, svgAnn);
    viewer.append(stage);

    // Toggle via button OR clicking the image
    const doToggle = () => {
      const on = toggleBtn.dataset.on === '1';
      toggleBtn.dataset.on = on ? '0' : '1';
      toggleBtn.textContent = on ? 'Show annotations' : 'Hide annotations';
      svgAnn.style.display = on ? 'none' : '';
    };
    toggleBtn.onclick = doToggle;
    stage.onclick = doToggle;

    const bars = panel.querySelector('.cmp-bars');
    panel.insertBefore(viewer, bars);
  }

  const img    = viewer.querySelector('.cmp-img');
  const svgBox = viewer.querySelector('.cmp-box-layer');
  const svgAnn = viewer.querySelector('.cmp-ann-layer');

  // Set image
  if (F.origImageUrl) {
    img.src = F.origImageUrl;
  } else if (F.folderName && F.element) {
    const ir = await api('GET', `/api/element-image?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(F.element)}&type=original`);
    if (ir.status === 200) img.src = ir.image;
  }

  // Draw VLM boxes (confidence colors)
  svgBox.replaceChildren();
  for (const b of boxes) {
    const color = CONF_COLORS[b.confidence] || '#fff';
    svgBox.append(svgEl('rect', {
      x: b.x1, y: b.y1, width: b.x2 - b.x1, height: b.y2 - b.y1,
      fill: 'transparent', stroke: color, 'stroke-width': 1.5,
      'vector-effect': 'non-scaling-stroke',
    }));
  }

  // Draw annotation layer: verdict-marked VLM boxes + drawn circles
  // Blue  = good (confirmed TP) + missed (should have been found)
  // Orange = bad (FP / false positive)
  svgAnn.replaceChildren();
  const toR = m => ({ x1: Math.min(m.x1,m.x2), y1: Math.min(m.y1,m.y2),
                       x2: Math.max(m.x1,m.x2), y2: Math.max(m.y1,m.y2) });

  const annRect = (x1, y1, x2, y2, stroke, fillA, dash) => {
    const attrs = { x: x1, y: y1, width: x2-x1, height: y2-y1,
      fill: `rgba(${fillA})`, stroke, 'stroke-width': 2,
      'vector-effect': 'non-scaling-stroke' };
    if (dash) attrs['stroke-dasharray'] = '4 2';
    svgAnn.append(svgEl('rect', attrs));
  };

  // Verdict-marked VLM boxes from current session
  for (const b of (S.data?.boxes || [])) {
    const v = verdict(b.id);
    if (v === 'good') annRect(b.x1, b.y1, b.x2, b.y2, '#3d9ffd', '61,159,253,.18', false);
    else if (v === 'bad') annRect(b.x1, b.y1, b.x2, b.y2, '#ff7c43', '255,124,67,.18', true);
  }

  // Drawn good circles → blue solid
  for (const m of S.goodCircles) {
    const r = toR(m);
    annRect(r.x1, r.y1, r.x2, r.y2, '#3d9ffd', '61,159,253,.18', false);
  }
  // Drawn bad circles → orange solid
  for (const m of S.badCircles) {
    const r = toR(m);
    annRect(r.x1, r.y1, r.x2, r.y2, '#ff7c43', '255,124,67,.18', false);
  }
  // Missed circles → blue dashed (real particles VLM missed)
  for (const m of S.missed) {
    const r = toR(m);
    annRect(r.x1, r.y1, r.x2, r.y2, '#3d9ffd', '61,159,253,.12', true);
  }
}

function comparePanels() {
  const b = $('cmp-baseline'), m = $('cmp-memory'); if (!b || !m) return;
  b.classList.remove('better', 'worse'); m.classList.remove('better', 'worse');
  const bf1 = parseFloat(b.dataset.f1), mf1 = parseFloat(m.dataset.f1);
  if (!isNaN(bf1) && !isNaN(mf1) && bf1 !== mf1) {
    if (mf1 > bf1) { m.classList.add('better'); b.classList.add('worse'); }
    else            { b.classList.add('better'); m.classList.add('worse'); }
  }
}

async function runComparison(useMemory) {
  if (!F.folderName || !F.element) { toast('Open a folder and select an element first.', true); return; }
  const panelId = useMemory ? 'cmp-memory' : 'cmp-baseline';
  const btnId   = useMemory ? 'btn-run-with-memory' : 'btn-run-baseline-mem';
  const btn = $(btnId);
  btn.disabled = true; btn.textContent = 'Running…';
  set$('cmp-run-status', 'textContent', `Running ${useMemory ? 'with memory' : 'baseline'}…`);
  if ($('cmp-progress')) $('cmp-progress').hidden = false;
  if ($('cmp-progress-fill')) $('cmp-progress-fill').style.width = '0%';

  let pass = 0;
  const prog = setInterval(() => {
    pass = Math.min(pass + 1, 4);
    if ($('cmp-progress-fill')) $('cmp-progress-fill').style.width = `${pass / 5 * 90}%`;
    if ($('cmp-progress-label')) $('cmp-progress-label').textContent = `Pass ${pass}/5 running…`;
  }, 12000);

  const res = await api('POST', '/api/vlm-run', {
    folder_name: F.folderName, element: F.element, use_memory: useMemory,
  });

  clearInterval(prog);
  if ($('cmp-progress-fill')) $('cmp-progress-fill').style.width = '100%';
  btn.disabled = false;
  btn.textContent = useMemory ? 'Run with memory' : 'Run baseline';

  if (res.status !== 200) {
    toast(res.error || 'Run failed', true);
    set$('cmp-run-status', 'textContent', 'Failed.');
    return;
  }

  if ($('cmp-progress-label')) $('cmp-progress-label').textContent = 'Done.';
  set$('cmp-run-status', 'textContent',
    `${useMemory ? 'Memory' : 'Baseline'} done — ${res.boxes.length} boxes`
    + (res.score ? `  F1 ${res.score.f1 != null ? (res.score.f1 * 100).toFixed(1) + '%' : '—'}` : ''));

  const panel = $(panelId);
  if (res.score) {
    fillCmpPanel(panelId, { ...res.score, boxes: res.boxes.length });
    renderCmpImage(panelId, res.boxes);
    if (panel) {
      const ts = res.timestamp ? res.timestamp.replace('T',' ').replace('Z','') : '';
      panel.querySelector('.cmp-title').innerHTML =
        (useMemory ? 'With memory' : 'Baseline <span class="mut">(no memory)</span>') +
        (ts ? ` <span class="mut" style="font-size:11px">${esc(ts)}</span>` : '');
    }
  } else if (panel) {
    panel.querySelector('.cmp-empty').textContent = `${res.boxes.length} boxes — no saved annotations to score against`;
  }

  comparePanels();
  loadVlmResult(res);  // also load into Review tab
}

/* ───────────────────────── events ───────────────────────── */
function bind() {
  document.addEventListener('click', ev => {
    const a = ev.target.closest('[data-act]'); if (a && ACTIONS[a.dataset.act]) return ACTIONS[a.dataset.act]();
    const v = ev.target.closest('[data-verdict]'); if (v) return setVerdict(v.dataset.verdict);
    const s = ev.target.closest('.seg[data-ctl] button[data-v]');
    if (s) { S[s.parentNode.dataset.ctl] = s.dataset.v; if (s.parentNode.dataset.ctl === 'mode') S.draft = null; renderAll(); }
    const iv = ev.target.closest('button[data-imgview]');
    if (iv) switchImageView(iv.dataset.imgview);
    const lb = ev.target.closest('.cmp-load-btn');
    if (lb) return toggleCmpRunList(lb.dataset.panel);
    const t = ev.target.closest('.tabs button');
    if (t) {
      // Auto-save when leaving Review tab (immediate, bypass debounce)
      if (!$('tab-review').hasAttribute('hidden') && t.dataset.tab !== 'review')
        autoSave();
      document.querySelectorAll('.tabs button').forEach(b => b.setAttribute('aria-selected', b === t));
      const target = 'tab-' + t.dataset.tab;
      document.querySelectorAll('.tab').forEach(p => {
        if (p.id === target) p.removeAttribute('hidden'); else p.setAttribute('hidden', '');
      });
      if (t.dataset.tab === 'review') layoutStage();
      if (t.dataset.tab === 'compare') initCompareTab().then(() => {
        for (const elInfo of _cmpElements) {
          if (elInfo.has_baseline || elInfo.has_memory || elInfo.has_opencv)
            loadCmpPanels(elInfo.element, elInfo.tiff_name || elInfo.element);
        }
      });
      if (t.dataset.tab === 'memory') {
        updateAnnotationStatus();
        api('GET', '/api/lessons').then(applyLessons);
        if (F.folderName && F.element) {
          const bts = S.annotationRunTs ? `&baseline_ts=${encodeURIComponent(S.annotationRunTs)}` : '';
          api('GET', `/api/compare?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(F.element)}${bts}`).then(res => {
            if (res.status !== 200) return;
            if (res.baseline?.file) loadRunIntoPanel('cmp-baseline', res.baseline.file);
            if (res.memory?.file)   loadRunIntoPanel('cmp-memory',   res.memory.file);
          });
        }
      }
    }
    if (ev.target === $('modal')) $('modal').hidden = true;
  });

  // TIFF file dropdown — pick a specific TIFF to run/review
  const selTiff = $('sel-tiff-file');
  if (selTiff) selTiff.addEventListener('change', async () => {
    const stem = selTiff.value;
    const entry = F.allTiffs.find(t => t.stem === stem);
    if (entry) {
      await autoSave();
      await loadElement(entry.element, entry);
      $('sel-element').value = entry.element;
    }
  });

  $('comment').addEventListener('input', ev => {
    const id = S.sel; if (!id) return;
    if (byId(id)) { S.marks[id] = { ...(S.marks[id] || { verdict: '' }), comment: ev.target.value }; }
    else if (missById(id)) missById(id).comment = ev.target.value;
    renderList(); autoSave();
  });

  // overlay: select boxes, or draw circles in missed mode
  const svg = $('overlay');
  const pt = ev => { const r = svg.getBoundingClientRect();
    return { x: (ev.clientX - r.left) / r.width, y: (ev.clientY - r.top) / r.height }; };
  svg.addEventListener('pointerdown', ev => {
    const hit = ev.target.closest('[data-id]');
    // clicking or dragging any placed GT rect — select it and start move
    if (hit && hit.classList.contains('miss')) {
      const p = pt(ev), m = circleById(hit.dataset.id);
      select(hit.dataset.id);
      if (S.sel) S.drag = { id: hit.dataset.id, origX1: m.x1, origY1: m.y1, origX2: m.x2, origY2: m.y2, startX: p.x, startY: p.y };
      svg.setPointerCapture(ev.pointerId);
      return;
    }
    if (S.mode === 'select') {
      if (hit) select(hit.dataset.id); else { S.sel = null; renderAll(); }
      return;
    }
    // drawing mode on empty space — start draft rect
    const p = pt(ev); S.draft = { x1: p.x, y1: p.y, x2: p.x, y2: p.y }; svg.setPointerCapture(ev.pointerId); renderOverlay();
  });
  svg.addEventListener('pointermove', ev => {
    if (S.drag) {
      const p = pt(ev), m = circleById(S.drag.id);
      if (m) {
        const dx = p.x - S.drag.startX, dy = p.y - S.drag.startY;
        m.x1 = Math.max(0, Math.min(1, S.drag.origX1 + dx));
        m.y1 = Math.max(0, Math.min(1, S.drag.origY1 + dy));
        m.x2 = Math.max(0, Math.min(1, S.drag.origX2 + dx));
        m.y2 = Math.max(0, Math.min(1, S.drag.origY2 + dy));
      }
      renderOverlay(); renderDetail(); return;
    }
    if (S.draft) { const p = pt(ev); S.draft.x2 = p.x; S.draft.y2 = p.y; renderOverlay(); return; }
    const hit = ev.target.closest('[data-id]'), tip = $('tip');
    if (!hit) { tip.hidden = true; return; }
    const id = hit.dataset.id, b = byId(id), v = verdict(id), circ = circleById(id);
    const ctLabel = circ ? (circleType(id) === 'good' ? 'good box' : circleType(id) === 'bad' ? 'bad box' : 'missed box') : '';
    tip.innerHTML = b ? `<b>${esc(id)}</b> · ${esc(b.element)}${v ? ` · ${v}` : ''}<br>${px(b)}`
                      : `<b>${esc(id)}</b> · ${ctLabel}${circ?.comment ? '<br>' + esc(circ.comment) : ''}`;
    tip.hidden = false; tip.style.left = ev.clientX + 14 + 'px'; tip.style.top = ev.clientY + 14 + 'px';
  });
  svg.addEventListener('pointerleave', () => { $('tip').hidden = true; });
  svg.addEventListener('pointerup', () => {
    if (S.drag) { S.drag = null; renderAll(); return; }
    if (!S.draft) return;
    const d = S.draft; S.draft = null;
    const rw = Math.abs(d.x2 - d.x1), rh = Math.abs(d.y2 - d.y1);
    if (rw < 0.01 || rh < 0.01) { renderOverlay(); toast('Drag further to draw a box.'); return; }
    const x1 = Math.min(d.x1, d.x2), y1 = Math.min(d.y1, d.y2);
    const x2 = Math.max(d.x1, d.x2), y2 = Math.max(d.y1, d.y2);
    let m;
    if (S.mode === 'good') {
      m = { id: 'G' + S.nextGood++, x1, y1, x2, y2, comment: '' };
      S.goodCircles.push(m);
    } else if (S.mode === 'bad') {
      m = { id: 'B' + S.nextBad++, x1, y1, x2, y2, comment: '' };
      S.badCircles.push(m);
    } else {
      m = { id: 'M' + S.nextMiss++, x1, y1, x2, y2, comment: '' };
      S.missed.push(m);
    }
    select(m.id); $('comment').focus(); autoSave();
  });

  document.addEventListener('keydown', ev => {
    const typing = ['TEXTAREA', 'INPUT', 'SELECT'].includes(document.activeElement.tagName);
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 's') { ev.preventDefault(); return ACTIONS.save(); }
    if (ev.key === 'Escape') {
      if (!$('modal').hidden) return ($('modal').hidden = true);
      if (typing) return document.activeElement.blur();
      S.draft = null; if (S.mode !== 'select') S.mode = 'select'; else S.sel = null; return renderAll();
    }
    // Arrow up/down: cycle through elements (works from anywhere, not just typing)
    if (!ev.ctrlKey && !ev.metaKey && !ev.altKey && (ev.key === 'ArrowUp' || ev.key === 'ArrowDown')) {
      const sel = $('sel-element');
      if (sel && sel.options.length > 1 && document.activeElement.tagName !== 'SELECT') {
        ev.preventDefault();
        const n = sel.options.length;
        sel.selectedIndex = ev.key === 'ArrowDown'
          ? (sel.selectedIndex + 1) % n
          : (sel.selectedIndex - 1 + n) % n;
        autoSave().then(() => {
          const v = sel.value;
          const tEntry = F.allTiffs.find(t => t.stem === v);
          if (tEntry) loadElement(tEntry.element, tEntry);
          else loadElement(v);  // fallback for normal (no-dupe) folders where value === element
        });
        return;
      }
    }
    if (typing || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const k = ev.key.toLowerCase();
    const map = { n: ACTIONS.next, p: ACTIONS.prev,
      s: () => { S.mode = 'select'; renderAll(); },
      g: () => { S.mode = 'good'; renderAll(); },
      b: () => { S.mode = 'bad'; renderAll(); },
      m: () => { S.mode = 'missed'; renderAll(); },
      h: () => { S.boxes = S.boxes === 'on' ? 'off' : 'on'; renderAll(); },
      c: () => { if (S.sel) { ev.preventDefault(); $('comment').focus(); } },
      delete: deleteMiss, backspace: deleteMiss, '+': ACTIONS['zoom-in'], '=': ACTIONS['zoom-in'],
      '-': ACTIONS['zoom-out'], '0': ACTIONS['zoom-fit'], '?': ACTIONS.help };
    if (map[k]) map[k]();
  });
  window.addEventListener('resize', layoutStage);
}

/* ───────────────────────── folder / element state ───────────────────────── */
// Keyed by element name: { tiffFile, pngFile, blobsJson }
const F = {
  folderName: '',       // basename of the opened folder (used as storage key)
  files: {},            // element → { tiff: File|null, png: File|null }
  blobs: {},            // element → [{id, x1,y1,x2,y2}]  from *_all_blobs.json if present
  element: '',          // currently loaded element
  origImageUrl: null,   // cached original data URL for current element
  imageView: 'original',// 'original' | 'vlm'
  allTiffs: [],         // [{stem, element, file}] — every TIFF found in the folder
  tiffName: '',         // stem of the currently loaded TIFF (e.g. 'scan_13_Al')
  tiffDupes: false,     // true when folder has multiple TIFFs for same element
};

// TIFF filename patterns: scan_0_Fe.tiff  or  Fe.tiff  or  scan_Fe.tiff etc.
function elementFromFilename(name) {
  const m = name.match(/[_-]([A-Z][a-z]?)\.tiff?$/i) || name.match(/^([A-Z][a-z]?)\.tiff?$/i);
  return m ? m[1] : null;
}

async function handleFolderPick(files) {
  F.files = {}; F.blobs = {}; F.folderName = ''; F.allTiffs = []; F.tiffName = ''; F.tiffDupes = false;

  // Derive folder name from first file's webkitRelativePath
  if (files[0]?.webkitRelativePath) {
    F.folderName = files[0].webkitRelativePath.split('/')[0];
  }

  let blobsJson = null;
  for (const f of files) {
    const name = f.name;
    if (name.endsWith('_all_blobs.json')) { blobsJson = f; continue; }
    const el = elementFromFilename(name);
    if (!el) continue;
    if (!F.files[el]) F.files[el] = { tiff: null, png: null };
    if (name.match(/\.tiff?$/i)) {
      F.files[el].tiff = f;
      F.allTiffs.push({ stem: name.replace(/\.tiff?$/i, ''), element: el, file: f });
    } else if (name.endsWith('_original.png')) F.files[el].png = f;
    else if (name.endsWith('.png') && !F.files[el].png) F.files[el].png = f;
  }
  F.allTiffs.sort((a, b) => a.stem.localeCompare(b.stem));

  // Parse blobs JSON if present
  if (blobsJson) {
    try {
      const text = await blobsJson.text();
      const data = JSON.parse(text);
      for (const [el, elData] of Object.entries(data.elements || {})) {
        F.blobs[el] = (elData.blobs || []).map(b => ({
          id: `${el}_${b.id}`, element: el,
          x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2,
        }));
      }
    } catch (e) { console.warn('Could not parse all_blobs.json:', e); }
  }

  const elements = Object.keys(F.files).sort();
  if (!elements.length) { toast('No TIFF or PNG files found in this folder.', true); return; }

  // Populate element dropdown — one option per TIFF, labelled "El — stem" when dupes exist
  const sel = $('sel-element');
  sel.replaceChildren();
  const elCounts = {};
  for (const t of F.allTiffs) elCounts[t.element] = (elCounts[t.element] || 0) + 1;
  F.tiffDupes = Object.values(elCounts).some(n => n > 1);
  if (F.tiffDupes) {
    for (const t of F.allTiffs) sel.append(new Option(`${t.element} — ${t.stem}`, t.stem));
  } else {
    for (const el of elements) sel.append(new Option(el, el));
  }
  $('lbl-element').hidden = false;
  populateEvalElements();
  refreshCmpElements();  // reset compare tab element list when folder changes
  populateTiffDropdown();

  $('data-badge').textContent = F.folderName || 'folder';
  $('data-badge').title = `${elements.length} elements · ${blobsJson ? 'boxes loaded' : 'no detection JSON'}`;
  $('data-badge').className = 'badge live';

  // Load first TIFF explicitly so tiffName is set
  const firstTiff = F.allTiffs[0];
  if (firstTiff) await loadElement(firstTiff.element, firstTiff);
  else await loadElement(elements[0]);
}

function populateTiffDropdown() {
  const sel = $('sel-tiff-file');
  const lbl = $('lbl-tiff-file');
  if (!sel) return;
  sel.replaceChildren();
  for (const t of F.allTiffs) sel.append(new Option(t.stem + '.tiff', t.stem));
  if (lbl) lbl.hidden = !F.allTiffs.length;
  if (F.tiffName) sel.value = F.tiffName;
}

function updateFilenameDisplay() {
  const fn = $('current-filename');
  const card = $('filename-card');
  if (fn) fn.textContent = F.tiffName ? F.tiffName + '.tiff' : (F.element || '—');
  if (card) card.hidden = !F.element;
}

async function loadElement(el, tiffEntry) {
  if (!el) return;
  if (!tiffEntry && !F.files[el]) return;
  F.element = el;
  F.tiffName = tiffEntry ? tiffEntry.stem : (F.allTiffs.find(t => t.element === el)?.stem || el);
  // Sync element dropdown — value is stem in dupe-mode folders, else element name
  const selEl = $('sel-element');
  if (selEl) selEl.value = F.tiffDupes ? F.tiffName : el;
  if ($('sel-tiff-file') && F.tiffName) $('sel-tiff-file').value = F.tiffName;

  const badge = $('data-badge');
  badge.textContent = `${F.folderName} / ${F.tiffName || el}`;

  const entry = tiffEntry ? { tiff: tiffEntry.file, png: null } : F.files[el];
  let imageDataUrl = null;

  // Prefer existing PNG; fall back to TIFF→server conversion
  if (entry.png) {
    imageDataUrl = await readFileAsDataURL(entry.png);
  } else if (entry.tiff) {
    badge.textContent = 'converting…';
    const tiffB64 = await readFileAsBase64(entry.tiff);
    const res = await api('POST', '/api/convert-tiff', { data: tiffB64, element: el, folder: F.folderName, tiff_name: F.tiffName || el });
    if (res.status !== 200) { toast(res.error || 'TIFF conversion failed', true); badge.textContent = 'error'; return; }
    imageDataUrl = res.image;
    badge.textContent = `${F.folderName} / ${F.tiffName || el}`;
  }

  if (!imageDataUrl) { toast(`No image file found for ${el}`, true); return; }

  F.origImageUrl = imageDataUrl;   // store before any await so switch-back always works
  F.imageView = 'original';
  updateViewToggle();

  // Build data object matching what the rest of the app expects
  const boxes = F.blobs[el] || [];
  S.data = {
    sample: F.folderName,
    method: 'manual',
    model: 'human',
    shape: [150, 150],   // updated below once image loads
    image: imageDataUrl,
    elements: [el],
    boxes,
  };
  S.marks = {}; S.missed = []; S.goodCircles = []; S.badCircles = [];
  S.sel = null; S.nextMiss = 1; S.nextGood = 1; S.nextBad = 1;
  S.vlmRun = null;
  S.elementsOn = new Set([el]);
  // Update Run tab labels and Review filename display
  if ($('run-loaded-label')) $('run-loaded-label').textContent = `${F.folderName} / ${F.tiffName || el}`;
  if ($('run-history-label')) $('run-history-label').textContent = `for ${F.tiffName || el}`;
  updateFilenameDisplay();

  $('composite').onload = () => {
    S.data.shape = [$('composite').naturalHeight, $('composite').naturalWidth];
    renderAll(); layoutStage();
  };
  $('composite').src = imageDataUrl;

  // Try to load existing annotations for this element
  const saved = await api('GET', `/api/annotations?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}`);
  if (saved.status === 200 && saved.found) {
    // Skip if annotation belongs to a different TIFF file (old annotations with no tiff_name restore for all)
    const savedTiff = saved.tiff_name || '';
    const currentTiff = F.tiffName || el;
    if (!savedTiff || savedTiff === currentTiff) {
      const toRect = m => m.x1 !== undefined ? m : { ...m, ...m.box };
      S.missed = (saved.missed || []).map(toRect);
      S.goodCircles = (saved.good_circles || []).map(toRect);
      S.badCircles = (saved.bad_circles || []).map(toRect);
      S.nextMiss = S.missed.length + 1;
      S.nextGood = S.goodCircles.length + 1;
      S.nextBad = S.badCircles.length + 1;
      for (const item of (saved.items || [])) S.marks[item.box_id] = { verdict: item.verdict, reasons: item.reasons || [], comment: item.comment || '' };
      S.annotationRunTs = saved.score?.vlm_run || null;
      const total = S.missed.length + S.goodCircles.length + S.badCircles.length;
      if (total) toast(`Loaded ${total} saved circle(s) for ${currentTiff}.`);
    }
  }

  try { updateAnnotationStatus(); } catch(e) { toast(`updateAnnotationStatus error: ${e.message}`, true); }
  try { renderAll(); } catch(e) { toast(`renderAll error: ${e.message}`, true); }
  try { layoutStage(); } catch(e) { toast(`layoutStage error: ${e.message}`, true); }
  badge.textContent = `${F.folderName} / ${el}`;
  badge.className = 'badge live';

  const _folder = F.folderName, _el = el;
  try {
    const hist = await api('GET', `/api/vlm-runs?folder=${encodeURIComponent(_folder)}&element=${encodeURIComponent(_el)}`);
    if (F.element !== _el || F.folderName !== _folder) return;
    loadVlmRunHistory(_folder, _el, hist);
    if (hist.status === 200 && hist.runs?.length > 0) {
      const currentTiff = F.tiffName || _el;
      const matchingRun = hist.runs.find(r => !r.tiff_name || r.tiff_name === currentTiff);
      if (matchingRun) {
        const run = await api('GET', `/api/vlm-run-load?folder=${encodeURIComponent(_folder)}&element=${encodeURIComponent(_el)}&file=${encodeURIComponent(matchingRun.file)}`);
        if (F.element !== _el || F.folderName !== _folder) return;
        if (run.status === 200) { loadVlmResult(run); await restoreAnnotationForRun(run.timestamp); }
      }
    }
  } catch(e) { toast(`VLM history error: ${e.message}`, true); }
}

async function switchImageView(view) {
  if (!F.folderName || !F.element) { toast('Open a folder and select an element first.', true); return; }
  if (view === F.imageView) return;
  if (view === 'vlm') {
    const tn = F.tiffName || F.element;
    const res = await api('GET', `/api/element-image?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(F.element)}&type=vlm&tiff_name=${encodeURIComponent(tn)}`);
    if (res.status !== 200) {
      toast('VLM input image not in cache — re-open the folder to regenerate it.', true);
      return;
    }
    $('composite').src = res.image;
  } else {
    if (!F.origImageUrl) { toast('Original image not loaded.', true); return; }
    $('composite').src = F.origImageUrl;
  }
  F.imageView = view;
  updateViewToggle();
}

function updateViewToggle() {
  const tog = $('view-toggle');
  if (!tog) return;
  tog.querySelectorAll('button[data-imgview]').forEach(b =>
    b.setAttribute('aria-pressed', F.imageView === b.dataset.imgview));
}

function updateAnnotationStatus() {
  const fe = $('ann-folder'), ee = $('ann-element'), ce = $('ann-count');
  if (fe) fe.textContent = F.folderName || '—';
  if (ee) ee.textContent = F.element || '—';
  const totalC = S.goodCircles.length + S.badCircles.length + S.missed.length;
  if (ce) ce.textContent = totalC ? `${totalC} (${S.goodCircles.length}✓ ${S.badCircles.length}✗ ${S.missed.length}◯)` : '0';
  updateFilenameDisplay();
}

/* ── file reading helpers ── */
function readFileAsDataURL(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = rej;
    r.readAsDataURL(file);
  });
}
function readFileAsBase64(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => {
      // result is "data:...;base64,XXXX" — strip prefix
      res(r.result.split(',')[1]);
    };
    r.onerror = rej;
    r.readAsDataURL(file);
  });
}

/* ───────────────────────── updated annotationJSON ─────────────────────────── */
function annotationJSON() {
  return {
    folder_name: F.folderName,
    element: F.element,
    tiff_name: F.tiffName || F.element,
    sample: S.data?.sample || '',
    method: S.data?.method || 'manual',
    model: S.data?.model || 'human',
    image_shape: S.data?.shape || [150, 150],
    created: new Date().toISOString(),
    items: (S.data?.boxes || []).filter(b => S.marks[b.id]).map(b => ({
      box_id: b.id, element: b.element,
      confidence: b.confidence || null,
      box: { x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 },
      verdict: S.marks[b.id].verdict, reasons: S.marks[b.id].reasons || [], comment: S.marks[b.id].comment || '' })),
    missed:       S.missed.map(m => ({ id: m.id, element: F.element || null,
      box: { x1: Math.min(m.x1,m.x2), y1: Math.min(m.y1,m.y2), x2: Math.max(m.x1,m.x2), y2: Math.max(m.y1,m.y2) }, comment: m.comment || '' })),
    good_circles: S.goodCircles.map(m => ({ id: m.id, element: F.element || null,
      box: { x1: Math.min(m.x1,m.x2), y1: Math.min(m.y1,m.y2), x2: Math.max(m.x1,m.x2), y2: Math.max(m.y1,m.y2) }, comment: m.comment || '' })),
    bad_circles:  S.badCircles.map(m => ({ id: m.id, element: F.element || null,
      box: { x1: Math.min(m.x1,m.x2), y1: Math.min(m.y1,m.y2), x2: Math.max(m.x1,m.x2), y2: Math.max(m.y1,m.y2) }, comment: m.comment || '' })),
    score: (() => {
      const sc = computeScore();
      return { tp: sc.tp, fp: sc.fp, fn: sc.fn,
               precision: sc.precision, recall: sc.recall, f1: sc.f1,
               vlm_run: S.vlmRun?.timestamp || null, model: S.vlmRun?.model || null };
    })(),
  };
}

/* ───────────────────────── load session ───────────────────────── */
function loadSessionFromJSON(data) {
  const toRect = m => m.x1 !== undefined ? m : { ...m, ...m.box };
  S.missed      = (data.missed       || []).map(toRect);
  S.goodCircles = (data.good_circles || []).map(toRect);
  S.badCircles  = (data.bad_circles  || []).map(toRect);
  // Advance counters past existing ids so new draws don't collide
  const maxNum = (arr, prefix) => arr.reduce((mx, x) => {
    const n = parseInt((x.id || '').replace(prefix, '')); return isNaN(n) ? mx : Math.max(mx, n + 1);
  }, 1);
  S.nextMiss = maxNum(S.missed, 'M');
  S.nextGood = maxNum(S.goodCircles, 'G');
  S.nextBad  = maxNum(S.badCircles, 'B');
  S.marks = {};
  for (const item of (data.items || []))
    S.marks[item.box_id] = { verdict: item.verdict, reasons: item.reasons || [], comment: item.comment || '' };
  const total = S.missed.length + S.goodCircles.length + S.badCircles.length;
  toast(`Loaded session: ${total} circle(s), ${Object.keys(S.marks).length} verdict(s).`);
  renderAll(); updateAnnotationStatus();
}

/* ───────────────────────── evaluate tab ───────────────────────── */
function populateEvalElements() {
  const container = $('eval-element-list'); if (!container) return;
  if (!F.allTiffs.length) { container.innerHTML = '<span class="mut">Open a folder first.</span>'; return; }
  container.className = 'eval-checklist';
  container.replaceChildren();
  for (const t of F.allTiffs) {
    const label = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.value = t.stem; cb.dataset.element = t.element;
    cb.checked = true; cb.className = 'eval-checkbox';
    const dot = document.createElement('i');
    dot.style.cssText = `width:9px;height:9px;border-radius:2px;display:inline-block;background:${ELEMENT_COLORS[t.element] || '#999'}`;
    const displayName = F.tiffDupes ? `${t.element} — ${t.stem}` : t.element;
    label.append(cb, dot, document.createTextNode(' ' + displayName));
    container.append(label);
  }
}

function getSelectedEvalElements() {
  return [...document.querySelectorAll('.eval-checkbox:checked')].map(cb => ({
    stem: cb.value, element: cb.dataset.element || cb.value,
  }));
}

function ensureEvalRow(stem, el) {
  const results = $('eval-results'); if (!results) return;
  if ($(`eval-row-${stem}`)) return;
  const row = document.createElement('div'); row.id = `eval-row-${stem}`; row.className = 'eval-row';
  const color = ELEMENT_COLORS[el] || '#999';
  const label = F.tiffDupes ? `${el} — ${stem}` : el;
  row.innerHTML = `<div class="eval-row-header"><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${color};margin-right:6px"></i><b>${esc(label)}</b></div>`;
  const grid = document.createElement('div'); grid.className = 'eval-panels-grid';
  ['baseline','memory'].forEach(type => {
    const p = document.createElement('div');
    p.id = `eval-${stem}-${type}`; p.className = 'cmp-panel';
    p.innerHTML = `<div class="cmp-title" style="margin:0 0 6px">${type === 'memory' ? 'With memory' : 'Baseline'}</div>`
      + `<div class="cmp-empty mut">— loading…</div><div class="cmp-bars" hidden></div>`;
    grid.append(p);
  });
  row.append(grid); results.append(row);
}

async function fillEvalPanel(panelId, stem, el, res) {
  const emptyEl = $(panelId)?.querySelector('.cmp-empty');
  if (emptyEl) emptyEl.hidden = true;  // always clear placeholder
  if (res.score) fillCmpPanel(panelId, { ...res.score, boxes: (res.boxes || []).length });
  else { const p = $(panelId); if (p) { const b = p.querySelector('.cmp-bars'); if (b) b.hidden = false; p.querySelector('.cmp-empty').textContent = `${(res.boxes||[]).length} boxes — no annotations`; p.querySelector('.cmp-empty').hidden = false; } }
  const imgRes = await api('GET', `/api/element-image?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&type=original&tiff_name=${encodeURIComponent(stem)}`);
  const panel = $(panelId); if (!panel) return;
  let viewer = panel.querySelector('.cmp-viewer');
  if (!viewer) {
    viewer = document.createElement('div'); viewer.className = 'cmp-viewer';
    const stage = document.createElement('div'); stage.className = 'cmp-stage';
    const img = document.createElement('img'); img.className = 'cmp-img'; img.alt = '';
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'cmp-svg'); svg.setAttribute('viewBox', '0 0 1 1');
    svg.setAttribute('preserveAspectRatio', 'none');
    stage.append(img, svg); viewer.append(stage);
    panel.insertBefore(viewer, panel.querySelector('.cmp-bars'));
  }
  if (imgRes.status === 200) viewer.querySelector('.cmp-img').src = imgRes.image;
  const svg = viewer.querySelector('.cmp-svg'); svg.replaceChildren();
  for (const b of (res.boxes || [])) {
    svg.append(svgEl('rect', { x: b.x1, y: b.y1, width: b.x2-b.x1, height: b.y2-b.y1,
      fill: 'transparent', stroke: CONF_COLORS[b.confidence] || '#fff',
      'stroke-width': 1.5, 'vector-effect': 'non-scaling-stroke' }));
  }
}

async function loadEvaluatePrevious() {
  if (!F.folderName) { toast('Open a folder first.', true); return; }
  const selected = getSelectedEvalElements();
  if (!selected.length) { toast('Select at least one element.', true); return; }

  const btn = $('btn-load-evaluate');
  btn.disabled = true; btn.textContent = 'Loading…';
  $('eval-results').replaceChildren();
  $('eval-progress').hidden = false;
  $('eval-progress-fill').style.width = '0%';

  let done = 0;
  try {
    for (const {stem, element: el} of selected) {
      $('eval-progress-label').textContent = `${stem} — finding runs…`;
      $('eval-status').textContent = `${stem}`;

      const cmp = await api('GET',
        `/api/compare?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&tiff_name=${encodeURIComponent(stem)}`);
      if (cmp.status !== 200) continue;

      ensureEvalRow(stem, el);

      if (cmp.baseline?.file) {
        const r = await api('GET',
          `/api/vlm-run-load?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&file=${encodeURIComponent(cmp.baseline.file)}`);
        if (r.status === 200) await fillEvalPanel(`eval-${stem}-baseline`, stem, el, r);
        else { const p = $(`eval-${stem}-baseline`); if (p) p.querySelector('.cmp-empty').textContent = 'No baseline run found'; }
      } else { const p = $(`eval-${stem}-baseline`); if (p) p.querySelector('.cmp-empty').textContent = 'No baseline run found'; }

      if (cmp.memory?.file) {
        const r = await api('GET',
          `/api/vlm-run-load?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&file=${encodeURIComponent(cmp.memory.file)}`);
        if (r.status === 200) await fillEvalPanel(`eval-${stem}-memory`, stem, el, r);
        else { const p = $(`eval-${stem}-memory`); if (p) p.querySelector('.cmp-empty').textContent = 'No memory run found'; }
      } else { const p = $(`eval-${stem}-memory`); if (p) p.querySelector('.cmp-empty').textContent = 'No memory run found'; }

      // Highlight better F1
      const bp = $(`eval-${stem}-baseline`), mp = $(`eval-${stem}-memory`);
      if (bp && mp) {
        const bf1 = parseFloat(bp.dataset.f1), mf1 = parseFloat(mp.dataset.f1);
        bp.classList.remove('better','worse'); mp.classList.remove('better','worse');
        if (!isNaN(bf1) && !isNaN(mf1) && bf1 !== mf1) {
          if (mf1 > bf1) { mp.classList.add('better'); bp.classList.add('worse'); }
          else            { bp.classList.add('better'); mp.classList.add('worse'); }
        }
      }

      done++;
      $('eval-progress-fill').style.width = `${done / selected.length * 100}%`;
    }
  } catch(e) {
    console.error('[load-evaluate]', e);
  } finally {
    btn.disabled = false; btn.textContent = 'Load previous';
    $('eval-status').textContent = '';
  }
  $('eval-progress-label').textContent = `Loaded ${done} element(s).`;
}

async function runEvaluate() {
  if (!F.folderName) { toast('Open a folder first.', true); return; }
  const selected = getSelectedEvalElements();
  if (!selected.length) { toast('Select at least one element.', true); return; }

  const btn = $('btn-run-evaluate');
  btn.disabled = true; btn.textContent = 'Running…';
  $('eval-results').replaceChildren();
  $('eval-progress').hidden = false;
  $('eval-progress-fill').style.width = '0%';

  const total = selected.length * 2; let done = 0;
  const prog = (label) => {
    done++;
    $('eval-progress-fill').style.width = `${done / total * 100}%`;
    $('eval-progress-label').textContent = label;
    $('eval-status').textContent = `${done}/${total} passes`;
  };

  try { for (const {stem, element: el} of selected) {
    // Ensure TIFF is in server cache
    const tiffEntry = F.allTiffs.find(t => t.stem === stem);
    if (tiffEntry?.file) {
      $('eval-progress-label').textContent = `${stem} — converting TIFF…`;
      const b64 = await readFileAsBase64(tiffEntry.file);
      await api('POST', '/api/convert-tiff', { data: b64, element: el, folder: F.folderName, tiff_name: stem });
    }

    ensureEvalRow(stem, el);

    // Baseline
    $('eval-progress-label').textContent = `${stem} — baseline (5 passes)…`;
    const baseRes = await api('POST', '/api/vlm-run', { folder_name: F.folderName, element: el, use_memory: false, tiff_name: stem });
    if (baseRes.status === 200) { await fillEvalPanel(`eval-${stem}-baseline`, stem, el, baseRes); }
    else { const p = $(`eval-${stem}-baseline`); if (p) p.querySelector('.cmp-empty').textContent = baseRes.error || 'Failed'; }
    prog(`${stem} baseline — ${(baseRes.boxes||[]).length} boxes`);

    // Memory
    $('eval-progress-label').textContent = `${stem} — with memory (5 passes)…`;
    const memRes = await api('POST', '/api/vlm-run', { folder_name: F.folderName, element: el, use_memory: true, tiff_name: stem });
    if (memRes.status === 200) { await fillEvalPanel(`eval-${stem}-memory`, stem, el, memRes); }
    else { const p = $(`eval-${stem}-memory`); if (p) p.querySelector('.cmp-empty').textContent = memRes.error || 'Failed'; }
    prog(`${stem} memory — ${(memRes.boxes||[]).length} boxes`);

    // Highlight better F1
    const bp = $(`eval-${stem}-baseline`), mp = $(`eval-${stem}-memory`);
    if (bp && mp) {
      const bf1 = parseFloat(bp.dataset.f1), mf1 = parseFloat(mp.dataset.f1);
      bp.classList.remove('better','worse'); mp.classList.remove('better','worse');
      if (!isNaN(bf1) && !isNaN(mf1) && bf1 !== mf1) {
        if (mf1 > bf1) { mp.classList.add('better'); bp.classList.add('worse'); }
        else            { bp.classList.add('better'); mp.classList.add('worse'); }
      }
    }
  }

  } catch(e) { console.error('[evaluate]', e); } finally {
    btn.disabled = false; btn.textContent = 'Run selected';
    $('eval-status').textContent = '';
  }
  $('eval-progress-label').textContent = `Done — ${selected.length} element(s) evaluated.`;
  toast(`Evaluate complete: ${selected.length} element(s).`);
}

/* ───────────────────────── start ───────────────────────── */
async function init() {
  S.data = makeDemo();
  S.elementsOn = new Set(S.data.elements);
  $('composite').src = S.data.image;
  bind(); layoutStage(); renderAll();

  $('folder-input').addEventListener('change', e => {
    const files = Array.from(e.target.files);
    if (files.length) handleFolderPick(files);
    e.target.value = '';
  });

  $('sel-element').addEventListener('change', async e => {
    if (e.target.value) { await autoSave(); loadElement(e.target.value); }
  });

  $('load-session-input').addEventListener('change', async e => {
    const f = e.target.files[0]; if (!f) return;
    e.target.value = '';
    let data;
    try {
      data = JSON.parse(await f.text());
    } catch (err) { toast(`Invalid JSON: ${err.message}`, true); return; }
    try {
      loadSessionFromJSON(data);
    } catch (err) { console.error('[load-session]', err); toast(`Load failed: ${err.message}`, true); }
  });

  const bwm = $('btn-run-with-memory');
  const bbl = $('btn-run-baseline-mem');
  if (bwm) bwm.addEventListener('click', () => runComparison(true));
  if (bbl) bbl.addEventListener('click', () => runComparison(false));

  const bev = $('btn-run-evaluate');
  if (bev) bev.addEventListener('click', runEvaluate);
  const blv = $('btn-load-evaluate');
  if (blv) blv.addEventListener('click', loadEvaluatePrevious);
  const bsa = $('eval-sel-all');
  if (bsa) bsa.addEventListener('click', () => document.querySelectorAll('.eval-checkbox').forEach(cb => cb.checked = true));
  const bsn = $('eval-sel-none');
  if (bsn) bsn.addEventListener('click', () => document.querySelectorAll('.eval-checkbox').forEach(cb => cb.checked = false));

  // Load prompts into Run tab
  api('GET', '/api/vlm-prompts').then(res => {
    if (res.status === 200) {
      $('prompt-overview-text').textContent = res.overview;
      $('prompt-quadrant-text').textContent = res.quadrant;
    } else {
      const msg = res.status === 0 ? '(server not running)' : res.status === 404 ? '(restart server to load)' : `(error ${res.status})`;
      $('prompt-overview-text').textContent = msg;
      $('prompt-quadrant-text').textContent = msg;
    }
  });

  // Compare tab wiring
  $('btn-cfg-save').addEventListener('click', saveCmpConfig);
  $('btn-cfg-reset').addEventListener('click', resetCmpConfig);
  $('btn-cmp-run-all').addEventListener('click', runAllOpencv);
  $('btn-cmp-export').addEventListener('click', exportCompare);
}
init();

/* ══════════════════════════════════════════════════════════════════
   COMPARE TAB
══════════════════════════════════════════════════════════════════ */

// Called when the Compare tab becomes visible
async function initCompareTab() {
  await loadCmpConfig();
  await refreshCmpElements();
}

// ── OpenCV config ─────────────────────────────────────────────────────────────

async function loadCmpConfig() {
  const res = await api('GET', '/api/opencv-config');
  if (res.status !== 200) { toast('Could not load OpenCV config', true); return; }
  $('cmp-cfg-textarea').value = JSON.stringify(res.config, null, 2);
  $('cmp-cfg-path').textContent = res.path || '';
  $('cmp-cfg-status').textContent = '';
}

async function saveCmpConfig() {
  let cfg;
  try { cfg = JSON.parse($('cmp-cfg-textarea').value); }
  catch (e) { toast('Invalid JSON — fix the config first', true); return; }
  const res = await api('POST', '/api/opencv-config-save', { config: cfg });
  if (res.status === 200) {
    toast('Config saved');
    $('cmp-cfg-status').textContent = 'saved ✓';
    setTimeout(() => $('cmp-cfg-status').textContent = '', 2500);
  } else toast(res.error || 'Save failed', true);
}

async function resetCmpConfig() {
  if (!confirm('Reset OpenCV config to built-in defaults?')) return;
  const res = await api('POST', '/api/opencv-config-reset', {});
  if (res.status === 200) {
    $('cmp-cfg-textarea').value = JSON.stringify(res.config, null, 2);
    toast('Config reset to defaults');
  } else toast(res.error || 'Reset failed', true);
}

// ── Element grid ──────────────────────────────────────────────────────────────

let _cmpElements = [];   // [{element, has_baseline, has_memory, has_opencv, has_cache}]

async function refreshCmpElements() {
  if (!F.folderName) {
    $('cmp-no-folder').hidden = false;
    $('cmp-elements').replaceChildren();
    $('cmp-export-card').hidden = true;
    return;
  }
  const res = await api('GET', `/api/compare-elements?folder=${encodeURIComponent(F.folderName)}`);
  if (res.status !== 200) { toast('Could not list elements', true); return; }
  _cmpElements = res.elements || [];

  $('cmp-no-folder').hidden = _cmpElements.length > 0;
  $('cmp-export-card').hidden = _cmpElements.length === 0;

  const container = $('cmp-elements');
  container.replaceChildren();
  for (const elInfo of _cmpElements) {
    container.appendChild(buildCmpElementCard(elInfo));
  }
}

function buildCmpElementCard(elInfo) {
  const el = elInfo.element;
  const tn = elInfo.tiff_name || el;
  const color = ELEMENT_COLORS[el] || '#888';
  const label = F.tiffDupes ? `${el} — ${tn}` : el;

  const card = document.createElement('section');
  card.className = 'card';
  card.id = `cmp-el-${tn}`;
  card.innerHTML = `
<div style="display:flex;align-items:center;gap:8px;margin-bottom:10px">
  <i style="display:inline-block;width:11px;height:11px;border-radius:50%;background:${color}"></i>
  <h3 style="margin:0">${esc(label)}</h3>
  <span class="cmp-ocv-status mut" style="margin-left:auto;font-size:12px"></span>
</div>
<div class="cmp-col-grid" style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px">
  ${cmpPanel('OpenCV Default',    tn, 'opencv',         elInfo.has_opencv)}
  ${cmpPanel('OpenCV + Dilation', tn, 'opencv_dilated', elInfo.has_opencv_dilated)}
  ${cmpPanel('VLM Baseline',      tn, 'baseline',       elInfo.has_baseline)}
  ${cmpPanel('VLM + Memory',      tn, 'memory',         elInfo.has_memory)}
</div>`;

  return card;
}

function cmpPanel(title, el, type, hasData) {
  return `
<div class="cmp-panel-wrap">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
    <span style="font-weight:700;font-size:12.5px">${title}</span>
    <span class="cmp-count-${type}-${el} mut" style="font-size:11.5px;font-family:monospace">
      ${hasData ? '(loading…)' : '—'}
    </span>
  </div>
  <div class="cmp-img-wrap" id="cmp-${type}-${el}"
       style="position:relative;aspect-ratio:1;background:#111;border-radius:3px;overflow:hidden">
    ${hasData
      ? '<div class="mut" style="display:flex;align-items:center;justify-content:center;height:100%;font-size:11px">loading…</div>'
      : `<div class="mut" style="display:flex;align-items:center;justify-content:center;height:100%;font-size:11px">${type === 'opencv' ? 'click Run OpenCV' : 'no run yet'}</div>`
    }
  </div>
</div>`;
}

// Load all panel images for an element/tiff combo
async function loadCmpPanels(el, tn = el, forceOpencv = false) {
  const tnParam = `&tiff_name=${encodeURIComponent(tn)}`;
  const [imgVlmRes, imgNativeRes, ocvRes, ocvdRes] = await Promise.all([
    api('GET', `/api/element-image?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&type=vlm${tnParam}`),
    api('GET', `/api/element-image?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&type=original${tnParam}`),
    api('GET', `/api/opencv-detect?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}${tnParam}${forceOpencv ? '&force=1' : ''}`),
    api('GET', `/api/opencv-detect-dilated?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}${tnParam}${forceOpencv ? '&force=1' : '&force=1'}`),
  ]);
  const imgSrc    = imgVlmRes.status    === 200 ? imgVlmRes.image    : null;
  const imgNative = imgNativeRes.status === 200 ? imgNativeRes.image : imgSrc;
  const ocvBoxes  = ocvRes.status  === 200 ? ocvRes.boxes  : [];
  const ocvdBoxes = ocvdRes.status === 200 ? ocvdRes.boxes : [];

  // Load baseline + memory runs filtered by tiff_name
  const baseRes = await api('GET', `/api/vlm-runs?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}`);
  const memRes  = await api('GET', `/api/vlm-runs-memory?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}`);

  const baseRun = baseRes.status === 200 ? (baseRes.runs || []).find(r => !r.tiff_name || r.tiff_name === tn) : null;
  const memRun  = memRes.status  === 200 ? (memRes.runs  || []).find(r => !r.tiff_name || r.tiff_name === tn) : null;

  let baseBoxes = [], memBoxes = [];
  if (baseRun?.file) {
    const r = await api('GET', `/api/vlm-run-load?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&file=${encodeURIComponent(baseRun.file)}`);
    if (r.status === 200) baseBoxes = r.boxes || [];
  }
  if (memRun?.file) {
    const r = await api('GET', `/api/vlm-run-load?folder=${encodeURIComponent(F.folderName)}&element=${encodeURIComponent(el)}&file=${encodeURIComponent(memRun.file)}`);
    if (r.status === 200) memBoxes = r.boxes || [];
  }

  renderCmpPanel(`cmp-opencv-${tn}`,         `cmp-count-opencv-${tn}`,         imgSrc,    ocvBoxes,  '#ffd200');
  renderCmpPanel(`cmp-opencv_dilated-${tn}`, `cmp-count-opencv_dilated-${tn}`, imgNative, ocvdBoxes, '#ffd200');
  renderCmpPanel(`cmp-baseline-${tn}`,       `cmp-count-baseline-${tn}`,       imgSrc,    baseBoxes, '#ffd200');
  renderCmpPanel(`cmp-memory-${tn}`,         `cmp-count-memory-${tn}`,         imgSrc,    memBoxes,  '#ffd200');
}

function renderCmpPanel(wrapId, countId, imgSrc, boxes, color) {
  const wrap = $(wrapId);
  if (!wrap) return;
  const countEl = document.querySelector(`.${countId}`) || document.getElementById(countId);

  const svgNS = 'http://www.w3.org/2000/svg';
  wrap.replaceChildren();

  if (imgSrc) {
    const img = document.createElement('img');
    img.src = imgSrc;
    img.style.cssText = 'width:100%;height:100%;object-fit:cover;display:block;image-rendering:pixelated';
    wrap.appendChild(img);
  } else {
    const ph = document.createElement('div');
    ph.className = 'mut';
    ph.style.cssText = 'display:flex;align-items:center;justify-content:center;height:100%;font-size:11px';
    ph.textContent = 'no image cached';
    wrap.appendChild(ph);
  }

  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 1 1');
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.style.cssText = 'position:absolute;inset:0;width:100%;height:100%';
  for (const b of boxes) {
    const r = document.createElementNS(svgNS, 'rect');
    r.setAttribute('x', b.x1); r.setAttribute('y', b.y1);
    r.setAttribute('width', b.x2 - b.x1); r.setAttribute('height', b.y2 - b.y1);
    r.setAttribute('style', `fill:none;stroke:${color};stroke-width:2px;vector-effect:non-scaling-stroke`);
    svg.appendChild(r);
  }
  wrap.appendChild(svg);

  if (countEl) countEl.textContent = `${boxes.length} boxes`;
}

async function runOpencvForElement(elInfo) {
  const tn = elInfo.tiff_name || elInfo.element;
  const card = $(`cmp-el-${tn}`);
  const statusEl = card?.querySelector('.cmp-ocv-status');
  if (statusEl) statusEl.textContent = 'running…';
  await loadCmpPanels(elInfo.element, tn, true);
  if (statusEl) statusEl.textContent = '';
}

async function runAllOpencv() {
  if (!F.folderName || !_cmpElements.length) {
    toast('Open a folder first', true); return;
  }
  const btn = $('btn-cmp-run-all');
  btn.disabled = true;
  btn.textContent = 'Running…';

  for (const elInfo of _cmpElements) {
    const tn = elInfo.tiff_name || elInfo.element;
    const statusEl = $(`cmp-el-${tn}`)?.querySelector('.cmp-ocv-status');
    if (statusEl) statusEl.textContent = '…';
    await runOpencvForElement(elInfo);
    if (statusEl) statusEl.textContent = '';
  }

  btn.disabled = false;
  btn.textContent = 'Run OpenCV (all elements)';
  toast('OpenCV done for all elements');
}

// ── Export ────────────────────────────────────────────────────────────────────

async function exportCompare() {
  if (!F.folderName || !_cmpElements.length) {
    toast('No elements loaded — open a folder first', true); return;
  }
  const btn = $('btn-cmp-export');
  const statusEl = $('cmp-export-status');
  const linkEl   = $('cmp-export-link');
  btn.disabled = true;
  statusEl.textContent = 'exporting…';
  linkEl.hidden = true;

  const elements  = _cmpElements.map(e => e.element);
  const tiffNames = _cmpElements.map(e => e.tiff_name || e.element);
  const label     = $('cmp-export-label').value.trim();
  const res = await api('POST', '/api/export-compare', { folder_name: F.folderName, elements, tiff_names: tiffNames, label });

  btn.disabled = false;
  if (res.status === 200) {
    statusEl.textContent = 'done ✓';
    toast('Benchmark exported');
    linkEl.hidden = false;
    linkEl.innerHTML = `Saved to: <code style="font-family:monospace">${esc(res.path)}</code>
      &nbsp;—&nbsp; view it at <a href="../../../benchmarks/runs/index.html" target="_blank">benchmark runs index</a>`;
    setTimeout(() => statusEl.textContent = '', 3000);
  } else {
    statusEl.textContent = 'failed';
    toast(res.error || 'Export failed', true);
  }
}
