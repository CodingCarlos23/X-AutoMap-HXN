/* VLM feedback tool — review UI.
 *
 * Works fully in the browser on built-in DEMO data. Everything that needs the server (loading real runs, saving,
 * distilling lessons, scoring) goes through api() to the stub routes in ../server.py, which answer 501 for now.
 *
 * Coordinates are fractions of the image (0–1, top-left origin), same as the benchmark JSON.
 */
'use strict';

const $ = id => document.getElementById(id);
const ELEMENT_COLORS = { Fe: '#ff5a4d', Ca: '#46d96b', S: '#4da3ff', Ti: '#ffd84d', K: '#d36bff', Si: '#4de3e3' };
const BAD_REASONS = ['noise / nothing there', 'two particles merged', 'too big', 'too small', 'misplaced', 'duplicate'];
const ZOOMS = [1, 1.5, 2, 3, 4];

const S = {
  data: null,              // {sample, method, model, shape:[h,w], image, elements:[], boxes:[{id, element, x1,y1,x2,y2}]}
  marks: {},               // box id → {verdict:'good'|'bad', reasons:[], comment}
  missed: [],              // [{id:'M1', cx, cy, r, comment}]
  sel: null,               // selected box id or missed id
  mode: 'select',          // 'select' | 'missed'
  boxes: 'on',
  list: 'all',
  zoom: 0,                 // index into ZOOMS; 0 = fit
  elementsOn: new Set(),
  nextMiss: 1,
  draft: null,             // circle being drawn
  drag: null,              // circle being moved: { id, origCx, origCy, startX, startY }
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
const missById = id => S.missed.find(m => m.id === id);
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
    const r = svgEl('rect', { x: b.x1, y: b.y1, width: b.x2 - b.x1, height: b.y2 - b.y1, 'data-id': b.id,
                              class: `box ${v} ${S.sel === b.id ? 'sel' : ''}`, stroke: ELEMENT_COLORS[b.element] || '#fff' });
    svg.append(r);
    if (v) svg.append(svgEl('rect', { x: b.x1 - pad, y: b.y1 - pad, width: b.x2 - b.x1 + 2 * pad,
                                      height: b.y2 - b.y1 + 2 * pad, class: `ring ${v}` }));
  }
  for (const m of S.missed)
    svg.append(svgEl('circle', { cx: m.cx, cy: m.cy, r: m.r, 'data-id': m.id,
      class: `miss ${S.sel === m.id ? 'sel' : ''} ${S.drag && S.drag.id === m.id ? 'dragging' : ''}` }));
  if (S.draft) svg.append(svgEl('circle', { cx: S.draft.cx, cy: S.draft.cy, r: S.draft.r, class: 'draft' }));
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
  const n = S.data.boxes.length, vs = Object.values(S.marks).map(m => m.verdict).filter(Boolean);
  const good = vs.filter(v => v === 'good').length, bad = vs.filter(v => v === 'bad').length;
  $('progress-fill').style.width = `${n ? (good + bad) / n * 100 : 0}%`;
  $('stats').innerHTML = `<div><b>${good + bad}/${n}</b><span>reviewed</span></div>
    <div class="s-good"><b>${good}</b><span>good</span></div><div class="s-bad"><b>${bad}</b><span>bad</span></div>
    <div class="s-miss"><b>${S.missed.length}</b><span>missed</span></div>`;
}

function renderDetail() {
  const id = S.sel, b = id && byId(id), m = id && missById(id);
  $('detail-id').textContent = id || '—';
  $('detail-actions').hidden = !(b || m);
  if (!b && !m) {
    $('detail-body').innerHTML = 'Click a box on the image, or press <kbd>N</kbd> for the next unreviewed box.';
    $('detail-body').className = 'mut'; return;
  }
  $('detail-body').className = '';
  const mk = S.marks[id] || {};
  if (b) {
    $('detail-body').innerHTML = `<div class="kv"><span>Element</span><span><i style="display:inline-block;width:9px;height:9px;border-radius:2px;
      background:${ELEMENT_COLORS[b.element]}"></i> ${esc(b.element)}</span><span>Location</span><span>${px(b)}</span>
      <span>Source</span><span>${esc(S.data.model)} · ${esc(S.data.method)}</span></div>`;
  } else {
    const [h, w] = S.data.shape;
    $('detail-body').innerHTML = `<div class="kv"><span>Type</span><span style="color:var(--miss);font-weight:600">Missed particle</span>
      <span>Centre</span><span>x ${Math.round(m.cx * w)}, y ${Math.round(m.cy * h)} px · r ${Math.round(m.r * w)} px</span></div>`;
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
    ...S.missed.map(m => ({ id: m.id, el: null, st: 'missed', note: m.comment })),
  ].filter(x => S.list === 'all' || x.st === S.list);
  if (!items.length) { ul.innerHTML = '<li class="mut">Nothing here.</li>'; return; }
  for (const x of items) {
    const li = document.createElement('li'); li.className = S.sel === x.id ? 'sel' : '';
    const sym = { good: '✓', bad: '✗', missed: '◯', todo: '·' }[x.st];
    li.innerHTML = `<span class="st ${x.st}">${sym}</span>` +
      (x.el ? `<i class="el" style="background:${ELEMENT_COLORS[x.el]}"></i>` : '<i class="el" style="background:var(--miss)"></i>') +
      `<b>${esc(x.id)}</b><span class="note">${esc(x.note || (x.el || 'missed particle'))}</span>`;
    li.onclick = () => select(x.id, true);
    ul.append(li);
  }
}

function renderControls() {
  document.querySelectorAll('.seg[data-ctl] button[data-v]').forEach(b =>
    b.setAttribute('aria-pressed', S[b.parentNode.dataset.ctl] === b.dataset.v));
  $('tab-review').classList.toggle('mode-missed', S.mode === 'missed');
  $('mode-hint').innerHTML = S.mode === 'missed'
    ? 'Circle mode: drag on a particle the VLM missed to place a circle. Drag an existing circle to move it. <kbd>Esc</kbd> or <kbd>S</kbd> to go back.'
    : 'Select mode: click a box. Drag a placed circle to move it. <kbd>G</kbd> good · <kbd>B</kbd> bad · <kbd>N</kbd>/<kbd>P</kbd> next / previous · <kbd>?</kbd> shortcuts.';
  $('zoom-label').textContent = S.zoom ? `${ZOOMS[S.zoom]}×` : 'Fit';
}

function layoutStage() {
  const sc = $('stage-scroll'), st = $('stage');
  const fit = Math.max(200, Math.min(sc.clientWidth, sc.clientHeight) - 24);
  const size = fit * (S.zoom ? ZOOMS[S.zoom] : 1);
  st.style.width = st.style.height = `${size}px`;
}

function renderAll() { renderOverlay(); renderChips(); renderStats(); renderDetail(); renderList(); renderControls(); }

/* ───────────────────────── actions ───────────────────────── */
function select(id, scroll) {
  S.sel = id; renderAll();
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
  if (v === 'good') step(1, true); else renderAll();
}
function deleteMiss() {
  const i = S.missed.findIndex(m => m.id === S.sel);
  if (i >= 0) { S.missed.splice(i, 1); S.sel = null; renderAll(); }
}

function annotationJSON() {
  return {
    sample: S.data.sample, method: S.data.method, model: S.data.model, image_shape: S.data.shape,
    created: new Date().toISOString(),
    items: S.data.boxes.filter(b => S.marks[b.id]).map(b => ({
      box_id: b.id, element: b.element, box: { x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 },
      verdict: S.marks[b.id].verdict, reasons: S.marks[b.id].reasons || [], comment: S.marks[b.id].comment || '' })),
    missed: S.missed.map(m => ({ id: m.id, circle: { cx: m.cx, cy: m.cy, r: m.r },
      box: { x1: m.cx - m.r, y1: m.cy - m.r, x2: m.cx + m.r, y2: m.cy + m.r }, comment: m.comment || '' })),
  };
}

function modal(title, html) { $('modal-title').textContent = title; $('modal-body').innerHTML = html; $('modal').hidden = false; }
const SHORTCUTS = [['S', 'Select mode'], ['M', 'Circle-missed mode'], ['G', 'Mark selected box good (and go to next)'],
  ['B', 'Mark selected box bad'], ['C', 'Focus the comment box'], ['N / P', 'Next unreviewed / previous box'],
  ['Del', 'Delete selected circle'], ['Esc', 'Deselect / leave circle mode'], ['+ / − / 0', 'Zoom in / out / fit'],
  ['H', 'Boxes on / off'], ['Ctrl+S', 'Save session'], ['?', 'This help']];

const ACTIONS = {
  'zoom-in': () => { S.zoom = Math.min(ZOOMS.length - 1, S.zoom + 1); layoutStage(); renderControls(); },
  'zoom-out': () => { S.zoom = Math.max(0, S.zoom - 1); layoutStage(); renderControls(); },
  'zoom-fit': () => { S.zoom = 0; layoutStage(); renderControls(); },
  next: () => step(1, true), prev: () => step(-1, false),
  'delete-miss': deleteMiss,
  save: async () => report(await api('POST', '/api/annotations', annotationJSON()), 'Saved.'),
  preview: () => modal('annotations.json (what Save will write)', `<pre>${esc(JSON.stringify(annotationJSON(), null, 2))}</pre>`),
  help: () => modal('Keyboard shortcuts', '<table>' + SHORTCUTS.map(([k, d]) =>
    `<tr><td>${k.split(' / ').map(x => `<kbd>${esc(x)}</kbd>`).join(' / ')}</td><td>${esc(d)}</td></tr>`).join('') + '</table>'),
  'modal-close': () => { $('modal').hidden = true; },
  distill: async () => report(await api('POST', '/api/lessons/distill', {}), 'Lessons updated.'),
  'lessons-reload': async () => report(await api('GET', '/api/lessons'), 'Reloaded.'),
  evaluate: async () => report(await api('POST', '/api/evaluate', {}), 'Scored.'),
};

/* ───────────────────────── events ───────────────────────── */
function bind() {
  document.addEventListener('click', ev => {
    const a = ev.target.closest('[data-act]'); if (a && ACTIONS[a.dataset.act]) return ACTIONS[a.dataset.act]();
    const v = ev.target.closest('[data-verdict]'); if (v) return setVerdict(v.dataset.verdict);
    const s = ev.target.closest('.seg[data-ctl] button[data-v]');
    if (s) { S[s.parentNode.dataset.ctl] = s.dataset.v; if (s.parentNode.dataset.ctl === 'mode') S.draft = null; renderAll(); }
    const t = ev.target.closest('.tabs button');
    if (t) {
      document.querySelectorAll('.tabs button').forEach(b => b.setAttribute('aria-selected', b === t));
      document.querySelectorAll('.tab').forEach(p => p.hidden = p.id !== 'tab-' + t.dataset.tab);
      if (t.dataset.tab === 'review') layoutStage();
    }
    if (ev.target === $('modal')) $('modal').hidden = true;
  });

  $('comment').addEventListener('input', ev => {
    const id = S.sel; if (!id) return;
    if (byId(id)) { S.marks[id] = { ...(S.marks[id] || { verdict: '' }), comment: ev.target.value }; }
    else if (missById(id)) missById(id).comment = ev.target.value;
    renderList();
  });

  // overlay: select boxes, or draw circles in missed mode
  const svg = $('overlay');
  const pt = ev => { const r = svg.getBoundingClientRect();
    return { x: (ev.clientX - r.left) / r.width, y: (ev.clientY - r.top) / r.height }; };
  svg.addEventListener('pointerdown', ev => {
    const hit = ev.target.closest('[data-id]');
    // clicking or dragging a placed circle — select it and start move
    if (hit && hit.classList.contains('miss')) {
      const p = pt(ev), m = missById(hit.dataset.id);
      select(hit.dataset.id);
      S.drag = { id: hit.dataset.id, origCx: m.cx, origCy: m.cy, startX: p.x, startY: p.y };
      svg.setPointerCapture(ev.pointerId);
      return;
    }
    if (S.mode === 'select') {
      if (hit) select(hit.dataset.id); else { S.sel = null; renderAll(); }
      return;
    }
    // missed mode on empty space — draw new circle
    const p = pt(ev); S.draft = { cx: p.x, cy: p.y, r: 0 }; svg.setPointerCapture(ev.pointerId); renderOverlay();
  });
  svg.addEventListener('pointermove', ev => {
    if (S.drag) {
      const p = pt(ev), m = missById(S.drag.id);
      if (m) {
        m.cx = Math.max(m.r, Math.min(1 - m.r, S.drag.origCx + (p.x - S.drag.startX)));
        m.cy = Math.max(m.r, Math.min(1 - m.r, S.drag.origCy + (p.y - S.drag.startY)));
      }
      renderOverlay(); renderDetail(); return;
    }
    if (S.draft) { const p = pt(ev); S.draft.r = Math.hypot(p.x - S.draft.cx, p.y - S.draft.cy); renderOverlay(); return; }
    const hit = ev.target.closest('[data-id]'), tip = $('tip');
    if (!hit) { tip.hidden = true; return; }
    const id = hit.dataset.id, b = byId(id), v = verdict(id);
    tip.innerHTML = b ? `<b>${esc(id)}</b> · ${esc(b.element)}${v ? ` · ${v}` : ''}<br>${px(b)}`
                      : `<b>${esc(id)}</b> · missed particle${missById(id).comment ? '<br>' + esc(missById(id).comment) : ''}`;
    tip.hidden = false; tip.style.left = ev.clientX + 14 + 'px'; tip.style.top = ev.clientY + 14 + 'px';
  });
  svg.addEventListener('pointerleave', () => { $('tip').hidden = true; });
  svg.addEventListener('pointerup', () => {
    if (S.drag) { S.drag = null; renderAll(); return; }
    if (!S.draft) return;
    const d = S.draft; S.draft = null;
    if (d.r < 0.008) { renderOverlay(); toast('Drag a little further to draw a circle.'); return; }
    const m = { id: 'M' + S.nextMiss++, cx: d.cx, cy: d.cy, r: d.r, comment: '' };
    S.missed.push(m); select(m.id); $('comment').focus();
  });

  document.addEventListener('keydown', ev => {
    const typing = ['TEXTAREA', 'INPUT', 'SELECT'].includes(document.activeElement.tagName);
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 's') { ev.preventDefault(); return ACTIONS.save(); }
    if (ev.key === 'Escape') {
      if (!$('modal').hidden) return ($('modal').hidden = true);
      if (typing) return document.activeElement.blur();
      S.draft = null; if (S.mode === 'missed') S.mode = 'select'; else S.sel = null; return renderAll();
    }
    if (typing || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const k = ev.key.toLowerCase();
    const map = { g: () => setVerdict('good'), b: () => setVerdict('bad'), n: ACTIONS.next, p: ACTIONS.prev,
      s: () => { S.mode = 'select'; renderAll(); }, m: () => { S.mode = 'missed'; renderAll(); },
      h: () => { S.boxes = S.boxes === 'on' ? 'off' : 'on'; renderAll(); },
      c: () => { if (S.sel) { ev.preventDefault(); $('comment').focus(); } },
      delete: deleteMiss, backspace: deleteMiss, '+': ACTIONS['zoom-in'], '=': ACTIONS['zoom-in'],
      '-': ACTIONS['zoom-out'], '0': ACTIONS['zoom-fit'], '?': ACTIONS.help };
    if (map[k]) map[k]();
  });
  window.addEventListener('resize', layoutStage);
}

/* ───────────────────────── start ───────────────────────── */
async function init() {
  S.data = makeDemo();                       // TODO: replace with api('GET', '/api/run?run=…&sample=…&method=…')
  S.elementsOn = new Set(S.data.elements);
  $('composite').src = S.data.image;
  bind(); layoutStage(); renderAll();
  const runs = await api('GET', '/api/runs');
  $('data-badge').title = runs.status === 0 ? runs.error
    : 'Loading real runs is not built yet — the page shows built-in demo data';
}
init();
