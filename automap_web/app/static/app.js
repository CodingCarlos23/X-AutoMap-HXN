'use strict';

const $ = id => document.getElementById(id);

const ELEMENT_COLORS = {
  Fe: '#ff5a4d', Ca: '#46d96b', S: '#4da3ff', Ti: '#ffd84d', K: '#d36bff', Si: '#4de3e3',
  Al: '#ff9040', Ba: '#b8e840', Cl: '#ff40b8', Cr: '#40e8b8', Mg: '#ffa0c8',
  Mn: '#c040ff', Ni: '#40b0ff', P: '#e8c040', Zn: '#d44080', Cu: '#40d4a0',
};

const SHAPE_COLORS = {
  circle:    '#2a94d6',
  ellipse:   '#40c0e0',
  triangle:  '#2e9e55',
  rectangle: '#c97d1a',
  polygon:   '#8c3bcc',
  ring:      '#e05050',
};

// App state
const A = {
  // automap
  configs: [],
  selectedConfig: null,
  runDir: null,
  samples: {},
  vlmSamples: {},
  currentSample: null,
  currentElement: null,
  // shape detector
  shapeFileB64: null,
  shapeFileName: 'shapes',
  shapeBaseImage: null,   // clean unannotated base image b64
  shapeShapes: [],        // [{type, vertices, area, bbox, points}]
  shapeFilter: { circle: true, ellipse: true, triangle: true, rectangle: true, polygon: true, ring: true },
  shapeHighlight: -1,
  // controls state
  ctrlMinArea:    50,
  ctrlBlur:       5,
  ctrlThresh:     'otsu',
  ctrlEpsilon:    0.04,
  ctrlMorphOp:    'none',
  ctrlMorphK:     5,
  ctrlUseHough:   true,
  ctrlFitEllipse: true,
};

/* ── API ── */
async function api(method, path, body) {
  try {
    const r = await fetch(path, { method, headers: { 'Content-Type': 'application/json' },
                                  body: body ? JSON.stringify(body) : undefined });
    const j = await r.json().catch(() => ({}));
    return { status: r.status, ...j };
  } catch(e) {
    return { status: 0, error: 'server not reachable' };
  }
}

let toastT;
function toast(msg, warn) {
  const t = $('toast'); t.textContent = msg; t.className = 'toast' + (warn ? ' warn' : '');
  t.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => t.hidden = true, 3200);
}

/* Mode switching, tab switching, goHome — defined in Queue section below */
$('btn-mode-automap').addEventListener('click', () => enterMode('automap'));
$('btn-mode-shape').addEventListener('click', () => enterMode('shape'));
document.querySelectorAll('#automap-tabs button').forEach(btn =>
  btn.addEventListener('click', () => showAutomapTab(btn.dataset.tab)));

/* ── Config loading ── */
async function loadConfigs() {
  const res = await api('GET', '/api/configs');
  if (res.status !== 200) { toast('Could not load configs — is the server running?', true); return; }
  A.configs = res.configs || [];
  const sel = $('config-select');
  sel.replaceChildren();
  sel.append(new Option('— select a config —', ''));
  for (const c of A.configs) sel.append(new Option(c.name, c.path));
}

$('config-select').addEventListener('change', e => {
  const path = e.target.value;
  A.selectedConfig = A.configs.find(c => c.path === path) || null;
  if (A.selectedConfig) {
    $('ci-sample').textContent = A.selectedConfig.sample_dir || '—';
    $('ci-model').textContent  = A.selectedConfig.model || '—';
    $('btn-detect').disabled   = false;
    $('status-badge').textContent = A.selectedConfig.name.replace('.json', '');
    $('status-badge').className   = 'badge live';
  } else {
    $('ci-sample').textContent = '—'; $('ci-model').textContent = '—';
    $('btn-detect').disabled = true; $('btn-vlm').disabled = true;
    $('status-badge').textContent = 'no config'; $('status-badge').className = 'badge';
  }
});

/* ── Run Detection (steps 1-2) ── */
$('btn-detect').addEventListener('click', async () => {
  if (!A.selectedConfig) return;
  const btn = $('btn-detect');
  btn.disabled = true; btn.textContent = 'Running…';
  $('run-status').textContent = 'Running OpenCV detection + material library…';
  $('run-progress').hidden = false;
  $('run-progress-fill').style.width = '30%';
  $('run-progress-label').textContent = 'Step 1-2: OpenCV detection + material library (may take 30-90s)…';

  const res = await api('POST', '/api/run-detection', { config_path: A.selectedConfig.path });

  btn.disabled = false; btn.textContent = 'Run detection (steps 1-2)';
  if (res.status !== 200) {
    toast(res.error || 'Detection failed', true);
    $('run-status').textContent = 'Failed.';
    $('run-progress-fill').style.width = '0%';
    return;
  }
  A.runDir = res.run_dir; A.samples = res.samples || {};
  A.currentSample = Object.keys(A.samples)[0] || null;
  $('run-progress-fill').style.width = '60%';
  $('run-progress-label').textContent = 'Steps 1-2 done. Ready for VLM cleanup.';
  $('run-status').textContent = `Done — ${Object.keys(A.samples).length} sample(s)`;
  $('btn-vlm').disabled = false;
  renderDetections(); renderMaterial();
  toast('Detection complete. Switch to Detections or Material tab.');
});

/* ── Run VLM Cleanup (step 3) ── */
$('btn-vlm').addEventListener('click', async () => {
  if (!A.runDir) return;
  const btn = $('btn-vlm');
  btn.disabled = true; btn.textContent = 'Running VLM…';
  $('run-status').textContent = 'Running VLM cleanup (1 API call per sample)…';
  $('run-progress-fill').style.width = '70%';
  $('run-progress-label').textContent = 'Step 3: VLM cleanup…';

  const res = await api('POST', '/api/run-vlm-cleanup', { run_dir: A.runDir });

  btn.disabled = false; btn.textContent = 'Run VLM cleanup (step 3)';
  if (res.status !== 200) {
    toast(res.error || 'VLM cleanup failed', true);
    $('run-status').textContent = 'VLM failed.'; return;
  }
  A.vlmSamples = res.samples || {};
  $('run-progress-fill').style.width = '100%';
  $('run-progress-label').textContent = 'All steps complete.';
  $('run-status').textContent = 'All done.';
  renderVlmCleanup();
  toast('VLM cleanup complete. Switch to VLM Cleanup tab.');
});

/* ── Render: Detections tab ── */
function renderDetections() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;
  const ul = $('element-list');
  ul.replaceChildren();
  for (const el of (sample.elements || [])) {
    const li = document.createElement('li');
    li.innerHTML = `<i class="dot" style="background:${ELEMENT_COLORS[el] || '#999'}"></i>${el}`;
    if (el === A.currentElement) li.classList.add('sel');
    li.onclick = () => { A.currentElement = el; renderDetections(); };
    ul.append(li);
  }
  if (!A.currentElement && sample.elements?.length) A.currentElement = sample.elements[0];
  const imgData = sample.element_images?.[A.currentElement];
  if (imgData) { $('detect-img').src = imgData; $('detect-viewer').hidden = false; }
  $('detect-el-label').textContent = A.currentElement ? `— ${A.currentElement}` : '';
  const st = sample.stats || {};
  $('detect-stats').hidden = false;
  $('detect-stats').innerHTML =
    `<div class="stat-box"><b>${st.total_element_boxes ?? '—'}</b><span>total boxes</span></div>`;
}

/* renderMaterial and renderVlmCleanup are defined in the Queue section below
   (they handle both normal + queue mode in one place) */

/* ══════════════════════════════════════════════════════════════
   Shape Detector
   ══════════════════════════════════════════════════════════════ */

/* ── SVG helper (matches feedback GUI pattern) ── */
const NS = 'http://www.w3.org/2000/svg';
function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

/* ── Overlay toggle ── */

document.querySelectorAll('#overlay-toggle .seg').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#overlay-toggle .seg').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    $('shape-svg').style.display = btn.dataset.val === 'off' ? 'none' : '';
  });
});

/* ── Detection controls ── */

$('ctrl-min-area').addEventListener('input', e => {
  A.ctrlMinArea = parseInt(e.target.value, 10);
  $('ctrl-min-area-val').textContent = A.ctrlMinArea + ' px²';
});

$('ctrl-epsilon').addEventListener('input', e => {
  A.ctrlEpsilon = parseInt(e.target.value, 10) / 100;
  $('ctrl-epsilon-val').textContent = A.ctrlEpsilon.toFixed(2);
});

document.querySelectorAll('#ctrl-blur-group .seg').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ctrl-blur-group .seg').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    A.ctrlBlur = parseInt(btn.dataset.val, 10);
  });
});

document.querySelectorAll('#ctrl-thresh-group .seg').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ctrl-thresh-group .seg').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    A.ctrlThresh = btn.dataset.val;
  });
});

document.querySelectorAll('#ctrl-morph-group .seg').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ctrl-morph-group .seg').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    A.ctrlMorphOp = btn.dataset.val;
  });
});

document.querySelectorAll('#ctrl-morphk-group .seg').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ctrl-morphk-group .seg').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    A.ctrlMorphK = parseInt(btn.dataset.val, 10);
  });
});

document.querySelectorAll('#ctrl-hough-group .seg').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ctrl-hough-group .seg').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    A.ctrlUseHough = btn.dataset.val === '1';
  });
});

document.querySelectorAll('#ctrl-ellipse-group .seg').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ctrl-ellipse-group .seg').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    A.ctrlFitEllipse = btn.dataset.val === '1';
  });
});

/* ── File upload ── */

$('btn-shape-upload').addEventListener('click', () => $('shape-file').click());

$('shape-file').addEventListener('change', e => {
  const file = e.target.files[0];
  if (!file) return;
  A.shapeFileName = file.name.replace(/\.[^.]+$/, '');
  $('shape-filename').textContent = file.name;
  $('shape-status').textContent = '';
  $('btn-shape-run').disabled = false;
  const reader = new FileReader();
  reader.onload = ev => { A.shapeFileB64 = ev.target.result; };
  reader.readAsDataURL(file);
});

/* ── Run shape detection ── */

$('btn-shape-run').addEventListener('click', async () => {
  if (!A.shapeFileB64) return;
  const btn = $('btn-shape-run');
  btn.disabled = true; btn.textContent = 'Detecting…';
  $('shape-status').textContent = 'Running…';

  const res = await api('POST', '/api/shape-detect', {
    image_b64:    A.shapeFileB64,
    min_area:     A.ctrlMinArea,
    blur_size:    A.ctrlBlur,
    thresh_type:  A.ctrlThresh,
    epsilon:      A.ctrlEpsilon,
    morph_op:     A.ctrlMorphOp,
    morph_kernel: A.ctrlMorphK,
    use_hough:    A.ctrlUseHough,
    fit_ellipses: A.ctrlFitEllipse,
  });

  btn.disabled = false; btn.textContent = 'Detect Shapes';
  if (res.status !== 200) {
    toast(res.error || 'Shape detection failed', true);
    $('shape-status').textContent = 'Failed.'; return;
  }
  $('shape-status').textContent = '';

  A.shapeBaseImage = res.base_image;
  A.shapeShapes    = res.shapes || [];
  A.shapeHighlight = -1;

  // Reset filters all-on (covers any new types)
  Object.keys(A.shapeFilter).forEach(k => A.shapeFilter[k] = true);
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.add('active'));

  renderSummaryStats(res.stats || {});
  renderShapesSVG();      // builds SVG overlay + sets img.src
  renderShapeList();

  $('btn-dl-png').disabled = false;
  $('btn-dl-csv').disabled = false;
  toast(`Found ${res.stats?.total ?? 0} shapes.`);
});

/* ── Fit stage to container (matches feedback layoutStage) ── */

function fitStage() {
  const scroll = document.querySelector('.shape-stage-scroll');
  const stage  = $('shape-stage');
  const img    = $('shape-img');
  if (!img.naturalWidth || $('shape-stage').hidden) return;

  const W = img.naturalWidth, H = img.naturalHeight;
  const availW = scroll.clientWidth  - 4;
  const availH = scroll.clientHeight - 4;
  const scale  = Math.min(availW / W, availH / H);

  stage.style.width  = Math.round(W * scale) + 'px';
  stage.style.height = Math.round(H * scale) + 'px';
}

window.addEventListener('resize', () => {
  if (!$('shape-stage').hidden) fitStage();
});

/* ── SVG rendering (feedback GUI pattern: img + absolute SVG overlay) ── */

function renderShapesSVG() {
  const img = $('shape-img');
  const svg = $('shape-svg');

  img.onload = () => {
    const W = img.naturalWidth, H = img.naturalHeight;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.replaceChildren();

    A.shapeShapes.forEach((s, i) => {
      const color = SHAPE_COLORS[s.type] || '#999';
      const pts = s.points;
      if (!pts || pts.length < 2) return;

      const g = svgEl('g', { 'data-idx': i, 'data-type': s.type });
      g.classList.add('shape-g');
      if (!A.shapeFilter[s.type]) g.classList.add('shape-hidden');

      const poly = svgEl('polygon', {
        points:              pts.map(p => p.join(',')).join(' '),
        stroke:              color,
        'stroke-width':      '2',
        'vector-effect':     'non-scaling-stroke',
        fill:                'transparent',
      });

      const [x, y, bw, bh] = s.bbox;
      const lbl = svgEl('text', {
        x:                   x + bw / 2,
        y:                   y + bh / 2 + 1,
        fill:                color,
        'font-size':         '11',
        'text-anchor':       'middle',
        'dominant-baseline': 'middle',
        'vector-effect':     'non-scaling-stroke',
      });
      lbl.textContent = s.type.substring(0, 3).toUpperCase();

      // Click on SVG shape also highlights
      g.addEventListener('click', () => selectShape(i));

      g.append(poly, lbl);
      svg.append(g);
    });

    $('shape-placeholder').hidden = true;
    $('shape-stage').hidden = false;
    fitStage();
  };

  img.src = A.shapeBaseImage;
}

function selectShape(idx) {
  A.shapeHighlight = A.shapeHighlight === idx ? -1 : idx;
  applyHighlight();
  // sync list row
  document.querySelectorAll('.shape-row').forEach(r =>
    r.classList.toggle('sel', parseInt(r.dataset.idx, 10) === A.shapeHighlight));
  if (A.shapeHighlight !== -1) {
    document.querySelector(`.shape-row[data-idx="${A.shapeHighlight}"]`)
      ?.scrollIntoView({ block: 'nearest' });
  }
}

function applyHighlight() {
  document.querySelectorAll('.shape-g').forEach(g => {
    const idx   = parseInt(g.dataset.idx, 10);
    const isHL  = idx === A.shapeHighlight;
    const color = SHAPE_COLORS[g.dataset.type] || '#999';
    const poly  = g.querySelector('polygon');
    const text  = g.querySelector('text');
    g.classList.toggle('shape-sel', isHL);
    if (isHL) {
      poly.setAttribute('stroke',       '#ffffff');
      poly.setAttribute('stroke-width', '3');
      poly.setAttribute('fill',         'rgba(255,255,255,0.15)');
      text.setAttribute('fill',         '#ffffff');
      text.setAttribute('font-weight',  'bold');
    } else {
      poly.setAttribute('stroke',       color);
      poly.setAttribute('stroke-width', '2');
      poly.setAttribute('fill',         'transparent');
      text.setAttribute('fill',         color);
      text.removeAttribute('font-weight');
    }
  });
}

/* ── Summary stats ── */

function renderSummaryStats(st) {
  $('ss-total').textContent     = st.total      ?? '—';
  $('ss-circles').textContent   = st.circles    ?? '—';
  $('ss-ellipses').textContent  = st.ellipses   ?? '—';
  $('ss-triangles').textContent = st.triangles  ?? '—';
  $('ss-rects').textContent     = st.rectangles ?? '—';
  $('ss-poly').textContent      = st.polygons   ?? '—';
  $('ss-rings').textContent     = st.rings      ?? '—';
  if (st.image_size) {
    $('shape-img-info').innerHTML =
      `<span>Image size</span><span>${st.image_size[0]} × ${st.image_size[1]} px</span>`;
  }
}

/* ── Shape list ── */

function renderShapeList() {
  const shapes = A.shapeShapes;
  $('shape-list-count').textContent = shapes.length ? `(${shapes.length})` : '';
  const listEl = $('shape-list');
  if (!shapes.length) {
    listEl.innerHTML = '<p class="mut" style="font-size:13px;margin:4px 0">No shapes detected.</p>';
    return;
  }
  listEl.replaceChildren();
  shapes.forEach((s, i) => {
    const color = SHAPE_COLORS[s.type] || '#999';
    const row   = document.createElement('div');
    row.className = 'shape-row' + (!A.shapeFilter[s.type] ? ' shape-row-hidden' : '');
    row.dataset.idx = i;
    const vLabel = s.vertices === 0 ? 'hough' : `${s.vertices}v`;
    row.innerHTML =
      `<i class="s-dot" style="background:${color}"></i>` +
      `<span class="s-type" style="color:${color}">${s.type}</span>` +
      `<span class="mut" style="font-size:12px">${vLabel}</span>` +
      `<span class="s-area">${Math.round(s.area).toLocaleString()} px²</span>`;
    row.addEventListener('click', () => selectShape(i));
    listEl.append(row);
  });
}

/* ── Shape type filter ── */

document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const type = btn.dataset.type;
    A.shapeFilter[type] = !A.shapeFilter[type];
    btn.classList.toggle('active', A.shapeFilter[type]);

    // Toggle SVG groups
    document.querySelectorAll(`.shape-g[data-type="${type}"]`).forEach(g =>
      g.classList.toggle('shape-hidden', !A.shapeFilter[type]));

    // Toggle list rows
    document.querySelectorAll('.shape-row').forEach(row => {
      const s = A.shapeShapes[parseInt(row.dataset.idx, 10)];
      if (s) row.classList.toggle('shape-row-hidden', !A.shapeFilter[s.type]);
    });

    // Clear highlight if its type is now hidden
    if (A.shapeHighlight !== -1) {
      const hs = A.shapeShapes[A.shapeHighlight];
      if (hs && !A.shapeFilter[hs.type]) {
        A.shapeHighlight = -1;
        document.querySelectorAll('.shape-row').forEach(r => r.classList.remove('sel'));
        applyHighlight();
      }
    }
  });
});

/* ── Download PNG (rasterise img + SVG overlay onto a canvas) ── */

$('btn-dl-png').addEventListener('click', () => {
  const imgEl = $('shape-img');
  if (!imgEl.src || $('shape-stage').hidden) return;
  const W = imgEl.naturalWidth, H = imgEl.naturalHeight;
  const cv  = document.createElement('canvas');
  cv.width  = W; cv.height = H;
  const ctx = cv.getContext('2d');
  ctx.drawImage(imgEl, 0, 0);

  // Stamp SVG overlay at native resolution
  const svgStr  = new XMLSerializer().serializeToString($('shape-svg'));
  const blob    = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
  const url     = URL.createObjectURL(blob);
  const overlay = new Image();
  overlay.onload = () => {
    ctx.drawImage(overlay, 0, 0, W, H);
    URL.revokeObjectURL(url);
    const a = document.createElement('a');
    a.href = cv.toDataURL('image/png');
    a.download = A.shapeFileName + '_detected.png';
    a.click();
  };
  overlay.src = url;
});

/* ── Export CSV ── */

$('btn-dl-csv').addEventListener('click', () => {
  if (!A.shapeShapes.length) return;
  const rows = [['index','type','vertices','area_px2','bbox_x','bbox_y','bbox_w','bbox_h']];
  A.shapeShapes.forEach((s, i) =>
    rows.push([i + 1, s.type, s.vertices, Math.round(s.area), ...s.bbox]));
  const a    = document.createElement('a');
  a.href     = URL.createObjectURL(new Blob([rows.map(r => r.join(',')).join('\n')], { type: 'text/csv' }));
  a.download = A.shapeFileName + '_shapes.csv';
  a.click();
  URL.revokeObjectURL(a.href);
});

/* ══════════════════════════════════════════════════════════════
   AutoMap + Queue (Option 3)
   ══════════════════════════════════════════════════════════════ */

const Q = {
  staged:      [],   // [{label, cx_px, cy_px, w_px, h_px, source, elements}]
  history:     [],   // from server
  pollTimer:   null,
};

/* ── Mode: queue ── */
$('btn-mode-queue').addEventListener('click', () => enterMode('queue'));
function enterMode(mode) {
  $('home-screen').hidden = true;
  $('topbar').hidden = false;
  A.mode = mode;

  $('btn-queue-tab').hidden = mode !== 'queue';
  $('material-stage-panel').hidden = true;
  $('vlm-stage-panel').hidden = true;

  if (mode === 'automap' || mode === 'queue') {
    $('topbar-title').textContent    = mode === 'queue' ? 'AutoMap + Queue' : 'AutoMap Web';
    $('topbar-subtitle').textContent = mode === 'queue'
      ? 'HXN · Detection + fine scan queue submission'
      : 'HXN · OpenCV detection + VLM cleanup';
    $('automap-tabs').hidden  = false;
    $('status-badge').hidden  = false;
    ['tab-shape'].forEach(id => $(id).hidden = true);
    showAutomapTab('config');
  } else if (mode === 'shape') {
    $('topbar-title').textContent    = 'Shape Detector';
    $('topbar-subtitle').textContent = 'HXN · OpenCV contour + shape classification';
    $('automap-tabs').hidden  = true;
    $('status-badge').hidden  = true;
    ['tab-config','tab-detections','tab-material','tab-vlm','tab-queue'].forEach(id => $(id).hidden = true);
    $('tab-shape').hidden = false;
  }
}

function showAutomapTab(name) {
  document.querySelectorAll('#automap-tabs button').forEach(b =>
    b.setAttribute('aria-selected', b.dataset.tab === name ? 'true' : 'false'));
  ['config','detections','material','vlm'].forEach(t => $('tab-' + t).hidden = t !== name);
  $('tab-queue').hidden = name !== 'queue';

  // Stage panels only in queue mode
  $('material-stage-panel').hidden = !(A.mode === 'queue' && name === 'material');
  $('vlm-stage-panel').hidden      = !(A.mode === 'queue' && name === 'vlm');

  // Start/stop queue polling
  if (name === 'queue') startQueuePoll(); else stopQueuePoll();
}

function goHome() {
  $('home-screen').hidden = false;
  $('topbar').hidden = true;
  stopQueuePoll();
  ['tab-config','tab-detections','tab-material','tab-vlm','tab-queue','tab-shape',
   'material-stage-panel','vlm-stage-panel'].forEach(id => $(id).hidden = true);
}
$('btn-home').addEventListener('click', goHome);

/* ── Material stage panel ── */

function renderMaterialStagePanel() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;
  const regions = sample.regions || [];
  const list    = $('material-stage-list');
  list.replaceChildren();
  $('btn-stage-material').disabled = regions.length === 0;

  if (!regions.length) {
    list.innerHTML = '<p class="mut" style="font-size:13px">No R-regions found — run detection first.</p>';
    return;
  }
  regions.forEach((r, i) => {
    const alreadyStaged = Q.staged.some(s => s.label === r.label && s.source === 'material');
    const row = document.createElement('div');
    row.className = 'stage-region-row';
    row.innerHTML =
      `<input type="checkbox" id="mr-${i}" data-idx="${i}" ${alreadyStaged ? 'checked' : ''}>` +
      `<label for="mr-${i}">${r.label}</label>` +
      `<span class="mut" style="font-size:12px">${r.box[2]}×${r.box[3]} px</span>` +
      (r.elements?.length ? `<span class="mut" style="font-size:12px">${r.elements.join(' + ')}</span>` : '');
    list.append(row);
  });
}

$('btn-stage-all-material').addEventListener('click', () => {
  document.querySelectorAll('#material-stage-list input[type=checkbox]').forEach(cb => cb.checked = true);
});
$('btn-stage-none-material').addEventListener('click', () => {
  document.querySelectorAll('#material-stage-list input[type=checkbox]').forEach(cb => cb.checked = false);
});

$('btn-stage-material').addEventListener('click', () => {
  const sample  = A.samples[A.currentSample];
  if (!sample) return;
  const regions = sample.regions || [];
  Q.staged = Q.staged.filter(s => s.source !== 'material');

  document.querySelectorAll('#material-stage-list input[type=checkbox]').forEach(cb => {
    if (!cb.checked) return;
    const r = regions[parseInt(cb.dataset.idx, 10)];
    if (!r) return;
    const [x, y, w, h] = r.box;
    Q.staged.push({ label: r.label, cx_px: x + w / 2, cy_px: y + h / 2,
                    w_px: w, h_px: h, source: 'material', elements: r.elements || [] });
  });

  renderStagedList();
  toast(`${Q.staged.length} region(s) staged. Go to Queue tab to send.`);
});

/* ── VLM stage panel ── */

function renderVlmStagePanel() {
  const sample = A.vlmSamples[A.currentSample];
  if (!sample) return;
  const boxes = sample.boxes || [];
  const list  = $('vlm-stage-list');
  list.replaceChildren();
  $('btn-stage-vlm').disabled = boxes.length === 0;

  if (!boxes.length) {
    list.innerHTML = '<p class="mut" style="font-size:13px">No VLM boxes — run VLM cleanup first.</p>';
    return;
  }
  boxes.forEach((b, i) => {
    // boxes may be {x1,y1,x2,y2} or [x1,y1,x2,y2]
    const [x1, y1, x2, y2] = Array.isArray(b) ? b : [b.x1, b.y1, b.x2, b.y2];
    const lbl = b.label || `V${i + 1}`;
    const alreadyStaged = Q.staged.some(s => s.label === lbl && s.source === 'vlm');
    const row = document.createElement('div');
    row.className = 'stage-region-row';
    row.innerHTML =
      `<input type="checkbox" id="vr-${i}" data-idx="${i}" ${alreadyStaged ? 'checked' : ''}>` +
      `<label for="vr-${i}">${lbl}</label>` +
      `<span class="mut" style="font-size:12px">${Math.round(x2-x1)}×${Math.round(y2-y1)} px</span>`;
    list.append(row);
  });
}

$('btn-stage-all-vlm').addEventListener('click', () => {
  document.querySelectorAll('#vlm-stage-list input[type=checkbox]').forEach(cb => cb.checked = true);
});
$('btn-stage-none-vlm').addEventListener('click', () => {
  document.querySelectorAll('#vlm-stage-list input[type=checkbox]').forEach(cb => cb.checked = false);
});

$('btn-stage-vlm').addEventListener('click', () => {
  const sample = A.vlmSamples[A.currentSample];
  if (!sample) return;
  const boxes  = sample.boxes || [];
  Q.staged = Q.staged.filter(s => s.source !== 'vlm');

  document.querySelectorAll('#vlm-stage-list input[type=checkbox]').forEach(cb => {
    if (!cb.checked) return;
    const b = boxes[parseInt(cb.dataset.idx, 10)];
    if (!b) return;
    const [x1, y1, x2, y2] = Array.isArray(b) ? b : [b.x1, b.y1, b.x2, b.y2];
    const w = x2 - x1, h = y2 - y1;
    const lbl = b.label || `V${parseInt(cb.dataset.idx, 10) + 1}`;
    Q.staged.push({ label: lbl, cx_px: x1 + w / 2, cy_px: y1 + h / 2,
                    w_px: w, h_px: h, source: 'vlm', elements: [] });
  });

  renderStagedList();
  toast(`${Q.staged.length} region(s) staged (VLM). Go to Queue tab to send.`);
});

/* ── Render staged list ── */

function renderStagedList() {
  const list = $('staged-list');
  $('staged-count').textContent = Q.staged.length ? `(${Q.staged.length})` : '';
  $('btn-send-queue').disabled  = Q.staged.length === 0 || !A.selectedConfig;

  if (!Q.staged.length) {
    list.innerHTML = '<p class="mut" style="font-size:13px">No regions staged yet.</p>';
    return;
  }
  list.replaceChildren();
  Q.staged.forEach((s, i) => {
    const srcBadge = s.source === 'vlm'
      ? '<span style="font-size:10.5px;background:#e8f5e9;color:var(--good);padding:1px 5px;border-radius:3px">VLM</span>'
      : '<span style="font-size:10.5px;background:var(--blue-5);color:var(--blue-60);padding:1px 5px;border-radius:3px">Mat</span>';
    const row = document.createElement('div');
    row.className = 'staged-row';
    row.innerHTML =
      `<span style="font-weight:600;min-width:28px">${s.label}</span>` +
      srcBadge +
      `<span class="mut" style="font-size:12px">${Math.round(s.w_px)}×${Math.round(s.h_px)} px</span>` +
      (s.elements?.length ? `<span class="mut" style="font-size:12px">${s.elements.join('+')} </span>` : '') +
      `<button style="margin-left:auto;font-size:11px;padding:1px 6px" data-remove="${i}">✕</button>`;
    row.querySelector('[data-remove]').addEventListener('click', () => {
      Q.staged.splice(i, 1);
      renderStagedList();
    });
    list.append(row);
  });
}

$('btn-clear-staged').addEventListener('click', () => {
  Q.staged = [];
  renderStagedList();
});

/* ── Send to queue ── */

$('btn-send-queue').addEventListener('click', async () => {
  if (!Q.staged.length || !A.selectedConfig) return;
  const btn = $('btn-send-queue');
  btn.disabled = true; btn.textContent = 'Sending…';
  $('queue-send-status').textContent = 'Submitting…';

  const source = Q.staged.some(s => s.source === 'vlm') ? 'vlm' : 'material';
  const res = await api('POST', '/api/queue/submit', {
    config_path: A.selectedConfig.path,
    regions:     Q.staged.map(s => ({
      label:  s.label,
      cx_px:  s.cx_px,
      cy_px:  s.cy_px,
      w_px:   s.w_px,
      h_px:   s.h_px,
    })),
    source,
  });

  btn.disabled = false; btn.textContent = 'Send to Queue →';
  if (!res.ok) {
    toast(res.error || 'Queue submit failed', true);
    $('queue-send-status').textContent = 'Failed.';
    return;
  }

  $('queue-send-status').textContent = `✓ ${res.count} scan(s) queued (${res.mode} mode)`;
  Q.staged = [];
  renderStagedList();
  refreshQueueAll();
  toast(`${res.count} fine scan(s) sent to queue.`);
});

/* ── Queue server status ── */

async function refreshQueueAll() {
  const [statusRes, histRes] = await Promise.all([
    api('GET', '/api/queue/status'),
    api('GET', '/api/queue/history'),
  ]);
  renderQueueStatus(statusRes);
  if (histRes.ok) {
    Q.history = histRes.history || [];
    renderQueueHistory();
  }
}

function renderQueueStatus(res) {
  const dot   = $('queue-dot');
  const label = $('queue-conn-label');
  if (!res.connected) {
    dot.className   = 'queue-dot disconn';
    label.textContent = `Disconnected — ${res.error || 'queue server not reachable'}`;
    $('qs-state').textContent  = '—';
    $('qs-count').textContent  = '—';
    $('qs-running').textContent = '—';
    $('qs-worker').textContent  = '—';
    return;
  }
  const state = res.manager_state || 'unknown';
  const busy  = state === 'executing_queue';
  dot.className     = busy ? 'queue-dot busy' : 'queue-dot conn';
  label.textContent = busy ? 'Running queue' : 'Connected · idle';
  $('qs-state').textContent   = state;
  $('qs-count').textContent   = res.items_in_queue ?? '0';
  $('qs-running').textContent = res.running_item_uid ? res.running_item_uid.slice(0, 20) + '…' : '—';
  $('qs-worker').textContent  = res.worker_environment_state || '—';
}

function renderQueueHistory() {
  const tbody = $('queue-history-body');
  $('queue-history-count').textContent = Q.history.length ? `(${Q.history.length})` : '';
  if (!Q.history.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="mut" style="text-align:center;padding:16px 0">No scans sent yet.</td></tr>';
    return;
  }
  tbody.replaceChildren();
  Q.history.forEach((item, i) => {
    const statusClass = {
      done:      'qs-status-done',
      running:   'qs-status-running',
      submitted: 'qs-status-submitted',
      failed:    'qs-status-failed',
    }[item.status] || '';
    const statusLabel = {
      done: '✓ done', running: '⟳ running', submitted: '• queued', failed: '✗ failed',
    }[item.status] || item.status;
    const tr = document.createElement('tr');
    tr.innerHTML =
      `<td>${i + 1}</td>` +
      `<td style="font-weight:600">${item.label}</td>` +
      `<td style="font-size:11.5px;background:${item.source==='vlm'?'var(--good-bg)':'var(--blue-5)'};
          color:${item.source==='vlm'?'var(--good)':'var(--blue-60)'};padding:2px 7px;border-radius:3px;
          white-space:nowrap">${item.source || '—'}</td>` +
      `<td class="mut" style="font-size:11.5px;white-space:nowrap">${item.submitted_at?.slice(11, 19) || '—'}</td>` +
      `<td class="mut" style="font-size:12px">${item.cx_um != null ? item.cx_um.toFixed(2) : '—'}</td>` +
      `<td class="mut" style="font-size:12px">${item.cy_um != null ? item.cy_um.toFixed(2) : '—'}</td>` +
      `<td class="uid">${item.uid || '—'}</td>` +
      `<td class="${statusClass}" style="white-space:nowrap">${statusLabel}</td>`;
    tbody.append(tr);
  });
}

$('btn-queue-refresh').addEventListener('click', refreshQueueAll);

$('btn-queue-clear-history').addEventListener('click', async () => {
  await api('POST', '/api/queue/clear', {});
  Q.history = [];
  renderQueueHistory();
});

/* ── Auto-poll when Queue tab is open ── */

function startQueuePoll() {
  if (Q.pollTimer) return;
  refreshQueueAll();
  Q.pollTimer = setInterval(refreshQueueAll, 5000);
}

function stopQueuePoll() {
  if (Q.pollTimer) { clearInterval(Q.pollTimer); Q.pollTimer = null; }
}

/* ── renderMaterial / renderVlmCleanup (handles both normal + queue mode) ── */

function renderMaterial() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;
  if (sample.library_image) $('material-img').src = sample.library_image;
  const st = sample.stats || {};
  $('material-stats').hidden = false;
  $('material-stats').innerHTML =
    `<div class="stat-box"><b>${st.library_regions ?? '—'}</b><span>R-regions</span></div>` +
    `<div class="stat-box"><b>${st.overlap_pairs ?? '—'}</b><span>overlap pairs</span></div>`;
  if (A.mode === 'queue') renderMaterialStagePanel();
}

function renderVlmCleanup() {
  const sample = A.vlmSamples[A.currentSample];
  if (!sample) return;
  if (sample.vlm_boxes_image) $('vlm-img').src = sample.vlm_boxes_image;
  if (sample.summary) $('vlm-summary').textContent = sample.summary;
  const st = sample.stats || {};
  $('vlm-stats').hidden = false;
  $('vlm-stats').innerHTML =
    `<div class="stat-box"><b>${st.library_regions ?? '—'}</b><span>R-regions in</span></div>` +
    `<div class="stat-box"><b>${st.vlm_boxes ?? '—'}</b><span>boxes out</span></div>` +
    `<div class="stat-box"><b>${st.regions_merged ?? '—'}</b><span>regions merged</span></div>` +
    `<div class="stat-box"><b style="color:var(--good)">${st.overlap_pairs_library ?? '—'} → ${st.overlap_pairs_vlm ?? '—'}</b><span>overlap pairs</span></div>`;
  if (A.mode === 'queue') renderVlmStagePanel();
}

/* ── Init ── */
loadConfigs();
