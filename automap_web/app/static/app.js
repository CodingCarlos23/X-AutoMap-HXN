'use strict';

const $ = id => document.getElementById(id);

// Element colors — matches benchmark report ELC palette (looks good on dark tooltip bg and SVG)
const ELEMENT_COLORS = {
  Al: '#64b5f6', Ar: '#b0bec5', Ba: '#ffcc80', Ca: '#81c784', Cl: '#4dd0e1',
  Co: '#f06292', Cr: '#9fa8da', Cu: '#ffab40', Fe: '#ff7043', K:  '#ce93d8',
  Mg: '#c5e1a5', Mn: '#f48fb1', Na: '#80deea', Ni: '#80cbc4', P:  '#fff59d',
  Pb: '#90a4ae', S:  '#ffd740', Si: '#d7b899', Ti: '#ef9a9a', Zn: '#b39ddb',
};
const EL_FB = ['#a5d6a7','#ffe082','#90caf9','#f8bbd0','#bcaaa4','#e6ee9c'];
function elColor(el) {
  return ELEMENT_COLORS[el] ||
    EL_FB[[...el].reduce((s, c) => s + c.charCodeAt(0), 0) % EL_FB.length];
}
function elSpan(el) { return `<span class="el" style="color:${elColor(el)}">${el}</span>`; }

/* ── tooltip helpers (benchmark report style) ── */
const TIP_WARN_LIB = '⚠ Library matches are hypotheses — verify with XRD/XANES.';
function tHead(h)       { return `<div class="t-head">${h}</div>`; }
function tRow(lbl, val) { return `<div class="t-row"><span class="t-lbl">${lbl}</span> ${val}</div>`; }
function tDim(s)        { return `<span class="t-dim">${s}</span>`; }
function tWarnLib()     { return `<div class="t-warn">${TIP_WARN_LIB}</div>`; }
function tLoc(box, shape) {
  const [h, w] = shape;
  const x1 = (box.x1*w).toFixed(0), x2 = (box.x2*w).toFixed(0);
  const y1 = (box.y1*h).toFixed(0), y2 = (box.y2*h).toFixed(0);
  const cx = ((box.x1+box.x2)*w/2).toFixed(0), cy = ((box.y1+box.y2)*h/2).toFixed(0);
  const bw = ((box.x2-box.x1)*w).toFixed(0),    bh = ((box.y2-box.y1)*h).toFixed(0);
  return `<div class="t-loc">x ${x1}–${x2}, y ${y1}–${y2} px</div>` +
    `<div class="t-meta">center (${cx}, ${cy}) · ${bw}×${bh} px · image ${w}×${h}</div>`;
}
function tUm(box, shape, cal) {
  const [h, w] = shape;
  const mpp_x = cal.mpp_x||1, mpp_y = cal.mpp_y||1;
  const ox = cal.true_origin_x||0, oy = cal.true_origin_y||0;
  const cx_um = ((box.x1+box.x2)*w/2 - ox)*mpp_x, cy_um = ((box.y1+box.y2)*h/2 - oy)*mpp_y;
  const wu = (box.x2-box.x1)*w*mpp_x, hu = (box.y2-box.y1)*h*mpp_y;
  return tRow('µm center:', `${cx_um.toFixed(2)}, ${cy_um.toFixed(2)} µm`) +
         tRow('µm size:',   `${wu.toFixed(2)} × ${hu.toFixed(2)} µm`);
}
function matTipHTML(r, shape) {
  const ratios = Object.entries(r.ratios || {}).sort((a, b) => b[1]-a[1])
    .map(([el, pct]) => `${elSpan(el)} ${pct.toFixed(1)}%`).join(', ');
  const matLine = r.material === 'no library match'
    ? tRow('Library:', tDim('no library match'))
    : tRow('Library match:', `${r.material} ${tDim('('+r.confidence+')')}`);
  return tHead(`${r.label} · ${r.id || r.label}`) +
    tLoc(r.box_norm, shape) + tWarnLib() +
    tRow('Elements:', (r.elements||[]).map(elSpan).join(', ')) +
    matLine + (ratios ? tRow('Ratios:', ratios) : '');
}
function positionTip(e) {
  const tt = $('detect-tooltip');
  if (tt.hidden) return;
  const rr = tt.getBoundingClientRect();
  tt.style.left = Math.min(e.clientX+14, innerWidth  - rr.width  - 8) + 'px';
  tt.style.top  = Math.min(e.clientY+14, innerHeight - rr.height - 8) + 'px';
}
function showTip(html, e) {
  const tt = $('detect-tooltip');
  tt.innerHTML = html;
  tt.hidden = false;
  positionTip(e);
}
function hideTip() { $('detect-tooltip').hidden = true; }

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
  hiddenElements:   new Set(),
  detectView:       'composite',  // 'composite' | 'element'
  detectElView:     'original',   // 'original' | 'input'
  selectedElement:  null,
  showDetectBoxes:  true,
  showMatBoxes:     true,
  showTooltips:     true,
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
  const placeholder = new Option('— Please select a JSON config —', '');
  placeholder.disabled = true;
  placeholder.selected = true;
  sel.append(placeholder);
  for (const c of A.configs) sel.append(new Option(c.name, c.path));
}

$('config-select').addEventListener('change', e => {
  $('run-files-info').hidden = true;
  $('prev-runs-panel').hidden = true;
  const path = e.target.value;
  A.selectedConfig = A.configs.find(c => c.path === path) || null;
  if (A.selectedConfig) {
    $('ci-sample').textContent = A.selectedConfig.sample_dir || '—';
    $('ci-model').textContent  = A.selectedConfig.model || '—';
    $('btn-detect').disabled       = false;
    $('btn-coarse-start').disabled = COARSE_STATE_RUNNING();
    $('status-badge').textContent = A.selectedConfig.name.replace('.json', '');
    $('status-badge').className   = 'badge live';
    // Check for previous runs
    checkPreviousRuns(path);
  } else {
    $('ci-sample').textContent = '—'; $('ci-model').textContent = '—';
    $('btn-detect').disabled = true; $('btn-vlm').disabled = true;
    $('btn-coarse-start').disabled = true;
    $('status-badge').textContent = 'no config'; $('status-badge').className = 'badge';
  }
});

async function checkPreviousRuns(configPath) {
  $('prev-runs-panel').hidden = true;
  $('run-files-loaded').hidden = true;
  const res = await api('GET', `/api/coarse-scan/previous-runs?config_path=${encodeURIComponent(configPath)}`);
  if (!res.ok) return;
  if (res.runs?.length) {
    renderPreviousRunsList(res.runs);
  } else {
    $('prev-runs-list').innerHTML = '<p class="mut" style="font-size:12px;margin:4px 0">No previous runs found for this config.</p>';
  }
}

function renderPreviousRunsList(runs) {
  const list = $('prev-runs-list');
  list.replaceChildren();
  runs.forEach((r, i) => {
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;align-items:center;gap:8px;padding:5px 0;border-bottom:1px solid var(--border)';
    if (i === runs.length - 1) row.style.borderBottom = 'none';
    const ts   = r.timestamp ? r.timestamp.replace('_', ' ') : '—';
    const vlm  = r.vlm_enabled ? '<span style="font-size:10px;background:var(--vlm-red-bg);color:var(--vlm-red);padding:1px 5px;border-radius:3px">VLM</span>' : '';
    row.innerHTML =
      `<span style="font-family:var(--mono);font-size:11px">${ts}</span>` +
      `<span class="mut" style="font-size:11px">${r.tile_count} tile(s)</span>${vlm}` +
      `<button style="margin-left:auto;font-size:11px;padding:2px 8px">Load</button>`;
    row.querySelector('button').addEventListener('click', async () => {
      const btn = row.querySelector('button');
      btn.disabled = true; btn.textContent = 'Loading…';
      const loadRes = await api('POST', '/api/coarse-scan/load-run', { tile_run_dirs: r.tile_run_dirs });
      if (!loadRes.ok) {
        toast(loadRes.error || 'Load failed', true);
        btn.disabled = false; btn.textContent = 'Load';
        return;
      }
      $('prev-runs-panel').hidden = true;
      await loadTileResults(true);   // silent — don't switch tabs
      showRunFiles(r);
      toast(`Loaded ${ts} — ${r.tile_count} tile(s).`);
    });
    list.append(row);
  });
}

function showRunFiles(run) {
  const box = $('run-files-loaded');
  if (!run?.tile_run_dirs?.length) { box.hidden = true; return; }

  const SEC = (label) => `<div style="margin-top:7px;font-size:10.5px;font-weight:600;color:var(--gray-60);text-transform:uppercase;letter-spacing:.04em">${label}</div>`;
  const F   = (name, desc) => `<div style="padding-left:8px;font-size:10.5px;font-family:var(--mono)">${name} <span class="mut" style="font-family:inherit">— ${desc}</span></div>`;
  const DIR = (path) => `<div style="margin-top:6px;font-size:11px;font-weight:600;color:var(--blue-60);word-break:break-all">${path.replace(/.*benchmarks\/runs\//, 'benchmarks/runs/')}/</div>`;

  const lines = [`<div class="mut" style="font-size:11px;margin-bottom:6px">Files created in this run (${run.tile_count} tile${run.tile_count>1?'s':''}):</div>`];

  run.tile_run_dirs.forEach(dir => {
    lines.push(DIR(dir));
    lines.push(SEC('Reports'));
    lines.push(F('results.json',           'structured detection + phase results'));
    lines.push(F('index.html',             'benchmark report (interactive viewer)'));
    lines.push(F('opencv_vlm_cleanup.html','VLM cleanup report'));
    lines.push(SEC('Detection'));
    lines.push(F('automap_*/automap_opencv_simple_standard/automap_opencv_simple_standard_det/MASTER_raw_detections.json', 'all raw blob positions'));
    lines.push(F('automap_*/automap_opencv_simple_standard/automap_opencv_simple_standard_det/phase_detections.json',       'union clusters + material matches'));
    lines.push(F('automap_*/automap_opencv_simple_standard/automap_opencv_simple_standard_det/phase_all_boxes.png',         'all detection boxes overlay'));
    lines.push(F('automap_*/automap_opencv_simple_standard/automap_opencv_simple_standard_det/phase_all_unions.png',        'all union regions'));
    lines.push(F('automap_*/automap_opencv_simple_standard/automap_opencv_simple_standard_det/phase_matches.png',           'matched regions'));
    lines.push(F('automap_*/automap_opencv_simple_standard/automap_opencv_simple_standard_all_blobs.json',                  'all blobs per method'));
    lines.push(SEC('Per-element images'));
    lines.push(F('automap_*/automap_opencv_simple_standard/images/[El]_original.png',      'normalized per-element TIFF views'));
    lines.push(F('automap_*/automap_opencv_simple_standard/images/[El]_model_input.png',   'preprocessed (dilated) fed to OpenCV'));
    lines.push(F('automap_*/automap_opencv_simple_standard/images/materials_composite.png','all-element composite'));
    lines.push(SEC('VLM Cleanup'));
    lines.push(F('automap_*/vlm_cleanup/vlm_boxes.json',   'VLM region boxes (JSON) → used for fine scan queue'));
    lines.push(F('automap_*/vlm_cleanup/vlm_input.png',    'composite image sent to Claude'));
    lines.push(F('automap_*/vlm_cleanup/1_initial_boxes.png','OpenCV boxes before cleanup'));
    lines.push(F('automap_*/vlm_cleanup/2_library_boxes.png','material library matches'));
    lines.push(F('automap_*/vlm_cleanup/3_vlm_boxes.png',  'final VLM-cleaned boxes'));
    lines.push(F('automap_*/vlm_cleanup/prompt.txt',        'full prompt sent to Claude'));
    lines.push(F('automap_*/vlm_cleanup/reply.txt',         'raw Claude response'));
    lines.push(F('automap_*/vlm_cleanup/cleanup.json',      'full VLM cleanup result JSON'));
    lines.push(F('automap_*/automap_opencv_simple_standard/scan_N_[El].tiff', 'element TIFF files used for detection'));
  });

  box.innerHTML = lines.join('');
  box.hidden = false;
}

$('btn-load-run').addEventListener('click', () => {
  $('prev-runs-panel').hidden = !$('prev-runs-panel').hidden;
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
  A.hiddenElements.clear();
  A.selectedElement = null;
  $('run-progress-fill').style.width = '60%';
  $('run-progress-label').textContent = 'Steps 1-2 done. Ready for VLM cleanup.';
  $('run-status').textContent = `Done — ${Object.keys(A.samples).length} sample(s)`;
  $('btn-vlm').disabled = false;
  renderDetections(); renderMaterial();

  // Compact file listing under the run buttons
  if (res.file_manifest) {
    const fm = res.file_manifest;
    const rows = (fm.files || []).map(f => {
      const link = f.url
        ? `<a href="${f.url}" target="_blank">${f.path}</a>`
        : `<span class="fi-path">${f.path}</span>`;
      return `<div class="fi-row">${link}<span class="fi-desc">— ${f.desc}</span></div>`;
    }).join('');
    $('run-files-info').innerHTML =
      `<div style="margin-bottom:4px"><span class="mut" style="font-size:11px">Saved to </span>` +
      `<span class="fi-dir">${fm.run_dir_abs}</span></div>` + rows;
    $('run-files-info').hidden = false;
  }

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
  refreshKeyStatus();   // update key status to show any new error
  toast('VLM cleanup complete. Switch to VLM Cleanup tab.');
});

/* ══════════════════════════════════════════════════════════════
   Detection tab — combined SVG overlay, colored by element
   ══════════════════════════════════════════════════════════════ */

function _detectImgSrc(sample) {
  if (A.detectView === 'composite') return sample.base_image;
  const el = A.selectedElement || sample.elements?.[0];
  const imgs = sample.el_images?.[el] || {};
  return (A.detectElView === 'input' ? imgs.input : null) || imgs.original || sample.base_image;
}

function _detectBoxColor(sample, el) {
  // Composite mode: match the actual color in the composite image
  // Per-element mode: use benchmark palette on grayscale background
  return A.detectView === 'composite'
    ? (sample.element_composite_colors?.[el] || elColor(el))
    : elColor(el);
}

function renderDetections() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;

  // Show/hide model-input toggle
  $('detect-el-view-ctl').hidden = A.detectView !== 'element';

  // File origin label next to heading
  if (A.runDir && sample) {
    const sName  = A.currentSample || Object.keys(A.samples)[0] || 'automap_0';
    const base   = `${A.runDir}/${sName}/automap_opencv_simple_standard`;
    const el     = A.selectedElement || sample.elements?.[0] || '?';
    const src    = A.detectView === 'element'
      ? `${base}/images/${el}_${A.detectElView}.png`
      : `${base}/images/materials_composite.png · ${A.runDir}/results.json`;
    $('detect-file-info').textContent = src;
  }

  // Element legend
  const ul = $('element-list');
  ul.replaceChildren();
  for (const el of (sample.elements || [])) {
    const count = (sample.element_boxes?.[el] || []).length;
    const li    = document.createElement('li');
    const on    = A.detectView === 'composite'
                  ? !A.hiddenElements.has(el)
                  : el === (A.selectedElement || sample.elements?.[0]);
    if (on) li.classList.add('sel');
    li.innerHTML =
      `<i class="dot" style="background:${_detectBoxColor(sample, el)}"></i>` +
      `<span>${el}</span>` +
      `<span class="mut" style="font-size:11px;margin-left:auto">${count}</span>`;
    li.onclick = () => {
      if (A.detectView === 'composite') {
        if (A.hiddenElements.has(el)) A.hiddenElements.delete(el); else A.hiddenElements.add(el);
        renderDetections();
      } else {
        A.selectedElement = el;
        renderDetections();
      }
    };
    ul.append(li);
  }

  // Stats
  const st = sample.stats || {};
  $('detect-stats').hidden = false;
  $('detect-stats').innerHTML =
    `<div class="stat-box"><b>${st.total_element_boxes ?? '—'}</b><span>total boxes</span></div>` +
    `<div class="stat-box"><b>${st.library_regions ?? '—'}</b><span>R-regions</span></div>`;

  // Load image
  const src = _detectImgSrc(sample);
  if (src) {
    const img = $('detect-img');
    const load = () => {
      $('detect-placeholder').hidden = true;
      $('detect-stage').hidden = false;
      fitDetectStage();
      renderDetectionSVG();
    };
    if (img.src !== src) { img.onload = load; img.src = src; }
    else if (img.complete) load();
  }
}

function renderDetectionSVG() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;
  const svg = $('detect-svg');
  svg.replaceChildren();
  if (!A.showDetectBoxes) return;

  const shape  = sample.shape || [150, 150];
  const orig_h = shape[0], orig_w = shape[1];
  svg.setAttribute('viewBox', `0 0 ${orig_w} ${orig_h}`);

  // In per-element mode show only the selected element; composite shows all non-hidden
  const activeEl = A.detectView === 'element' ? (A.selectedElement || sample.elements?.[0]) : null;

  for (const [el, boxes] of Object.entries(sample.element_boxes || {})) {
    if (A.detectView === 'element' && el !== activeEl) continue;
    if (A.detectView === 'composite' && A.hiddenElements.has(el)) continue;
    const color = _detectBoxColor(sample, el);
    boxes.forEach((box, idx) => {
      const x = box.x1 * orig_w, y = box.y1 * orig_h;
      const w = (box.x2 - box.x1) * orig_w, h = (box.y2 - box.y1) * orig_h;
      const rect = svgEl('rect', {
        x: x.toFixed(2), y: y.toFixed(2),
        width:  Math.max(0.5, w).toFixed(2),
        height: Math.max(0.5, h).toFixed(2),
        stroke: color, 'stroke-width': '1.5',
        'vector-effect': 'non-scaling-stroke',
        fill: 'transparent',
      });
      rect.addEventListener('mouseenter', (e) => {
        rect.setAttribute('fill', color + '28');
        if (A.showTooltips) {
          const html =
            tHead(`${el} · box #${idx + 1} of ${boxes.length}`) +
            tLoc(box, shape) +
            tRow('Element:', elSpan(el)) +
            tUm(box, shape, sample.calibration || {});
          showTip(html, e);
        }
      });
      rect.addEventListener('mouseleave', () => {
        rect.setAttribute('fill', 'transparent');
        hideTip();
      });
      svg.append(rect);
    });
  }
}

function fitDetectStage() {
  const scroll = document.querySelector('.detect-stage-scroll');
  const stage  = $('detect-stage');
  const img    = $('detect-img');
  if (!img.naturalWidth || stage.hidden) return;
  if (!scroll || scroll.clientHeight === 0) return;   // tab not yet visible
  const W = img.naturalWidth, H = img.naturalHeight;
  const scale = Math.min((scroll.clientWidth - 4) / W, (scroll.clientHeight - 4) / H);
  stage.style.width  = Math.round(W * scale) + 'px';
  stage.style.height = Math.round(H * scale) + 'px';
}

$('detect-svg').addEventListener('mousemove', positionTip);
$('material-svg').addEventListener('mousemove', positionTip);

/* ── Boxes / tooltips toggle buttons ── */
function wireToggle(ctlId, onFn, offFn) {
  document.querySelectorAll(`#${ctlId} .seg`).forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll(`#${ctlId} .seg`).forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      (btn.dataset.val === 'on' ? onFn : offFn)();
    });
  });
}
function wireSeg(id, fn) {
  document.querySelectorAll(`#${id} .seg`).forEach(btn =>
    btn.addEventListener('click', () => {
      document.querySelectorAll(`#${id} .seg`).forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      fn(btn.dataset.val);
    }));
}
wireSeg('detect-view-ctl', val => {
  A.detectView = val;
  if (val === 'element' && !A.selectedElement) {
    A.selectedElement = A.samples[A.currentSample]?.elements?.[0] || null;
  }
  renderDetections();
});
wireSeg('detect-el-view-ctl', val => { A.detectElView = val; renderDetections(); });
wireToggle('detect-boxes-ctl',
  () => { A.showDetectBoxes = true;  renderDetectionSVG(); },
  () => { A.showDetectBoxes = false; renderDetectionSVG(); hideTip(); });
wireToggle('detect-tips-ctl',
  () => { A.showTooltips = true; },
  () => { A.showTooltips = false; hideTip(); });
wireToggle('mat-boxes-ctl',
  () => { A.showMatBoxes = true;  renderMaterialSVG(); },
  () => { A.showMatBoxes = false; renderMaterialSVG(); hideTip(); });
wireToggle('mat-tips-ctl',
  () => { A.showTooltips = true; },
  () => { A.showTooltips = false; hideTip(); });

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
  if (!$('shape-stage').hidden)   fitStage();
  if (!$('detect-stage').hidden)  fitDetectStage();
  if (!$('mat-stage').hidden)     fitMatStage();
  if (!$('vlm-stage').hidden)     fitVlmStage();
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

  if (mode === 'automap' || mode === 'queue') {
    $('topbar-title').textContent    = mode === 'queue' ? 'AutoMap + Queue' : 'Automap Offline';
    $('topbar-subtitle').textContent = mode === 'queue'
      ? 'HXN · Detection + fine scan queue submission'
      : 'HXN · OpenCV detection + VLM cleanup on existing TIFFs';
    // Offline: show detection buttons; Queue: hide buttons, rename heading
    const isQueue = mode === 'queue';
    $('run-pipeline-btns').hidden = isQueue;
    if (isQueue) {
      $('run-pipeline-heading').innerHTML =
        '<span style="color:var(--blue-60);font-weight:600">Files created from pipeline</span>';
    } else {
      $('run-pipeline-heading').innerHTML =
        'Run pipeline <span class="mut" style="font-weight:400;font-size:12.5px">' +
        '— OpenCV detection + VLM cleanup on existing TIFFs</span>';
    }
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

  // Re-fit stages now that the tab is visible (they may have been sized while hidden)
  const tabPrefix = { detections: 'detect', material: 'mat', vlm: 'vlm' }[name];
  if (tabPrefix) {
    // Re-render mosaic grid with correct dimensions (was 0 when tab was hidden)
    if ($(`${tabPrefix}-mosaic-wrap`) && !$(`${tabPrefix}-mosaic-wrap`).hidden) {
      renderMosaicGrid(tabPrefix);
    }
    // Re-fit single-tile stage
    if (name === 'detections' && !$('detect-stage').hidden) { fitDetectStage(); renderDetectionSVG(); }
    if (name === 'material'   && !$('mat-stage').hidden)    { fitMatStage(); renderMaterialSVG(); }
    if (name === 'vlm'        && !$('vlm-stage').hidden)    { fitVlmStage(); renderVlmSVG(); }
  }

  // Start/stop queue polling
  if (name === 'queue') startQueuePoll(); else stopQueuePoll();
}

function goHome() {
  $('home-screen').hidden = false;
  $('topbar').hidden = true;
  stopQueuePoll();
  ['tab-config','tab-detections','tab-material','tab-vlm','tab-queue','tab-shape']
    .forEach(id => $(id).hidden = true);
}
$('btn-home').addEventListener('click', goHome);

/* ── Queue staging helpers (shared by material card clicks and VLM card clicks) ── */

function _stageFromBox(r, source) {
  const [x, y, w, h] = r.box;
  Q.staged.push({ label: r.label, cx_px: x + w / 2, cy_px: y + h / 2,
                  w_px: w, h_px: h, source, elements: r.elements || [] });
}

function _stageFromVlmBox(b, source) {
  const bx     = b.box || b;   // coords are nested under b.box
  const shape  = A.samples[A.currentSample]?.shape || [150, 150];
  const orig_h = shape[0], orig_w = shape[1];
  const cx_px  = (bx.x1 + bx.x2) / 2 * orig_w;
  const cy_px  = (bx.y1 + bx.y2) / 2 * orig_h;
  const w_px   = (bx.x2 - bx.x1) * orig_w;
  const h_px   = (bx.y2 - bx.y1) * orig_h;
  Q.staged.push({ label: b.label, cx_px, cy_px, w_px, h_px, source, elements: b.elements || [] });
}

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
      ? '<span style="font-size:10.5px;background:var(--vlm-red-bg);color:var(--vlm-red);padding:1px 5px;border-radius:3px">VLM</span>'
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
      `<td style="font-size:11.5px;background:${item.source==='vlm'?'var(--vlm-red-bg)':'var(--blue-5)'};
          color:${item.source==='vlm'?'var(--vlm-red)':'var(--blue-60)'};padding:2px 7px;border-radius:3px;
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

/* ══════════════════════════════════════════════════════════════
   Material tab — SVG-overlaid composite + region info cards
   ══════════════════════════════════════════════════════════════ */

/* Build a compact file-location block for the sidebar */
function fileLocBlock(dir, entries) {
  const rows = entries.map(e =>
    `<div class="file-loc-entry">` +
    `<span class="file-loc-name">${e.name}</span>` +
    `<span class="file-loc-desc">${e.desc}</span>` +
    `</div>`
  ).join('');
  return `<div class="file-loc-block"><div class="file-loc-dir">${dir}</div>${rows}</div>`;
}

function renderMaterial() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;

  // Load composite (same base_image as detection tab)
  if (sample.base_image) {
    const img = $('material-img');
    img.onload = () => {
      $('mat-placeholder').hidden = true;
      $('mat-stage').hidden = false;
      fitMatStage();
      renderMaterialSVG();
    };
    if (img.src !== sample.base_image) {
      img.src = sample.base_image;
    } else if (img.complete) {
      $('mat-placeholder').hidden = true;
      $('mat-stage').hidden = false;
      fitMatStage();
      renderMaterialSVG();
    }
  }

  // Stats
  const st = sample.stats || {};
  $('material-stats').hidden = false;
  $('material-stats').innerHTML =
    `<div class="stat-box"><b>${st.library_regions ?? '—'}</b><span>R-regions</span></div>` +
    `<div class="stat-box"><b>${st.overlap_pairs ?? '—'}</b><span>overlap pairs</span></div>`;

  // Detection file locations
  if (A.runDir) {
    const sName  = A.currentSample || Object.keys(A.samples)[0];
    const n    = (sample.elements || []).length;
    const base = `${A.runDir}/${sName}/automap_opencv_simple_standard`;
    $('material-output-paths').innerHTML =
      fileLocBlock(`${base}/images/`, [
        { name: `[El]_original.png ×${n}`,    desc: 'raw normalized per-element TIFFs' },
        { name: `[El]_model_input.png ×${n}`, desc: 'preprocessed (dilated) fed to OpenCV' },
        { name: 'materials_composite.png',     desc: 'all-element composite (displayed above)' },
      ]) +
      fileLocBlock(`${base}/automap_opencv_simple_standard_det/`, [
        { name: 'phase_detections.json',       desc: 'union regions + material matches' },
        { name: 'MASTER_raw_detections.json',  desc: 'all raw blob positions' },
        { name: 'fine_scans_table_*.csv',      desc: 'queue-ready scan positions' },
      ]);
    $('material-output-info').hidden = false;
  }

  renderRegionCards(sample.regions || []);
}

function renderMaterialSVG() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;
  const svg = $('material-svg');
  svg.replaceChildren();
  if (!A.showMatBoxes) return;

  const shape  = sample.shape || [150, 150];
  const orig_h = shape[0], orig_w = shape[1];
  svg.setAttribute('viewBox', `0 0 ${orig_w} ${orig_h}`);

  (sample.regions || []).forEach(r => {
    const bn = r.box_norm;
    if (!bn) return;
    const x = bn.x1 * orig_w, y = bn.y1 * orig_h;
    const w = (bn.x2 - bn.x1) * orig_w, h = (bn.y2 - bn.y1) * orig_h;
    const isStaged = Q.staged.some(s => s.label === r.label && s.source === 'material');
    const g = svgEl('g', {'data-label': r.label, style: 'cursor:pointer'});

    const baseStroke = isStaged ? '#2e7d32' : '#00e5ff';
    const baseFill   = isStaged ? 'rgba(46,125,50,.18)' : 'transparent';
    const rect = svgEl('rect', {
      x: x.toFixed(2), y: y.toFixed(2),
      width: Math.max(0.5, w).toFixed(2), height: Math.max(0.5, h).toFixed(2),
      stroke: baseStroke, 'stroke-width': '1.5',
      'vector-effect': 'non-scaling-stroke', fill: baseFill,
    });

    const fs = Math.max(3, Math.min(10, h * 0.35));
    const lbl = svgEl('text', {
      x: (x + w / 2).toFixed(2), y: (y + h / 2).toFixed(2),
      fill: baseStroke, 'font-size': fs.toFixed(1),
      'text-anchor': 'middle', 'dominant-baseline': 'central',
      'vector-effect': 'non-scaling-stroke',
      style: 'font-weight:700;font-family:monospace;pointer-events:none',
    });
    lbl.textContent = r.label;

    const setHL = (on) => {
      if (isStaged) return;  // don't override green when staged
      rect.setAttribute('fill',         on ? '#00e5ff22' : 'transparent');
      rect.setAttribute('stroke-width', on ? '2.5' : '1.5');
      document.querySelectorAll('.region-card').forEach(c =>
        c.classList.toggle('hl', on && c.dataset.label === r.label));
      if (on) document.querySelector(`.region-card[data-label="${r.label}"]`)
                ?.scrollIntoView({ block: 'nearest' });
    };
    g.addEventListener('mouseenter', (e) => {
      setHL(true);
      if (A.showTooltips) showTip(matTipHTML(r, shape), e);
    });
    g.addEventListener('mouseleave', () => { setHL(false); hideTip(); });
    g.append(rect, lbl);
    svg.append(g);
  });
}

function renderRegionCards(regions) {
  const list = $('region-list');
  if (!list) return;
  $('region-list-count').textContent = regions.length ? `(${regions.length})` : '';
  list.replaceChildren();

  if (!regions.length) {
    list.innerHTML = '<p class="mut" style="font-size:13px;margin:4px 0">No regions found.</p>';
    return;
  }

  regions.forEach(r => {
    const isSelected = Q.staged.some(s => s.label === r.label && s.source === 'material');
    const card = document.createElement('div');
    card.className   = 'region-card' + (isSelected ? ' region-selected' : '');
    card.dataset.label = r.label;

    const chips = (r.elements || []).map(el =>
      `<span class="el-chip" style="background:${elColor(el)}">${el}</span>`
    ).join('');

    const confCls = r.confidence === 'high' ? 'conf-high'
                  : r.confidence === 'low'  ? 'conf-low' : 'conf-none';
    const confBadge = (r.confidence && r.confidence !== '—')
      ? `<span class="conf-badge ${confCls}">${r.confidence}</span>` : '';

    const ratioItems = Object.entries(r.ratios || {}).map(([el, pct]) => {
      const color = elColor(el);
      const barW  = Math.max(2, Math.round(pct * 0.5));
      return `<span class="ratio-item">` +
        `<span class="ratio-bar" style="background:${color};width:${barW}px"></span>` +
        `<span style="color:${color};font-weight:600">${el}</span>` +
        `<span class="mut">${pct.toFixed(1)}%</span></span>`;
    }).join('');

    const matLine = r.material === 'no library match'
      ? `<div class="region-no-match">no library match</div>`
      : `<div class="region-material">${r.material}</div>`;

    card.innerHTML =
      `<div class="region-card-top"><span class="region-label">${r.label}</span>${chips}${confBadge}</div>` +
      matLine +
      (ratioItems ? `<div class="region-ratios">${ratioItems}</div>` : '');

    // Click toggles staged state
    card.addEventListener('click', () => {
      const idx = Q.staged.findIndex(s => s.label === r.label && s.source === 'material');
      if (idx >= 0) Q.staged.splice(idx, 1);
      else _stageFromBox(r, 'material');
      renderRegionCards(regions);
      renderMaterialSVG();
      renderStagedList();
    });

    // Hover syncs with SVG (only when not selected)
    const setHL = (on) => {
      if (isSelected) return;
      card.classList.toggle('hl', on);
      document.querySelectorAll('#material-svg g').forEach(g => {
        const mine = g.dataset.label === r.label;
        g.querySelector('rect')?.setAttribute('fill',         (on && mine) ? '#00e5ff22' : 'transparent');
        g.querySelector('rect')?.setAttribute('stroke-width', (on && mine) ? '2.5' : '1.5');
      });
    };
    card.addEventListener('mouseenter', () => setHL(true));
    card.addEventListener('mouseleave', () => setHL(false));
    list.append(card);
  });
}

function fitMatStage() {
  const scroll = document.querySelector('.mat-stage-scroll');
  const stage  = $('mat-stage');
  const img    = $('material-img');
  if (!img.naturalWidth || stage.hidden) return;
  if (!scroll || scroll.clientHeight === 0) return;   // tab not yet visible
  const W = img.naturalWidth, H = img.naturalHeight;
  const scale = Math.min((scroll.clientWidth - 4) / W, (scroll.clientHeight - 4) / H);
  stage.style.width  = Math.round(W * scale) + 'px';
  stage.style.height = Math.round(H * scale) + 'px';
}

function renderVlmCleanup() {
  const sample = A.vlmSamples[A.currentSample];
  if (!sample) return;

  // Use clean composite (no baked-in yellow boxes) as background; SVG draws the red result boxes
  const imgSrc = A.samples[A.currentSample]?.base_image || sample.vlm_input_image;
  if (imgSrc) {
    const img = $('vlm-img');
    const load = () => {
      $('vlm-placeholder').hidden = true;
      $('vlm-stage').hidden = false;
      fitVlmStage();
      renderVlmSVG();
    };
    if (img.src !== imgSrc) { img.onload = load; img.src = imgSrc; }
    else if (img.complete) load();
  }

  // API error display
  if (sample.error) {
    $('vlm-error-msg').textContent = sample.error;
    $('vlm-error-box').hidden = false;
  } else {
    $('vlm-error-box').hidden = true;
  }

  if (sample.summary) $('vlm-summary').textContent = sample.summary;
  const st = sample.stats || {};
  $('vlm-stats').hidden = false;
  $('vlm-stats').innerHTML =
    `<div class="stat-box"><b>${st.library_regions ?? '—'}</b><span>R-regions in</span></div>` +
    `<div class="stat-box"><b>${st.vlm_boxes ?? '—'}</b><span>boxes out</span></div>` +
    `<div class="stat-box"><b>${st.regions_merged ?? '—'}</b><span>regions merged</span></div>` +
    `<div class="stat-box"><b style="color:var(--good)">${st.overlap_pairs_library ?? '—'} → ${st.overlap_pairs_vlm ?? '—'}</b><span>overlap pairs</span></div>`;

  // Prompt card
  const promptCard = $('vlm-prompt-card');
  if (sample.prompt) {
    $('vlm-prompt-text').textContent = sample.prompt;
    promptCard.hidden = false;
    $('vlm-prompt-wrap').hidden = true;
    $('btn-vlm-prompt').textContent = 'Show';
  } else {
    promptCard.hidden = true;
  }

  // VLM output file locations
  if (A.runDir) {
    const sName = A.currentSample || Object.keys(A.vlmSamples)[0];
    const dir   = `${A.runDir}/${sName}/vlm_cleanup/`;
    $('vlm-output-paths').innerHTML = fileLocBlock(dir, [
      { name: 'vlm_input.png',   desc: 'composite image sent to Claude' },
      { name: '3_vlm_boxes.png', desc: 'VLM-cleaned boxes on composite' },
      { name: 'prompt.txt',      desc: 'full prompt + Claude response' },
    ]);
    $('vlm-output-info').hidden = false;
  }

  // VLM region cards
  renderVlmRegionCards(sample.boxes || []);
  $('vlm-regions-card').hidden = !(sample.boxes?.length > 0);
}

const VLM_RED = '#ff5a4d';

function renderVlmSVG() {
  const sample = A.vlmSamples[A.currentSample];
  if (!sample) return;
  const svg = $('vlm-svg');
  svg.replaceChildren();

  (sample.boxes || []).forEach((b) => {
    const lbl      = b.label || 'V?';
    const bx       = b.box || b;   // coords nested under b.box
    const matName  = b.library?.[0]?.name || 'no library match';
    const matConf  = b.library?.[0]?.confidence || '';
    const isStaged = Q.staged.some(s => s.label === lbl && s.source === 'vlm');
    const color    = isStaged ? '#2e7d32' : VLM_RED;
    const fillCol  = isStaged ? 'rgba(46,125,50,.18)' : 'transparent';

    const g = svgEl('g', {'data-label': lbl, style: 'cursor:pointer'});
    const w = bx.x2 - bx.x1, h = bx.y2 - bx.y1;
    const rect = svgEl('rect', {
      x: bx.x1, y: bx.y1, width: Math.max(0.005, w), height: Math.max(0.005, h),
      stroke: color, 'stroke-width': '1.5',
      'vector-effect': 'non-scaling-stroke', fill: fillCol,
    });
    const lblEl = svgEl('text', {
      x: bx.x1 + w / 2, y: bx.y1 + h / 2,
      fill: color, 'font-size': '0.025',
      'text-anchor': 'middle', 'dominant-baseline': 'central',
      'vector-effect': 'non-scaling-stroke',
      style: 'font-weight:700;font-family:monospace;pointer-events:none',
    });
    lblEl.textContent = lbl;

    g.addEventListener('mouseenter', (e) => {
      if (!isStaged) {
        rect.setAttribute('fill', VLM_RED + '22');
        rect.setAttribute('stroke-width', '2.5');
      }
      document.querySelectorAll('.vlm-card').forEach(c =>
        c.classList.toggle('hl', c.dataset.label === lbl));
      document.querySelector(`.vlm-card[data-label="${lbl}"]`)
        ?.scrollIntoView({ block: 'nearest' });
      if (A.showTooltips) {
        const tipHtml = tHead(`${lbl} · VLM region`) +
          tLoc(bx, A.samples[A.currentSample]?.shape || [150, 150]) +
          tRow('Elements:', (b.elements||[]).map(elSpan).join(', ') || tDim('—')) +
          (matName !== 'no library match'
            ? tRow('Material:', `${matName} ${tDim('(' + matConf + ')')}`)
            : tRow('Material:', tDim('no library match'))) +
          (b.merged_from?.length > 1 ? tRow('Merged from:', b.merged_from.join(', ')) : '') +
          (b.note ? tRow('Note:', b.note.slice(0, 120)) : '');
        showTip(tipHtml, e);
      }
    });
    g.addEventListener('mouseleave', () => {
      if (!isStaged) {
        rect.setAttribute('fill', 'transparent');
        rect.setAttribute('stroke-width', '1.5');
      }
      document.querySelectorAll('.vlm-card').forEach(c => c.classList.remove('hl'));
      hideTip();
    });
    // Click on SVG box also toggles staging (same as clicking the card)
    g.addEventListener('click', () => {
      const idx = Q.staged.findIndex(s => s.label === lbl && s.source === 'vlm');
      if (idx >= 0) Q.staged.splice(idx, 1);
      else _stageFromVlmBox(b, 'vlm');
      renderVlmRegionCards(sample.boxes || []);
      renderVlmSVG();
      renderStagedList();
      $('btn-send-queue').disabled = Q.staged.length === 0 || !A.selectedConfig;
    });
    g.append(rect, lblEl);
    svg.append(g);
  });
}
$('vlm-svg').addEventListener('mousemove', positionTip);

function renderVlmRegionCards(boxes) {
  const list = $('vlm-region-list');
  if (!list) return;
  $('vlm-region-count').textContent = boxes.length ? `(${boxes.length})` : '';
  list.replaceChildren();
  if (!boxes.length) {
    list.innerHTML = '<p class="mut" style="font-size:13px;margin:4px 0">No VLM regions.</p>';
    return;
  }
  boxes.forEach(b => {
    const lbl      = b.label || 'V?';
    const isSelected = Q.staged.some(s => s.label === lbl && s.source === 'vlm');
    const card = document.createElement('div');
    card.className     = 'region-card vlm-card' + (isSelected ? ' region-selected' : '');
    card.dataset.label = lbl;
    card.style.borderColor = '';  // CSS handles: neutral default, red when .region-selected

    const chips = (b.elements || []).map(el =>
      `<span class="el-chip" style="background:${elColor(el)}">${el}</span>`
    ).join('');

    const matName = b.library?.[0]?.name;
    const matConf = b.library?.[0]?.confidence || '';
    const matLine = (matName && matName !== 'no library match')
      ? `<div class="region-material">${matName} <span class="mut" style="font-size:11px">(${matConf})</span></div>`
      : `<div class="region-no-match">no library match</div>`;

    const mergedLine = (b.merged_from?.length > 1)
      ? `<div class="mut" style="font-size:11px">merged ${b.merged_from.join(', ')}</div>` : '';

    const noteLine = b.note
      ? `<p class="mut" style="font-size:11px;margin:3px 0 0;line-height:1.4">${b.note.slice(0, 90)}${b.note.length > 90 ? '…' : ''}</p>` : '';

    card.innerHTML =
      `<div class="region-card-top">` +
        `<span class="region-label">${lbl}</span>` +
        chips +
      `</div>` +
      matLine + mergedLine + noteLine;

    // Click toggles staged
    card.addEventListener('click', () => {
      const idx = Q.staged.findIndex(s => s.label === lbl && s.source === 'vlm');
      if (idx >= 0) Q.staged.splice(idx, 1);
      else _stageFromVlmBox(b, 'vlm');
      renderVlmRegionCards(boxes);
      renderVlmSVG();
      renderStagedList();
    });

    // Hover syncs with SVG
    card.addEventListener('mouseenter', () => {
      card.classList.add('hl');
      document.querySelectorAll('#vlm-svg g').forEach(g => {
        if (g.dataset.label === lbl && !isSelected) {
          g.querySelector('rect')?.setAttribute('fill', VLM_RED + '22');
          g.querySelector('rect')?.setAttribute('stroke-width', '2.5');
        }
      });
    });
    card.addEventListener('mouseleave', () => {
      card.classList.remove('hl');
      document.querySelectorAll('#vlm-svg g').forEach(g => {
        if (g.dataset.label === lbl && !isSelected) {
          g.querySelector('rect')?.setAttribute('fill', 'transparent');
          g.querySelector('rect')?.setAttribute('stroke-width', '1.5');
        }
      });
    });
    list.append(card);
  });
}

function fitVlmStage() {
  const scroll = document.querySelector('.vlm-stage-scroll');
  const stage  = $('vlm-stage');
  const img    = $('vlm-img');
  if (!img.naturalWidth || stage.hidden) return;
  if (!scroll || scroll.clientHeight === 0) return;
  const W = img.naturalWidth, H = img.naturalHeight;
  const scale = Math.min((scroll.clientWidth - 4) / W, (scroll.clientHeight - 4) / H);
  stage.style.width  = Math.round(W * scale) + 'px';
  stage.style.height = Math.round(H * scale) + 'px';
}

$('btn-vlm-prompt').addEventListener('click', () => {
  const wrap = $('vlm-prompt-wrap');
  wrap.hidden = !wrap.hidden;
  $('btn-vlm-prompt').textContent = wrap.hidden ? 'Show' : 'Hide';
});

/* ══════════════════════════════════════════════════════════════
   API Key management
   ══════════════════════════════════════════════════════════════ */

async function refreshKeyStatus() {
  const res = await api('GET', '/api/key/status');
  const dot    = $('key-dot');
  const label  = $('key-status-label');
  const errLbl = $('key-error-label');

  if (!res.ok) return;

  const hasKey = res.source !== 'none';
  const hasErr = !!res.last_error;

  const hasWarn = !!res.warning;
  dot.className = hasErr  ? 'queue-dot disconn'
                : hasWarn ? 'queue-dot busy'      // amber = key found but suspect
                : hasKey  ? 'queue-dot conn'
                :            'queue-dot';

  label.textContent = hasErr  ? `401 — key invalid/expired (${res.source})`
                    : hasWarn ? `⚠ ${res.source}`
                    : hasKey  ? `Key active — ${res.source}`
                    :           'No API key — VLM cleanup will fail';

  if (hasErr || hasWarn) {
    errLbl.textContent = res.last_error || res.warning;
    errLbl.hidden = false;
  } else {
    errLbl.hidden = true;
  }
}

$('btn-key-set').addEventListener('click', async () => {
  const key = $('key-input').value.trim();
  if (!key) { toast('Enter a key first', true); return; }
  const res = await api('POST', '/api/key/set', { key });
  if (res.ok) {
    $('key-input').value = '';
    toast('API key set for this session.');
    refreshKeyStatus();
  }
});

$('btn-key-clear').addEventListener('click', async () => {
  await api('POST', '/api/key/set', { key: '' });
  $('key-input').value = '';
  toast('API key cleared.');
  refreshKeyStatus();
});

/* ══════════════════════════════════════════════════════════════
   Coarse Scan
   ══════════════════════════════════════════════════════════════ */

const CS = {
  pollTimer:  null,
  prevStatus: 'idle',
  running:    false,
};
function COARSE_STATE_RUNNING() { return CS.running; }

// Status → human label + dot class
const COARSE_STATUS_INFO = {
  idle:     { label: 'idle',          dot: '' },
  starting: { label: 'starting…',     dot: 'queue-dot busy' },
  running:  { label: 'running',       dot: 'queue-dot busy' },
  stopping: { label: 'stopping…',     dot: 'queue-dot busy' },
  done:     { label: '✓ done',        dot: 'queue-dot conn' },
  stopped:  { label: '■ stopped',     dot: 'queue-dot' },
  error:    { label: '✗ error',       dot: 'queue-dot disconn' },
};

function _coarseStatusInfo(raw) {
  if (!raw) return COARSE_STATUS_INFO.idle;
  if (raw.startsWith('tile_'))    return { label: 'detecting…',     dot: 'queue-dot busy' };
  if (raw.startsWith('vlm_tile_')) return { label: 'VLM cleanup…',  dot: 'queue-dot busy' };
  return COARSE_STATUS_INFO[raw] || { label: raw, dot: 'queue-dot busy' };
}

$('btn-coarse-start').addEventListener('click', async () => {
  if (!A.selectedConfig) return;
  const vlm = $('coarse-vlm-check').checked;
  const btn = $('btn-coarse-start');
  btn.disabled = true; btn.textContent = 'Starting…';
  $('coarse-error-label').hidden = true;

  const res = await api('POST', '/api/coarse-scan/start', {
    config_path: A.selectedConfig.path,
    vlm_enabled: vlm,
  });

  btn.textContent = '▶ Run Pipeline';
  if (!res.ok) {
    btn.disabled = false;
    $('coarse-error-label').textContent = res.error || 'Start failed';
    $('coarse-error-label').hidden = false;
    toast(res.error || 'Coarse scan start failed', true);
    return;
  }
  $('btn-coarse-stop').disabled = false;
  $('coarse-log-box').hidden = false;
  // Pre-draw all gray dots immediately so grid appears at once
  if (res.total_tiles > 0) {
    renderCoarseTileGrid(0, res.total_tiles, 'running');
    $('coarse-tile-grid').hidden = false;
  }
  startCoarsePoll();
  toast('Coarse scan started.');
});

$('btn-coarse-stop').addEventListener('click', async () => {
  await api('POST', '/api/coarse-scan/stop', {});
  $('btn-coarse-stop').disabled = true;
  toast('Stop signal sent.');
});

$('btn-open-logs').addEventListener('click', async () => {
  const res = await api('POST', '/api/coarse-scan/open-logs', {});
  if (!res.ok) toast(`Could not open folder: ${res.path}`, true);
});

function startCoarsePoll() {
  if (CS.pollTimer) return;
  pollCoarseScan();
  CS.pollTimer = setInterval(pollCoarseScan, 2000);
}

function stopCoarsePoll() {
  clearInterval(CS.pollTimer);
  CS.pollTimer = null;
}

async function pollCoarseScan() {
  const res = await api('GET', '/api/coarse-scan/status');
  if (!res.ok) {
    // Server unreachable during run — show warning but keep polling
    $('coarse-status-label').textContent = 'server unreachable…';
    return;
  }
  renderCoarseStatus(res);

  const terminal = !res.running && ['done','stopped','error'].includes(res.status);
  if (terminal) {
    stopCoarsePoll();
    $('btn-coarse-start').disabled = !A.selectedConfig;
    $('btn-coarse-stop').disabled = true;
    if (res.status === 'done') {
      toast('Coarse scan done — loading tile results…');
      loadTileResults();
    }
  }
}

function renderCoarseStatus(res) {
  CS.running = !!res.running;
  const info = _coarseStatusInfo(res.status);
  $('coarse-dot').className   = info.dot || 'queue-dot';
  $('coarse-status-label').textContent = info.label;

  // Tile progress label
  if (res.tile_num && res.total_tiles) {
    $('coarse-tile-label').textContent = `Tile ${res.tile_num} / ${res.total_tiles}`;
    renderCoarseTileGrid(res.tile_num, res.total_tiles, res.status);
    $('coarse-tile-grid').hidden = false;
  }

  // DB / scan_id label
  if (res.db_connected !== null && res.db_connected !== undefined) {
    const scanStr = res.scan_id ? ` · scan_id=${res.scan_id}` : '';
    $('coarse-db-label').textContent = res.db_connected
      ? `DB ✓${scanStr}`
      : `DB offline — folder detection${scanStr}`;
  } else if (res.status === 'running' || res.status === 'starting') {
    const mode = A.selectedConfig ? '' : '';
    $('coarse-db-label').textContent = '';
  }

  // Error display
  if (res.error) {
    $('coarse-error-label').textContent = res.error;
    $('coarse-error-label').hidden = false;
  }

  // Log file path label
  if (res.log_file) {
    const fname = res.log_file.split('/').pop();
    $('coarse-log-file-label').textContent = fname;
    $('coarse-log-box').hidden = false;
  }

  // Log console
  const logLines = res.log_tail || [];
  if (logLines.length) {
    const pre = $('coarse-log');
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 10;
    pre.textContent = logLines.join('\n');
    if (atBottom) pre.scrollTop = pre.scrollHeight;
    $('coarse-log-box').hidden = false;
  }
}

function renderCoarseTileGrid(current, total, status) {
  const grid = $('coarse-tile-grid');
  const allDone = status === 'done' || status === 'stopped';
  const isVlm   = status && status.startsWith('vlm_tile_');
  // Only rebuild when something meaningful changes
  const _cacheKey = `${current}-${total}-${allDone}`;
  if (grid.dataset.cacheKey === _cacheKey) return;
  grid.dataset.cacheKey = _cacheKey;
  grid.replaceChildren();

  // Compute best grid width from total tiles (up to 10 per row)
  const cols = Math.min(total, 10);
  grid.style.gridTemplateColumns = `repeat(${cols}, 14px)`;
  grid.style.display = 'grid';
  grid.style.gap = '3px';
  for (let i = 1; i <= total; i++) {
    const cell = document.createElement('div');
    cell.title  = `Tile ${i}/${total}`;
    cell.style.cssText = 'width:14px;height:14px;border-radius:3px;transition:background .3s';
    cell.style.background =
      allDone                  ? '#4caf50'   // all green when done
      : i < current            ? '#4caf50'   // done tile — green
      : i === current && isVlm ? '#9c27b0'   // VLM step — purple
      : i === current          ? '#2196f3'   // detecting — blue
      :                          '#333';     // pending — dark gray
    grid.append(cell);
  }
}

/* ══════════════════════════════════════════════════════════════
   Mosaic tile grid — Detection / Material / VLM tabs
   ══════════════════════════════════════════════════════════════ */

const MG = {
  // 'all' = mosaic grid overview; any other value = sample key (e.g. 'automap_0')
  detect: 'all',
  mat:    'all',
  vlm:    'all',
  // zoom levels (1 = fit)
  detectZoom: 1,
  matZoom:    1,
  vlmZoom:    1,
};

/* ── Load tile results after pipeline completes ── */
async function loadTileResults(_silent = false) {
  const res = await api('GET', '/api/coarse-scan/tile-results');
  if (!res.ok || !res.samples) return;

  A.samples    = res.samples;
  A.vlmSamples = {};
  // Build vlmSamples from tile VLM data embedded in samples
  for (const [k, s] of Object.entries(res.samples)) {
    if (s.vlm) A.vlmSamples[k] = s.vlm;
  }
  A.currentSample = Object.keys(A.samples)[0] || null;
  A.hiddenElements.clear();
  A.selectedElement = null;

  buildTileSwitchers();
  renderMosaicAll();
  // Only auto-switch to Detections tab on live pipeline completion (not on manual load)
  if (!_silent && (A.mode === 'queue' || A.mode === 'automap')) showAutomapTab('detections');
  toast(`Loaded ${res.tile_count} tile(s). Showing all tiles — click any to focus.`);
}

/* ── Build tile switcher buttons for all three tabs ── */
function buildTileSwitchers() {
  const tiles = Object.keys(A.samples);
  if (!tiles.length) return;

  ['detect', 'mat', 'vlm'].forEach(tab => {
    const sw   = $(`${tab}-tile-switcher`);
    const wrap = $(`${tab}-tile-btns`);
    sw.hidden = false;
    wrap.replaceChildren();

    // "All" button
    const allBtn = document.createElement('button');
    allBtn.className   = 'tile-btn active';
    allBtn.textContent = '⊞ All';
    allBtn.addEventListener('click', () => setTileView(tab, 'all'));
    wrap.append(allBtn);

    // One button per tile
    tiles.forEach(tile => {
      const btn = document.createElement('button');
      btn.className   = 'tile-btn';
      btn.textContent = tile;
      btn.dataset.tile = tile;
      btn.addEventListener('click', () => setTileView(tab, tile));
      wrap.append(btn);
    });
  });
}

function setTileView(tab, tileKey) {
  MG[tab] = tileKey;
  MG[`${tab}Zoom`] = 1;

  // Update button active states
  document.querySelectorAll(`#${tab}-tile-btns .tile-btn`).forEach(btn => {
    const isAll  = btn.textContent === '⊞ All';
    btn.classList.toggle('active', tileKey === 'all' ? isAll : btn.dataset.tile === tileKey);
  });

  // Show/hide mosaic grid vs single stage
  const mosaic = $(`${tab}-mosaic-wrap`);
  const scroll = $(`${tab}-stage-scroll`);
  if (tileKey === 'all') {
    mosaic.hidden = false;
    if (scroll) scroll.hidden = true;
    renderMosaicGrid(tab);
  } else {
    mosaic.hidden = true;
    if (scroll) scroll.hidden = false;
    A.currentSample = tileKey;
    applyTabZoom(tab, 1);
    if (tab === 'detect')  { renderDetections(); }
    if (tab === 'mat')     { renderMaterial(); }
    if (tab === 'vlm')     { renderVlmCleanup(); }
  }
}

/* ── Render mosaic grid (all tiles at once) ── */
function renderMosaicAll() {
  renderMosaicGrid('detect');
  renderMosaicGrid('mat');
  renderMosaicGrid('vlm');
  // Start in "all" view
  ['detect', 'mat', 'vlm'].forEach(tab => setTileView(tab, 'all'));
}

function renderMosaicGrid(tab) {
  const tiles  = Object.keys(A.samples);
  const cols   = tiles.length <= 2 ? tiles.length : Math.ceil(Math.sqrt(tiles.length));
  const rows   = Math.ceil(tiles.length / cols);
  const wrap   = $(`${tab}-mosaic-wrap`);
  const grid   = $(`${tab}-mosaic-grid`);

  // Calculate square cell size that fits all tiles within the available viewport
  const GAP = 4, PAD = 8;
  const availW = (wrap.clientWidth  || 600) - PAD;
  const availH = (wrap.clientHeight || 400) - PAD;
  const cellW  = Math.floor((availW - (cols - 1) * GAP) / cols);
  const cellH  = Math.floor((availH - (rows - 1) * GAP) / rows);
  const cell_px = Math.max(60, Math.min(cellW, cellH)); // square, 60px min

  grid.style.gridTemplateColumns = `repeat(${cols}, ${cell_px}px)`;
  grid.style.gridTemplateRows    = `repeat(${rows}, ${cell_px}px)`;
  grid.replaceChildren();

  tiles.forEach(tile => {
    const sample = A.samples[tile];
    if (!sample?.base_image) return;

    const cell = document.createElement('div');
    cell.className = 'mosaic-cell';
    cell.dataset.tile = tile;
    cell.style.width  = cell_px + 'px';
    cell.style.height = cell_px + 'px';

    const img = document.createElement('img');
    img.src = sample.base_image;
    img.alt = tile;

    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    img.onload = () => {
      // VLM boxes are normalized [0,1]; detection/material boxes are in pixel coords
      if (tab === 'vlm') {
        svg.setAttribute('viewBox', '0 0 1 1');
        svg.setAttribute('preserveAspectRatio', 'none');
      } else {
        svg.setAttribute('viewBox', `0 0 ${sample.shape?.[1] || 150} ${sample.shape?.[0] || 150}`);
      }
      _drawMosaicBoxes(svg, sample, tab);
    };

    const lbl = document.createElement('div');
    lbl.className   = 'mosaic-label';
    lbl.textContent = tile;

    cell.append(img, svg, lbl);
    cell.addEventListener('click', () => setTileView(tab, tile));

    // Simple hover tooltip for the cell
    cell.addEventListener('mouseenter', () => cell.style.borderColor = 'var(--blue-60)');
    cell.addEventListener('mouseleave', () => cell.style.borderColor = '');

    grid.append(cell);
  });
}

function _drawMosaicBoxes(svg, sample, tab) {
  svg.replaceChildren();
  if (tab === 'detect') {
    // Draw element boxes
    for (const [el, boxes] of Object.entries(sample.element_boxes || {})) {
      const color = sample.element_composite_colors?.[el] || elColor(el);
      const [h, w] = sample.shape || [150, 150];
      boxes.forEach(box => {
        const r = svgEl('rect', {
          x: (box.x1 * w).toFixed(1), y: (box.y1 * h).toFixed(1),
          width: Math.max(0.5, (box.x2 - box.x1) * w).toFixed(1),
          height: Math.max(0.5, (box.y2 - box.y1) * h).toFixed(1),
          stroke: color, 'stroke-width': '2', fill: 'transparent',
          'vector-effect': 'non-scaling-stroke',
        });
        svg.append(r);
      });
    }
  } else if (tab === 'mat') {
    // Draw region boxes
    const [h, w] = sample.shape || [150, 150];
    (sample.regions || []).forEach(r => {
      const bn = r.box_norm;
      if (!bn) return;
      svg.append(svgEl('rect', {
        x: (bn.x1 * w).toFixed(1), y: (bn.y1 * h).toFixed(1),
        width: Math.max(0.5, (bn.x2 - bn.x1) * w).toFixed(1),
        height: Math.max(0.5, (bn.y2 - bn.y1) * h).toFixed(1),
        stroke: '#00e5ff', 'stroke-width': '2', fill: 'transparent',
        'vector-effect': 'non-scaling-stroke',
      }));
    });
  } else if (tab === 'vlm') {
    // Draw VLM boxes
    const vlm = A.vlmSamples[sample._tileKey] || sample.vlm;
    if (!vlm?.boxes) return;
    (vlm.boxes || []).forEach(b => {
      const bx = b.box || b;
      svg.append(svgEl('rect', {
        x: bx.x1, y: bx.y1,
        width: Math.max(0.005, bx.x2 - bx.x1), height: Math.max(0.005, bx.y2 - bx.y1),
        stroke: VLM_RED, 'stroke-width': '2', fill: 'transparent',
        'vector-effect': 'non-scaling-stroke',
      }));
    });
  }
}

/* ── Zoom controls ── */
function applyTabZoom(tab, level) {
  MG[`${tab}Zoom`] = level;
  const scroll = $(`${tab}-stage-scroll`);
  if (!scroll) return;
  const inner = scroll.firstElementChild?.tagName !== 'DIV' ? scroll : scroll;
  // Apply via CSS transform on the inner stage
  const stage = $(`${tab === 'detect' ? 'detect' : tab === 'mat' ? 'mat' : 'vlm'}-stage`);
  if (stage) {
    stage.style.transform       = level === 1 ? '' : `scale(${level})`;
    stage.style.transformOrigin = 'top left';
    // Expand scroll area to match scaled size
    if (level > 1) {
      scroll.style.overflow = 'auto';
    } else {
      scroll.style.overflow = 'hidden';
    }
  }
}

function wireZoom(tab) {
  $(`${tab}-zoom-in`).addEventListener('click', () => {
    applyTabZoom(tab, Math.min(4, MG[`${tab}Zoom`] * 1.5));
  });
  $(`${tab}-zoom-out`).addEventListener('click', () => {
    applyTabZoom(tab, Math.max(0.25, MG[`${tab}Zoom`] / 1.5));
  });
  $(`${tab}-zoom-reset`).addEventListener('click', () => setTileView(tab, 'all'));

  // Mouse wheel zoom on focused stage
  const scroll = $(`${tab}-stage-scroll`);
  if (scroll) {
    scroll.addEventListener('wheel', (e) => {
      if (MG[tab] === 'all') return;
      e.preventDefault();
      const delta = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      applyTabZoom(tab, Math.min(4, Math.max(0.25, MG[`${tab}Zoom`] * delta)));
    }, { passive: false });
  }
}
wireZoom('detect');
wireZoom('mat');
wireZoom('vlm');

/* ── Init ── */
loadConfigs();
refreshKeyStatus();
// Reconnect to any coarse scan state when the page loads
(async () => {
  const res = await api('GET', '/api/coarse-scan/status');
  if (!res.ok) return;

  // Always render status so dot/label are correct on load
  renderCoarseStatus(res);

  if (res.running) {
    // Pipeline mid-run — reconnect polling and show controls
    $('btn-coarse-stop').disabled = false;
    $('coarse-log-box').hidden = false;
    startCoarsePoll();
  } else if (res.status === 'done') {
    // Pipeline finished before this page load — load tile results silently.
    // Do NOT show "done" in status (would look like a stale run indicator);
    // just restore the grid so the tabs are populated.
    $('coarse-log-box').hidden = true;    // keep log hidden — user didn't run this session
    $('coarse-status-label').textContent = 'idle';  // reset visual to idle
    $('coarse-dot').className = 'queue-dot';
    const tileRes = await api('GET', '/api/coarse-scan/tile-results');
    if (tileRes.ok && tileRes.samples && Object.keys(tileRes.samples).length) {
      A.samples    = tileRes.samples;
      A.vlmSamples = {};
      for (const [k, s] of Object.entries(tileRes.samples)) {
        if (s.vlm) A.vlmSamples[k] = s.vlm;
      }
      A.currentSample = Object.keys(A.samples)[0] || null;
      A.hiddenElements.clear();
      A.selectedElement = null;
      buildTileSwitchers();
      renderMosaicAll();
    }
  } else {
    // Idle or fresh server — keep clean
    $('coarse-log-box').hidden = true;
    $('coarse-status-label').textContent = 'idle';
    $('coarse-dot').className = 'queue-dot';
  }
})();
