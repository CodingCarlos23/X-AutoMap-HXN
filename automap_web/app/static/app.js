'use strict';

const $ = id => document.getElementById(id);

const ELEMENT_COLORS = {
  Fe: '#ff5a4d', Ca: '#46d96b', S: '#4da3ff', Ti: '#ffd84d', K: '#d36bff', Si: '#4de3e3',
  Al: '#ff9040', Ba: '#b8e840', Cl: '#ff40b8', Cr: '#40e8b8', Mg: '#ffa0c8',
  Mn: '#c040ff', Ni: '#40b0ff', P: '#e8c040', Zn: '#d44080', Cu: '#40d4a0',
};

// App state
const A = {
  configs: [],
  selectedConfig: null,
  runDir: null,
  samples: {},          // from run-detection: {sampleName: {elements, element_images, library_image, stats}}
  vlmSamples: {},       // from run-vlm-cleanup
  currentSample: null,
  currentElement: null,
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

/* ── Tab switching ── */
document.querySelectorAll('.tabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach(b => b.setAttribute('aria-selected', b === btn));
    const target = 'tab-' + btn.dataset.tab;
    document.querySelectorAll('.tab').forEach(p => {
      if (p.id === target) p.removeAttribute('hidden'); else p.setAttribute('hidden', '');
    });
  });
});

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
    $('ci-sample').textContent = '—';
    $('ci-model').textContent  = '—';
    $('btn-detect').disabled   = true;
    $('btn-vlm').disabled      = true;
    $('status-badge').textContent = 'no config';
    $('status-badge').className   = 'badge';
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

  A.runDir   = res.run_dir;
  A.samples  = res.samples || {};
  A.currentSample = Object.keys(A.samples)[0] || null;

  $('run-progress-fill').style.width = '60%';
  $('run-progress-label').textContent = 'Steps 1-2 done. Ready for VLM cleanup.';
  $('run-status').textContent = `Done — ${Object.keys(A.samples).length} sample(s)`;
  $('btn-vlm').disabled = false;

  renderDetections();
  renderMaterial();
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
    $('run-status').textContent = 'VLM failed.';
    return;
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
    const color = ELEMENT_COLORS[el] || '#999';
    li.innerHTML = `<i class="dot" style="background:${color}"></i>${el}`;
    if (el === A.currentElement) li.classList.add('sel');
    li.onclick = () => { A.currentElement = el; renderDetections(); };
    ul.append(li);
  }
  if (!A.currentElement && sample.elements?.length) A.currentElement = sample.elements[0];

  const img = $('detect-img');
  const imgData = sample.element_images?.[A.currentElement];
  if (imgData) {
    img.src = imgData;
    $('detect-viewer').hidden = false;
  }
  $('detect-el-label').textContent = A.currentElement ? `— ${A.currentElement}` : '';

  const st = sample.stats || {};
  $('detect-stats').hidden = false;
  $('detect-stats').innerHTML =
    `<div class="stat-box"><b>${st.total_element_boxes ?? '—'}</b><span>total boxes</span></div>`;
}

/* ── Render: Material tab ── */
function renderMaterial() {
  const sample = A.samples[A.currentSample];
  if (!sample) return;
  if (sample.library_image) {
    $('material-img').src = sample.library_image;
  }
  const st = sample.stats || {};
  $('material-stats').hidden = false;
  $('material-stats').innerHTML =
    `<div class="stat-box"><b>${st.library_regions ?? '—'}</b><span>R-regions</span></div>` +
    `<div class="stat-box"><b>${st.overlap_pairs ?? '—'}</b><span>overlap pairs</span></div>`;
}

/* ── Render: VLM Cleanup tab ── */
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
}

/* ── Init ── */
loadConfigs();
