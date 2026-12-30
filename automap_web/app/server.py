#!/usr/bin/env python3
"""
AutoMap Web — browser UI for the OpenCV + VLM cleanup pipeline.

Run (from repo root):
    pixi run automap-web          → http://localhost:8001

Storage:
    benchmarks/runs/<run>/        output from the detection pipeline
"""
import argparse
import base64
import io
import json
import os
import pathlib
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

APP      = pathlib.Path(__file__).resolve().parent
REPO     = APP.parent.parent
STATIC   = APP / "static"
BENCH    = REPO / "benchmarks"
CONFIGS  = REPO / "configs"
RUNS     = BENCH / "runs"
RUN_LOGS = REPO / "run_logs"
RUN_LOGS.mkdir(exist_ok=True)

# Make benchmark helpers importable
sys.path.insert(0, str(BENCH))
# Make src/automap_hxn importable (queue, utils)
sys.path.insert(0, str(REPO / "src"))

# ── Session state (in-memory, lives for the server process) ───────────────────
import datetime as _dt
QUEUE_HISTORY: list = []   # [{uid, label, cx_um, cy_um, submitted_at, status}]
MANUAL_API_KEY: str  = ""  # user-entered key override (never written to disk)
LAST_VLM_ERROR: str  = ""  # last VLM API error message, cleared on success

# ── Coarse scan state ─────────────────────────────────────────────────────────
COARSE_STATE: dict = {
    "running":      False,
    "status":       "idle",   # idle|starting|running|vlm_tile|done|error|stopped
    "tile_num":     0,
    "total_tiles":  0,
    "scan_id":      None,
    "db_connected": None,     # True / False / None (not checked yet)
    "vlm_enabled":  False,
    "log":          [],       # captured print lines from the coarse scan thread
    "error":        None,
    "tile_run_dirs": [],      # web benchmark run dirs created per tile during VLM
}
_COARSE_ABORT   = threading.Event()
_COARSE_THREAD: threading.Thread | None = None
_COARSE_THREAD_ID: int | None = None   # ident of running coarse-scan thread
_RUN_LOG_FILE = None                   # open file handle for current run log

# ── Stdout capture — mirrors all output to log file + coarse-thread capture ───
_ORIG_STDOUT = sys.stdout

class _LogCapture:
    """Write every line to real stdout, to the run log file, and (coarse-thread only)
    into COARSE_STATE["log"] so the web UI can display it."""
    def write(self, s):
        _ORIG_STDOUT.write(s)
        # Write everything to the log file while one is open
        if _RUN_LOG_FILE is not None:
            try:
                _RUN_LOG_FILE.write(s)
                _RUN_LOG_FILE.flush()
            except Exception:
                pass
        # Capture into the in-memory log for the UI (coarse-scan thread only)
        s2 = s.rstrip("\n").rstrip("\r")
        if s2 and _COARSE_THREAD_ID and threading.current_thread().ident == _COARSE_THREAD_ID:
            COARSE_STATE["log"].append(s2)
            if len(COARSE_STATE["log"]) > 200:
                COARSE_STATE["log"] = COARSE_STATE["log"][-200:]
    def flush(self):   _ORIG_STDOUT.flush()
    def __getattr__(self, n): return getattr(_ORIG_STDOUT, n)

sys.stdout = _LogCapture()


# ── helpers ───────────────────────────────────────────────────────────────────

def _b64_png(path: pathlib.Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _img_to_b64(rgb_array) -> str:
    import cv2
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def todo(what):
    return 501, {"ok": False, "todo": what}


def _norm_box_px(box, img) -> list:
    """Convert a normalized {x1,y1,x2,y2} dict to pixel [x,y,w,h] using img shape."""
    h, w = img.shape[:2]
    if isinstance(box, dict):
        x1 = int(box["x1"] * w);  y1 = int(box["y1"] * h)
        x2 = int(box["x2"] * w);  y2 = int(box["y2"] * h)
        return [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]
    # Already [x,y,w,h] pixel list
    return [int(v) for v in box]


# ── API handlers ──────────────────────────────────────────────────────────────

def list_configs(query, body):
    """GET /api/configs — list JSON configs in configs/ (recursive)"""
    if not CONFIGS.exists():
        return 200, {"ok": True, "configs": []}
    cfgs = []
    for p in sorted(CONFIGS.rglob("*.json")):
        try:
            d = json.loads(p.read_text())
            # Show subfolder prefix in name so duplicates are distinguishable
            rel = p.relative_to(CONFIGS)
            display_name = str(rel)   # e.g. "subdir/my_config.json"
            cfgs.append({
                "name":       display_name,
                "path":       str(p.relative_to(REPO)),
                "sample_dir": d.get("sample_dir", ""),
                "model":      d.get("vlm_cleanup", {}).get("model", d.get("vlm", {}).get("model", "?")),
            })
        except Exception:
            pass
    return 200, {"ok": True, "configs": cfgs}


def run_detection(query, body):
    """POST /api/run-detection  body: {config_path}
    Runs steps 1-2 (OpenCV detection + material library) via run_comparison.run().
    Returns combined base image, per-element normalized boxes, full region metadata,
    original scan shape, and calibration params for client-side µm conversion.
    """
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    config_path = body.get("config_path", "")
    if not config_path:
        return 400, {"ok": False, "error": "config_path required"}

    cfg_file = REPO / config_path
    if not cfg_file.exists():
        return 404, {"ok": False, "error": f"Config not found: {config_path}"}

    try:
        import run_comparison
        config = json.loads(cfg_file.read_text())

        # Load calibration from automap_config if present
        cal = {"mpp_x": 1.0, "mpp_y": 1.0, "true_origin_x": 0.0, "true_origin_y": 0.0}
        ac_path_str = config.get("automap_config", "")
        if ac_path_str:
            for base in (REPO, cfg_file.parent):
                ac_path = base / ac_path_str
                if ac_path.exists():
                    try:
                        cp = json.loads(ac_path.read_text()).get("calibration_params", {})
                        cal = {
                            "mpp_x":         float(cp.get("microns_per_pixel_x", 1.0)),
                            "mpp_y":         float(cp.get("microns_per_pixel_y", 1.0)),
                            "true_origin_x": float(cp.get("true_origin_x", 0.0)),
                            "true_origin_y": float(cp.get("true_origin_y", 0.0)),
                        }
                    except Exception:
                        pass
                    break

        print(f"[detection] running steps 1-2 from {cfg_file.name} …", flush=True)
        t0 = time.time()
        run_dir = run_comparison.run(config, cfg_file.resolve(), no_vlm=True)
        print(f"[detection] done in {time.time()-t0:.1f}s → {run_dir}", flush=True)

        results_path = run_dir / "results.json"
        results = json.loads(results_path.read_text())

        from opencv_vlm_cleanup import composite_rgb, upscale

        OC = "opencv:simple:standard"
        samples_out = {}
        for s, sd in results.get("samples", {}).items():
            elements = list(sd.get("elements", {}).keys())
            sample_dir = run_dir / s / "automap_opencv_simple_standard"

            tiffs = []
            for el in elements:
                ef = sd["elements"][el].get("file", "")
                tp = sample_dir / ef if ef else None
                if tp and tp.exists():
                    tiffs.append(tp)

            comp = composite_rgb(tiffs) if tiffs else None
            big  = upscale(comp) if comp is not None else None

            # Base composite image (upscaled, no boxes) for client-side SVG overlay
            base_image = _img_to_b64(big) if big is not None else None

            # Colors used by composite_rgb / _build_composite (ELEM_COLORS_RGB, indexed by position)
            _COMP_COLORS = [
                (220,60,60),(60,200,60),(60,120,220),(230,200,50),(160,60,220),
                (230,130,40),(50,210,210),(240,100,180),(100,220,80),(50,170,180),
            ]
            element_composite_colors = {
                el: "#{:02x}{:02x}{:02x}".format(*_COMP_COLORS[i % len(_COMP_COLORS)])
                for i, el in enumerate(elements)
            }

            # Per-element saved images (original TIFF, model input) for per-element view
            img_dir = sample_dir / "images"
            el_images: dict = {}
            for el in elements:
                el_images[el] = {}
                for view, key in (("original", "original"), ("model_input", "input")):
                    p = img_dir / f"{el}_{view}.png"
                    if p.exists():
                        el_images[el][key] = _b64_png(p)

            # Per-element normalized boxes {x1,y1,x2,y2} — client draws colored SVG rects
            element_boxes: dict = {}
            total_boxes = 0
            for el in elements:
                el_boxes = sd["elements"][el].get("boxes", {}).get(OC, [])
                element_boxes[el] = el_boxes
                total_boxes += len(el_boxes)

            # Phase/library regions with full metadata
            regs = sd.get("phase", {}).get("regions", {}).get(OC, [])
            overlap_count = 0
            if regs and big is not None:
                from opencv_vlm_cleanup import overlap_pairs
                overlap_count = overlap_pairs([r["box"] for r in regs])

            # Original TIFF shape [h, w] for client-side px↔µm conversion
            orig_shape = [int(comp.shape[0]), int(comp.shape[1])] if comp is not None else [150, 150]

            regions_out = [
                {
                    "label":      f"R{k + 1}",
                    "box_norm":   r["box"],                     # {x1,y1,x2,y2} normalized
                    "box":        _norm_box_px(r["box"], comp), # [x,y,w,h] original px for queue
                    "elements":   r.get("elements", []),
                    "material":   r.get("material", "no library match"),
                    "confidence": str(r.get("confidence", "—")),
                    "ratios":     r.get("ratios", {}),
                }
                for k, r in enumerate(regs)
            ] if comp is not None else []

            samples_out[s] = {
                "elements":                elements,
                "base_image":              base_image,
                "element_composite_colors": element_composite_colors,
                "el_images":               el_images,
                "element_boxes":           element_boxes,
                "stats": {
                    "total_element_boxes": total_boxes,
                    "library_regions":     len(regs),
                    "overlap_pairs":       overlap_count,
                },
                "regions":     regions_out,
                "shape":       orig_shape,   # [h, w]
                "calibration": cal,
            }

        # File manifest — key paths shown in the web UI
        run_rel = str(run_dir.relative_to(REPO))
        run_from_runs = run_dir.relative_to(RUNS)
        manifest_files = []
        for fname, desc in [
            ("results.json", "Structured detection + phase results"),
            ("index.html",   "Benchmark report (interactive viewer)"),
        ]:
            if (run_dir / fname).exists():
                manifest_files.append({
                    "path": f"{run_rel}/{fname}",
                    "url":  f"/runs/{run_from_runs}/{fname}",
                    "desc": desc,
                })
        for s_name in samples_out:
            det_dir = run_dir / s_name / "automap_opencv_simple_standard" / "automap_opencv_simple_standard_det"
            for csv_p in sorted(det_dir.glob("fine_scans_table*.csv")):
                manifest_files.append({
                    "path": str(csv_p.relative_to(REPO)),
                    "url":  f"/runs/{run_from_runs}/{csv_p.relative_to(run_dir)}",
                    "desc": f"Fine scan queue positions ({s_name})",
                })
            pd_p = det_dir / "phase_detections.json"
            if pd_p.exists():
                manifest_files.append({
                    "path": str(pd_p.relative_to(REPO)),
                    "url":  f"/runs/{run_from_runs}/{pd_p.relative_to(run_dir)}",
                    "desc": f"Union clusters + material matches ({s_name})",
                })

        return 200, {
            "ok":      True,
            "run_dir": run_rel,
            "samples": samples_out,
            "file_manifest": {
                "run_dir_abs": str(run_dir.resolve()),
                "report_url":  f"/runs/{run_from_runs}/index.html",
                "files":       manifest_files,
            },
        }

    except Exception as e:
        import traceback
        print(f"[detection] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def run_vlm_cleanup(query, body):
    """POST /api/run-vlm-cleanup  body: {run_dir, dry_run?}
    Runs step 3 (VLM cleanup) on an existing run folder.
    Returns cleaned composite image + stats.
    """
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    run_dir_rel = body.get("run_dir", "")
    dry_run     = bool(body.get("dry_run", False))
    if not run_dir_rel:
        return 400, {"ok": False, "error": "run_dir required"}

    run_dir = REPO / run_dir_rel
    if not run_dir.exists():
        return 404, {"ok": False, "error": f"Run dir not found: {run_dir_rel}"}

    try:
        global LAST_VLM_ERROR
        from opencv_vlm_cleanup import cleanup_run
        from automap_hxn import vlm_pipeline

        # ── Key resolution ─────────────────────────────────────────────────────
        # The GPG file has ANTHROPIC_API_KEY=sk-ant-<32-hex> (39 chars = AIFAPIM key with
        # sk-ant- prefix). resolve_key() returns that immediately with the DEFAULT Anthropic
        # URL → 401. We must parse GPG ourselves, detect the bad key, and set AIFAPIM vars
        # so resolve_key takes the proxy path instead.
        import subprocess
        env_key = os.environ.get("ANTHROPIC_API_KEY", "")
        print(f"[vlm-key] env ANTHROPIC_API_KEY: "
              f"{'SET (' + str(len(env_key)) + ' chars)' if env_key else 'not set'}", flush=True)

        if not MANUAL_API_KEY:
            # Parse GPG directly to find AIFAPIM credentials
            gpg_path = os.path.expanduser("~/.private_env.gpg")
            if os.path.exists(gpg_path):
                try:
                    r = subprocess.run(
                        ["gpg", "--quiet", "--batch", "--yes", "--decrypt", gpg_path],
                        capture_output=True, text=True, timeout=15)
                    if r.returncode == 0:
                        gpg = {}
                        for line in r.stdout.splitlines():
                            line = line.strip().lstrip("export ")
                            if "=" in line:
                                k, v = line.split("=", 1)
                                gpg[k.strip()] = v.strip().strip("\"'")
                        a_key  = gpg.get("ANTHROPIC_API_KEY", "")
                        ap_key = gpg.get("AIFAPIM_API_KEY", "")
                        ap_host= gpg.get("AIFAPIM_HOST", "")
                        print(f"[vlm-key] GPG → ANTHROPIC_API_KEY: {len(a_key)} chars, "
                              f"AIFAPIM_HOST: {ap_host or 'not found'}", flush=True)

                        if ap_key and ap_host:
                            # Set AIFAPIM vars + clear ANTHROPIC_API_KEY so resolve_key
                            # takes the proxy path and builds the correct proxy URL
                            os.environ["AIFAPIM_API_KEY"] = ap_key
                            os.environ["AIFAPIM_HOST"]    = ap_host
                            os.environ.pop("ANTHROPIC_API_KEY", None)
                            print(f"[vlm-key] ✓ Using NSLS-II proxy: {ap_host}", flush=True)
                        elif a_key and len(a_key) > 60:
                            # Real direct Anthropic key
                            os.environ["ANTHROPIC_API_KEY"] = a_key
                            print(f"[vlm-key] ✓ Using direct Anthropic key ({len(a_key)} chars)", flush=True)
                        else:
                            print(f"[vlm-key] ✗ GPG had no usable credentials", flush=True)
                    else:
                        print(f"[vlm-key] GPG failed (returncode={r.returncode}) — passphrase cached?", flush=True)
                except Exception as gpe:
                    print(f"[vlm-key] GPG error: {gpe}", flush=True)
            else:
                print(f"[vlm-key] no ~/.private_env.gpg found", flush=True)
        else:
            print(f"[vlm-key] using manual API key override", flush=True)
        # ── End key resolution ─────────────────────────────────────────────────

        print(f"[vlm-cleanup] step 3 on {run_dir.name} dry_run={dry_run} …", flush=True)
        t0 = time.time()
        try:
            results = cleanup_run(run_dir, dry_run=dry_run)
        except SystemExit:
            # cleanup_run calls sys.exit() when no key is found — catch so server stays alive
            msg = ("No API key found after GPG lookup. "
                   "Either load GPG key (eval \"$(gpg --quiet --batch --yes --decrypt ~/.private_env.gpg)\") "
                   "or set a manual key in the Config tab.")
            print(f"[vlm-cleanup] ERROR: {msg}", flush=True)
            LAST_VLM_ERROR = msg
            return 500, {"ok": False, "error": msg}
        print(f"[vlm-cleanup] done in {time.time()-t0:.1f}s", flush=True)

        samples_out = {}
        any_error = ""
        for s, sd in results.get("samples", {}).items():
            vc = sd.get("vlm_cleanup", {})
            if vc.get("error"):
                any_error = vc["error"]
            # Read generated images
            vlm_dir        = run_dir / s / "vlm_cleanup"
            vlm_input_path = vlm_dir / "vlm_input.png"
            vlm_boxes_path = vlm_dir / "3_vlm_boxes.png"
            prompt_path    = vlm_dir / "prompt.txt"
            samples_out[s] = {
                "vlm_input_image": _b64_png(vlm_input_path) if vlm_input_path.exists() else None,
                "vlm_boxes_image": _b64_png(vlm_boxes_path) if vlm_boxes_path.exists() else None,
                "boxes":   [{**b, "label": f"V{i+1}"} for i, b in enumerate(vc.get("boxes", []))],
                "summary": vc.get("summary", ""),
                "stats":   vc.get("stats", {}),
                "error":   vc.get("error"),
                "prompt":  prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else None,
            }
        LAST_VLM_ERROR = any_error   # "" on success, error string on failure

        return 200, {"ok": True, "run_dir": run_dir_rel, "samples": samples_out}

    except Exception as e:
        import traceback
        print(f"[vlm-cleanup] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def queue_status(query, body):
    """GET /api/queue/status — live status from bluesky queueserver."""
    try:
        from automap_hxn.utils import RM
        st = RM.status()
        return 200, {
            "ok":                     True,
            "connected":              True,
            "manager_state":          st.get("manager_state", "unknown"),
            "items_in_queue":         st.get("items_in_queue", 0),
            "running_item_uid":       st.get("running_item_uid"),
            "worker_environment_state": st.get("worker_environment_state", "unknown"),
            "re_state":               st.get("re_state", "unknown"),
        }
    except Exception as e:
        return 200, {"ok": True, "connected": False, "error": str(e)}


def queue_submit(query, body):
    """POST /api/queue/submit  body: {config_path, regions: [{label,cx_px,cy_px,w_px,h_px}]}
    Converts pixel bbox regions to microns, builds fine scan plan args,
    submits to bluesky queueserver, records in QUEUE_HISTORY.
    """
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    config_path = body.get("config_path", "")
    regions     = body.get("regions", [])
    if not config_path:
        return 400, {"ok": False, "error": "config_path required"}
    if not regions:
        return 400, {"ok": False, "error": "no regions to submit"}

    cfg_file = REPO / config_path
    if not cfg_file.exists():
        return 404, {"ok": False, "error": f"Config not found: {config_path}"}

    try:
        import pandas as pd
        from automap_hxn.queue import build_fine_scan_requests, submit_queue_requests

        bench_cfg = json.loads(cfg_file.read_text())

        # Locate the live scan config (has calibration + fine_scan_params)
        ac_path_str = bench_cfg.get("automap_config", "")
        if not ac_path_str:
            return 400, {
                "ok": False,
                "error": "This config has no automap_config path — it is a benchmark-only config. "
                         "Use a live scan config to submit to the queue.",
            }
        ac_path = pathlib.Path(ac_path_str)
        if not ac_path.is_absolute():
            # Try repo-root-relative first (e.g. "configs/benchmark configs/..."), then cfg-dir-relative
            ac_path = REPO / ac_path_str
            if not ac_path.exists():
                ac_path = cfg_file.parent / ac_path_str
        if not ac_path.exists():
            return 404, {"ok": False, "error": f"automap_config not found: {ac_path}"}

        ac = json.loads(ac_path.read_text())
        cal   = ac.get("calibration_params", {})
        mpp_x = float(cal.get("microns_per_pixel_x", 1.0))
        mpp_y = float(cal.get("microns_per_pixel_y", 1.0))
        orig_x = float(cal.get("true_origin_x", 0.0))
        orig_y = float(cal.get("true_origin_y", 0.0))

        rows = []
        for r in regions:
            rows.append({
                "label": r["label"],
                "cx":    (r["cx_px"] - orig_x) * mpp_x,
                "cy":    (r["cy_px"] - orig_y) * mpp_y,
                "num_x": r["w_px"] * mpp_x,
                "num_y": r["h_px"] * mpp_y,
            })
        df = pd.DataFrame(rows)

        mode, requests = build_fine_scan_requests(str(ac_path), df)
        result = submit_queue_requests(requests)

        now = _dt.datetime.now().isoformat(timespec="seconds")
        for item in result.get("submitted", []):
            QUEUE_HISTORY.append({
                "uid":          item.get("item_uid", ""),
                "label":        item.get("label", ""),
                "cx_um":        next((r["cx"] for r in rows if r["label"] == item.get("label")), None),
                "cy_um":        next((r["cy"] for r in rows if r["label"] == item.get("label")), None),
                "submitted_at": now,
                "status":       "submitted",
                "source":       body.get("source", "material"),
            })

        return 200, {"ok": True, "submitted": result.get("submitted", []), "mode": mode, "count": len(result.get("submitted", []))}

    except Exception as e:
        import traceback
        print(f"[queue-submit] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def queue_history(query, body):
    """GET /api/queue/history — return QUEUE_HISTORY with live status updates."""
    try:
        from automap_hxn.utils import RM
        st = RM.status()
        running_uid  = st.get("running_item_uid")
        is_idle      = st.get("manager_state") == "idle"

        # Get full list of UIDs still in queue
        try:
            qi = RM.queue_get()
            queued_uids = {i.get("item_uid") for i in qi.get("items", [])}
        except Exception:
            queued_uids = None

        for item in QUEUE_HISTORY:
            if item["status"] in ("done", "failed"):
                continue
            uid = item["uid"]
            if uid == running_uid:
                item["status"] = "running"
            elif queued_uids is not None and uid not in queued_uids and uid != running_uid:
                item["status"] = "done"
            elif queued_uids is None and is_idle and item["status"] == "running":
                item["status"] = "done"
    except Exception:
        pass  # queue server unreachable — return history as-is

    return 200, {"ok": True, "history": list(QUEUE_HISTORY)}


def queue_clear(query, body):
    """POST /api/queue/clear — wipe in-memory history."""
    QUEUE_HISTORY.clear()
    return 200, {"ok": True}


def run_shape_detect(query, body):
    """POST /api/shape-detect
    Enhanced shape detection pipeline:
      - Morphological open/close preprocessing
      - RETR_CCOMP hierarchy for ring (donut) detection
      - Ellipse fitting via cv2.fitEllipse
      - HoughCircles as a parallel, robust circle detector
      - IoU-based NMS to deduplicate overlapping results
    Returns clean base image + shape data (polygon points) for browser SVG rendering.
    """
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    image_b64 = body.get("image_b64", "")
    if not image_b64:
        return 400, {"ok": False, "error": "image_b64 required"}

    min_area_param = max(1,     float(body.get("min_area",    50)))
    blur_size      =            int(body.get("blur_size",     5))
    thresh_type    =            body.get("thresh_type",       "otsu")
    epsilon_factor = max(0.005, min(0.3, float(body.get("epsilon", 0.04))))
    morph_op       =            body.get("morph_op",          "none")   # none/open/close/both
    morph_kernel   = max(3,     int(body.get("morph_kernel",  5)))
    use_hough      =            bool(body.get("use_hough",    True))
    fit_ellipses   =            bool(body.get("fit_ellipses", True))

    try:
        import cv2
        import numpy as np
        from collections import Counter

        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        raw = base64.b64decode(image_b64)

        arr = None
        try:
            import tifffile
            arr = tifffile.imread(io.BytesIO(raw))
        except Exception:
            pass
        if arr is None:
            buf_np = np.frombuffer(raw, dtype=np.uint8)
            arr = cv2.imdecode(buf_np, cv2.IMREAD_UNCHANGED)
        if arr is None:
            return 400, {"ok": False, "error": "Could not decode image"}

        while arr.ndim > 3:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[2] > 1:
            gray_raw = arr.max(axis=2)
        elif arr.ndim == 3:
            gray_raw = arr[:, :, 0]
        else:
            gray_raw = arr

        mn, mx = float(gray_raw.min()), float(gray_raw.max())
        gray8 = ((gray_raw.astype(np.float32) - mn) / (mx - mn) * 255).astype(np.uint8) \
                if mx > mn else np.zeros_like(gray_raw, dtype=np.uint8)

        h0, w0 = gray8.shape
        if max(h0, w0) < 1024:
            scale = 1024 / max(h0, w0)
            gray8 = cv2.resize(gray8, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_NEAREST)
        h, w = gray8.shape

        # Base image (no annotations) for browser SVG rendering
        display = cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)
        ok_base, buf_base = cv2.imencode(".png", display)
        base_b64 = ("data:image/png;base64," + base64.b64encode(buf_base.tobytes()).decode()) if ok_base else ""

        # ── Preprocessing ────────────────────────────────────────────
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray8)

        mk = morph_kernel | 1   # ensure odd
        morph_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        if morph_op in ("open",  "both"):
            enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_OPEN,  morph_kern)
        if morph_op in ("close", "both"):
            enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, morph_kern)

        if blur_size > 1:
            bk = blur_size | 1
            processed = cv2.GaussianBlur(enhanced, (bk, bk), 0)
        else:
            processed = enhanced

        if thresh_type == "adaptive":
            thresh_img = cv2.adaptiveThreshold(
                processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        else:
            _, thresh_img = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # ── Contour detection (CCOMP gives outer + hole hierarchy) ───
        contours, hierarchy = cv2.findContours(thresh_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        h_arr = hierarchy[0] if hierarchy is not None else []

        shapes = []
        for idx, cnt in enumerate(contours):
            # Skip inner holes — they belong to ring shapes
            if idx < len(h_arr) and h_arr[idx][3] >= 0:
                continue

            area = cv2.contourArea(cnt)
            if area < min_area_param:
                continue

            peri = cv2.arcLength(cnt, True)
            if peri == 0:
                continue

            approx = cv2.approxPolyDP(cnt, epsilon_factor * peri, True)
            n = len(approx)
            circularity = 4 * np.pi * area / (peri * peri)

            # Ring: outer contour that has at least one inner hole
            has_child = idx < len(h_arr) and h_arr[idx][2] >= 0

            if has_child:
                shape_type = "ring"
            elif n == 3:
                shape_type = "triangle"
            elif n == 4:
                shape_type = "rectangle"
            elif circularity > 0.78 and n >= 6:
                shape_type = "circle"
            elif fit_ellipses and len(cnt) >= 5:
                # Fit an ellipse; classify by aspect ratio + fit quality
                (_, _), (MA, ma), _ = cv2.fitEllipse(cnt)
                if MA > 0:
                    aspect   = min(MA, ma) / max(MA, ma)
                    fit_qual = area / (np.pi * (MA / 2) * (ma / 2))
                    if aspect < 0.72 and fit_qual > 0.60:
                        shape_type = "ellipse"
                    elif aspect >= 0.72 and circularity > 0.55 and fit_qual > 0.60:
                        shape_type = "circle"
                    else:
                        shape_type = "polygon"
                else:
                    shape_type = "polygon"
            else:
                shape_type = "polygon"

            x, y, bw, bh = cv2.boundingRect(cnt)
            shapes.append({
                "type":     shape_type,
                "vertices": int(n),
                "area":     round(float(area), 1),
                "bbox":     [int(x), int(y), int(bw), int(bh)],
                "points":   approx.reshape(-1, 2).tolist(),
                "source":   "contour",
            })

        # ── HoughCircles (parallel circle detector) ───────────────────
        if use_hough:
            hough_blur = cv2.GaussianBlur(enhanced, (9, 9), 2)
            min_r = max(3, int(np.sqrt(min_area_param / np.pi)))
            max_r = min(h, w) // 3
            circles = cv2.HoughCircles(
                hough_blur, cv2.HOUGH_GRADIENT,
                dp=1.2, minDist=max(10, h // 20),
                param1=60, param2=28,
                minRadius=min_r, maxRadius=max_r,
            )
            if circles is not None:
                for cx, cy, r in np.round(circles[0]).astype(int):
                    area = float(np.pi * r * r)
                    if area < min_area_param:
                        continue
                    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                    pts = [[int(cx + r * np.cos(a)), int(cy + r * np.sin(a))] for a in angles]
                    shapes.append({
                        "type":     "circle",
                        "vertices": 0,
                        "area":     round(area, 1),
                        "bbox":     [max(0, int(cx - r)), max(0, int(cy - r)), int(2 * r), int(2 * r)],
                        "points":   pts,
                        "source":   "hough",
                    })

        # ── NMS: remove duplicates (Hough often overlaps contour circles) ──
        def _iou(b1, b2):
            ix1 = max(b1[0], b2[0]);           iy1 = max(b1[1], b2[1])
            ix2 = min(b1[0]+b1[2], b2[0]+b2[2]); iy2 = min(b1[1]+b1[3], b2[1]+b2[3])
            inter = max(0, ix2-ix1) * max(0, iy2-iy1)
            union = b1[2]*b1[3] + b2[2]*b2[3] - inter
            return inter / union if union > 0 else 0.0

        shapes.sort(key=lambda s: s["area"], reverse=True)
        kept = []
        for s in shapes:
            if all(_iou(s["bbox"], k["bbox"]) < 0.4 for k in kept):
                kept.append(s)
        shapes = kept

        tc = Counter(s["type"] for s in shapes)
        return 200, {
            "ok":         True,
            "base_image": base_b64,
            "shapes":     shapes,
            "stats": {
                "total":      len(shapes),
                "circles":    tc.get("circle",    0),
                "ellipses":   tc.get("ellipse",   0),
                "triangles":  tc.get("triangle",  0),
                "rectangles": tc.get("rectangle", 0),
                "polygons":   tc.get("polygon",   0),
                "rings":      tc.get("ring",      0),
                "image_size": [w, h],
            },
        }

    except Exception as e:
        import traceback
        print(f"[shape-detect] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def key_status(query, body):
    """GET /api/key/status — resolve API key and return source + last error."""
    global MANUAL_API_KEY, LAST_VLM_ERROR
    source, warning = "none", ""
    try:
        from automap_hxn import vlm_pipeline
        env_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if MANUAL_API_KEY:
            source = "manual override"
        elif env_key:
            if len(env_key) < 60:
                source = "env (looks invalid — too short)"
                warning = f"ANTHROPIC_API_KEY is only {len(env_key)} chars; real keys are 100+. GPG/proxy may have better key."
            else:
                source = "env/gpg"
        else:
            # Try resolving without env to show what GPG/proxy gives
            key, a_url, _ = vlm_pipeline.resolve_key("anthropic")
            if key:
                source = "gpg/proxy" + (" (proxy)" if "nsls2" in a_url or "hermes" in a_url else "")
            else:
                source = "none"
    except Exception as e:
        source = "error"; warning = str(e)[:80]
    return 200, {"ok": True, "source": source, "warning": warning,
                 "last_error": LAST_VLM_ERROR, "manual_set": bool(MANUAL_API_KEY)}


def key_set(query, body):
    """POST /api/key/set  body: {key}  — store manual API key for this session."""
    global MANUAL_API_KEY, LAST_VLM_ERROR
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    key = body.get("key", "").strip()
    MANUAL_API_KEY = key
    LAST_VLM_ERROR = ""   # reset error when key changes
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
        print(f"[key] manual API key set ({key[:8]}…)", flush=True)
    else:
        os.environ.pop("ANTHROPIC_API_KEY", None)
        print("[key] manual API key cleared", flush=True)
    return 200, {"ok": True, "cleared": not bool(key)}


# ══════════════════════════════════════════════════════════════════════════════
#  Coarse scan — start / status / stop
# ══════════════════════════════════════════════════════════════════════════════

def _vlm_boxes_to_fine_df(vlm_boxes, tile_dir_path, tile_params):
    """Convert VLM {x1,y1,x2,y2} normalized boxes to a fine-scan DataFrame (µm).

    Returns a pandas DataFrame with columns {label, cx, cy, num_x, num_y}
    or None if no boxes or conversion fails.
    """
    if not vlm_boxes:
        return None
    try:
        import pandas as pd
        import tifffile as _tf

        cal   = tile_params.get("calibration_params", {})
        mpp_x = float(cal.get("microns_per_pixel_x", 1.0))
        mpp_y = float(cal.get("microns_per_pixel_y", 1.0))
        ox    = float(cal.get("true_origin_x", 0.0))
        oy    = float(cal.get("true_origin_y", 0.0))

        # Image pixel dimensions from first TIFF in tile dir
        h, w = 150, 150
        for tf in sorted(pathlib.Path(tile_dir_path).glob("scan_*.tiff")):
            try:
                arr = _tf.imread(str(tf))
                while arr.ndim > 2:
                    arr = arr[0]
                h, w = arr.shape
                break
            except Exception:
                pass

        rows = []
        for i, box in enumerate(vlm_boxes):
            bx = box.get("box", box)
            cx_px  = (bx["x1"] + bx["x2"]) / 2 * w
            cy_px  = (bx["y1"] + bx["y2"]) / 2 * h
            cx_um  = (cx_px - ox) * mpp_x
            cy_um  = (cy_px - oy) * mpp_y
            num_x  = max(0.5, (bx["x2"] - bx["x1"]) * w * mpp_x)
            num_y  = max(0.5, (bx["y2"] - bx["y1"]) * h * mpp_y)
            rows.append({"label": f"Union Box VLM-V{i+1}", "cx": cx_um, "cy": cy_um,
                         "num_x": num_x, "num_y": num_y})
        return pd.DataFrame(rows) if rows else None
    except Exception as _e:
        print(f"[COARSE-VLM] _vlm_boxes_to_fine_df error: {_e}", flush=True)
        return None


def _make_tile_benchmark_config(tile_dir_path, real_config, scan_id):
    """Build a minimal benchmark-format config dict for a single mosaic tile.

    real_config is the user-selected config (benchmark or scan format).
    Elements come from real_config["elements"] (benchmark format) or
    real_config["export_params"]["elem_list"] (scan format) — benchmark wins.
    """
    # Benchmark configs store elements at top level; scan configs store in export_params
    elem_list = real_config.get("elements", [])
    if not elem_list:
        ep = real_config.get("export_params", {})
        elem_list = ep.get("elem_list", [])
        if elem_list and isinstance(elem_list[0], list):
            elem_list = list({e for sub in elem_list for e in sub})
    print(f"[COARSE-VLM] Tile elements for detection: {elem_list}", flush=True)

    vlm_model = real_config.get("vlm_cleanup", {}).get("model", "claude-sonnet-4-6")
    # Pass through the automap_config reference so run_comparison can load calibration.
    # real_config may be the benchmark config (which has automap_config) or the scan config
    # (which doesn't). Either way, avoid passing None — omit the key if not set.
    ac_path = real_config.get("automap_config") or ""
    return {
        "run_name":        f"coarse_tile_{scan_id}",
        "sample_dir":      str(tile_dir_path),
        "elements":        elem_list,
        **({"automap_config": ac_path} if ac_path else {}),
        "automap_raw":     False,
        "stardist":        {"enabled": False},
        "vlm":             {"model": vlm_model, "variants": [], "normalize": True,
                            "upscale": True, "car_cell_px": 5, "car_stretch_pct": 95,
                            "max_workers": 1},
        "match_iou":           real_config.get("match_iou", 0.25),
        "phase_match_overlap": real_config.get("phase_match_overlap", 0.5),
        "level3":              {"enabled": False},
        "vlm_cleanup":         {"model": vlm_model, "max_tokens": 16384},
        "calibration_params":  real_config.get("calibration_params", {}),
        # Forward detection params so run_comparison uses the config's settings, not defaults
        "segmentation_params": real_config.get("segmentation_params", {}),
        "detection_methods":   real_config.get("detection_methods", {}),
        "morphology_params":   real_config.get("morphology_params", {}),
    }


def _make_on_tile_done(vlm_enabled, real_config):
    """Return the on_tile_done callback for the coarse scan thread."""
    def _on_tile_done(out_dir_str, scan_id, tile_num, total_tiles, opencv_result):
        global COARSE_STATE
        tile_dir = pathlib.Path(out_dir_str)

        # Always update tile progress
        COARSE_STATE.update({
            "tile_num":    tile_num,
            "total_tiles": total_tiles,
            "scan_id":     scan_id,
            "status":      f"tile_{tile_num}_of_{total_tiles}",
        })
        print(f"[COARSE-WEB] Tile {tile_num}/{total_tiles} detection done "
              f"(scan_id={scan_id})", flush=True)

        if not vlm_enabled:
            print(f"[COARSE-WEB] VLM skipped (not enabled)", flush=True)
            return None   # use OpenCV tables as-is

        # ── Run VLM cleanup ───────────────────────────────────────────────────
        COARSE_STATE["status"] = f"vlm_tile_{tile_num}_of_{total_tiles}"
        print(f"[COARSE-VLM] Running VLM for tile {tile_num}/{total_tiles} ...", flush=True)
        try:
            import tempfile, json as _json
            from opencv_vlm_cleanup import cleanup_run
            import run_comparison

            # Build a temp config pointing to the tile's TIFF directory
            tile_cfg = _make_tile_benchmark_config(tile_dir, real_config, scan_id)

            # Write temp config to a tempfile so run_comparison.run() can open it
            with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", delete=False, dir="/tmp") as _tf:
                _json.dump(tile_cfg, _tf)
                tmp_cfg_path = pathlib.Path(_tf.name)

            try:
                web_run_dir = run_comparison.run(tile_cfg, tmp_cfg_path, no_vlm=True)
                vlm_res     = cleanup_run(web_run_dir, dry_run=False)
                # Store run dir so tile-results endpoint can serve it to the UI
                COARSE_STATE["tile_run_dirs"].append(str(web_run_dir))
            finally:
                tmp_cfg_path.unlink(missing_ok=True)

            # Collect VLM boxes across all samples and persist to disk
            # so coarse_tile_results can serve them without re-running VLM
            all_vlm_boxes = []
            for _s, _sd in vlm_res.get("samples", {}).items():
                _boxes = _sd.get("vlm_cleanup", {}).get("boxes", [])
                all_vlm_boxes.extend(_boxes)
                # Save per-sample VLM boxes to vlm_boxes.json alongside other VLM artifacts
                _vdir = web_run_dir / _s / "vlm_cleanup"
                _vdir.mkdir(parents=True, exist_ok=True)
                (_vdir / "vlm_boxes.json").write_text(
                    json.dumps(_boxes, indent=2), encoding="utf-8"
                )

            n_vlm = len(all_vlm_boxes)
            print(f"[COARSE-VLM] ✓ Tile {tile_num}/{total_tiles}: "
                  f"{n_vlm} VLM region(s)", flush=True)

            if n_vlm == 0:
                print(f"[COARSE-VLM] No VLM regions — falling back to OpenCV", flush=True)
                return None

            # Convert VLM boxes → fine scan DataFrame
            tile_params = {}
            if real_config.get("calibration_params"):
                tile_params["calibration_params"] = real_config["calibration_params"]

            vlm_df = _vlm_boxes_to_fine_df(all_vlm_boxes, tile_dir, tile_params)
            if vlm_df is None or vlm_df.empty:
                print(f"[COARSE-VLM] Box conversion failed — falling back to OpenCV", flush=True)
                return None

            # Return result with VLM fine-scan tables replacing OpenCV tables
            import copy
            override = copy.deepcopy(opencv_result) if opencv_result else {}
            override["fine_scans_tables"] = {"vlm_cleanup": vlm_df}
            print(f"[COARSE-VLM] ✓ Using VLM fine scans: {len(vlm_df)} positions", flush=True)
            return override

        except Exception as _e:
            import traceback
            print(f"[COARSE-VLM] ✗ VLM failed tile {tile_num}: {_e} — using OpenCV", flush=True)
            print(traceback.format_exc(), flush=True)
            return None   # fall back to OpenCV tables

    return _on_tile_done


def _coarse_worker(config_path: str, vlm_enabled: bool):
    """Background thread: runs mosaic_overlap_scan_auto_relative with VLM hook."""
    global COARSE_STATE, _COARSE_THREAD_ID, _COARSE_ABORT, _RUN_LOG_FILE

    _COARSE_THREAD_ID = threading.current_thread().ident

    # Open a timestamped log file that captures ALL stdout during this run
    import datetime as _dt2
    _cfg_stem = pathlib.Path(config_path).stem
    _ts       = _dt2.datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = RUN_LOGS / f"run_{_ts}_{_cfg_stem}.txt"
    _RUN_LOG_FILE = open(_log_path, "w", encoding="utf-8", buffering=1)
    _RUN_LOG_FILE.write(f"=== AutoMap Pipeline run ===\n"
                        f"Config : {config_path}\n"
                        f"VLM    : {vlm_enabled}\n"
                        f"Started: {_dt2.datetime.now()}\n"
                        f"{'='*44}\n\n")
    _RUN_LOG_FILE.flush()

    COARSE_STATE.update({
        "running":      True,
        "status":       "starting",
        "tile_num":     0,
        "total_tiles":  0,
        "scan_id":      None,
        "db_connected": None,
        "vlm_enabled":  vlm_enabled,
        "log":          [],
        "error":        None,
        "log_file":     str(_log_path),
        "tile_run_dirs": [],
    })

    try:
        cfg_file    = REPO / config_path
        real_config = json.loads(cfg_file.read_text())

        # Config is self-contained — validated in coarse_start, used directly here.
        beamline_cfg_path = str(cfg_file)
        print(f"[COARSE-WEB] Config (self-contained): {cfg_file.name}", flush=True)

        # Quick DB connection check for status display (non-blocking, 2s timeout)
        db_connected = False
        try:
            from concurrent.futures import ThreadPoolExecutor
            def _db_check():
                from hxntools.CompositeBroker import db
                return db[-1].start["scan_id"] is not None
            with ThreadPoolExecutor(max_workers=1) as _ex:
                db_connected = _ex.submit(_db_check).result(timeout=2)
        except Exception:
            pass
        COARSE_STATE["db_connected"] = db_connected
        mode = str(real_config.get("execution_params", {}).get("mode", "simulation")).lower()
        cfg_scan_id = real_config.get("scan_params", {}).get("scan_id")
        print(f"[COARSE-WEB] ════════════════════════════════════════", flush=True)
        print(f"[COARSE-WEB] Config      : {cfg_file.name}", flush=True)
        print(f"[COARSE-WEB] Mode        : {mode}", flush=True)
        print(f"[COARSE-WEB] scan_id     : {cfg_scan_id!r} (from config)", flush=True)
        print(f"[COARSE-WEB] DB online   : {db_connected}", flush=True)
        print(f"[COARSE-WEB] VLM enabled : {vlm_enabled}", flush=True)
        print(f"[COARSE-WEB] ════════════════════════════════════════", flush=True)

        from automap_hxn.workflows import mosaic_overlap_scan_auto_relative
        COARSE_STATE["status"] = "running"

        on_tile_done = _make_on_tile_done(vlm_enabled, real_config)
        mosaic_overlap_scan_auto_relative(
            beamline_params=beamline_cfg_path,   # motor/queue mechanics
            initial_scan_path=beamline_cfg_path, # analyze_data_local uses this for elements
            abort_event=_COARSE_ABORT,
            on_tile_done=on_tile_done,           # VLM callback overrides with 6el results
        )

        if _COARSE_ABORT.is_set():
            COARSE_STATE["status"] = "stopped"
            print("[COARSE-WEB] Stopped by user.", flush=True)
        else:
            COARSE_STATE["status"] = "done"
            print("[COARSE-WEB] ✓ All tiles complete.", flush=True)

    except Exception as _e:
        import traceback
        COARSE_STATE["status"] = "error"
        COARSE_STATE["error"]  = str(_e)
        print(f"[COARSE-WEB] ✗ ERROR: {traceback.format_exc()}", flush=True)
    finally:
        COARSE_STATE["running"] = False
        _COARSE_THREAD_ID = None
        # Close and flush the run log
        if _RUN_LOG_FILE is not None:
            try:
                import datetime as _dt3
                _RUN_LOG_FILE.write(f"\n{'='*44}\nFinished: {_dt3.datetime.now()}\n"
                                    f"Status  : {COARSE_STATE['status']}\n")
                _RUN_LOG_FILE.close()
            except Exception:
                pass
            _RUN_LOG_FILE = None

        # Manifest writing deferred — will be added later when multi-run memory is implemented


def coarse_start(query, body):
    """POST /api/coarse-scan/start  body: {config_path, vlm_enabled?}"""
    global _COARSE_THREAD, _COARSE_ABORT
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    config_path = body.get("config_path", "")
    if not config_path:
        return 400, {"ok": False, "error": "config_path required"}
    cfg_file = REPO / config_path
    if not cfg_file.exists():
        return 404, {"ok": False, "error": f"Config not found: {config_path}"}
    if COARSE_STATE.get("running"):
        return 409, {"ok": False, "error": "Coarse scan already running"}

    # Strict validation — config must contain all required fields directly.
    # No automap_config resolution; if anything is missing, tell the user exactly what to add.
    try:
        _cfg = json.loads(cfg_file.read_text())
        _mp  = _cfg.get("mosaic_params", {})
        _sp  = _cfg.get("scan_params", {})
        _ep  = _cfg.get("export_params", {})
        _xp  = _cfg.get("execution_params", {})
        _missing = []
        if not (_mp.get("mot1_e") is not None or _sp.get("mot1_e") is not None):
            _missing.append("mosaic_params.mot1_e  (or scan_params.mot1_e) — tile X end µm")
        if not (_mp.get("mot1_s") is not None or _sp.get("mot1_s") is not None):
            _missing.append("mosaic_params.mot1_s  (or scan_params.mot1_s) — tile X start µm")
        if not (_mp.get("xlen") is not None):
            _missing.append("mosaic_params.xlen  — total mosaic X extent µm")
        if not (_mp.get("ylen") is not None):
            _missing.append("mosaic_params.ylen  — total mosaic Y extent µm")
        if not _ep.get("data_wd"):
            _missing.append("export_params.data_wd  — path to folder containing automap_* tile dirs")
        if not _xp.get("mode"):
            _missing.append("execution_params.mode  — 'real', 'offline', or 'simulation'")
        if _missing:
            return 400, {
                "ok": False,
                "error": (
                    f"'{cfg_file.name}' is missing required fields for the pipeline. "
                    f"Add these to your JSON config:\n" + "\n".join(f"  • {m}" for m in _missing)
                ),
            }
    except Exception as _ve:
        return 400, {"ok": False, "error": f"Could not validate config: {_ve}"}

    vlm_enabled = bool(body.get("vlm_enabled", True))

    # Pre-compute tile grid size so UI can draw dots immediately
    try:
        _c   = json.loads(cfg_file.read_text())
        _mp  = _c.get("mosaic_params", {}); _sp = _c.get("scan_params", {})
        _m1e = float(_mp.get("mot1_e") or _sp.get("mot1_e", 0))
        _m1s = float(_mp.get("mot1_s") or _sp.get("mot1_s", 0))
        _gs  = (_m1e - _m1s) * (1 - float(_mp.get("overlap_per", 0)) * 0.01)
        import numpy as np
        _nx  = len(np.arange(_gs / 2, float(_mp.get("xlen", _gs)), _gs))
        _ny  = len(np.arange(_gs / 2, float(_mp.get("ylen", _gs)), _gs))
        _total_tiles = int(_nx * _ny)
    except Exception:
        _total_tiles = 0
    COARSE_STATE["total_tiles"] = _total_tiles

    _COARSE_ABORT.clear()
    _COARSE_THREAD = threading.Thread(
        target=_coarse_worker, args=(config_path, vlm_enabled), daemon=True)
    _COARSE_THREAD.start()
    return 200, {"ok": True, "started": True, "vlm_enabled": vlm_enabled,
                 "total_tiles": _total_tiles}


def coarse_status(query, body):
    """GET /api/coarse-scan/status"""
    s = dict(COARSE_STATE)
    s["log_tail"] = s.pop("log", [])[-30:]   # last 30 lines to client
    return 200, {"ok": True, **s}


def coarse_stop(query, body):
    """POST /api/coarse-scan/stop"""
    _COARSE_ABORT.set()
    COARSE_STATE["status"] = "stopping"
    return 200, {"ok": True}


def coarse_tile_results(query, body):
    """GET /api/coarse-scan/tile-results
    Returns detection + VLM results for every tile processed in the last pipeline run.
    Each tile becomes a separate sample keyed by its folder name (e.g. 'automap_0').
    """
    tile_run_dirs = COARSE_STATE.get("tile_run_dirs", [])
    if not tile_run_dirs:
        return 404, {"ok": False, "error": "No tile results yet — run the pipeline first."}

    try:
        from opencv_vlm_cleanup import composite_rgb, upscale, overlap_pairs as _overlap_pairs

        OC = "opencv:simple:standard"
        all_samples: dict = {}
        global_run_dir = None  # first run dir for manifest

        for run_dir_str in tile_run_dirs:
            run_dir = pathlib.Path(run_dir_str)
            results_path = run_dir / "results.json"
            if not results_path.exists():
                continue
            results = json.loads(results_path.read_text())
            if global_run_dir is None:
                global_run_dir = run_dir

            # calibration from results (may be in first sample)
            cal = {"mpp_x": 1.0, "mpp_y": 1.0, "true_origin_x": 0.0, "true_origin_y": 0.0}
            for _s, _sd in results.get("samples", {}).items():
                _c = _sd.get("calibration", {})
                if _c:
                    cal = _c
                break

            for s, sd in results.get("samples", {}).items():
                elements   = list(sd.get("elements", {}).keys())
                sample_dir = run_dir / s / "automap_opencv_simple_standard"

                tiffs = []
                for el in elements:
                    ef = sd["elements"][el].get("file", "")
                    tp = sample_dir / ef if ef else None
                    if tp and tp.exists():
                        tiffs.append(tp)

                comp = composite_rgb(tiffs) if tiffs else None
                big  = upscale(comp) if comp is not None else None
                base_image = _img_to_b64(big) if big is not None else None

                _COMP_COLORS = [
                    (220,60,60),(60,200,60),(60,120,220),(230,200,50),(160,60,220),
                    (230,130,40),(50,210,210),(240,100,180),(100,220,80),(50,170,180),
                ]
                el_colors = {
                    el: "#{:02x}{:02x}{:02x}".format(*_COMP_COLORS[i % len(_COMP_COLORS)])
                    for i, el in enumerate(elements)
                }

                img_dir  = sample_dir / "images"
                el_images: dict = {}
                for el in elements:
                    el_images[el] = {}
                    for view, key in (("original", "original"), ("model_input", "input")):
                        p = img_dir / f"{el}_{view}.png"
                        if p.exists():
                            el_images[el][key] = _b64_png(p)

                element_boxes: dict = {}
                total_boxes = 0
                for el in elements:
                    el_boxes = sd["elements"][el].get("boxes", {}).get(OC, [])
                    element_boxes[el] = el_boxes
                    total_boxes += len(el_boxes)

                regs = sd.get("phase", {}).get("regions", {}).get(OC, [])
                overlap_count = 0
                if regs and big is not None:
                    overlap_count = _overlap_pairs([r["box"] for r in regs])

                orig_shape = [int(comp.shape[0]), int(comp.shape[1])] if comp is not None else [150, 150]

                regions_out = [
                    {
                        "label":      f"R{k+1}",
                        "box_norm":   r["box"],
                        "box":        _norm_box_px(r["box"], comp),
                        "elements":   r.get("elements", []),
                        "material":   r.get("material", "no library match"),
                        "confidence": str(r.get("confidence", "—")),
                        "ratios":     r.get("ratios", {}),
                    }
                    for k, r in enumerate(regs)
                ] if comp is not None else []

                # VLM results for this tile if available
                vlm_dir        = run_dir / s / "vlm_cleanup"
                vlm_input_path = vlm_dir / "vlm_input.png"
                vlm_boxes_path = vlm_dir / "3_vlm_boxes.png"
                prompt_path    = vlm_dir / "prompt.txt"
                vlm_data = None
                if vlm_dir.exists():
                    _vlm_boxes_file = vlm_dir / "vlm_boxes.json"
                    if _vlm_boxes_file.exists():
                        try:
                            _boxes = json.loads(_vlm_boxes_file.read_text())
                            vlm_data = {
                                "vlm_input_image": _b64_png(vlm_input_path) if vlm_input_path.exists() else None,
                                "vlm_boxes_image": _b64_png(vlm_boxes_path) if vlm_boxes_path.exists() else None,
                                "boxes": [{**b, "label": f"V{i+1}"} for i, b in enumerate(_boxes)],
                                "summary": f"{len(_boxes)} VLM region(s)",
                                "stats": {"vlm_boxes": len(_boxes)},
                                "prompt": prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else None,
                            }
                        except Exception:
                            pass

                # Use tile folder name as the sample key so the UI shows "automap_0" etc.
                tile_key = s  # e.g. "automap_0"
                run_rel  = str(run_dir.relative_to(REPO))
                all_samples[tile_key] = {
                    "elements":                 elements,
                    "base_image":               base_image,
                    "element_composite_colors": el_colors,
                    "el_images":                el_images,
                    "element_boxes":            element_boxes,
                    "stats": {
                        "total_element_boxes": total_boxes,
                        "library_regions":     len(regs),
                        "overlap_pairs":       overlap_count,
                    },
                    "regions":     regions_out,
                    "shape":       orig_shape,
                    "calibration": cal,
                    "run_dir":     run_rel,
                    "vlm":         vlm_data,
                }

        if not all_samples:
            return 404, {"ok": False, "error": "Tile run dirs found but no results loaded."}

        return 200, {"ok": True, "samples": all_samples, "tile_count": len(all_samples)}

    except Exception as e:
        import traceback
        print(f"[tile-results] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def coarse_previous_runs(query, body):
    """GET /api/coarse-scan/previous-runs?config_path=...
    Returns manifests saved in run_logs/ that match the given config.
    """
    config_path = query.get("config_path", "")
    cfg_stem    = pathlib.Path(config_path).stem if config_path else ""
    runs = []
    for mf in sorted(RUN_LOGS.glob("manifest_*.json"), reverse=True):
        try:
            m = json.loads(mf.read_text())
            # Match by config stem or exact path
            if cfg_stem and cfg_stem not in mf.name and m.get("config_path") != config_path:
                continue
            # Verify at least one tile run dir still exists
            if not any(pathlib.Path(d).exists() for d in m.get("tile_run_dirs", [])):
                continue
            runs.append({
                "manifest":     mf.name,
                "timestamp":    m.get("timestamp", ""),
                "config_path":  m.get("config_path", ""),
                "tile_count":   m.get("tile_count", 0),
                "vlm_enabled":  m.get("vlm_enabled", False),
                "finished":     m.get("finished", ""),
                "tile_run_dirs": m.get("tile_run_dirs", []),
            })
        except Exception:
            pass
    return 200, {"ok": True, "runs": runs[:20]}


def coarse_load_run(query, body):
    """POST /api/coarse-scan/load-run  body: {tile_run_dirs: [...]}
    Loads a previous pipeline run into COARSE_STATE so tile-results can serve it.
    """
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    tile_run_dirs = body.get("tile_run_dirs", [])
    if not tile_run_dirs:
        return 400, {"ok": False, "error": "tile_run_dirs required"}
    # Validate dirs exist
    missing = [d for d in tile_run_dirs if not pathlib.Path(d).exists()]
    if missing:
        return 404, {"ok": False, "error": f"Dirs not found: {missing[:3]}"}
    COARSE_STATE["tile_run_dirs"] = tile_run_dirs
    COARSE_STATE["status"]        = "done"   # triggers tile-results to serve
    print(f"[COARSE-WEB] Loaded previous run — {len(tile_run_dirs)} tile(s)", flush=True)
    return 200, {"ok": True, "tile_count": len(tile_run_dirs)}


def coarse_open_logs(query, body):
    """POST /api/coarse-scan/open-logs — open run_logs/ in the file manager."""
    import subprocess
    RUN_LOGS.mkdir(exist_ok=True)
    try:
        subprocess.Popen(["xdg-open", str(RUN_LOGS)])
        return 200, {"ok": True, "path": str(RUN_LOGS)}
    except Exception as _e:
        return 500, {"ok": False, "error": str(_e), "path": str(RUN_LOGS)}


ROUTES = {
    ("GET",  "/api/configs"):          list_configs,
    ("POST", "/api/run-detection"):    run_detection,
    ("POST", "/api/run-vlm-cleanup"):  run_vlm_cleanup,
    ("POST", "/api/shape-detect"):     run_shape_detect,
    # API key management
    ("GET",  "/api/key/status"):       key_status,
    ("POST", "/api/key/set"):          key_set,
    # Queue server integration
    ("GET",  "/api/queue/status"):        queue_status,
    ("POST", "/api/queue/submit"):        queue_submit,
    ("GET",  "/api/queue/history"):       queue_history,
    ("POST", "/api/queue/clear"):         queue_clear,
    # Coarse scan / Run Pipeline
    ("POST", "/api/coarse-scan/start"):        coarse_start,
    ("GET",  "/api/coarse-scan/status"):       coarse_status,
    ("POST", "/api/coarse-scan/stop"):         coarse_stop,
    ("POST", "/api/coarse-scan/open-logs"):         coarse_open_logs,
    ("GET",  "/api/coarse-scan/tile-results"):      coarse_tile_results,
    ("GET",  "/api/coarse-scan/previous-runs"):     coarse_previous_runs,
    ("POST", "/api/coarse-scan/load-run"):          coarse_load_run,
}


# ── HTTP plumbing ──────────────────────────────────────────────────────────────

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(STATIC), **kw)

    def _api(self, method):
        url = urlparse(self.path)
        fn  = ROUTES.get((method, url.path))
        if not fn:
            return self._json(404, {"ok": False, "error": f"no route {method} {url.path}"})
        body = None
        if method == "POST":
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"ok": False, "error": "body is not valid JSON"})
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        status, payload = fn(query, body)
        self._json(status, payload)

    def _json(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/api/"):
            return self._api("GET")
        # Serve benchmark report files from benchmarks/runs/
        if self.path.startswith("/runs/"):
            rel = self.path[6:].lstrip("/").split("?")[0]
            try:
                p = (RUNS / rel).resolve()
                if not str(p).startswith(str(RUNS.resolve())):
                    return self._json(403, {"error": "forbidden"})
                if p.is_file():
                    import mimetypes
                    mime, _ = mimetypes.guess_type(str(p))
                    data = p.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mime or "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            except Exception:
                pass
            return self._json(404, {"error": "not found"})
        super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api/"):
            return self._api("POST")
        self._json(404, {"ok": False, "error": "POST only under /api/"})

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def handle_error(self, request, client_address):
        # Suppress broken-pipe noise (browser closed connection before response finished)
        import sys as _sys
        t, v, _ = _sys.exc_info()
        if t is BrokenPipeError or (t is ConnectionResetError):
            return
        super().handle_error(request, client_address)

    def log_message(self, fmt, *args):
        if "/api/" in str(args[0] if args else "") or "code 4" in fmt % args or "code 5" in fmt % args:
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"AutoMap Web → http://localhost:{args.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
