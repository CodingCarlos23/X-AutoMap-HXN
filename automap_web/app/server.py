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
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

APP      = pathlib.Path(__file__).resolve().parent
REPO     = APP.parent.parent
STATIC   = APP / "static"
BENCH    = REPO / "benchmarks"
CONFIGS  = BENCH / "configs"
RUNS     = BENCH / "runs"

# Make benchmark helpers importable
sys.path.insert(0, str(BENCH))
# Make src/automap_hxn importable (queue, utils)
sys.path.insert(0, str(REPO / "src"))

# ── Queue state (in-memory, lives for the server process) ─────────────────────
import datetime as _dt
QUEUE_HISTORY: list = []   # [{uid, label, cx_um, cy_um, submitted_at, status}]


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
    """GET /api/configs — list JSON configs in benchmarks/configs/ (recursive)"""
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
    Returns per-element box data + composite images as base64.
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
        print(f"[detection] running steps 1-2 from {cfg_file.name} …", flush=True)
        t0 = time.time()
        run_dir = run_comparison.run(config, cfg_file.resolve(), no_vlm=True)
        print(f"[detection] done in {time.time()-t0:.1f}s → {run_dir}", flush=True)

        results_path = run_dir / "results.json"
        results = json.loads(results_path.read_text())

        # Build response: per-element images + library composite per sample
        from opencv_vlm_cleanup import composite_rgb, upscale, draw_boxes
        import cv2

        OC = "opencv:simple:standard"
        samples_out = {}
        for s, sd in results.get("samples", {}).items():
            elements = list(sd.get("elements", {}).keys())
            sample_dir = run_dir / s / "automap_opencv_simple_standard"

            # Per-element: composite tinted to show just that element's boxes
            tiffs = []
            for el in elements:
                ef = sd["elements"][el].get("file", "")
                tp = sample_dir / ef if ef else None
                if tp and tp.exists():
                    tiffs.append(tp)

            comp = composite_rgb(tiffs) if tiffs else None
            big  = upscale(comp) if comp is not None else None

            el_images = {}
            if big is not None:
                for el in elements:
                    el_boxes = sd["elements"][el].get("boxes", {}).get(OC, [])
                    img = draw_boxes(big, el_boxes, (255, 255, 255), thick=1)
                    el_images[el] = _img_to_b64(img)

            # Library composite (all union regions)
            library_img = None
            regs = sd.get("phase", {}).get("regions", {}).get(OC, [])
            if big is not None and regs:
                labels = [f"R{k}" for k in range(1, len(regs) + 1)]
                lib_arr = draw_boxes(big, [r["box"] for r in regs], (255, 220, 0), labels)
                library_img = _img_to_b64(lib_arr)
            elif big is not None:
                library_img = _img_to_b64(big)

            # Count stats
            total_boxes = sum(len(sd["elements"][e].get("boxes", {}).get(OC, [])) for e in elements)
            overlap_count = 0
            if regs:
                from opencv_vlm_cleanup import overlap_pairs
                overlap_count = overlap_pairs([r["box"] for r in regs])

            samples_out[s] = {
                "elements":       elements,
                "element_images": el_images,
                "library_image":  library_img,
                "stats": {
                    "total_element_boxes": total_boxes,
                    "library_regions":     len(regs),
                    "overlap_pairs":       overlap_count,
                },
                # Region list for queue staging (box = [x, y, w, h] pixels in upscaled image)
                "regions": [
                    {
                        "label":    f"R{k + 1}",
                        "box":      _norm_box_px(r["box"], big),
                        "elements": r.get("elements", []),
                    }
                    for k, r in enumerate(regs)
                ] if big is not None else [],
            }

        return 200, {
            "ok":      True,
            "run_dir": str(run_dir.relative_to(REPO)),
            "samples": samples_out,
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
        from opencv_vlm_cleanup import cleanup_run
        print(f"[vlm-cleanup] step 3 on {run_dir.name} dry_run={dry_run} …", flush=True)
        t0 = time.time()
        results = cleanup_run(run_dir, dry_run=dry_run)
        print(f"[vlm-cleanup] done in {time.time()-t0:.1f}s", flush=True)

        samples_out = {}
        for s, sd in results.get("samples", {}).items():
            vc = sd.get("vlm_cleanup", {})
            # Read generated images
            vlm_input_path = run_dir / s / "vlm_cleanup" / "vlm_input.png"
            vlm_boxes_path = run_dir / s / "vlm_cleanup" / "3_vlm_boxes.png"
            samples_out[s] = {
                "vlm_input_image": _b64_png(vlm_input_path) if vlm_input_path.exists() else None,
                "vlm_boxes_image": _b64_png(vlm_boxes_path) if vlm_boxes_path.exists() else None,
                "boxes":   vc.get("boxes", []),
                "summary": vc.get("summary", ""),
                "stats":   vc.get("stats", {}),
                "error":   vc.get("error"),
            }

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
            # Try repo-root-relative first (e.g. "benchmarks/configs/..."), then cfg-dir-relative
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


ROUTES = {
    ("GET",  "/api/configs"):          list_configs,
    ("POST", "/api/run-detection"):    run_detection,
    ("POST", "/api/run-vlm-cleanup"):  run_vlm_cleanup,
    ("POST", "/api/shape-detect"):     run_shape_detect,
    # Queue server integration
    ("GET",  "/api/queue/status"):     queue_status,
    ("POST", "/api/queue/submit"):     queue_submit,
    ("GET",  "/api/queue/history"):    queue_history,
    ("POST", "/api/queue/clear"):      queue_clear,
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
        super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api/"):
            return self._api("POST")
        self._json(404, {"ok": False, "error": "POST only under /api/"})

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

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
