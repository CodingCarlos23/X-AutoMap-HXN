#!/usr/bin/env python3
"""
VLM feedback tool — small local web server.

Serves the review page (feedback/app/static/) and a JSON API the page calls.

Run (from the repo root):
    pixi run feedback                      # or: pixi run python feedback/app/server.py [--port 8000]
then open http://localhost:8000

Storage layout:
    feedback/annotations/<folder>/<element>.json   ground-truth circles
    feedback/vlm_runs/<folder>/<element>/<ts>.json VLM detection results
    feedback/cache/<folder>/<element>.{tiff,png}   cached source images
    feedback/memory/                               feedback_log.jsonl
"""
import argparse
import base64
import io
import json
import os
import pathlib
import re
import subprocess
import time
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

APP         = pathlib.Path(__file__).resolve().parent
FEEDBACK    = APP.parent
REPO        = FEEDBACK.parent
STATIC      = APP / "static"
ANNOTATIONS = FEEDBACK / "annotations"
MEMORY      = FEEDBACK / "memory"
RUNS        = REPO / "benchmarks" / "runs"
CACHE       = FEEDBACK / "cache"
VLM_RUNS    = FEEDBACK / "vlm_runs"
CONFIGS     = FEEDBACK / "configs"
OPENCV_CFG  = CONFIGS / "opencv_default.json"

OPENCV_DEFAULT = {
    "_description": "OpenCV contour-based blob detection on VLM input image (6× scale, 5× brightness).",
    "blur_kernel": 5,
    "threshold_min": 25,
    "min_area_px": 30,
    "max_area_px": 40000,
    "dilate_kernel": 0,
    "_dilated_description": "Params for 'OpenCV + Dilation' column — runs on native 150x150 TIFF to match the main GUI pipeline.",
    "dilated_kernel_size": 3,
    "dilated_iterations": 2,
    "dilated_threshold_min": 30,
    "dilated_min_area_px": 1,
    "dilated_max_area_px": 10000,
}

# ── VLM constants ─────────────────────────────────────────────────────────────
CLAUDE_MODEL       = "claude-sonnet-5-5"
INSPECT_SCALE      = 6
INSPECT_BRIGHTNESS = 5.0
NMS_IOU_THRESH     = 0.5

OVERVIEW_PROMPT_TMPL = """\
You are analyzing an XRF (X-ray fluorescence) scan of a {element} sample.
The image is {W}×{H} pixels with floating-point intensities normalised to 0–255.

I am providing TWO images:
  1. The normalised grayscale PNG at native {W}×{H} resolution.
  2. A {scale}× enlarged, {brightness}× brightness-boosted inspection copy to reveal faint features.

TASK: Return comprehensive tight bounding boxes in native {W}×{H} coordinate space.

RULES:
- Use visual judgment only — no thresholding or connected-component logic.
- Aim for HIGH RECALL: include faint spatially coherent regions, not just obvious
  bright spots.
- Keep boxes tight around individual particles; do NOT merge separate particles
  into one large group box.
- Assign each box a confidence:
    "high"   = clearly bright, unambiguous
    "medium" = moderately visible
    "low"    = faint but spatially coherent

Return ONLY valid JSON with no markdown code fences:
{{
  "detections": [
    {{"x1": int, "y1": int, "x2": int, "y2": int, "confidence": "high"|"medium"|"low"}}
  ]
}}
x1,y1 = top-left corner; x2,y2 = bottom-right corner (native {W}×{H} pixels)."""

QUADRANT_PROMPT_TMPL = """\
You are analyzing one QUADRANT of a {W}×{H} XRF {element} scan.

The quadrant is shown at {scale}× scale with {brightness}× brightness boost so faint particles
are visible. Return coordinates in FULL IMAGE native space by adding the offsets
below to your quadrant-local coordinates before returning them.

  Native quadrant size : {native_w} × {native_h} pixels
  Full-image x offset  : {ox}
  Full-image y offset  : {oy}

TASK: Detect ALL AOIs (bright particles/clusters) including faint ones.

RULES (same as the overview pass):
- Visual judgment only; aim for high recall.
- Tight boxes per particle; no group boxes.
- Confidence: "high" / "medium" / "low"
- ADD the offsets to convert quadrant coords → full-image coords before returning.

Return ONLY valid JSON with no markdown code fences:
{{
  "detections": [
    {{"x1": int, "y1": int, "x2": int, "y2": int, "confidence": "high"|"medium"|"low"}}
  ]
}}"""


# ── API handlers ───────────────────────────────────────────────────────────────

def todo(what: str):
    return 501, {"ok": False, "todo": what}


def _make_client():
    """Try multiple key sources; return Anthropic client or raise RuntimeError.
    Priority: ANTHROPIC_API_KEY env → GPG decrypt → AIFAPIM proxy (last resort).
    GPG is tried before APIM because the .gpg file contains ANTHROPIC_API_KEY.
    """
    from anthropic import Anthropic

    # 1. GPG-encrypted file — loads AIFAPIM_API_KEY / AIFAPIM_HOST (and ANTHROPIC_API_KEY if present)
    gpg_path = pathlib.Path.home() / ".private_env.gpg"
    if gpg_path.exists():
        try:
            result = subprocess.run(
                ["gpg", "--quiet", "--batch", "--yes", "--decrypt", str(gpg_path)],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    if line.startswith("export "):
                        try:
                            k, v = line[7:].split("=", 1)
                            os.environ[k.strip()] = v.strip().strip('"\'')
                        except ValueError:
                            pass
            else:
                print(f"[vlm] GPG returned code {result.returncode}", flush=True)
        except Exception as e:
            print(f"[vlm] GPG decrypt failed: {e}", flush=True)

    # 2. BNL APIM proxy (same setup as BNL detect_aoi.py — works with AIFAPIM_API_KEY)
    apim_key = os.environ.get("AIFAPIM_API_KEY")
    if apim_key:
        host = os.environ.get("AIFAPIM_HOST", "hermes.nsls2.bnl.gov")
        print(f"[vlm] using BNL APIM proxy at {host}", flush=True)
        return Anthropic(base_url=f"https://{host}/anthropic", api_key=apim_key)

    # 3. Direct Anthropic key (fallback)
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if key and key.startswith("sk-ant-api"):
        print("[vlm] using ANTHROPIC_API_KEY direct", flush=True)
        return Anthropic(api_key=key)

    raise RuntimeError(
        "No API key found. Ensure ~/.private_env.gpg contains AIFAPIM_API_KEY and AIFAPIM_HOST, "
        "or set ANTHROPIC_API_KEY in your environment."
    )


def _iou(a, b):
    xi1 = max(a["x1"], b["x1"]); yi1 = max(a["y1"], b["y1"])
    xi2 = min(a["x2"], b["x2"]); yi2 = min(a["y2"], b["y2"])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    if inter == 0:
        return 0.0
    union = ((a["x2"]-a["x1"])*(a["y2"]-a["y1"])
             + (b["x2"]-b["x1"])*(b["y2"]-b["y1"]) - inter)
    return inter / union if union > 0 else 0.0


def _nms(dets):
    rank = {"high": 0, "medium": 1, "low": 2}
    dets = sorted(dets, key=lambda d: rank.get(d.get("confidence", "low"), 3))
    keep, suppressed = [], set()
    for i, d in enumerate(dets):
        if i in suppressed:
            continue
        keep.append(d)
        for j, other in enumerate(dets[i+1:], start=i+1):
            if j not in suppressed and _iou(d, other) > NMS_IOU_THRESH:
                suppressed.add(j)
    return keep


def _clamp(dets, W, H):
    out = []
    for d in dets:
        x1 = max(0, min(d["x1"], W - 1))
        y1 = max(0, min(d["y1"], H - 1))
        x2 = max(0, min(d["x2"], W))
        y2 = max(0, min(d["y2"], H))
        if x2 > x1 and y2 > y1:
            out.append({**d, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return out


def _parse_detections(raw):
    raw = raw.strip()
    if "```" in raw:
        raw = "\n".join(l for l in raw.splitlines() if not l.strip().startswith("```")).strip()
    brace = raw.find("{")
    if brace > 0:
        raw = raw[brace:]
    rbrace = raw.rfind("}")
    if rbrace != -1:
        raw = raw[:rbrace + 1]
    try:
        return json.loads(raw).get("detections", [])
    except json.JSONDecodeError as e:
        print(f"[vlm] JSON parse error: {e} — raw[:200]: {raw[:200]}", flush=True)
        return []


def _call_model(client, images_b64, prompt):
    content = []
    for img in images_b64:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}})
    content.append({"type": "text", "text": prompt})
    t0 = time.perf_counter()
    response = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=8192,
        messages=[{"role": "user", "content": content}],
    )
    elapsed = time.perf_counter() - t0
    usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    text = next((b.text for b in response.content if b.type == "text"), "")
    return text, elapsed, usage


def _png_b64(img_pil):
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _score_boxes(boxes, folder_name, element):
    """Score VLM boxes against saved annotation circles. Returns dict or None."""
    ann_path = ANNOTATIONS / folder_name / f"{element}.json"
    if not ann_path.exists():
        return None
    try:
        ann = json.loads(ann_path.read_text())
    except Exception:
        return None

    def center_in_rect(box, rect):
        cx = (box["x1"] + box["x2"]) / 2
        cy = (box["y1"] + box["y2"]) / 2
        x1, x2 = min(rect["x1"], rect["x2"]), max(rect["x1"], rect["x2"])
        y1, y2 = min(rect["y1"], rect["y2"]), max(rect["y1"], rect["y2"])
        return x1 <= cx <= x2 and y1 <= cy <= y2

    def _rect(c):
        b = c.get("box", c)   # circles are saved as {box:{x1,y1,x2,y2}} or directly
        return b

    good  = [_rect(c) for c in ann.get("good_circles", [])]
    bad   = [_rect(c) for c in ann.get("bad_circles", [])]
    items = ann.get("items", [])
    fn    = len(ann.get("missed", []))

    tp = (sum(1 for i in items if i.get("verdict") == "good") +
          sum(1 for b in boxes if any(center_in_rect(b, c) for c in good)))
    fp = (sum(1 for i in items if i.get("verdict") == "bad") +
          sum(1 for b in boxes if any(center_in_rect(b, c) for c in bad)))

    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall    = tp / (tp + fn) if tp + fn > 0 else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall > 0 else None)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def _run_detection(tiff_path: pathlib.Path, element: str, folder_name: str, lessons: str = None, tiff_name: str = None):
    import numpy as np
    import tifffile
    from PIL import Image, ImageEnhance

    def _with_memory(prompt):
        if not lessons:
            return prompt
        return (f"LESSONS FROM PREVIOUS REVIEWS — apply these rules when detecting:\n"
                f"{lessons}\n\n---\n\n{prompt}")

    client = _make_client()
    tag = "with-memory" if lessons else "baseline"
    print(f"[vlm] {element} — starting 5-pass detection ({tag}) with {CLAUDE_MODEL}", flush=True)

    arr = tifffile.imread(str(tiff_path)).astype(np.float32)
    lo, hi = arr.min(), arr.max()
    if hi > lo:
        arr = (arr - lo) / (hi - lo) * 255.0
    gray = arr.astype(np.uint8)
    H, W = gray.shape

    # Build inspection copy (6×, 5× brightness)
    def make_insp(a):
        img = Image.fromarray(a).resize((a.shape[1] * INSPECT_SCALE, a.shape[0] * INSPECT_SCALE), Image.NEAREST)
        return ImageEnhance.Brightness(img).enhance(INSPECT_BRIGHTNESS)

    native_img = Image.fromarray(gray).convert("RGB")
    insp_img   = make_insp(gray)

    all_dets = []
    call_times = []
    total_in = total_out = 0

    # Pass 1 — overview
    print(f"[vlm] {element} — Pass 1/5 overview…", flush=True)
    prompt1 = _with_memory(OVERVIEW_PROMPT_TMPL.format(
        element=element, W=W, H=H,
        scale=INSPECT_SCALE, brightness=INSPECT_BRIGHTNESS,
    ))
    raw, t, usage = _call_model(client, [_png_b64(native_img), _png_b64(insp_img)], prompt1)
    dets = _parse_detections(raw)
    call_times.append(t); total_in += usage["input_tokens"]; total_out += usage["output_tokens"]
    print(f"[vlm] {element} — Pass 1 done: {len(dets)} candidates ({t:.1f}s) [in:{usage['input_tokens']} out:{usage['output_tokens']}]", flush=True)
    all_dets.extend(dets)

    # Passes 2–5 — quadrants
    mh, mw = H // 2, W // 2
    quads = [
        {"label": "TL", "arr": gray[:mh, :mw],  "ox": 0,  "oy": 0},
        {"label": "TR", "arr": gray[:mh, mw:],   "ox": mw, "oy": 0},
        {"label": "BL", "arr": gray[mh:, :mw],   "ox": 0,  "oy": mh},
        {"label": "BR", "arr": gray[mh:, mw:],   "ox": mw, "oy": mh},
    ]
    for i, q in enumerate(quads, start=2):
        print(f"[vlm] {element} — Pass {i}/5 quadrant {q['label']} (offset x={q['ox']},y={q['oy']})…", flush=True)
        qh, qw = q["arr"].shape
        prompt_q = _with_memory(QUADRANT_PROMPT_TMPL.format(
            element=element, W=W, H=H,
            scale=INSPECT_SCALE, brightness=INSPECT_BRIGHTNESS,
            native_w=qw, native_h=qh, ox=q["ox"], oy=q["oy"],
        ))
        raw, t, usage = _call_model(client, [_png_b64(make_insp(q["arr"]))], prompt_q)
        dets = _parse_detections(raw)
        call_times.append(t); total_in += usage["input_tokens"]; total_out += usage["output_tokens"]
        print(f"[vlm] {element} — Pass {i} done: {len(dets)} candidates ({t:.1f}s) [in:{usage['input_tokens']} out:{usage['output_tokens']}]", flush=True)
        all_dets.extend(dets)

    raw_count = len(all_dets)
    all_dets  = _clamp(all_dets, W, H)
    all_dets  = _nms(all_dets)
    print(f"[vlm] {element} — {raw_count} raw → {len(all_dets)} after NMS  total time: {sum(call_times):.1f}s", flush=True)

    # Convert to fractional coords and assign IDs
    boxes = []
    for k, d in enumerate(all_dets, start=1):
        boxes.append({
            "id":         f"VLM_{k}",
            "element":    element,
            "x1":         d["x1"] / W,
            "y1":         d["y1"] / H,
            "x2":         d["x2"] / W,
            "y2":         d["y2"] / H,
            "confidence": d.get("confidence", "low"),
        })

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_data = {
        "timestamp":        ts,
        "model":            CLAUDE_MODEL,
        "folder":           folder_name,
        "element":          element,
        "image_shape":      [H, W],
        "tiff_name":        tiff_name or element,
        "workflow":         "5-pass-bnl",
        "method":           "5-pass-bnl-memory" if lessons else "5-pass-bnl",
        "overview_prompt":  OVERVIEW_PROMPT_TMPL,
        "quadrant_prompt":  QUADRANT_PROMPT_TMPL,
        "nms_threshold":    NMS_IOU_THRESH,
        "raw_count":        raw_count,
        "usage":            {"input_tokens": total_in, "output_tokens": total_out},
        "call_times":       [round(t, 2) for t in call_times],
        "boxes":            boxes,
        "score":            _score_boxes(boxes, folder_name, element),
    }

    subdir  = "memory" if lessons else "baseline"
    suffix  = "_memory" if lessons else "_baseline"
    fname   = f"{ts}{suffix}.json"
    out_dir = VLM_RUNS / folder_name / element / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / fname).write_text(json.dumps(run_data, indent=2))
    run_data["_relpath"] = f"{subdir}/{fname}"
    print(f"[vlm] {element} — saved to vlm_runs/{folder_name}/{element}/{subdir}/{fname}", flush=True)

    return run_data


def convert_tiff(query, body):
    """POST /api/convert-tiff  body: {data: base64 TIFF, element: str, folder: str, tiff_name?: str}"""
    if not body or "data" not in body:
        return 400, {"ok": False, "error": "body must contain 'data' (base64 TIFF)"}
    element   = body.get("element", "?")
    folder    = body.get("folder", "")
    tiff_name = body.get("tiff_name", "") or element  # e.g. 'scan_13_Al'; falls back to element
    try:
        import numpy as np
        import tifffile
        from PIL import Image

        print(f"[convert] {tiff_name} — decoding TIFF…", flush=True)
        raw = base64.b64decode(body["data"])
        arr = tifffile.imread(io.BytesIO(raw))

        print(f"[convert] {tiff_name} — normalizing {arr.shape} {arr.dtype}…", flush=True)
        arr = arr.astype(float)
        lo, hi = arr.min(), arr.max()
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255
        else:
            arr = np.zeros_like(arr)
        img = Image.fromarray(arr.astype("uint8"), mode="L").convert("RGB")

        # Cache for VLM runs and image toggle (keyed by tiff_name, not just element)
        if folder:
            from PIL import ImageEnhance
            cache_dir = CACHE / folder
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"{tiff_name}.tiff").write_bytes(raw)
            img.save(cache_dir / f"{tiff_name}.png")
            # VLM inspection copy: 6× scale, 5× brightness (what the VLM sees)
            vlm_img = img.resize((img.width * INSPECT_SCALE, img.height * INSPECT_SCALE), Image.NEAREST)
            vlm_img = ImageEnhance.Brightness(vlm_img).enhance(INSPECT_BRIGHTNESS)
            vlm_img.save(cache_dir / f"{tiff_name}_vlm.png")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        h, w = arr.shape[:2]
        print(f"[convert] {element} — done ({w}×{h}px, {len(buf.getvalue())//1024}KB PNG)", flush=True)
        return 200, {"ok": True, "image": b64, "shape": [h, w]}
    except Exception as e:
        print(f"[convert] {element} — ERROR: {e}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def vlm_run(query, body):
    """POST /api/vlm-run  body: {folder_name, element, use_memory?, tiff_name?}"""
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    folder     = body.get("folder_name", "")
    element    = body.get("element", "")
    use_memory = bool(body.get("use_memory", False))
    tiff_name  = body.get("tiff_name", "") or element  # specific file stem, e.g. 'scan_13_Al'
    if not folder or not element:
        return 400, {"ok": False, "error": "folder_name and element required"}

    tiff_path = CACHE / folder / f"{tiff_name}.tiff"
    if not tiff_path.exists():
        return 404, {"ok": False, "error": f"Cached TIFF not found: {tiff_path.relative_to(REPO)}. Convert the TIFF first by opening the folder in the app."}

    lessons = None
    if use_memory:
        lessons_path = MEMORY / "lessons.md"
        if not lessons_path.exists():
            return 400, {"ok": False, "error": "No lessons.md found — run Refine prompt first."}
        raw = lessons_path.read_text()
        lessons = re.sub(r'^<!--.*?-->\n?', '', raw, flags=re.DOTALL).strip()

    try:
        run_data = _run_detection(tiff_path, element, folder, lessons=lessons, tiff_name=tiff_name)
        score = _score_boxes(run_data["boxes"], folder, element)
        return 200, {
            "ok":          True,
            "timestamp":   run_data["timestamp"],
            "model":       run_data["model"],
            "method":      run_data["method"],
            "raw_count":   run_data["raw_count"],
            "usage":       run_data["usage"],
            "boxes":       run_data["boxes"],
            "use_memory":  use_memory,
            "file":        run_data.get("_relpath", ""),
            "score":       score,
        }
    except RuntimeError as e:
        return 500, {"ok": False, "error": str(e)}
    except Exception as e:
        print(f"[vlm] ERROR: {e}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def _list_runs_from(dirs, folder, element):
    """Return sorted run summaries from a list of directories."""
    runs = []
    seen = set()
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json"), reverse=True):
            if p.name in seen:
                continue
            seen.add(p.name)
            try:
                data = json.loads(p.read_text())
                # skip memory runs appearing in root (backward compat)
                if "memory" in data.get("method", "") and d == VLM_RUNS / folder / element:
                    continue
                sc = data.get("score") or _score_boxes(data.get("boxes", []), folder, element)
                runs.append({
                    "timestamp": data.get("timestamp", p.stem),
                    "model":     data.get("model", "?"),
                    "method":    data.get("method", "5-pass-bnl"),
                    "count":     len(data.get("boxes", [])),
                    "raw_count": data.get("raw_count", 0),
                    "score":     sc,
                    "file":      str(p.relative_to(VLM_RUNS / folder / element)),
                    "tiff_name": data.get("tiff_name", ""),
                })
            except Exception:
                pass
    runs.sort(key=lambda r: r["timestamp"], reverse=True)
    return runs


def list_vlm_runs(query, body):
    """GET /api/vlm-runs?folder=&element= — baseline runs only (for Run tab history)."""
    folder  = query.get("folder", "")
    element = query.get("element", "")
    print(f"[history] listing runs for folder={folder!r} element={element!r}", flush=True)
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}
    base = VLM_RUNS / folder / element
    runs = _list_runs_from([base / "baseline", base], folder, element)
    return 200, {"ok": True, "runs": runs}


def list_vlm_runs_memory(query, body):
    """GET /api/vlm-runs-memory?folder=&element= — memory runs only."""
    folder  = query.get("folder", "")
    element = query.get("element", "")
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}
    base = VLM_RUNS / folder / element / "memory"
    runs = _list_runs_from([base], folder, element)
    return 200, {"ok": True, "runs": runs}


def get_element_image(query, body):
    """GET /api/element-image?folder=&element=&type=original|vlm&tiff_name="""
    folder    = query.get("folder", "")
    element   = query.get("element", "")
    itype     = query.get("type", "original")
    tiff_name = query.get("tiff_name", "") or element
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}
    fname = f"{tiff_name}_vlm.png" if itype == "vlm" else f"{tiff_name}.png"
    path = CACHE / folder / fname
    if not path.exists():
        return 404, {"ok": False, "error": f"{fname} not in cache — open the folder first to convert the TIFF"}
    b64 = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    return 200, {"ok": True, "image": b64}


def load_vlm_run_file(query, body):
    """GET /api/vlm-run-load?folder=&element=&file= — full run data including boxes."""
    folder  = query.get("folder", "")
    element = query.get("element", "")
    file    = query.get("file", "")
    if not (folder and element and file):
        return 400, {"ok": False, "error": "folder, element, and file required"}
    # file may be a relative path like "baseline/ts.json" or just "ts.json"
    path = VLM_RUNS / folder / element / file
    if not path.exists():
        # backward compat: try subfolders
        for sub in ("baseline", "memory"):
            alt = VLM_RUNS / folder / element / sub / pathlib.Path(file).name
            if alt.exists():
                path = alt
                break
        else:
            return 404, {"ok": False, "error": f"run not found: {file}"}
    try:
        d = json.loads(path.read_text())
        if not d.get("score"):
            d["score"] = _score_boxes(d.get("boxes", []), folder, element)
        return 200, {"ok": True, **d}
    except Exception as e:
        return 500, {"ok": False, "error": str(e)}


def get_vlm_prompts(query, body):
    """GET /api/vlm-prompts"""
    return 200, {
        "ok":       True,
        "model":    CLAUDE_MODEL,
        "workflow": "5-pass-bnl",
        "overview": OVERVIEW_PROMPT_TMPL,
        "quadrant": QUADRANT_PROMPT_TMPL,
    }


def export_comparison(query, body):
    """POST /api/export  body: {folder_name, element, good_circles, bad_circles, missed_circles, vlm_boxes, score}"""
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    folder  = body.get("folder_name", "")
    element = body.get("element", "")
    if not folder or not element:
        return 400, {"ok": False, "error": "folder_name and element required"}

    cache_png = CACHE / folder / f"{element}.png"
    if not cache_png.exists():
        return 404, {"ok": False, "error": "Cached PNG not found — open the element in the app first."}

    try:
        from PIL import Image, ImageDraw, ImageFont

        SCALE = 4
        src = Image.open(cache_png).convert("RGB")
        W, H = src.size
        sw, sh = W * SCALE, H * SCALE

        def scaled(img):
            return img.resize((sw, sh), Image.NEAREST)

        def make_panel(title):
            img = scaled(src).copy()
            draw = ImageDraw.Draw(img)
            draw.text((4, 4), title, fill=(255, 255, 255))
            return img, draw

        CONF_COLORS = {"high": (0, 220, 60), "medium": (255, 210, 0), "low": (255, 100, 160)}

        vlm_boxes      = body.get("vlm_boxes", [])
        good_circles   = body.get("good_circles", [])
        bad_circles    = body.get("bad_circles", [])
        missed_circles = body.get("missed_circles", [])
        score          = body.get("score", {})

        # Determine TP/FP per box using same logic as frontend
        pos_gt = good_circles + missed_circles
        scored = {}
        for box in vlm_boxes:
            cx = (box["x1"] + box["x2"]) / 2
            cy = (box["y1"] + box["y2"]) / 2
            hit_pos = any(((cx - c["cx"])**2 + (cy - c["cy"])**2) <= c["r"]**2 for c in pos_gt)
            hit_neg = any(((cx - c["cx"])**2 + (cy - c["cy"])**2) <= c["r"]**2 for c in bad_circles)
            scored[box["id"]] = "tp" if hit_pos else ("fp" if hit_neg else "unscored")

        # Panel 1 — VLM boxes (confidence colors, TP solid / FP dashed)
        p1, d1 = make_panel(f"VLM  ({len(vlm_boxes)} boxes)")
        for box in vlm_boxes:
            color = CONF_COLORS.get(box.get("confidence", "low"), (200, 200, 200))
            x1, y1, x2, y2 = int(box["x1"]*sw), int(box["y1"]*sh), int(box["x2"]*sw), int(box["y2"]*sh)
            st = scored.get(box["id"], "unscored")
            if st == "fp":
                # dashed — draw 4 segments
                for x in range(x1, x2, 8): d1.line([(x, y1), (min(x+4, x2), y1)], fill=color, width=1)
                for x in range(x1, x2, 8): d1.line([(x, y2), (min(x+4, x2), y2)], fill=color, width=1)
                for y in range(y1, y2, 8): d1.line([(x1, y), (x1, min(y+4, y2))], fill=color, width=1)
                for y in range(y1, y2, 8): d1.line([(x2, y), (x2, min(y+4, y2))], fill=color, width=1)
            else:
                d1.rectangle([x1, y1, x2, y2], outline=color, width=1)

        # Panel 2 — ground truth circles
        p2, d2 = make_panel(f"Ground Truth  ({len(pos_gt)} real · {len(bad_circles)} bad)")
        for c in good_circles:
            cx, cy, r = int(c["cx"]*sw), int(c["cy"]*sh), int(c["r"]*sw)
            d2.ellipse([cx-r, cy-r, cx+r, cy+r], outline=(67, 209, 106), width=2)
        for c in missed_circles:
            cx, cy, r = int(c["cx"]*sw), int(c["cy"]*sh), int(c["r"]*sw)
            d2.ellipse([cx-r, cy-r, cx+r, cy+r], outline=(255, 154, 31), width=2)
        for c in bad_circles:
            cx, cy, r = int(c["cx"]*sw), int(c["cy"]*sh), int(c["r"]*sw)
            d2.ellipse([cx-r, cy-r, cx+r, cy+r], outline=(255, 82, 82), width=2)

        # Panel 3 — overlap (TP=green, FP=red, FN=orange circles)
        tp = score.get("tp", 0); fp = score.get("fp", 0); fn = score.get("fn", 0)
        f1 = score.get("f1", 0)
        p3, d3 = make_panel(f"Overlap  P={score.get('precision',0):.2f} R={score.get('recall',0):.2f} F1={f1:.2f}")
        # draw GT circles colored by whether they were hit
        hit_circle_ids = set()
        for box in vlm_boxes:
            if scored.get(box["id"]) == "tp":
                cx = (box["x1"] + box["x2"]) / 2
                cy = (box["y1"] + box["y2"]) / 2
                for c in pos_gt:
                    if ((cx - c["cx"])**2 + (cy - c["cy"])**2) <= c["r"]**2:
                        hit_circle_ids.add(c["id"])
        for c in pos_gt:
            cx, cy, r = int(c["cx"]*sw), int(c["cy"]*sh), int(c["r"]*sw)
            color = (67, 209, 106) if c["id"] in hit_circle_ids else (255, 154, 31)
            d3.ellipse([cx-r, cy-r, cx+r, cy+r], outline=color, width=2)
        for box in vlm_boxes:
            if scored.get(box["id"]) == "fp":
                x1, y1, x2, y2 = int(box["x1"]*sw), int(box["y1"]*sh), int(box["x2"]*sw), int(box["y2"]*sh)
                d3.rectangle([x1, y1, x2, y2], outline=(255, 82, 82), width=1)

        # Assemble 3-panel
        gap = 8
        total_w = sw * 3 + gap * 2
        canvas = Image.new("RGB", (total_w, sh + 24), (30, 30, 30))
        canvas.paste(p1, (0, 0))
        canvas.paste(p2, (sw + gap, 0))
        canvas.paste(p3, ((sw + gap) * 2, 0))

        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        return 200, {"ok": True, "image": b64}
    except Exception as e:
        import traceback
        print(f"[export] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def _ann_filename(element, run_ts=""):
    """Return annotation filename: {element}_{run_ts}.json or {element}.json fallback."""
    return f"{element}_{run_ts}.json" if run_ts else f"{element}.json"


def load_annotations(query, body):
    folder  = query.get("folder", "")
    element = query.get("element", "")
    run_ts  = query.get("run", "")   # optional: load annotation for a specific run
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element are required"}
    path = ANNOTATIONS / folder / _ann_filename(element, run_ts)
    # Fallback to legacy single-file for backward compat
    if not path.exists() and run_ts:
        path = ANNOTATIONS / folder / f"{element}.json"
        if path.exists():
            # Only return if it belongs to this run
            try:
                d = json.loads(path.read_text())
                if d.get("score", {}).get("vlm_run", "") != run_ts:
                    return 200, {"ok": True, "found": False}
            except Exception:
                return 200, {"ok": True, "found": False}
    if not path.exists():
        return 200, {"ok": True, "found": False}
    try:
        data = json.loads(path.read_text())
        return 200, {"ok": True, "found": True, **data}
    except Exception as e:
        return 500, {"ok": False, "error": str(e)}


def save_annotations(query, body):
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    folder = body.get("folder_name", "")
    element = body.get("element", "")
    if not folder or not element:
        return 400, {"ok": False, "error": "body must contain folder_name and element"}
    run_ts  = body.get("score", {}).get("vlm_run", "")
    fname   = _ann_filename(element, run_ts)
    out_dir = ANNOTATIONS / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / fname).write_text(json.dumps(body, indent=2))
    MEMORY.mkdir(parents=True, exist_ok=True)
    log_line = json.dumps({"folder": folder, "element": element, "run": run_ts,
                           "circles": len(body.get("missed", [])),
                           "verdicts": len(body.get("items", []))})
    with open(MEMORY / "feedback_log.jsonl", "a") as f:
        f.write(log_line + "\n")
    return 200, {"ok": True, "saved": str((out_dir / fname).relative_to(REPO))}


def delete_annotations(query, body):
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    folder = body.get("folder_name", "")
    element = body.get("element", "")
    if not folder or not element:
        return 400, {"ok": False, "error": "folder_name and element required"}
    run_ts = body.get("run_ts", "")
    path   = ANNOTATIONS / folder / _ann_filename(element, run_ts)
    if not path.exists() and not run_ts:
        path = ANNOTATIONS / folder / f"{element}.json"  # legacy fallback
    if path.exists():
        path.unlink()
        return 200, {"ok": True, "deleted": True}
    return 200, {"ok": True, "deleted": False}


def list_runs(query, body):
    if not RUNS.is_dir():
        return 200, {"ok": True, "runs": []}
    runs = []
    for run_dir in sorted(RUNS.iterdir()):
        if not run_dir.is_dir() or run_dir.name == "index.html":
            continue
        samples = {}
        for sample_dir in sorted(run_dir.iterdir()):
            if not sample_dir.is_dir():
                continue
            methods = [m.name for m in sorted(sample_dir.iterdir())
                       if m.is_dir() and (m / (m.name + "_all_blobs.json")).exists()]
            if methods:
                samples[sample_dir.name] = {"methods": methods}
        if samples:
            runs.append({"name": run_dir.name, "samples": samples})
    return 200, {"ok": True, "runs": runs}


def load_run(query, body):
    run = query.get("run", "")
    sample = query.get("sample", "")
    method = query.get("method", "")
    if not (run and sample and method):
        return 400, {"ok": False, "error": "run, sample, and method are required"}
    method_dir = RUNS / run / sample / method
    if not method_dir.is_dir():
        return 404, {"ok": False, "error": f"not found: {method_dir.relative_to(REPO)}"}
    blobs_file = method_dir / (method + "_all_blobs.json")
    if not blobs_file.exists():
        return 404, {"ok": False, "error": f"{blobs_file.name} not found"}
    blobs_data = json.loads(blobs_file.read_text())
    elements_dict = blobs_data.get("elements", {})
    boxes = []
    for el, el_data in elements_dict.items():
        for blob in el_data.get("blobs", []):
            boxes.append({"id": f"{el}_{blob['id']}", "element": el,
                          "x1": blob["x1"], "y1": blob["y1"], "x2": blob["x2"], "y2": blob["y2"]})
    boxes.sort(key=lambda b: (b["y1"], b["x1"]))
    image_b64 = None
    composites = list(method_dir.glob("*_multi_elements_composite.png"))
    if composites:
        image_b64 = "data:image/png;base64," + base64.b64encode(composites[0].read_bytes()).decode()
    return 200, {"ok": True, "sample": sample, "method": blobs_data.get("method", method),
                 "model": str(blobs_data.get("source", "unknown")),
                 "shape": blobs_data.get("image_shape", [150, 150]),
                 "image": image_b64, "elements": list(elements_dict.keys()), "boxes": boxes}


def _scan_annotations():
    """Return (files, counts) across all saved annotation JSONs."""
    files, tp, fp, fn_missed = [], 0, 0, 0
    for path in sorted(ANNOTATIONS.glob("**/*.json")):
        try:
            d = json.loads(path.read_text())
        except Exception:
            continue
        files.append((path, d))
        for item in d.get("items", []):
            if item.get("verdict") == "good":  tp += 1
            elif item.get("verdict") == "bad": fp += 1
        fn_missed += len(d.get("missed", []))
        tp += len(d.get("good_circles", []))
        fp += len(d.get("bad_circles", []))
    return files, tp, fp, fn_missed


def get_lessons(query, body):
    """GET /api/lessons — current lessons.md + log stats + version list + annotation counts."""
    lessons_path = MEMORY / "lessons.md"
    raw = lessons_path.read_text() if lessons_path.exists() else None

    version = None
    content = None
    if raw:
        m = re.search(r'<!-- version: (\S+)', raw)
        version = m.group(1) if m else None
        content = re.sub(r'^<!--.*?-->\n?', '', raw, flags=re.DOTALL).strip()

    log_items = log_sessions = 0
    log_path = MEMORY / "feedback_log.jsonl"
    if log_path.exists():
        lines = [l for l in log_path.read_text().splitlines() if l.strip()]
        log_sessions = len(lines)
        for l in lines:
            try:
                d = json.loads(l)
                log_items += d.get("verdicts", 0) + d.get("circles", 0)
            except Exception:
                pass

    versions_dir = MEMORY / "versions"
    versions = []
    if versions_dir.exists():
        for p in sorted(versions_dir.glob("lessons_*.md"), reverse=True):
            versions.append({"timestamp": p.stem.replace("lessons_", ""), "file": p.name})

    _, ann_tp, ann_fp, ann_missed = _scan_annotations()

    return 200, {
        "ok": True,
        "found": content is not None,
        "content": content,
        "version": version,
        "log_items": log_items,
        "log_sessions": log_sessions,
        "versions": versions,
        "ann_tp": ann_tp,
        "ann_fp": ann_fp,
        "ann_missed": ann_missed,
    }


def refine_prompt(query, body):
    """POST /api/lessons/refinement — summarise all annotations, call Claude, write lessons.md."""
    files, total_tp, total_fp, total_missed = _scan_annotations()
    if not files:
        return 400, {"ok": False, "error": "No saved annotations found. Review and save some first."}

    lines = []
    for path, d in files:
        folder  = d.get("folder_name", path.parent.name)
        element = d.get("element", "?")
        sc      = d.get("score", {})
        shape   = d.get("image_shape", [150, 150])
        H, W    = shape[0], shape[1]

        f1_str = f"{sc['f1']:.2f}" if sc.get("f1") is not None else "?"
        p_str  = f"{sc['precision']:.2f}" if sc.get("precision") is not None else "?"
        r_str  = f"{sc['recall']:.2f}" if sc.get("recall") is not None else "?"
        lines.append(f"\n### {folder} / {element}  F1={f1_str} P={p_str} R={r_str}")

        bad_items  = [i for i in d.get("items", []) if i.get("verdict") == "bad"]
        good_noted = [i for i in d.get("items", []) if i.get("verdict") == "good" and i.get("comment")]
        missed     = d.get("missed", [])

        if bad_items:
            lines.append(f"False positives ({len(bad_items)}):")
            for item in bad_items:
                b   = item.get("box", {})
                wpx = round((b.get("x2", 0) - b.get("x1", 0)) * W)
                hpx = round((b.get("y2", 0) - b.get("y1", 0)) * H)
                rsn = ", ".join(item.get("reasons", [])) or "—"
                row = f"  - {element} {item.get('box_id','')} conf={item.get('confidence','?')} {wpx}×{hpx}px [{rsn}]"
                if item.get("comment"):
                    row += f'  "{item["comment"]}"'
                lines.append(row)

        if good_noted:
            lines.append(f"True positives with notes ({len(good_noted)}):")
            for item in good_noted:
                b   = item.get("box", {})
                wpx = round((b.get("x2", 0) - b.get("x1", 0)) * W)
                hpx = round((b.get("y2", 0) - b.get("y1", 0)) * H)
                lines.append(f"  - {element} conf={item.get('confidence','?')} {wpx}×{hpx}px  \"{item['comment']}\"")

        if missed:
            lines.append(f"Missed particles ({len(missed)}):")
            for m in missed:
                b   = m.get("box", {})
                wpx = round((b.get("x2", 0) - b.get("x1", 0)) * W)
                hpx = round((b.get("y2", 0) - b.get("y1", 0)) * H)
                el  = m.get("element") or element
                row = f"  - {el} ≈{wpx}×{hpx}px"
                if m.get("comment"):
                    row += f'  "{m["comment"]}"'
                lines.append(row)

    summary = "\n".join(lines)

    prompt = f"""You are analysing human feedback on a VLM (vision-language model) that detects particles in XRF (X-ray fluorescence) scans.

The reviewer looked at VLM bounding boxes and labelled each:
  good  = true positive (real particle correctly detected)
  bad   = false positive (noise or error), with reasons and free-text comment
  missed = real particle the VLM failed to detect

FEEDBACK DATA  ({total_tp} TP · {total_fp} FP · {total_missed} missed  across {len(files)} element scans):
{summary}

Write a concise `lessons.md` the VLM can use in its next detection run.

Use this exact structure:

# Detection Lessons

## What to detect (true positives)
- One rule per bullet. Element-specific where the data supports it.

## What to reject (false positives)
- One rule per bullet. Cite size / confidence / element from the data.

## What gets missed
- One rule per bullet. Patterns of particles consistently skipped.

## Confidence calibration
- One rule per bullet. When low / medium / high confidence correlates with accuracy.

Rules must be specific and grounded in the data above. Each rule = one sentence. 20 rules maximum total."""

    try:
        client = _make_client()
        response = client.messages.create(
            model=CLAUDE_MODEL, max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        content = next((b.text for b in response.content if b.type == "text"), "")
    except Exception as e:
        return 500, {"ok": False, "error": f"LLM call failed: {e}"}

    MEMORY.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    header  = f"<!-- version: {ts} tp:{total_tp} fp:{total_fp} missed:{total_missed} files:{len(files)} -->\n"
    on_disk = header + content

    (MEMORY / "lessons.md").write_text(on_disk)
    versions_dir = MEMORY / "versions"
    versions_dir.mkdir(exist_ok=True)
    (versions_dir / f"lessons_{ts}.md").write_text(on_disk)
    print(f"[refinement] wrote lessons.md v{ts}  ({total_tp} TP, {total_fp} FP, {total_missed} missed, {len(files)} files)", flush=True)

    return 200, {
        "ok": True,
        "content": content,
        "version": ts,
        "ann_count": len(files),
        "ann_tp": total_tp,
        "ann_fp": total_fp,
        "ann_missed": total_missed,
    }


def memory_delete(query, body):
    """POST /api/memory/delete — wipe lessons.md, all lesson versions, and feedback_log.jsonl."""
    import shutil
    deleted = []
    lessons_path = MEMORY / "lessons.md"
    if lessons_path.exists():
        lessons_path.unlink()
        deleted.append("lessons.md")
    versions_dir = MEMORY / "versions"
    if versions_dir.exists():
        shutil.rmtree(versions_dir)
        deleted.append("versions/")
    log_path = MEMORY / "feedback_log.jsonl"
    if log_path.exists():
        log_path.unlink()
        deleted.append("feedback_log.jsonl")
    print(f"[memory] deleted: {', '.join(deleted) or 'nothing to delete'}", flush=True)
    return 200, {"ok": True, "deleted": deleted}


def evaluate(query, body):
    return todo("score runs against annotations")


def _run_summary(p, folder, element):
    d     = json.loads(p.read_text())
    score = d.get("score") or _score_boxes(d.get("boxes", []), folder, element)
    return {
        "timestamp": d.get("timestamp", p.stem),
        "model":     d.get("model", "?"),
        "method":    d.get("method", "?"),
        "file":      str(p.relative_to(VLM_RUNS / folder / element)),
        "boxes":     len(d.get("boxes", [])),
        "score":     score,
    }


def get_compare(query, body):
    """GET /api/compare?folder=&element=&tiff_name=
    Baseline: the run the user reviewed (from annotation score.vlm_run), or latest baseline.
    Memory:   latest run from memory/ subfolder.
    Both filtered to the specific tiff_name when provided.
    """
    folder    = query.get("folder", "")
    element   = query.get("element", "")
    tiff_name = query.get("tiff_name", "") or element
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}

    base = VLM_RUNS / folder / element

    baseline_ts = query.get("baseline_ts", "")

    def _matches_tiff(p):
        try:
            d = json.loads(p.read_text())
            return d.get("tiff_name", element) == tiff_name
        except Exception:
            return False

    # ── Baseline: locked to the annotated run ──────────────────────────────────
    baseline = None
    ann_candidates = []
    if baseline_ts:
        ann_candidates.append(ANNOTATIONS / folder / _ann_filename(element, baseline_ts))
    ann_candidates.append(ANNOTATIONS / folder / f"{element}.json")
    for ann_path in ann_candidates:
        if not ann_path.exists():
            continue
        try:
            ann = json.loads(ann_path.read_text())
            ts  = baseline_ts or ann.get("score", {}).get("vlm_run", "")
            if ts:
                for sub in ("baseline", ""):
                    search = base / sub if sub else base
                    matches = [p for p in (search.glob(f"{ts}*.json") if search.exists() else [])
                               if _matches_tiff(p)]
                    if matches:
                        baseline = _run_summary(matches[0], folder, element)
                        break
        except Exception:
            pass
        if baseline:
            break
    # fall back to latest baseline run matching tiff_name
    if not baseline:
        for sub in ("baseline", ""):
            search = base / sub if sub else base
            if search.exists():
                for p in sorted(search.glob("*.json"), reverse=True):
                    try:
                        d = json.loads(p.read_text())
                        if "memory" not in d.get("method", "") and _matches_tiff(p):
                            baseline = _run_summary(p, folder, element); break
                    except Exception:
                        pass
            if baseline:
                break

    # ── Memory: latest from memory/ subfolder matching tiff_name ──────────────
    memory = None
    mem_dir = base / "memory"
    if mem_dir.exists():
        for p in sorted(mem_dir.glob("*.json"), reverse=True):
            try:
                if _matches_tiff(p):
                    memory = _run_summary(p, folder, element); break
            except Exception:
                pass

    return 200, {"ok": True, "baseline": baseline, "memory": memory}


# ── Compare tab: OpenCV config ────────────────────────────────────────────────

def _load_opencv_cfg():
    if OPENCV_CFG.exists():
        try:
            return json.loads(OPENCV_CFG.read_text())
        except Exception:
            pass
    return OPENCV_DEFAULT.copy()


def opencv_config(query, body):
    """GET /api/opencv-config — return current config + file path."""
    cfg = _load_opencv_cfg()
    return 200, {
        "ok":         True,
        "config":     cfg,
        "path":       str(OPENCV_CFG.relative_to(REPO)),
        "is_default": not OPENCV_CFG.exists(),
    }


def opencv_config_save(query, body):
    """POST /api/opencv-config-save  body: {config: {...}}"""
    if not body or "config" not in body:
        return 400, {"ok": False, "error": "body must contain 'config'"}
    cfg = body["config"]
    CONFIGS.mkdir(parents=True, exist_ok=True)
    OPENCV_CFG.write_text(json.dumps(cfg, indent=2))
    return 200, {"ok": True, "config": cfg}


def opencv_config_reset(query, body):
    """POST /api/opencv-config-reset — restore factory defaults."""
    CONFIGS.mkdir(parents=True, exist_ok=True)
    OPENCV_CFG.write_text(json.dumps(OPENCV_DEFAULT, indent=2))
    return 200, {"ok": True, "config": OPENCV_DEFAULT.copy()}


def opencv_detect(query, body):
    """GET /api/opencv-detect?folder=&element=&tiff_name=&force=0
    Runs contour detection on the cached VLM input PNG.
    Returns boxes in normalized 0-1 coords (same as VLM runs).
    Caches result to cache/{folder}/{tiff_name}_opencv.json.
    """
    folder    = query.get("folder", "")
    element   = query.get("element", "")
    tiff_name = query.get("tiff_name", "") or element
    force     = query.get("force", "0") == "1"
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}

    cache_file = CACHE / folder / f"{tiff_name}_opencv.json"
    if cache_file.exists() and not force:
        try:
            d = json.loads(cache_file.read_text())
            return 200, {"ok": True, "boxes": d["boxes"], "cached": True,
                         "config": d.get("config", {}), "count": len(d["boxes"])}
        except Exception:
            pass

    vlm_png = CACHE / folder / f"{tiff_name}_vlm.png"
    if not vlm_png.exists():
        return 404, {"ok": False, "error": "VLM input image not cached — open folder and load element first."}
    native_png = CACHE / folder / f"{tiff_name}.png"
    if not native_png.exists():
        return 404, {"ok": False, "error": "Native PNG not cached."}

    try:
        import cv2
        import numpy as np
        from PIL import Image as PILImage

        with PILImage.open(native_png) as im:
            W_native, H_native = im.size

        img = cv2.imread(str(vlm_png))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H_vlm, W_vlm = gray.shape

        cfg = _load_opencv_cfg()

        blur_k = int(cfg.get("blur_kernel", 5))
        if blur_k > 0:
            if blur_k % 2 == 0:
                blur_k += 1
            gray = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

        dilate_k = int(cfg.get("dilate_kernel", 0))
        if dilate_k > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
            gray = cv2.dilate(gray, kernel, iterations=1)

        thresh_min = int(cfg.get("threshold_min", 25))
        _, binary = cv2.threshold(gray, thresh_min, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = float(cfg.get("min_area_px", 30))
        max_area = float(cfg.get("max_area_px", 40000))

        boxes = []
        for k, cnt in enumerate(contours, start=1):
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append({
                "id":         f"OCV_{k}",
                "element":    element,
                "x1":         round(x / W_vlm, 4),
                "y1":         round(y / H_vlm, 4),
                "x2":         round((x + w) / W_vlm, 4),
                "y2":         round((y + h) / H_vlm, 4),
                "confidence": "high",
                "area_px":    round(area),
            })

        result = {
            "folder": folder, "element": element, "tiff_name": tiff_name,
            "image_shape": [H_native, W_native],
            "vlm_image_shape": [H_vlm, W_vlm],
            "config": cfg, "boxes": boxes,
            "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        }
        cache_file.write_text(json.dumps(result, indent=2))
        print(f"[opencv] {tiff_name}: {len(boxes)} boxes", flush=True)
        return 200, {"ok": True, "boxes": boxes, "cached": False,
                     "config": cfg, "count": len(boxes)}

    except Exception as e:
        import traceback
        print(f"[opencv] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def opencv_detect_dilated(query, body):
    """GET /api/opencv-detect-dilated?folder=&element=&tiff_name=&force=0
    Runs normalize + morphological dilation + contour detection on the native TIFF,
    matching the main AutoMap GUI pipeline exactly.
    Caches to cache/{folder}/{tiff_name}_opencv_dilated.json.
    """
    folder    = query.get("folder", "")
    element   = query.get("element", "")
    tiff_name = query.get("tiff_name", "") or element
    force     = query.get("force", "0") == "1"
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}

    cache_file = CACHE / folder / f"{tiff_name}_opencv_dilated.json"
    if cache_file.exists() and not force:
        try:
            d = json.loads(cache_file.read_text())
            return 200, {"ok": True, "boxes": d["boxes"], "cached": True,
                         "config": d.get("config", {}), "count": len(d["boxes"])}
        except Exception:
            pass

    tiff_path = CACHE / folder / f"{tiff_name}.tiff"
    if not tiff_path.exists():
        return 404, {"ok": False, "error": "Native TIFF not cached — open folder and load element first."}

    try:
        import cv2
        import numpy as np
        import tifffile

        cfg = _load_opencv_cfg()
        kernel_size  = int(cfg.get("dilated_kernel_size",  3))
        iterations   = int(cfg.get("dilated_iterations",   2))
        thresh_min   = int(cfg.get("dilated_threshold_min", 30))
        min_area     = float(cfg.get("dilated_min_area_px",  5))
        max_area     = float(cfg.get("dilated_max_area_px",  10000))

        # Load native TIFF and normalize (GUI pipeline — matches normalize_and_dilate in utils.py)
        arr = tifffile.imread(str(tiff_path)).astype(np.float32)
        arr = np.nan_to_num(arr)
        norm = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        H, W = norm.shape[:2]

        # Morphological dilation — matches GUI normalize_and_dilate()
        kernel  = np.ones((kernel_size, kernel_size), np.uint8)
        dilated = cv2.dilate(norm, kernel, iterations=iterations)

        # Threshold + contours on dilated image
        _, binary = cv2.threshold(dilated, thresh_min, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for k, cnt in enumerate(contours, start=1):
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append({
                "id":         f"OCVD_{k}",
                "element":    element,
                "x1":         round(x / W, 4),
                "y1":         round(y / H, 4),
                "x2":         round((x + w) / W, 4),
                "y2":         round((y + h) / H, 4),
                "confidence": "high",
                "area_px":    round(area),
            })

        used_cfg = {
            "dilated_kernel_size": kernel_size, "dilated_iterations": iterations,
            "dilated_threshold_min": thresh_min,
            "dilated_min_area_px": min_area, "dilated_max_area_px": max_area,
        }
        result = {
            "folder": folder, "element": element, "tiff_name": tiff_name,
            "image_shape": [H, W], "config": used_cfg, "boxes": boxes,
            "timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        }
        cache_file.write_text(json.dumps(result, indent=2))
        print(f"[opencv-dilated] {tiff_name}: {len(boxes)} boxes", flush=True)
        return 200, {"ok": True, "boxes": boxes, "cached": False,
                     "config": used_cfg, "count": len(boxes)}

    except Exception as e:
        import traceback
        print(f"[opencv-dilated] ERROR: {traceback.format_exc()}", flush=True)
        return 500, {"ok": False, "error": str(e)}


def compare_elements(query, body):
    """GET /api/compare-elements?folder= — list per-tiff entries that have VLM runs or cache."""
    folder = query.get("folder", "")
    if not folder:
        return 400, {"ok": False, "error": "folder required"}
    base = VLM_RUNS / folder
    # Gather per-tiff entries from run files
    entries = {}  # (element, tiff_name) -> entry dict
    if base.exists():
        for el_dir in sorted(base.iterdir()):
            if not el_dir.is_dir():
                continue
            el = el_dir.name
            for subdir in ("baseline", "memory"):
                subpath = el_dir / subdir
                if not subpath.exists():
                    continue
                for jf in sorted(subpath.glob("*.json"), reverse=True):
                    try:
                        d = json.loads(jf.read_text())
                        tn = d.get("tiff_name", el)
                        key = (el, tn)
                        if key not in entries:
                            entries[key] = {"element": el, "tiff_name": tn,
                                            "has_baseline": False, "has_memory": False}
                        entries[key]["has_" + subdir] = True
                    except Exception:
                        pass
    # Also surface TIFFs that are only in cache (converted but not yet run)
    cache_dir = CACHE / folder
    if cache_dir.exists():
        import re as _re
        for f in cache_dir.iterdir():
            if f.suffix != ".tiff":
                continue
            tn = f.stem
            m = _re.search(r"[_-]([A-Z][a-z]?)$", tn)
            el = m.group(1) if m else tn
            key = (el, tn)
            if key not in entries:
                entries[key] = {"element": el, "tiff_name": tn,
                                "has_baseline": False, "has_memory": False}
    result = []
    for (el, tn), entry in sorted(entries.items()):
        entry["has_opencv"]          = (CACHE / folder / f"{tn}_opencv.json").exists()
        entry["has_opencv_dilated"]  = (CACHE / folder / f"{tn}_opencv_dilated.json").exists()
        entry["has_cache"]           = (CACHE / folder / f"{tn}_vlm.png").exists()
        result.append(entry)
    return 200, {"ok": True, "elements": result}
    return 200, {"ok": True, "elements": result}


# ── Compare tab: HTML report export ───────────────────────────────────────────

def _boxes_to_svg_rects(boxes, color, opacity=1.0):
    """Return SVG <rect> elements for a list of boxes in 0-1 coords."""
    rects = []
    for b in boxes:
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        rects.append(
            f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" '
            f'style="fill:none;stroke:{color};stroke-width:2px;'
            f'stroke-opacity:{opacity};vector-effect:non-scaling-stroke"/>'
        )
    return "\n".join(rects)


def _build_compare_html(element_data, folder, ts, label):
    date_str = ts[:10].replace("T", " ")
    label_str = f" — {label}" if label else ""

    element_sections = []
    for ed in element_data:
        el   = ed["element"]
        img  = ed.get("img_b64", "")
        ocv  = ed["opencv"]
        base = ed["baseline"]
        mem  = ed["memory"]
        img_src = f"data:image/png;base64,{img}" if img else ""

        def panel(title, boxes, color, ts_label=""):
            svg_rects = _boxes_to_svg_rects(boxes, color)
            ts_note = f'<div class="ts">{ts_label}</div>' if ts_label else ""
            return f"""
<div class="col">
  <div class="col-hdr">
    <span class="col-title">{title}</span>
    <span class="col-count">{len(boxes)} boxes</span>
  </div>
  {ts_note}
  <div class="img-wrap">
    {'<img src="' + img_src + '" alt="' + el + '">' if img_src else '<div class="no-img">no image</div>'}
    <svg viewBox="0 0 1 1" preserveAspectRatio="none" class="box-overlay">
      {svg_rects}
    </svg>
  </div>
</div>"""

        ocvd = ed["opencv_dilated"]
        ocv_panel   = panel("OpenCV Default",      ocv["boxes"],  "#ffd200", "")
        ocvd_panel  = panel("OpenCV + Dilation",   ocvd["boxes"], "#ffd200", "")
        base_panel  = panel("VLM Baseline",        base["boxes"], "#ffd200", base.get("ts", ""))
        mem_panel   = panel("VLM + Memory",        mem["boxes"],  "#ffd200", mem.get("ts",  ""))

        element_sections.append(f"""
<section class="el-section">
  <h2><span class="el-dot" style="background:{_el_color(el)}"></span>{el}</h2>
  <div class="col-grid">
    {ocv_panel}
    {ocvd_panel}
    {base_panel}
    {mem_panel}
  </div>
</section>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Compare: {folder}{label_str} — {ts[:15]}</title>
<style>
:root {{
  --blue-70:#1a4480; --blue-60:#005ea2;
  --surface-0:#f0f0f0; --surface-1:#ffffff; --border:#dfe1e2;
  --text-primary:#1b1b1b; --text-secondary:#565c65; --text-muted:#71767a;
  --font-sans:"Public Sans",system-ui,-apple-system,sans-serif;
  --font-mono:"Roboto Mono","Courier New",monospace;
}}
@media (prefers-color-scheme:dark){{
  :root{{--surface-0:#121211;--surface-1:#1a1a19;--border:#383835;
         --text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#9a998f;}}
}}
*,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:var(--font-sans);background:var(--surface-0);color:var(--text-primary);font-size:14px;line-height:1.5}}
header{{background:var(--blue-70);color:#fff;padding:1.5rem}}
header .agency{{font-size:.75rem;letter-spacing:.08em;text-transform:uppercase;opacity:.75}}
header h1{{font-size:1.6rem}}
header .meta{{opacity:.8;font-size:.88rem;margin-top:.2rem}}
nav{{background:var(--blue-60);padding:0 1.5rem}}
nav a{{color:rgba(255,255,255,.85);text-decoration:none;padding:.6rem 1rem;font-size:.875rem;font-weight:600;display:inline-block}}
nav a:hover{{color:#fff}}
main{{max-width:1600px;margin:0 auto;padding:1.25rem 1.5rem}}
.el-section{{background:var(--surface-1);border:1px solid var(--border);border-left:4px solid var(--blue-60);
             border-radius:6px;margin-bottom:1.5rem;padding:1rem 1.25rem}}
.el-section h2{{font-size:1rem;font-weight:700;color:var(--blue-70);display:flex;align-items:center;gap:.5rem;margin-bottom:.9rem}}
.el-dot{{width:11px;height:11px;border-radius:50%;flex-shrink:0}}
.col-grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:.75rem}}
.col{{display:flex;flex-direction:column;gap:.35rem}}
.col-hdr{{display:flex;justify-content:space-between;align-items:center}}
.col-title{{font-weight:700;font-size:.85rem}}
.col-count{{font-size:.78rem;font-family:var(--font-mono);color:var(--text-muted)}}
.ts{{font-size:.7rem;color:var(--text-muted);font-family:var(--font-mono)}}
.img-wrap{{position:relative;width:100%;aspect-ratio:1;background:#111;border-radius:3px;overflow:hidden}}
.img-wrap img{{width:100%;height:100%;object-fit:cover;display:block;image-rendering:pixelated}}
.no-img{{width:100%;height:100%;display:flex;align-items:center;justify-content:center;color:rgba(255,255,255,.3);font-size:.8rem}}
.box-overlay{{position:absolute;inset:0;width:100%;height:100%}}
footer{{background:var(--blue-70);color:rgba(255,255,255,.65);text-align:center;padding:1.25rem;font-size:.84rem;margin-top:2rem}}
@media(max-width:900px){{.col-grid{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<header>
  <div class="agency">Brookhaven National Laboratory — HXN Beamline</div>
  <h1>Method Comparison{label_str}</h1>
  <div class="meta">Folder: {folder} &mdash; {len(element_data)} elements &mdash; {date_str}</div>
</header>
<nav><a href="../index.html">&#8592; Benchmark runs</a></nav>
<main>
{''.join(element_sections)}
</main>
<footer>HXN AutoMap &mdash; Compare tab export &mdash; {ts}</footer>
</body>
</html>"""


def _el_color(el):
    colors = {
        'Fe': '#ff5a4d', 'Ca': '#46d96b', 'S': '#4da3ff', 'Ti': '#ffd84d',
        'K': '#d36bff', 'Si': '#4de3e3', 'Al': '#ff9040', 'Ba': '#b8e840',
        'Cl': '#ff40b8', 'Cr': '#40e8b8', 'Mg': '#ffa0c8', 'Mn': '#c040ff',
        'Ni': '#40b0ff', 'P': '#e8c040',
    }
    return colors.get(el, '#888888')


def _inject_runs_index_row(run_name, folder, elements, ts, label):
    """Prepend a row for this compare run into benchmarks/runs/index.html."""
    index_path = RUNS / "index.html"
    if not index_path.exists():
        return
    try:
        html = index_path.read_text(encoding="utf-8")
        date_str = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}T{ts[9:11]}:{ts[11:13]}:{ts[13:15]}"
        el_str   = ", ".join(elements[:6]) + ("…" if len(elements) > 6 else "")
        label_part = f"<div class=\"sub\">{label}</div>" if label else ""
        new_row = (
            f'<tr><td><a href="{run_name}/index.html">{run_name}</a>'
            f'{label_part}</td>'
            f'<td>{date_str}</td><td>—</td><td>{folder}</td>'
            f'<td>—</td><td>—</td><td>—</td><td>—</td>'
            f'<td>Compare: OpenCV · VLM Baseline · VLM+Memory &mdash; {el_str}</td></tr>\n'
        )
        # Insert after the header <tr> (first </tr> in the table)
        insert_at = html.find("</tr>\n<tr>")
        if insert_at == -1:
            insert_at = html.find("</tr>")
        if insert_at != -1:
            html = html[:insert_at + 5] + "\n" + new_row + html[insert_at + 5:]
            index_path.write_text(html, encoding="utf-8")
    except Exception as e:
        print(f"[compare] could not update runs index: {e}", flush=True)


def export_compare(query, body):
    """POST /api/export-compare  body: {folder_name, elements: [...], label?}"""
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    folder   = body.get("folder_name", "")
    elements = body.get("elements", [])
    label    = body.get("label", "")
    if not folder or not elements:
        return 400, {"ok": False, "error": "folder_name and elements required"}

    ts       = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{ts[:15]}_compare_{folder}"
    run_dir  = RUNS / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    element_data = []
    for element in elements:
        vlm_png = CACHE / folder / f"{element}_vlm.png"
        img_b64 = ""
        if vlm_png.exists():
            img_b64 = base64.b64encode(vlm_png.read_bytes()).decode()

        def _latest_boxes(subdir):
            d = VLM_RUNS / folder / element / subdir
            if not d.exists():
                return [], ""
            for p in sorted(d.glob("*.json"), reverse=True):
                try:
                    data = json.loads(p.read_text())
                    return data.get("boxes", []), data.get("timestamp", "")
                except Exception:
                    pass
            return [], ""

        def _latest_baseline_boxes():
            base = VLM_RUNS / folder / element
            for sub in ("baseline", ""):
                search = base / sub if sub else base
                if not search.exists():
                    continue
                for p in sorted(search.glob("*.json"), reverse=True):
                    try:
                        d = json.loads(p.read_text())
                        if "memory" not in d.get("method", ""):
                            return d.get("boxes", []), d.get("timestamp", "")
                    except Exception:
                        pass
            return [], ""

        opencv_boxes, opencv_dilated_boxes = [], []
        for key, out in [("_opencv", opencv_boxes), ("_opencv_dilated", opencv_dilated_boxes)]:
            p = CACHE / folder / f"{element}{key}.json"
            if p.exists():
                try:
                    out.extend(json.loads(p.read_text()).get("boxes", []))
                except Exception:
                    pass

        baseline_boxes, baseline_ts = _latest_baseline_boxes()
        memory_boxes,   memory_ts   = _latest_boxes("memory")

        element_data.append({
            "element":        element,
            "img_b64":        img_b64,
            "opencv":         {"boxes": opencv_boxes},
            "opencv_dilated": {"boxes": opencv_dilated_boxes},
            "baseline":       {"boxes": baseline_boxes, "ts": baseline_ts},
            "memory":         {"boxes": memory_boxes,   "ts": memory_ts},
        })

    html = _build_compare_html(element_data, folder, ts, label)
    (run_dir / "index.html").write_text(html, encoding="utf-8")
    _inject_runs_index_row(run_name, folder, elements, ts, label)
    print(f"[compare] exported {run_name} ({len(elements)} elements)", flush=True)

    return 200, {
        "ok":      True,
        "run_name": run_name,
        "path":    str((run_dir / "index.html").relative_to(REPO)),
    }


ROUTES = {
    ("GET",  "/api/runs"):               list_runs,
    ("GET",  "/api/run"):                load_run,
    ("POST", "/api/convert-tiff"):       convert_tiff,
    ("GET",  "/api/annotations"):        load_annotations,
    ("POST", "/api/annotations"):        save_annotations,
    ("POST", "/api/annotations/delete"): delete_annotations,
    ("POST", "/api/vlm-run"):            vlm_run,
    ("GET",  "/api/vlm-runs"):           list_vlm_runs,
    ("GET",  "/api/vlm-runs-memory"):    list_vlm_runs_memory,
    ("GET",  "/api/vlm-run-load"):       load_vlm_run_file,
    ("GET",  "/api/element-image"):      get_element_image,
    ("GET",  "/api/vlm-prompts"):        get_vlm_prompts,
    ("POST", "/api/export"):             export_comparison,
    ("GET",  "/api/lessons"):            get_lessons,
    ("GET",  "/api/compare"):            get_compare,
    ("POST", "/api/lessons/refinement"): refine_prompt,
    ("POST", "/api/memory/delete"):      memory_delete,
    ("POST", "/api/evaluate"):           evaluate,
    # Compare tab
    ("GET",  "/api/opencv-config"):       opencv_config,
    ("POST", "/api/opencv-config-save"):  opencv_config_save,
    ("POST", "/api/opencv-config-reset"): opencv_config_reset,
    ("GET",  "/api/opencv-detect"):         opencv_detect,
    ("GET",  "/api/opencv-detect-dilated"): opencv_detect_dilated,
    ("GET",  "/api/compare-elements"):      compare_elements,
    ("POST", "/api/export-compare"):      export_compare,
}


# ── HTTP plumbing ──────────────────────────────────────────────────────────────

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(STATIC), **kw)

    def _api(self, method):
        url = urlparse(self.path)
        fn = ROUTES.get((method, url.path))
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
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"VLM feedback tool → http://localhost:{args.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
