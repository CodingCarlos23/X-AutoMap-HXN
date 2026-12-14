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


def _run_detection(tiff_path: pathlib.Path, element: str, folder_name: str, lessons: str = None):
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
    """POST /api/convert-tiff  body: {data: base64 TIFF, element: str, folder: str}"""
    if not body or "data" not in body:
        return 400, {"ok": False, "error": "body must contain 'data' (base64 TIFF)"}
    element = body.get("element", "?")
    folder  = body.get("folder", "")
    try:
        import numpy as np
        import tifffile
        from PIL import Image

        print(f"[convert] {element} — decoding TIFF…", flush=True)
        raw = base64.b64decode(body["data"])
        arr = tifffile.imread(io.BytesIO(raw))

        print(f"[convert] {element} — normalizing {arr.shape} {arr.dtype}…", flush=True)
        arr = arr.astype(float)
        lo, hi = arr.min(), arr.max()
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255
        else:
            arr = np.zeros_like(arr)
        img = Image.fromarray(arr.astype("uint8"), mode="L").convert("RGB")

        # Cache for VLM runs and image toggle
        if folder:
            from PIL import ImageEnhance
            cache_dir = CACHE / folder
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"{element}.tiff").write_bytes(raw)
            img.save(cache_dir / f"{element}.png")
            # VLM inspection copy: 6× scale, 5× brightness (what the VLM sees)
            vlm_img = img.resize((img.width * INSPECT_SCALE, img.height * INSPECT_SCALE), Image.NEAREST)
            vlm_img = ImageEnhance.Brightness(vlm_img).enhance(INSPECT_BRIGHTNESS)
            vlm_img.save(cache_dir / f"{element}_vlm.png")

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
    """POST /api/vlm-run  body: {folder_name, element, use_memory?}"""
    if not body:
        return 400, {"ok": False, "error": "empty body"}
    folder     = body.get("folder_name", "")
    element    = body.get("element", "")
    use_memory = bool(body.get("use_memory", False))
    if not folder or not element:
        return 400, {"ok": False, "error": "folder_name and element required"}

    tiff_path = CACHE / folder / f"{element}.tiff"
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
        run_data = _run_detection(tiff_path, element, folder, lessons=lessons)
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
    """GET /api/element-image?folder=&element=&type=original|vlm"""
    folder  = query.get("folder", "")
    element = query.get("element", "")
    itype   = query.get("type", "original")
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}
    fname = f"{element}_vlm.png" if itype == "vlm" else f"{element}.png"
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
    """GET /api/compare?folder=&element=
    Baseline: the run the user reviewed (from annotation score.vlm_run), or latest baseline.
    Memory:   latest run from memory/ subfolder.
    """
    folder  = query.get("folder", "")
    element = query.get("element", "")
    if not folder or not element:
        return 400, {"ok": False, "error": "folder and element required"}

    base = VLM_RUNS / folder / element

    baseline_ts = query.get("baseline_ts", "")

    # ── Baseline: locked to the annotated run ──────────────────────────────────
    baseline = None
    # Try per-run annotation file first, then legacy {element}.json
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
                    matches = list(search.glob(f"{ts}*.json")) if search.exists() else []
                    if matches:
                        baseline = _run_summary(matches[0], folder, element)
                        break
        except Exception:
            pass
        if baseline:
            break
    # fall back to latest baseline run
    if not baseline:
        for sub in ("baseline", ""):
            search = base / sub if sub else base
            if search.exists():
                for p in sorted(search.glob("*.json"), reverse=True):
                    try:
                        d = json.loads(p.read_text())
                        if "memory" not in d.get("method", ""):
                            baseline = _run_summary(p, folder, element); break
                    except Exception:
                        pass
            if baseline:
                break

    # ── Memory: latest from memory/ subfolder ──────────────────────────────────
    memory = None
    mem_dir = base / "memory"
    if mem_dir.exists():
        for p in sorted(mem_dir.glob("*.json"), reverse=True):
            try:
                memory = _run_summary(p, folder, element); break
            except Exception:
                pass

    return 200, {"ok": True, "baseline": baseline, "memory": memory}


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
    ("POST", "/api/evaluate"):           evaluate,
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
