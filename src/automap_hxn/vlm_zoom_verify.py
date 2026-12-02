"""Zoom + verify particle detection for XRF element maps (benchmark variant "zoom_verify").

A single VLM call cannot place small boxes accurately: it has to guess coordinates on an unmarked image
and never sees where its boxes landed. This workflow changes what the model sees instead of the wording:

  1. The scan is cut into overlapping tiles (2×2 by default), each enlarged with nearest-neighbour so one
     scan pixel is a visible block, contrast-stretched so faint signal shows, and framed with scan-pixel
     coordinate ticks and gridlines.
  2. Detect call (per tile): the model reads box edges off the ticks, in scan pixels.
  3. Verify call (per tile): the same tile is sent back with the candidate boxes drawn on it; the model
     moves, tightens, splits, deletes or adds boxes and returns the complete corrected list.
  4. Tile boxes are converted to fractional full-image coordinates and duplicates in the overlaps merged.

The result has the same feature schema as vlm_pipeline.query_vlm_features (fractional x1/y1/x2/y2, label,
description) plus "confidence", so the co-location / materials step reads it unchanged.
"""

import base64
import json

import cv2
import numpy as np

from . import vlm_pipeline

MARGIN = 46          # px of white frame around a tile, holds the tick labels
MAX_SIDE = 1024      # rendered tile (frame included) never exceeds this
CONF_COLORS_BGR = {"high": (0, 200, 0), "medium": (0, 200, 255), "low": (60, 60, 255)}

ZOOM_SYSTEM_PROMPT = (
    "You are analyzing one tile of an XRF (X-ray fluorescence) scan image. "
    "Pixel intensity encodes elemental signal strength - brighter means stronger signal - on a dark background. "
    "The tile is an enlarged crop of the full scan: each small square block is one scan pixel, and the contrast "
    "has been stretched so that faint signal is visible.\n\n"
    "COORDINATES\n"
    "The numbers along all four sides of the tile are scan-pixel coordinates: x runs left to right, y runs top "
    "to bottom, and thin gridlines mark every 5 pixels. Read every box edge off these numbers and gridlines - "
    "never estimate a position by eye as a fraction of the image. Give x1, y1, x2, y2 in scan pixels exactly as "
    "labelled on the axes (for example x1=83, y1=17, x2=86, y2=21), as whole numbers. x1 < x2, y1 < y2.\n"
    "Box edges fall on the boundaries between pixel blocks, and most of them lie BETWEEN gridlines: find the "
    "nearest gridline, then count pixel blocks from it (5 blocks between gridlines). Do not snap edges to the "
    "gridlines - a list where most coordinates are multiples of 5 is wrong.\n\n"
    "WHAT COUNTS AS A PARTICLE\n"
    "- Every bright particle, cluster or region of elevated signal, including faint ones, as long as it is "
    "spatially coherent (several neighbouring pixels above their surroundings). Many particles are only 2-4 "
    "pixels across.\n"
    "- A diffuse, hazy region also counts. If it contains a distinct brighter core, box the core and the haze "
    "separately.\n"
    "- Ignore only pure noise: isolated single-pixel specks at the noise floor.\n"
    "- Report what is actually there. Do not invent boxes in empty areas, and do not stop early in a busy tile.\n\n"
    "BOX RULES\n"
    "- One box per particle. Particles that touch or sit close together but are distinct get separate boxes; "
    "never draw one large box around a group.\n"
    "- Tight boxes: the edges sit on the particle's outline with no margin of dark background. Most particles "
    "are 2-6 pixels wide, so most boxes are that small; a box 10 or more pixels wide is only for a single "
    "genuinely large particle or a hazy region.\n"
    "- A particle cut off by the edge of the tile is boxed up to the edge.\n\n"
    "CONFIDENCE\n"
    "high = bright and unmistakable; medium = clearly visible but dim or very small; low = faint, could be noise. "
    "Include a doubtful particle as low rather than leaving it out.\n\n"
    "OUTPUT\n"
    "Respond ONLY with valid JSON using this exact schema - no text outside the JSON object:\n"
    '{"features": [{"id": 1, "label": "XRF particle", "x1": 83, "y1": 17, "x2": 86, "y2": 21, '
    '"confidence": "high", "description": "small bright isolated particle"}], "total_count": 1}\n'
    "Keep each description to a few words."
)

DETECT_USER = (
    "This tile covers x {x0}-{x1} and y {y0}-{y1} of a {W}x{H} pixel scan. "
    "Find every particle in it and return JSON only, with coordinates in scan pixels read off the axes."
)

VERIFY_USER = (
    "This is the same tile (x {x0}-{x1}, y {y0}-{y1}) with your {n} candidate boxes drawn on it. "
    "Each box is outlined just outside its edges and numbered with its id; green = high, yellow = medium, "
    "red = low confidence.\n\n"
    "Your candidate list:\n{boxes}\n\n"
    "Go through the boxes one at a time. For each, look at the pixels inside its outline and just outside it, "
    "then fix the list:\n"
    "1. A box sitting on empty background, or whose particle lies partly or wholly outside the outline: move it "
    "onto the particle, or delete it if there is no particle.\n"
    "2. A box with dark background between its outline and the particle: shrink it until every edge touches "
    "the particle, counting pixel blocks from the gridlines. Expect to tighten many boxes.\n"
    "3. A box that covers several separate particles: replace it with one box per particle.\n"
    "4. Any particle you can see that has no box, including faint coherent ones: add it.\n"
    "5. Boxes that are already right: keep them unchanged.\n\n"
    "Return the COMPLETE corrected list (not only the changes) as JSON in the same schema, with ids renumbered "
    "from 1. JSON only."
)

PROMPT_FOR_REPORT = (ZOOM_SYSTEM_PROMPT + "\n\n--- user message, detect call (per tile) ---\n" + DETECT_USER
                     + "\n\n--- user message, verify call (per tile, sent with the boxes drawn on the tile) ---\n"
                     + VERIFY_USER)


# ── Image rendering ───────────────────────────────────────────────────────────

def load_stretched(path, gamma: float = 0.5, lo_pct: float = 1.0, hi_pct: float = 99.8) -> np.ndarray:
    """Load an element map and contrast-stretch it for viewing: black point at lo_pct, white point at
    hi_pct, then a gamma curve (< 1 lifts faint signal without clipping the bright particles). uint8, 2-D."""
    arr = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if arr is None:
        raise ValueError(f"Could not read image: {path}")
    if arr.ndim != 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    arr = np.nan_to_num(arr.astype(np.float32))
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    n = np.clip((arr - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(arr)
    return (np.power(n, gamma) * 255).astype(np.uint8)


def tile_layout(W: int, H: int, grid: int = 2, overlap: int = 10) -> list:
    """Overlapping tiles (x0, y0, x1, y1) in scan pixels covering a W×H image with a grid×grid layout."""
    def spans(n):
        if grid <= 1 or n <= 2 * overlap:
            return [(0, n)]
        size = int(np.ceil((n + (grid - 1) * overlap) / grid))
        return [(o, o + size) for o in (int(round(i * (n - size) / (grid - 1))) for i in range(grid))]
    return [(x0, y0, x1, y1) for (y0, y1) in spans(H) for (x0, x1) in spans(W)]


def render_tile(img: np.ndarray, tile, boxes: "list | None" = None) -> np.ndarray:
    """Enlarged tile with scan-pixel coordinate ticks, gridlines and (optionally) candidate boxes. BGR uint8.

    Coordinates are pixel edges: scan pixel column c spans x = c … c+1, so a box x1=10, x2=15 covers
    columns 10–14. Boxes are outlined one screen pixel outside their edges so they do not hide the particle.
    """
    x0, y0, x1, y1 = tile
    w, h = x1 - x0, y1 - y0
    k = int(max(3, min(16, (MAX_SIDE - 2 * MARGIN) // max(w, h))))
    crop = cv2.resize(img[y0:y1, x0:x1], (w * k, h * k), interpolation=cv2.INTER_NEAREST)
    body = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR).astype(np.float32)
    grid_color = np.array((255, 255, 0), np.float32)  # cyan
    for v in range(x0, x1 + 1):
        if v % 5 == 0 and x0 < v < x1:
            a = 0.35 if v % 10 == 0 else 0.18
            c = (v - x0) * k
            body[:, c] = body[:, c] * (1 - a) + grid_color * a
    for v in range(y0, y1 + 1):
        if v % 5 == 0 and y0 < v < y1:
            a = 0.35 if v % 10 == 0 else 0.18
            r = (v - y0) * k
            body[r, :] = body[r, :] * (1 - a) + grid_color * a
    out = np.full((h * k + 2 * MARGIN, w * k + 2 * MARGIN, 3), 255, np.uint8)
    out[MARGIN:MARGIN + h * k, MARGIN:MARGIN + w * k] = body.clip(0, 255).astype(np.uint8)
    font, fs, black = cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0)
    for v in range(x0, x1 + 1):
        if v % 5 == 0:
            c = MARGIN + (v - x0) * k
            (tw, th), _ = cv2.getTextSize(str(v), font, fs, 1)
            cv2.line(out, (c, MARGIN - 5), (c, MARGIN - 1), black, 1)
            cv2.line(out, (c, MARGIN + h * k), (c, MARGIN + h * k + 4), black, 1)
            cv2.putText(out, str(v), (c - tw // 2, MARGIN - 9), font, fs, black, 1, cv2.LINE_AA)
            cv2.putText(out, str(v), (c - tw // 2, MARGIN + h * k + 9 + th), font, fs, black, 1, cv2.LINE_AA)
    for v in range(y0, y1 + 1):
        if v % 5 == 0:
            r = MARGIN + (v - y0) * k
            (tw, th), _ = cv2.getTextSize(str(v), font, fs, 1)
            cv2.line(out, (MARGIN - 5, r), (MARGIN - 1, r), black, 1)
            cv2.line(out, (MARGIN + w * k, r), (MARGIN + w * k + 4, r), black, 1)
            cv2.putText(out, str(v), (MARGIN - 8 - tw, r + th // 2), font, fs, black, 1, cv2.LINE_AA)
            cv2.putText(out, str(v), (MARGIN + w * k + 8, r + th // 2), font, fs, black, 1, cv2.LINE_AA)
    cv2.putText(out, "x", (4, 14), font, fs, black, 1, cv2.LINE_AA)
    cv2.putText(out, "y", (4, 30), font, fs, black, 1, cv2.LINE_AA)
    for b in boxes or []:
        col = CONF_COLORS_BGR.get(str(b.get("confidence", "")).lower(), (255, 160, 0))
        p1 = (int(round(MARGIN + (b["x1"] - x0) * k)) - 1, int(round(MARGIN + (b["y1"] - y0) * k)) - 1)
        p2 = (int(round(MARGIN + (b["x2"] - x0) * k)), int(round(MARGIN + (b["y2"] - y0) * k)))
        cv2.rectangle(out, p1, p2, col, 1)
        cv2.rectangle(out, (p1[0] - 1, p1[1] - 1), (p2[0] + 1, p2[1] + 1), col, 1)  # 2 px, growing outwards
        cv2.putText(out, str(b.get("id", "")), (p1[0], max(MARGIN + 9, p1[1] - 2)), font, 0.33, col, 1, cv2.LINE_AA)
    return out


def _b64(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return base64.b64encode(buf.tobytes()).decode()


def overview_b64(img: np.ndarray, max_dim: int = 900) -> str:
    """Whole stretched image, nearest-neighbour enlarged with no frame, so fractional boxes map straight on."""
    h, w = img.shape[:2]
    k = max(1, max_dim // max(h, w))
    return _b64(cv2.cvtColor(cv2.resize(img, (w * k, h * k), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR))


# ── Box handling ──────────────────────────────────────────────────────────────

def _tile_boxes(features: list, tile) -> list:
    """Model features → clean boxes in scan pixels, clipped to the tile; anything unusable is dropped."""
    x0, y0, x1, y1 = tile
    out = []
    for f in features or []:
        try:
            bx1, by1, bx2, by2 = (float(f[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        bx1, bx2 = sorted((min(max(bx1, x0), x1), min(max(bx2, x0), x1)))
        by1, by2 = sorted((min(max(by1, y0), y1), min(max(by2, y0), y1)))
        if bx2 - bx1 < 0.5 or by2 - by1 < 0.5:
            continue
        conf = str(f.get("confidence", "medium")).lower()
        out.append({"id": len(out) + 1, "label": f.get("label") or "XRF particle",
                    "x1": round(bx1, 1), "y1": round(by1, 1), "x2": round(bx2, 1), "y2": round(by2, 1),
                    "confidence": conf if conf in CONF_COLORS_BGR else "medium",
                    "description": str(f.get("description", ""))[:120]})
    return out


def _inter(a, b):
    return (max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
            * max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])))


def _area(a):
    return (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])


def merge_tiles(per_tile: list, iou_thresh: float = 0.4, contain_thresh: float = 0.8) -> list:
    """Combine tile boxes (scan pixels); where two boxes from DIFFERENT tiles are the same particle seen in
    the overlap (IoU ≥ iou_thresh, or one mostly inside the other), keep the larger one."""
    boxes = [dict(b, _tile=i) for i, bs in enumerate(per_tile) for b in bs]
    boxes.sort(key=_area, reverse=True)
    kept = []
    for b in boxes:
        dup = False
        for k in kept:
            if k["_tile"] == b["_tile"]:
                continue
            i = _inter(b, k)
            if i <= 0:
                continue
            if i / (_area(b) + _area(k) - i) >= iou_thresh or i / _area(b) >= contain_thresh:
                dup = True
                break
        if not dup:
            kept.append(b)
    kept.sort(key=lambda b: (b["y1"], b["x1"]))
    return kept


# ── Workflow ──────────────────────────────────────────────────────────────────

_PARSE_RANK = {"ok": 0, "recovered": 1, "failed": 2}


def locate(path, model: str, provider: str, key: str = "",
           anthropic_url: str = vlm_pipeline.ANTHROPIC_API_URL, openai_url: str = vlm_pipeline.OPENAI_API_URL,
           grid: int = 2, overlap: int = 10, verify_rounds: int = 1, gamma: float = 0.5,
           max_tokens: int = 16384, meta: "dict | None" = None, save_dir=None, name: str = "tile") -> "tuple[list, str]":
    """Run the zoom + verify workflow on one element map.

    Returns (features, overview_b64). Features use fractional full-image coordinates like query_vlm_features.
    `meta` (if a dict) gets summed tokens, truncated (any call), worst parse_status, per-call details, the
    replies as text, and box counts before / after verification. `save_dir` keeps every tile image sent.
    """
    img = load_stretched(path, gamma=gamma)
    H, W = img.shape[:2]
    tiles = tile_layout(W, H, grid=grid, overlap=overlap)
    calls, texts, per_tile, n_detect = [], [], [], 0

    def _call(image_bgr, prompt, tag):
        m = {}
        text = vlm_pipeline.query_vlm_text(_b64(image_bgr), ZOOM_SYSTEM_PROMPT, prompt, model, provider, key,
                                           anthropic_url=anthropic_url, openai_url=openai_url,
                                           max_tokens=max_tokens, meta=m)
        parsed, status = vlm_pipeline.parse_locate_json_status(text or "{}")
        calls.append({"call": tag, "stop_reason": m.get("stop_reason"), "truncated": bool(m.get("truncated")),
                      "parse_status": status, "input_tokens": m.get("input_tokens"),
                      "output_tokens": m.get("output_tokens")})
        texts.append(f"===== {tag} =====\n{text}")
        return parsed.get("features", []), status

    for ti, tile in enumerate(tiles):
        x0, y0, x1, y1 = tile
        fmt = dict(x0=x0, y0=y0, x1=x1, y1=y1, W=W, H=H)
        clean = render_tile(img, tile)
        if save_dir is not None:
            cv2.imwrite(str(save_dir / f"{name}_tile{ti + 1}_detect.png"), clean)
        feats, _ = _call(clean, DETECT_USER.format(**fmt), f"tile {ti + 1} detect")
        boxes = _tile_boxes(feats, tile)
        n_detect += len(boxes)
        for r in range(verify_rounds):
            if not boxes:
                break
            drawn = render_tile(img, tile, boxes)
            if save_dir is not None:
                cv2.imwrite(str(save_dir / f"{name}_tile{ti + 1}_verify{r + 1}.png"), drawn)
            listing = json.dumps([{k: b[k] for k in ("id", "x1", "y1", "x2", "y2", "confidence")} for b in boxes])
            feats, status = _call(drawn, VERIFY_USER.format(n=len(boxes), boxes=listing, **fmt),
                                  f"tile {ti + 1} verify {r + 1}")
            fixed = _tile_boxes(feats, tile)
            if status != "failed" and fixed:  # an unusable verify reply keeps the detect boxes
                boxes = fixed
        per_tile.append(boxes)

    merged = merge_tiles(per_tile)
    features = [{"id": i + 1, "label": b["label"],
                 "x1": round(b["x1"] / W, 4), "y1": round(b["y1"] / H, 4),
                 "x2": round(b["x2"] / W, 4), "y2": round(b["y2"] / H, 4),
                 "confidence": b["confidence"], "description": b["description"]}
                for i, b in enumerate(merged)]
    if meta is not None:
        tin = [c["input_tokens"] for c in calls if c["input_tokens"] is not None]
        tout = [c["output_tokens"] for c in calls if c["output_tokens"] is not None]
        worst = max((c["parse_status"] for c in calls), key=lambda s: _PARSE_RANK.get(s, 2), default="ok")
        cut = [c["call"] for c in calls if c["truncated"]]
        meta.update(stop_reason="max_tokens" if cut else "end_turn", truncated=bool(cut),
                    input_tokens=sum(tin) if tin else None, output_tokens=sum(tout) if tout else None,
                    parse_status=worst, text="\n\n".join(texts), n_calls=len(calls), calls=calls,
                    tiles=[list(t) for t in tiles], boxes_after_detect=n_detect,
                    boxes_after_verify=sum(map(len, per_tile)), boxes_merged=len(features))
    return features, overview_b64(img)
