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


# ── helpers ───────────────────────────────────────────────────────────────────

def _b64_png(path: pathlib.Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _img_to_b64(rgb_array) -> str:
    import cv2
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def todo(what):
    return 501, {"ok": False, "todo": what}


# ── API handlers ──────────────────────────────────────────────────────────────

def list_configs(query, body):
    """GET /api/configs — list JSON configs in benchmarks/configs/"""
    if not CONFIGS.exists():
        return 200, {"ok": True, "configs": []}
    cfgs = []
    for p in sorted(CONFIGS.glob("*.json")):
        try:
            d = json.loads(p.read_text())
            cfgs.append({
                "name":       p.name,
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
                "elements":      elements,
                "element_images": el_images,
                "library_image": library_img,
                "stats": {
                    "total_element_boxes": total_boxes,
                    "library_regions":     len(regs),
                    "overlap_pairs":       overlap_count,
                },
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


ROUTES = {
    ("GET",  "/api/configs"):          list_configs,
    ("POST", "/api/run-detection"):    run_detection,
    ("POST", "/api/run-vlm-cleanup"):  run_vlm_cleanup,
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
