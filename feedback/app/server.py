#!/usr/bin/env python3
"""
VLM feedback tool — small local web server.

Serves the review page (feedback/app/static/) and a JSON API the page calls. Uses only the Python standard
library. The API routes are STUBS for now: they answer 501 "not implemented" so the page can show a clear
message; fill them in later (see the TODO in each handler).

Run (from the repo root):
    pixi run feedback                      # or: pixi run python feedback/app/server.py [--port 8000]
then open http://localhost:8000

Data folders (created on first use, see feedback/README.md):
    feedback/sessions/<session>/<sample>/   vlm_run.json · annotations.json · composite_annotated.png
    feedback/memory/                         feedback_log.jsonl · lessons.md (+ lessons_history/) · examples/
    feedback/evaluations/                    with- vs without-memory scores
"""
import argparse
import json
import pathlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

APP = pathlib.Path(__file__).resolve().parent
FEEDBACK = APP.parent                      # feedback/
REPO = FEEDBACK.parent                     # repo root
STATIC = APP / "static"
SESSIONS = FEEDBACK / "sessions"
MEMORY = FEEDBACK / "memory"
EVALUATIONS = FEEDBACK / "evaluations"
RUNS = REPO / "benchmarks" / "runs"        # existing benchmark runs the tool reviews (read-only)


# ── API handlers (stubs) ───────────────────────────────────────────────────────
# Each takes (query: dict, body: dict | None) and returns (status, payload).

def todo(what: str):
    return 501, {"ok": False, "todo": what}


def list_runs(query, body):
    # TODO: list benchmark runs under RUNS that the tool can review (sweeps, cleanup runs, comparisons)
    return todo("list benchmark runs")


def load_run(query, body):
    # TODO: for ?run=<name>&sample=<sample>&method=<method>: build the composite PNG and return
    #       {image, shape, elements, boxes:[{id, element, x1, y1, x2, y2}], meta}
    return todo("load a run's composite and boxes")


def list_sessions(query, body):
    # TODO: list SESSIONS/<session>/session.json
    return todo("list review sessions")


def save_annotations(query, body):
    # TODO: write SESSIONS/<session>/<sample>/annotations.json (+ vlm_run.json, composite_annotated.png)
    #       and append each item to MEMORY/feedback_log.jsonl
    return todo("save annotations")


def get_lessons(query, body):
    # TODO: return MEMORY/lessons.md text + its version list (lessons_history/)
    return todo("read lessons.md")


def distill_lessons(query, body):
    # TODO: one LLM call (automap_hxn.vlm_pipeline.query_llm_text) feedback_log.jsonl → new lessons.md version
    return todo("distill lessons with an LLM")


def evaluate(query, body):
    # TODO: score with-memory vs without-memory runs against a sample's annotations (precision / recall / F1)
    return todo("score runs against annotations")


ROUTES = {
    ("GET", "/api/runs"): list_runs,
    ("GET", "/api/run"): load_run,
    ("GET", "/api/sessions"): list_sessions,
    ("POST", "/api/annotations"): save_annotations,
    ("GET", "/api/lessons"): get_lessons,
    ("POST", "/api/lessons/distill"): distill_lessons,
    ("POST", "/api/evaluate"): evaluate,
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
        self.send_header("Cache-Control", "no-store")  # always serve the latest page while developing
        super().end_headers()

    def log_message(self, fmt, *args):
        if "/api/" in str(args[0] if args else "") or "code 4" in fmt % args or "code 5" in fmt % args:
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer can open the page")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"VLM feedback tool → http://localhost:{args.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
