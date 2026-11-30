# VLM feedback tool

Review a VLM run's boxes in the browser (good / bad / missed), save the feedback, distill it into short
lessons for the next run's prompt, and measure whether the memory helped. Design: `docs/vlm_feedback_loop.html`.

## Run

```
pixi run feedback            # then open http://localhost:8000
```

Options: `pixi run python feedback/app/server.py --port 8001`.

## Status

- **UI** (`app/static/`): built — review page, Memory and Evaluate tabs. It runs on built-in **demo data**.
- **Server** (`app/server.py`): serves the page; every `/api/...` route is a stub that answers 501 "not built yet".

## Layout

```
feedback/
    app/                         code (committed)
        server.py                local web server (Python standard library only) + API stubs
        static/                  index.html · app.js · style.css · vendor/ (JS libraries, saved locally — no CDN)
    sessions/<session>/<sample>/ vlm_run.json · annotations.json · composite_annotated.png   (gitignored)
    memory/                      feedback_log.jsonl · lessons.md (+ lessons_history/) · examples/
                                 (only lessons.md is committed)
    evaluations/                 with- vs without-memory scores                             (gitignored)
```

## API (stubs in `app/server.py`)

| Route | Purpose |
|---|---|
| `GET /api/runs` | list benchmark runs to review (`benchmarks/runs/`) |
| `GET /api/run?run=&sample=&method=` | composite image + boxes for one run / sample / method |
| `GET /api/sessions` | list saved review sessions |
| `POST /api/annotations` | save a review (body = the JSON from "Preview JSON") |
| `GET /api/lessons` | current `lessons.md` + versions |
| `POST /api/lessons/distill` | one LLM call: feedback log → new `lessons.md` version |
| `POST /api/evaluate` | score with- vs without-memory runs against annotations |

## annotations.json

Coordinates are fractions of the image (0–1, top-left origin), same as the benchmark results.

```json
{
  "sample": "automap_0", "method": "vlm:car_standalone", "model": "claude-sonnet-5-5", "image_shape": [150, 150],
  "items":  [{"box_id": "B3", "element": "Fe", "box": {"x1": 0.1, "y1": 0.2, "x2": 0.15, "y2": 0.26},
              "verdict": "bad", "reasons": ["two particles merged"], "comment": "..."}],
  "missed": [{"id": "M1", "circle": {"cx": 0.5, "cy": 0.6, "r": 0.02},
              "box": {"x1": 0.48, "y1": 0.58, "x2": 0.52, "y2": 0.62}, "comment": "clear Ca spot"}]
}
```
