#!/usr/bin/env python3
"""
Model sweep report — one or more VLM methods, several models (only the model changes).
Built only from the sweep folder's saved results (no API calls, rerun freely).

Usage:
  pixi run python benchmarks/model_sweep_report.py benchmarks/runs/<timestamp>_<sweep name>
Writes <sweep>/model_sweep.html.
"""
import argparse
import html
import json
import pathlib

from report import GRP_CSS, TIP_CSS, grouped_table
from car_vs_opencv_report import el_list, svg_boxes, t_head, t_loc, t_row, t_warn, unnamed

e = html.escape
VENDOR = lambda m: "Claude" if m.startswith("claude") else "OpenAI" if m.startswith(("gpt", "o1", "o3", "o4")) else "Other"


def _iou(a, b):
    w = min(a["x2"], b["x2"]) - max(a["x1"], b["x1"])
    h = min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - i)


def match(a, b, thr):
    """One-to-one greedy IoU matching → (matched, sum of IoU)."""
    pairs = sorted(((_iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    ua, ub, n, s = set(), set(), 0, 0.0
    for sc, i, j in pairs:
        if sc < thr:
            break
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); n += 1; s += sc
    return n, s


def hbars(rows, unit=""):
    """Horizontal bars, one per model, coloured by vendor: rows = [(label, value, vendor)]."""
    W, rh, lw = 1100, 40, 200
    mx = max([v for _, v, _ in rows] + [1])
    H = rh * len(rows) + 6
    out = [f'<svg class=chart viewBox="0 0 {W} {H}" role="img">']
    for k, (lab, v, ven) in enumerate(rows):
        y = 3 + k * rh
        w = (W - lw - 70) * v / mx
        out.append(f'<text class="ax" x="{lw - 8}" y="{y + 24}" text-anchor="end">{e(lab)}</text>')
        if w > 0:
            out.append(f'<rect class="bar v-{ven}" x="{lw}" y="{y + 4}" width="{w:.1f}" height="28" rx="4" '
                       f'data-tip="{e(t_head(e(lab)) + t_row("Value:", f"{v:,.0f}{unit}"))}"/>')
        out.append(f'<text class="val" x="{lw + w + 6:.1f}" y="{y + 24}">{v:,.0f}{unit}</text>')
    out.append("</svg>")
    return "".join(out)


def hbars2(rows, labels, unit="", fmt="{:,.0f}"):
    """Paired horizontal bars per model, one per method: rows = [(model, [v_method1, v_method2, …], vendor)]."""
    W, bh, gap, lw = 1100, 22, 14, 200
    k = len(labels)
    rh = bh * k + gap
    mx = max([v for _, vs, _ in rows for v in vs] + [1e-9])
    H = rh * len(rows) + 6
    out = [f'<svg class=chart viewBox="0 0 {W} {H}" role="img">']
    for i, (lab, vs, ven) in enumerate(rows):
        y0 = 3 + i * rh
        out.append(f'<text class="ax" x="{lw - 8}" y="{y0 + bh * k / 2 + 5}" text-anchor="end">{e(lab)}</text>')
        for j, v in enumerate(vs):
            y = y0 + j * bh
            w = (W - lw - 190) * v / mx
            txt = fmt.format(v) + unit
            if w > 0:
                out.append(f'<rect class="bar v-{ven} m{j}" x="{lw}" y="{y + 2}" width="{w:.1f}" height="{bh - 4}" rx="3" '
                           f'data-tip="{e(t_head(e(lab) + " · " + e(labels[j])) + t_row("Value:", txt))}"/>')
            out.append(f'<text class="val" x="{lw + w + 6:.1f}" y="{y + bh - 7}">{txt} '
                       f'<tspan class=ml>{e(labels[j])}</tspan></text>')
    out.append("</svg>")
    return "".join(out)


def _price(m, c):
    """Logged cost, or tokens × the current price table when the run was not priced."""
    if c.get("cost_usd") is not None:
        return c["cost_usd"]
    from run_comparison import DEFAULT_PRICING
    p = DEFAULT_PRICING.get(m)
    if p and c.get("input_tokens") is not None and c.get("output_tokens") is not None:
        return (c["input_tokens"] * p[0] + c["output_tokens"] * p[1]) / 1e6
    return None


def build(sweep: pathlib.Path) -> pathlib.Path:
    meta = json.loads((sweep / "sweep.json").read_text())
    runs = {}
    for m in meta["models"]:
        if m.get("folder") and not m.get("excluded") and (sweep / m["folder"] / "results.json").exists():
            runs[m["model"]] = json.loads((sweep / m["folder"] / "results.json").read_text())
    models = [m["model"] for m in meta["models"] if m["model"] in runs]
    failed = [m for m in meta["models"] if m["model"] not in runs and not m.get("excluded")]
    excluded = [m for m in meta["models"] if m.get("excluded")]
    base = meta.get("baseline") if meta.get("baseline") in runs else (models[0] if models else None)
    any_r = runs[models[0]] if models else {}
    methods = list(any_r.get("vlm_variants") or []) or ["vlm:car_standalone"]
    s_name = next(iter(any_r.get("samples", {"?": {}})))
    els = list(any_r["samples"][s_name]["elements"]) if models else []
    thr = any_r.get("match_iou", 0.25)
    folder_of = {x["model"]: x["folder"] for x in meta["models"]}
    wall = {x["model"]: x.get("time_s") for x in meta["models"]}

    def mcalls(m, method):
        return [c for c in runs[m].get("calls", []) if c.get("method") == method]

    def mstats(m, method):
        calls = mcalls(m, method)
        costs = [_price(m, c) for c in calls]
        loc_t = [c["time_s"] for c in calls if c.get("kind") == "locate" and c.get("time_s")]
        return {"boxes": sum(len(boxes(m, el, method)) for el in els),
                "regions": len(runs[m]["samples"][s_name]["phase"]["regions"].get(method, [])),
                "calls": len(calls), "tin": sum(c.get("input_tokens") or 0 for c in calls),
                "tout": sum(c.get("output_tokens") or 0 for c in calls),
                "cost": sum(x for x in costs if x is not None), "priced": all(x is not None for x in costs),
                "api_s": sum(c.get("time_s") or 0 for c in calls),
                "per_img": sum(loc_t) / len(loc_t) if loc_t else None,
                "bad": sum(1 for c in calls if c.get("error") or c.get("truncated") or c.get("parse_status") == "failed")}

    def boxes(m, el, method):
        return runs[m]["samples"][s_name]["elements"].get(el, {}).get("boxes", {}).get(method, [])

    short = {mt: mt.split(":", 1)[-1].replace("_", " ") for mt in methods}

    def f1_vs_base(m, method, el_list_=None):
        if not base or m == base:
            return None
        mt = nb = nm = 0
        for el in (el_list_ or els):
            a_, b_ = boxes(base, el, method), boxes(m, el, method)
            mt += match(a_, b_, thr)[0]; nb += len(a_); nm += len(b_)
        return 2 * mt / (nb + nm) if (nb + nm) else 0.0

    def pane(m, method, el):
        d0 = runs[base or models[0]]["samples"][s_name]["elements"][el]
        ims = runs[m]["samples"][s_name]["elements"][el]["images"].get(method, {}) or d0["images"].get(method, {})
        img = ims.get("original", "")
        inp = ims.get("input", "")
        bx = boxes(m, el, method)
        d = runs[m]["samples"][s_name]["elements"][el]
        err = d.get("errors", {}).get(method) or d.get("flags", {}).get(method)
        ov = svg_boxes({f"v{VENDOR(m)}": [(b_, t_head(f"{e(m)} · {e(short[method])} · box #{k + 1} of {len(bx)}")
                                           + t_loc(b_, d0["shape"]) + t_warn() + t_row("Element:", el_list([el])))
                                          for k, b_ in enumerate(bx)]})
        return (f'<div class=pane><div class=ph><span class="vd v-{VENDOR(m)}"></span><b>{e(m)}</b> · {len(bx)} boxes'
                + (f' <span class=bad title="{e(err)}">⚠</span>' if err else "")
                + f'</div><div class=pic><img class=i-orig loading=lazy src="{e(folder_of[m])}/{e(img)}" alt="original">'
                + (f'<img class=i-input loading=lazy src="{e(folder_of[m])}/{e(inp)}" alt="model input">' if inp
                   else '<div class="i-input noinp">no model input saved</div>')
                + f'{ov}</div></div>')

    def mpane(m, method):
        ph = runs[m]["samples"][s_name]["phase"]
        regs = ph["regions"].get(method, [])
        comp = ph.get("images", {}).get(method, {}).get("plain", "")
        shape0 = runs[m]["samples"][s_name]["elements"][els[0]]["shape"]
        tips = [(x["box"], t_head(f'{e(m)} · {e(short[method])} · region {e(str(x.get("id", "")))}') + t_loc(x["box"], shape0)
                 + t_warn() + t_row("Elements:", el_list(x.get("elements")))
                 + t_row("LLM Best Guess:", f'{e(x.get("material") or "")} <span class="t-dim">(self-rated '
                                            f'{e(str(x.get("confidence", "")))})</span>')
                 + (t_row("Reasoning:", e(x["reasoning"])) if x.get("reasoning") else "")) for x in regs]
        err = ph.get("errors", {}).get(method)
        return (f'<div class=pane><div class=ph><span class="vd v-{VENDOR(m)}"></span><b>{e(m)}</b> · {len(regs)} regions'
                + (f' <span class=bad title="{e(err)}">⚠ {e(err[:60])}</span>' if err else "")
                + f'</div><div class=pic><img loading=lazy src="{e(folder_of[m])}/{e(comp)}" alt="">'
                f'{svg_boxes({f"v{VENDOR(m)}": tips})}</div></div>')

    def method_rows(make):
        return "".join(f'<h4 class=mh>{e(short[mt])} <span class=mut>— {e(any_r.get("model_input", {}).get(mt, ""))}</span></h4>'
                       f'<div class=grid3>{"".join(make(m, mt) for m in models)}</div>' for mt in methods)

    ST = {(m, mt): mstats(m, mt) for m in models for mt in methods}
    labels = [short[mt] for mt in methods]
    ch_boxes = hbars2([(m, [ST[m, mt]["boxes"] for mt in methods], VENDOR(m)) for m in models], labels)
    ch_time = hbars2([(m, [ST[m, mt]["per_img"] or 0 for mt in methods], VENDOR(m)) for m in models], labels, " s")
    ch_cost = hbars2([(m, [ST[m, mt]["cost"] for mt in methods], VENDOR(m)) for m in models], labels, "", "${:.2f}")

    # stats table under the charts: models × methods, plus whole-run time / cost
    rows = []
    for m in models:
        cells, tot_c, priced = [], 0.0, True
        for mt in methods:
            st = ST[m, mt]
            f1 = f1_vs_base(m, mt)
            cells.append([st["boxes"], st["regions"], f'{st["per_img"]:.0f} s' if st["per_img"] else "—",
                          f'${st["cost"]:.2f}' if st["priced"] else "not priced",
                          "baseline" if f1 is None else f"{f1:.2f}", st["bad"]])
            tot_c += st["cost"]; priced &= st["priced"]
        cells.append([f'{wall[m]:.0f} s' if wall.get(m) else "—", f"${tot_c:.2f}" if priced else f"≥ ${tot_c:.2f}"])
        rows.append((f'<span class="vd v-{VENDOR(m)}"></span><b>{e(m)}</b>', cells))
    t_final = grouped_table("Model", [(e(short[mt]), "reg" if k % 2 == 0 else "loc",
                                       ["Boxes", "Material regions", "Time / image", "Cost",
                                        f"F1 vs {e(base or '?')}", "Failed calls"])
                                      for k, mt in enumerate(methods)]
                            + [("Whole run", "info", ["Wall time", "Total cost"])], rows)

    # per-element toggles: all methods together, small table underneath
    details = []
    for el in els:
        trows = [(f'<span class="vd v-{VENDOR(m)}"></span>{e(m)}',
                  [[len(boxes(m, el, mt)), "—" if f1_vs_base(m, mt, [el]) is None else f"{f1_vs_base(m, mt, [el]):.2f}"]
                   for mt in methods]) for m in models]
        t_el = grouped_table("Model", [(e(short[mt]), "reg" if k % 2 == 0 else "loc", ["Boxes", f"F1 vs {e(base or '?')}"])
                                       for k, mt in enumerate(methods)], trows)
        oc = len(runs[models[0]]["samples"][s_name]["elements"][el]["boxes"].get("opencv:simple:standard", []))
        details.append(f'<details><summary>{e(el)} <span class=mut>— '
                       + " · ".join(f'{e(short[mt])}: ' + ", ".join(f"{len(boxes(m, el, mt))}" for m in models) for mt in methods)
                       + f' · OpenCV {oc}</span></summary>{method_rows(lambda m, mt, el=el: pane(m, mt, el))}'
                       f'<div class=tw>{t_el}</div></details>')

    mlists = "".join(f'<details><summary>{e(m)} · {e(short[mt])} — {len(runs[m]["samples"][s_name]["phase"]["regions"].get(mt, []))}'
                     f' material regions</summary><ol class=rl>' + "".join(
                         f'<li><b>{"<i>unnamed</i>" if unnamed(x.get("material")) else e(x.get("material") or "")}</b> '
                         f'<span class=mut>({e(str(x.get("confidence", "")))}) · {e(", ".join(x.get("elements") or []))}</span>'
                         + (f'<div class=mut>{e(x["reasoning"])}</div>' if x.get("reasoning") else "") + "</li>"
                         for x in runs[m]["samples"][s_name]["phase"]["regions"].get(mt, [])) + "</ol></details>"
                     for mt in methods for m in models)
    sections = f"""<h2 id=final>1 · Summary: {" vs ".join(e(x) for x in labels)}</h2>
<div class=legend>{"".join(f'<span><svg width=26 height=12><rect class="bar v-Claude m{j}" width=26 height=12 rx=2/></svg> {e(x)}</span>' for j, x in enumerate(labels))}
<span class=mut>(upper bar = {e(labels[0])}, lower bar = {e(labels[-1])}; colour = vendor)</span></div>
<div class=panel><h4>Boxes found (all elements)</h4>{ch_boxes}</div>
<div class=panel><h4>Mean time per image call</h4>{ch_time}</div>
<div class=panel><h4>Cost</h4>{ch_cost}</div>
<p class=lead>Time / image = mean API time of one element call. Wall time = the whole model run (all methods, calls run
4 at a time). Cost = logged cost, or logged tokens × list price per 1M tokens. F1 = box agreement with
{e(base or "?")} at IoU ≥ {thr} (agreement, not accuracy).</p>
<div class=tw>{t_final}</div>

<h2>2 · Detection per element</h2>
<p class=lead>Open an element to see every model on {" and ".join(e(x) for x in labels)}, one row of panels per method
(same 3-column layout so the methods line up), with that element's numbers underneath. OpenCV box count is shown for reference.
Counts in each collapsed row are in model order: {', '.join(e(m) for m in models)}.</p>
{"".join(details)}

<h2>3 · Materials</h2>
<div class=warn>⚠ LLM results may be inaccurate — they need manual review and correction.</div>
<details open><summary>Material regions — all models, {" and ".join(e(x) for x in labels)}</summary>{method_rows(mpane)}</details>
{mlists}"""

    fail_html = "".join(f'<div class=warn>{e(m["model"])} left out of this report: {e(m["excluded"])} '
                        f'(its files are kept in {e(str(m.get("folder")))}/).</div>' for m in excluded)
    fail_html += "".join(f'<div class=warn>⚠ {e(m["model"])}: no results (exit {m.get("exit_code")}) — see '
                        f'logs/{e(m["model"])}.log</div>' for m in failed)
    total_cost = sum(_price(m, c) or 0 for m, r in runs.items() for c in r.get("calls", []))
    total_calls = sum(len(r.get("calls", [])) for r in runs.values())
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<title>Model sweep — {e(sweep.name)}</title>
<style>
.viz-root{{color-scheme:light;--surface-0:#f4f4f2;--surface-1:#fcfcfb;--border:#dcdbd6;--text-primary:#0b0b0b;
 --text-secondary:#52514e;--text-muted:#77766f;--grid:#e6e5e0;--v-claude:#eb6834;--v-openai:#1baf7a;--v-other:#8a8984;
 --warn:#8a5a00;--warn-bg:#fff4dc}}
@media (prefers-color-scheme:dark){{:root:where(:not([data-theme="light"])) .viz-root{{color-scheme:dark;
 --surface-0:#121211;--surface-1:#1a1a19;--border:#34332f;--text-primary:#f0efec;--text-secondary:#c3c2b7;
 --text-muted:#9b9a90;--grid:#2c2b28;--v-claude:#d95926;--v-openai:#199e70;--warn:#f0c060;--warn-bg:#3a2e12}}}}
*{{box-sizing:border-box}} body{{margin:0;font:14px/1.45 system-ui,sans-serif}}
.viz-root{{background:var(--surface-0);color:var(--text-primary);min-height:100vh;padding:24px 32px 64px}}
h1{{margin:0 0 4px;font-size:22px}} h2{{margin:30px 0 6px;font-size:18px}} h3{{margin:22px 0 6px;font-size:15.5px}} h4{{margin:0 0 6px}}
h2.meth{{border-top:3px solid var(--border);padding-top:18px;font-size:20px}}
.mut{{color:var(--text-muted);font-weight:normal}} p.lead{{color:var(--text-secondary);max-width:1000px}}
.tiles{{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}}
.tile{{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:8px 14px;min-width:130px}}
.tile b{{display:block;font-size:20px}} .tile span{{color:var(--text-secondary);font-size:12px}}
.panel{{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin:10px 0;max-width:1300px}}
.legend{{display:flex;gap:16px;font-size:13px;color:var(--text-secondary);margin-bottom:6px}}
.vd{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}}
.vd.v-Claude,.bar.v-Claude{{background:var(--v-claude);fill:var(--v-claude)}}
.vd.v-OpenAI,.bar.v-OpenAI{{background:var(--v-openai);fill:var(--v-openai)}}
.vd.v-Other,.bar.v-Other{{background:var(--v-other);fill:var(--v-other)}}
.tw{{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;overflow-x:auto;margin:10px 0;width:fit-content;max-width:100%}}
.tw table.grp{{font-size:13px}}
.chart{{width:100%;height:auto;display:block}} .chart .ax,.chart .val{{fill:var(--text-secondary);font-size:15px}}
details{{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;margin:8px 0;padding:8px 12px}}
details>summary{{cursor:pointer;font-weight:600}}
.grid3{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:6px 0 12px}}
.mh{{margin:14px 0 4px;font-size:14px}}
.bar.m1{{opacity:.55}} .ml{{fill:var(--text-muted);font-size:12px}}
@media (max-width:1100px){{.grid3{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
.gridm{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:10px;margin-top:10px}}
.pane{{background:var(--surface-0);border:1px solid var(--border);border-radius:6px;padding:6px}}
.ph{{font-size:12.5px;margin-bottom:4px}} .bad{{color:#c0392b}}
.pic{{position:relative;line-height:0}} .pic img{{width:100%;image-rendering:pixelated}}
.ov{{position:absolute;inset:0;width:100%;height:100%}}
.ov rect{{fill:transparent;stroke-width:1.6;vector-effect:non-scaling-stroke}} .ov rect:hover{{stroke-width:3.5}}
.g-vClaude rect{{stroke:var(--v-claude)}} .g-vOpenAI rect{{stroke:var(--v-openai)}} .g-vOther rect{{stroke:var(--v-other)}}
.rl{{font-size:13px;padding-left:22px}} .rl li{{margin-bottom:5px}}
.warn{{background:var(--warn-bg);color:var(--warn);border-radius:4px;padding:6px 10px;font-size:12.5px;margin:8px 0}}
.ctl{{position:sticky;top:0;z-index:5;background:var(--surface-0);padding:8px 0;border-bottom:1px solid var(--border);
 display:flex;gap:8px 10px;align-items:center;flex-wrap:wrap;margin:10px 0;font-size:13px}}
.ctl-l{{color:var(--text-secondary);font-weight:600;margin-left:6px}}
.seg{{display:inline-flex;border:1px solid var(--border);border-radius:4px;overflow:hidden}}
.seg button{{font:inherit;font-size:12.5px;padding:4px 11px;border:0;background:var(--surface-1);color:var(--text-primary);cursor:pointer}}
.seg button+button{{border-left:1px solid var(--border)}}
.seg button[aria-pressed="true"]{{background:#1a4480;color:#fff}}
.pic .i-input{{display:none}} body.view-input .pic .i-input{{display:block}} body.view-input .pic .i-orig{{display:none}}
.noinp{{line-height:1.4;padding:40px 8px;text-align:center;color:var(--text-muted);background:var(--surface-1)}}
body.boxes-off .ov{{display:none}} body.tips-off #tip{{display:none!important}}
{TIP_CSS}
{GRP_CSS}
</style></head>
<body><div class=viz-root>
<h1>Model sweep <span class=mut>— {e(", ".join(methods))} · {e(s_name)}, {len(els)} elements</span></h1>
<p class=lead>Sweep <code>{e(sweep.name)}</code> · {e(meta.get("created", ""))}. Only the model changes: same images,
prompts and settings for every model. The same model also names the materials. Baseline for agreement:
<b>{e(base or "?")}</b>. Agreement is not accuracy: there is no hand-labelled ground truth.
Methods: {" · ".join(e(mt) for mt in methods)}.</p>
<div class=legend><span><i class="vd v-Claude"></i>Claude</span><span><i class="vd v-OpenAI"></i>OpenAI</span></div>
<div class=tiles><div class=tile><b>{len(models)}</b><span>models with results</span></div>
<div class=tile><b>{total_calls}</b><span>API calls</span></div>
<div class=tile><b>${total_cost:.2f}</b><span>total cost (logged, or tokens × list price)</span></div></div>
{fail_html}

<div class=ctl>
<span class=ctl-l>Image</span><span class=seg data-ctl=view><button data-v=original>Original</button><button data-v=input>Model input</button></span>
<span class=ctl-l>Boxes</span><span class=seg data-ctl=boxes><button data-v=on>Boxes on</button><button data-v=off>Boxes off</button></span>
<span class=ctl-l>Tooltips</span><span class=seg data-ctl=tips><button data-v=on>Tooltips on</button><button data-v=off>Tooltips off</button></span>
<span class=mut>Original = the normalized scan; Model input = the exact image the model was sent (car mosaic for car standalone).</span>
</div>
{sections}
<div id=tip></div></div>
<script>
const ST={{view:'original',boxes:'on',tips:'on'}};
function syncCtl(){{document.body.classList.toggle('view-input',ST.view==='input');
 document.body.classList.toggle('boxes-off',ST.boxes==='off');document.body.classList.toggle('tips-off',ST.tips==='off');
 document.querySelectorAll('.seg[data-ctl] button').forEach(b=>b.setAttribute('aria-pressed',ST[b.parentNode.dataset.ctl]===b.dataset.v));}}
document.querySelectorAll('.seg[data-ctl] button').forEach(b=>b.onclick=()=>{{ST[b.parentNode.dataset.ctl]=b.dataset.v;syncCtl();}});
syncCtl();
const tip=document.getElementById('tip');
document.addEventListener('mousemove',ev=>{{const t=ev.target.closest('[data-tip]');
  if(!t){{tip.style.display='none';return}} tip.innerHTML=t.dataset.tip;tip.style.display='block';
  const r=tip.getBoundingClientRect();
  tip.style.left=Math.min(ev.clientX+14,innerWidth-r.width-8)+'px';tip.style.top=Math.min(ev.clientY+14,innerHeight-r.height-8)+'px';}});
</script></body></html>"""
    out = sweep / "model_sweep.html"
    out.write_text(page)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dir", type=pathlib.Path)
    print("Report →", build(ap.parse_args().sweep_dir.resolve()))
