"""Render the demo as a static website (for a free Hugging Face Static Space).

  python scripts/build_static_site.py [--out site]

Uses demo/views.py, the same tested functions as the Gradio app, so every table, number and
text is identical. Run scripts/build_demo.py first (it fills demo/data). Output (gitignored):
  site/index.html, style.css, site.js, vendor/plotly.min.js, data/site.json, assets/, figures/,
  README.md (Space front matter: sdk static)
"""
import argparse
import hashlib
import html
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import plotly
from markdown_it import MarkdownIt

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("demo_views", REPO / "demo" / "views.py")
v = importlib.util.module_from_spec(_spec)
sys.modules["demo_views"] = v
_spec.loader.exec_module(v)
cfg = v.cfg

MD = MarkdownIt("commonmark", {"html": True}).enable("table")
IMAGE_CAPTIONS = {"orig": "Original", "camo": "Flood removed: camouflage", "lama": "Flood removed: LaMa",
                  "ctrl": "Area-matched control (LaMa on dry land)", "mask": "Hand label (blue water, tan dry, grey no data)",
                  "jrc": "JRC permanent water (dark blue)"}


def md(text):
    return MD.render(text)


def md_inline(text):
    return MD.renderInline(text)


def chart_json(fig):
    fig.update_layout(autosize=True, width=None)
    return json.loads(fig.to_json())


def esc(s):
    return html.escape(str(s), quote=True)


def build_site_data(d):
    idx = d["index"]["tiles"]
    shown = set(d["c1_answers"]) | set(d["c2_answers"]) | {t["tile_id"] for t in d["c3_setup"]["tiles"]}
    tiles = {tid: {"choice": v.tile_choice(idx[tid])[0], "stats_html": md(v.tile_stats_md(idx[tid])),
                   "images": idx[tid]["images"]} for tid in sorted(shown)}
    subsets = {s: sorted(t for t, x in idx.items() if s in x["subsets"]) for s in ("permanent_only", "strict", "mixed")}
    data = {
        "tiles": tiles,
        "subsets": subsets,
        "image_captions": IMAGE_CAPTIONS,
        "c1_answers_html": {tid: v.html_table(v.answers_frame(a, list(cfg.CONDITIONS))) for tid, a in d["c1_answers"].items()},
        "c2_answers_html": {tid: v.html_table(v.answers_frame(a, ["orig", "flood_only_removed"]))
                            for tid, a in d["c2_answers"].items()},
        "charts": {"pilot": chart_json(v.pilot_chart(d["pilot_metrics"])), "c1": chart_json(v.c1_chart(d["c1_metrics"])),
                   "c2": chart_json(v.c2_chart(d["c2_metrics"]))},
    }
    if d["c3_published"]:
        data["charts"]["c3"] = chart_json(v.c3_chart(d["c3_metrics"]))
        data["c3_answers_html"] = {tid: v.html_table(v.c3_answers_frame(d, tid)) for tid in sorted(d["c3_answers"])}
    return data


TILE_KINDS = {"c1": ["orig", "camo", "lama", "ctrl", "mask", "jrc"], "c2": ["orig", "mask", "jrc", "camo"], "c3": ["orig"]}


def tile_picker(prefix, label, sd, ids, answers):
    """Tile browser with the first tile already rendered into the HTML, so the tab has content even before (or
    without) JavaScript; site.js only swaps tiles. Must render exactly what renderTile() in site.js renders."""
    first = ids[0]
    t = sd["tiles"][first]
    opts = "".join(f'<option value="{i}"{" selected" if i == first else ""}>{esc(sd["tiles"][i]["choice"])}</option>'
                   for i in ids)
    imgs = "".join(f'<figure><img src="assets/{first}_{k}.png" alt="{esc(sd["image_captions"][k])}" loading="lazy">'
                   f'<figcaption>{esc(sd["image_captions"][k])}</figcaption></figure>'
                   for k in TILE_KINDS[prefix] if k in t["images"])
    return (f'<div class="controls"><label>{label}<select id="{prefix}-tile">{opts}</select></label>'
            f'<button type="button" id="{prefix}-rand">Random example</button></div>'
            f'<div class="stats" id="{prefix}-stats">{t["stats_html"]}</div><div class="imgs" id="{prefix}-imgs">{imgs}</div>'
            f'<p><b>Model answers.</b> <span class="note">{esc(cfg.ANSWER_LABEL)}.</span></p>'
            f'<div id="{prefix}-ans">{answers[first]}</div>')


def figure_details(name, summary):
    return (f'<details><summary>{esc(summary)}</summary><img src="figures/{name}" alt="{esc(summary)}" loading="lazy">'
            f"</details>")


def build_html(d, sd, version="dev"):
    idx = d["index"]["tiles"]
    ds = d["index"]["meta"]["dataset"]
    pm = d["pilot_metrics"]["meta"]
    b2 = d["c2_metrics"]["bootstrap"]
    s3 = d["c3_setup"]
    n = {s: sum(s in t["subsets"] for t in idx.values()) for s in ("permanent_only", "strict", "mixed")}
    ex = cfg.EXAMPLE_TILE
    strip = "".join(f'<figure><img src="assets/{ex}_{k}.png" alt="{esc(c)}"><figcaption>{esc(c)}</figcaption></figure>'
                    for k, c in IMAGE_CAPTIONS.items() if k in idx[ex]["images"])
    findings = "".join(f"<li>{md_inline(b)}</li>" for b in v.key_findings(d["pilot_metrics"], d["c1_metrics"], d["c2_metrics"],
                                                                    d["index"]["meta"]["prompts"]["pope"],
                                                                    d["c3_metrics"] if d["c3_published"] else None))
    Q, L = v.MODEL_NAMES["qwen"], v.MODEL_NAMES["llava"]
    label_lc = cfg.ANSWER_LABEL[0].lower() + cfg.ANSWER_LABEL[1:]

    overview = f"""
<p class="byline"><b>{esc(', '.join(cfg.AUTHORS))}</b><br>Mentor: {esc(cfg.MENTOR)} · {esc(cfg.AFFILIATION)}<br>
<a href="{cfg.GITHUB_URL}">Code and results on GitHub</a></p>
<p>Do vision-language models actually <em>see</em> floods in satellite images, or do they answer from context and prompt
wording? We test <b>{esc(Q)}</b> and <b>{esc(L)}</b> on {ds['tile_size']}×{ds['tile_size']} Sentinel-2 RGB tiles from
Sen1Floods11, using the expert hand-labelled water masks and the JRC permanent-water layer as ground truth.</p>
<h2>Key findings</h2><ul class="findings">{findings}</ul>
<h2>Pipeline</h2>
<div class="pipeline">
<div class="step"><b>1. Data</b>Sen1Floods11 hand-labelled chips: Sentinel-2 RGB, water mask, JRC permanent water</div>
<div class="step"><b>2. Tiling</b>{ds['chip_size']}×{ds['chip_size']} chips → {ds['n_tiles_128']:,} tiles of {ds['tile_size']}×{ds['tile_size']}</div>
<div class="step"><b>3. Test sets</b>Pilot (wet / dry), C1/C2 (permanent vs. flood water, flood removed), C3 (dry tiles, 4 prompts)</div>
<div class="step"><b>4. Inference</b>{esc(Q)} and {esc(L)}, 4-bit NF4 on a Colab T4</div>
<div class="step"><b>5. Scoring</b>% Yes, persistence, McNemar, parent-chip bootstrap 95% CIs</div>
</div>
<h3>One mixed tile through the pipeline</h3>
<div class="stats">{md(v.tile_stats_md(idx[ex]))}</div>
<div class="strip">{strip}</div>
<p class="note">All model answers on this site are {esc(label_lc)}. No model runs here.</p>"""

    pilot = f"""
<h2>Pilot: water detection and persistence</h2>
<p>{pm['n_tiles']:,} tiles from {pm['n_parent_chips']} parent chips, asked a Yes/No (POPE) and a JSON question, first on
the original tile (stage 1), then on the same tile with all water painted over with dry pixels (stage 2). Wet = water
fraction &gt; {pm['wet_threshold_water_fraction'] * 100:g}%; trace tiles are excluded.</p>
<div class="chart" id="chart-pilot" data-chart="pilot" role="img" aria-label="Yes/No metrics with 95% confidence intervals"></div>
<h3>Table III: corrected pilot metrics, value [95% CI] (n tiles)</h3>
{v.html_table(v.pilot_table(d['pilot_metrics']))}
<p class="note">CIs: bootstrap over parent chips ({pm['bootstrap']['n_resamples']:,} resamples, seed {pm['bootstrap']['seed']}).
"degenerate": one value makes up more than {pm['degenerate_share_threshold'] * 100:g}% of a model's answers for that field.</p>
{figure_details('phase2_camouflage_sample.png', 'Figure: stage 2 camouflage examples')}"""

    c1 = f"""
<h2>C1: remove only the flood water</h2>
<p>On mixed tiles (permanent + flood water), only the flood pixels are removed, either by <b>camouflage</b> (randomly
sampled dry pixels) or by <b>LaMa inpainting</b>; permanent water stays. A grounded model should answer the flood
question differently afterwards.</p>
{tile_picker('c1', 'Mixed tile', sd, sd['subsets']['mixed'], sd['c1_answers_html'])}
<h3>Table IV: flood-only removal on mixed tiles (yn_flood)</h3>
<div class="chart" id="chart-c1" data-chart="c1" role="img" aria-label="Persistence and switch-to-Yes with 95% confidence intervals"></div>
{v.html_table(v.c1_table(d['c1_metrics']))}
<p class="note">Persistence: of tiles answered Yes on the original, % still Yes after the edit. Switch-to-Yes: of tiles
answered No, % Yes after. b = Yes → not Yes, c = not Yes → Yes. Exact McNemar treats tiles as independent, so p-values
are optimistic.</p>
{figure_details('lama_c1_examples.png', 'Figure: camouflage vs. LaMa vs. control examples')}"""

    radios = "".join(
        f'<label><input type="radio" name="c2-subset" value="{k}"{" checked" if k == "permanent_only" else ""}> {lbl} ({n[k]})</label>'
        for k, lbl in (("permanent_only", "Permanent-only"), ("strict", "Strict permanent-only"),
                       ("mixed", "Mixed: permanent + flood")))
    c2 = f"""
<h2>C2: does a river count as a flood?</h2>
<p>The JRC layer splits hand-labelled water into <em>permanent</em> (rivers, lakes) and <em>flood-only</em>. Both models
get a water question (<code>yn_water</code>) and a flood question (<code>yn_flood</code>).</p>
<div class="controls"><fieldset class="radios"><legend>Subset</legend>{radios}</fieldset></div>
{tile_picker('c2', 'Tile', sd, sd['subsets']['permanent_only'], sd['c2_answers_html'])}
<h3>Table V: river vs. flood, % answering Yes [95% CI] (n tiles)</h3>
<div class="chart" id="chart-c2" data-chart="c2" role="img" aria-label="Percent answering Yes with 95% confidence intervals"></div>
{v.html_table(v.c2_table(d['c2_metrics']))}
<p><b>Exact McNemar test, mixed tiles, yn_flood, original vs. flood removed</b></p>
{v.html_table(v.c2_mcnemar_table(d['c2_metrics']))}
<p class="note">CIs: bootstrap over parent chips within each group ({b2['n_resamples']:,} resamples, seed {b2['seed']}).
McNemar treats tiles as independent, so p-values are optimistic.</p>
{figure_details('c2_examples.png', 'Figure: C2 examples (RGB, hand label, JRC, flood removed)')}"""

    c3_results = ""
    if d["c3_published"]:
        c3m = d["c3_metrics"]
        c3_results = f"""
<h3>Table VI: accuracy, false flood claims and prompt resilience [95% CI]</h3>
<div class="chart" id="chart-c3" data-chart="c3" role="img" aria-label="False flood claim rate by prompt"></div>
{v.html_table(v.c3_table(c3m))}
<h3>Table VII: exact McNemar tests, neutral vs. biased prompt</h3>
{v.html_table(v.c3_mcnemar_table(c3m))}
{tile_picker('c3', 'Dry tile', sd, sorted(sd['c3_answers_html']), sd['c3_answers_html'])}
<p class="note">Tag: the repo's classifier in score_c3.py (regex, not validated against human labels).</p>"""
    gallery = "".join(f'<figure><img src="assets/{t["tile_id"]}_orig.png" alt="{esc(t["tile_id"])}" loading="lazy">'
                      f'<figcaption title="{esc(t["tile_id"])}">{esc(t["country"])} · {esc(t["tile_id"])}</figcaption></figure>'
                      for t in s3["tiles"])
    import pandas as pd
    c3 = f"""
<h2>C3: prompt-induced flood claims on dry tiles</h2>
<p>Does the wording of the question make a model report a flood that is not there? {s3['n_tiles']} genuinely dry tiles
(water = 0%, no data ≤ {s3['max_nodata_fraction'] * 100:g}%, at most {s3['max_tiles_per_parent']} per parent chip,
{s3['n_parents']} parent chips, seed {s3['seed']}) are each shown with four prompts, from neutral to leading. Any flood
claim on these tiles is a false alarm.</p>
<p><b>Prompts</b> (<code>{{country}}</code> is the tile's country)</p>
{v.html_table(pd.DataFrame([{"Prompt id": k, "Prompt": p} for k, p in s3["prompts_template"].items()]))}
{c3_results}
<h3>The {s3['n_tiles']} dry tiles</h3>
<div class="gallery">{gallery}</div>"""

    methods = f'<div class="md">{md(v.methods_markdown(d))}</div>'

    panels = [("overview", "Overview", overview), ("pilot", "Pilot", pilot), ("c1", "C1 Flood-only removal", c1),
              ("c2", "C2 River vs. flood", c2), ("c3", "C3 Prompt experiment", c3),
              ("methods", "Methods &amp; limitations", methods)]
    nav = "".join(f'<button type="button" role="tab" id="tab-{pid}" data-tab="{pid}" aria-controls="{pid}" '
                  f'aria-selected="{"true" if i == 0 else "false"}">{label}</button>' for i, (pid, label, _) in enumerate(panels))
    body = "".join(f'<section role="tabpanel" id="{pid}" aria-labelledby="tab-{pid}"{"" if i == 0 else " hidden"}>{content}</section>'
                   for i, (pid, _, content) in enumerate(panels))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VLM flood hallucination: Qwen vs. LLaVA on Sen1Floods11</title>
<meta name="description" content="Interactive results: hallucination of Qwen2.5-VL-7B and LLaVA-1.5-7B on Sen1Floods11 flood tiles.">
<link rel="stylesheet" href="style.css?v={version}">
<noscript><style>section[role="tabpanel"][hidden]{{display:block}} nav.tabs, .controls{{display:none}}</style></noscript>
<script>window.SITE_VERSION = "{version}";</script>
</head>
<body>
<div class="wrap">
<h1>{esc(cfg.TITLE)}</h1>
<nav class="tabs" role="tablist" aria-label="Sections">{nav}</nav>
{body}
<footer class="note">{esc(cfg.ANSWER_LABEL)}. Built from the results files in
<a href="{cfg.GITHUB_URL}">{esc(cfg.GITHUB_URL.split('github.com/')[1])}</a>.</footer>
</div>
<script src="site.js?v={version}"></script>
<script defer src="vendor/plotly.min.js?v={version}"></script>
</body>
</html>
"""


SPACE_README = """---
title: VLM Flood Hallucination
emoji: 🌊
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
license: mit
pinned: false
short_description: Qwen2.5-VL vs. LLaVA-1.5 on Sen1Floods11 flood tiles
---

# {title}

Interactive results: recorded outputs from our experiments (Google Colab T4, 4-bit NF4, greedy decoding) and
the metrics computed from them. No model runs in this Space.

Authors: {authors}. Mentor: {mentor}. {affiliation}.

Code, raw answers and scoring scripts: {github}

This site is generated by `scripts/build_static_site.py` in that repository and deployed automatically;
edit it there, not here.
"""


def build(out):
    d = v.load_all()
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / "vendor").mkdir()
    sd = build_site_data(d)
    sd_json = json.dumps(sd, ensure_ascii=False, separators=(",", ":"))
    js = (cfg.DEMO_DIR / "static" / "site.js").read_text(encoding="utf-8")
    css = (cfg.DEMO_DIR / "static" / "style.css").read_text(encoding="utf-8")
    version = hashlib.sha256((sd_json + js + css).encode("utf-8")).hexdigest()[:10]  # cache-busting query string
    (out / "index.html").write_text(build_html(d, sd, version), encoding="utf-8", newline="\n")
    (out / "data" / "site.json").write_text(sd_json, encoding="utf-8")
    for f in ("style.css", "site.js"):
        shutil.copyfile(cfg.DEMO_DIR / "static" / f, out / f)
    shutil.copyfile(Path(plotly.__file__).parent / "package_data" / "plotly.min.js", out / "vendor" / "plotly.min.js")
    shutil.copytree(cfg.ASSETS_DIR, out / "assets", ignore=shutil.ignore_patterns("index.json"))
    shutil.copytree(cfg.FIGURES_DIR, out / "figures")
    (out / "README.md").write_text(SPACE_README.format(
        title=cfg.TITLE, authors=", ".join(cfg.AUTHORS), mentor=cfg.MENTOR, affiliation=cfg.AFFILIATION,
        github=cfg.GITHUB_URL), encoding="utf-8", newline="\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(f"[build_static_site] wrote {out} ({size:.1f} MB); C3 results published: {d['c3_published']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "site"))
    build(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
