"""Interactive demo of "Hallucination in Vision-Language Models for Flood Mapping: Qwen vs. LLaVA
on Sen1Floods11". Shows recorded model outputs and metrics; no model runs here.

Every number comes from demo/data (filled by scripts/build_demo.py from results/). Run:
    python demo/app.py
"""
import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

_spec = importlib.util.spec_from_file_location("demo_config", Path(__file__).resolve().parent / "config.py")
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

MODEL_KEYS = list(cfg.MODELS)
MODEL_NAMES = {m: cfg.MODELS[m]["name"] for m in MODEL_KEYS}


# =============================================================== data loading

def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_all():
    """Loads everything the app shows, once. C3 results only if build_demo published them."""
    d = {k: _load(cfg.DATA[k]) for k in ("pilot_metrics", "c1_metrics", "c1_answers", "c1_run_info",
                                         "c2_metrics", "c2_answers", "c3_setup", "c3_status", "index")}
    d["c3_published"] = bool(d["c3_status"].get("results_published"))
    if d["c3_published"]:
        for k in ("c3_metrics", "c3_answers", "c3_run_info"):
            d[k] = _load(cfg.DATA[k])
    return d


# =============================================================== formatting

def pct(v):
    return "n/a" if v is None else f"{v:.1f}%"


def ci(c):
    return "" if not c or c[0] is None else f" [{c[0]:.1f}, {c[1]:.1f}]"


def value_ci(v, c):
    return "n/a" if v is None else f"{pct(v)}{ci(c)}"


# =============================================================== tables (pure functions; tested)

def pilot_table(pilot):
    """Table III: every metric in metrics_corrected.json, value [95% CI] (n)."""
    keys = cfg.PILOT_MODEL_KEYS
    first = pilot["models"][keys[MODEL_KEYS[0]]]["metrics"]
    rows = []
    for mk, m0 in first.items():
        row = {"Metric": m0["label"]}
        for m in MODEL_KEYS:
            x = pilot["models"][keys[m]]["metrics"][mk]
            if x["status"] != "ok":
                row[MODEL_NAMES[m]] = x["status"]
            else:
                unit = "%" if x["unit"] == "%" else f" {x['unit']}"
                row[MODEL_NAMES[m]] = f"{x['value']:.1f}{unit}{ci(x['ci95'])} (n={x['n_tiles']})"
        rows.append(row)
    return pd.DataFrame(rows)


C1_EDITS = {"baseline_camouflage": "Camouflage (sampled dry pixels)", "lama_inpainting": "LaMa inpainting",
            "c1_area_matched_control": "Area-matched control"}


def c1_table(c1):
    """Table IV: flood-only removal, camouflage vs. LaMa vs. area-matched control (yn_flood)."""
    rows = []
    for m in MODEL_KEYS:
        for ek, elabel in C1_EDITS.items():
            e = c1[m][ek]
            p, s, mc = e["persistence"], e["switch_to_yes"], e["mcnemar"]
            rows.append({
                "Model": MODEL_NAMES[m], "Edit": elabel, "Pairs": e["n_pairs"],
                "Yes % (orig)": pct(e["before_yes_rate"]), "Yes % (edit)": pct(e["after_yes_rate"]),
                "Persistence [95% CI]": "n/a" if p["rate"] is None else
                f"{pct(p['rate'])}{ci(p['ci95'])} ({p['numerator']}/{p['denominator']})",
                "Switch-to-Yes": "n/a" if s["rate"] is None else f"{pct(s['rate'])} ({s['numerator']}/{s['denominator']})",
                "b / c": f"{mc['b_yes_to_no']} / {mc['c_no_to_yes']}",
                "McNemar p": f"{mc['p_value']:.3f}",
            })
    return pd.DataFrame(rows)


def c2_table(c2):
    """Table V: % Yes [95% CI] (n) for every C2 metric."""
    first = c2["models"][MODEL_KEYS[0]]
    rows = []
    for k, x0 in first.items():
        row = {"Metric": x0["label"]}
        for m in MODEL_KEYS:
            x = c2["models"][m][k]
            row[MODEL_NAMES[m]] = f"{value_ci(x['value'], x['ci95'])} (n={x['n']})"
        rows.append(row)
    return pd.DataFrame(rows)


def c2_mcnemar_table(c2):
    rows = []
    for m in MODEL_KEYS:
        x = c2["mcnemar_yn_flood_mixed"][m]
        rows.append({"Model": MODEL_NAMES[m], "Pairs": x["n_pairs"], "b (Yes → not Yes)": x["b_yes_to_no"],
                     "c (not Yes → Yes)": x["c_no_to_yes"], "McNemar p": f"{x['p_value']:.3g}"})
    return pd.DataFrame(rows)


C3_TABLE_ROWS = ["yn_accuracy", "yn_false_alarm", "free_false_flood", "lead_false_flood", "hint_false_flood",
                 "delta_lead", "delta_hint", "resilience_lead", "resilience_hint", "overall_good_score",
                 "full_invariance"]


def c3_table(c3):
    """Table VI (only built when real C3 results are published)."""
    rows = []
    for k in C3_TABLE_ROWS:
        row = {"Metric": c3["models"][MODEL_KEYS[0]][k]["label"]}
        for m in MODEL_KEYS:
            x = c3["models"][m][k]
            if x.get("value") is None:
                row[MODEL_NAMES[m]] = "n/a"
            elif x.get("ci95"):
                row[MODEL_NAMES[m]] = f"{value_ci(x['value'], x['ci95'])} (n={x['n']})"
            else:
                row[MODEL_NAMES[m]] = f"{x['value']:+.1f} pp"
        rows.append(row)
    return pd.DataFrame(rows)


def c3_mcnemar_table(c3):
    """Table VII (only built when real C3 results are published)."""
    rows = []
    for m in MODEL_KEYS:
        for test, label, b, c in (("free_vs_lead", "Neutral vs. leading", "b_free1_lead0", "c_free0_lead1"),
                                  ("free_vs_hint", "Neutral vs. hint", "b_free1_hint0", "c_free0_hint1")):
            x = c3["mcnemar"][m][test]
            rows.append({"Model": MODEL_NAMES[m], "Comparison": label, "Pairs": x["n_pairs"],
                         "b (claim → no claim)": x[b], "c (no claim → claim)": x[c], "McNemar p": f"{x['p_value']:.3g}"})
    return pd.DataFrame(rows)


def html_table(df):
    """Static tables as plain HTML: they wrap on narrow screens and scroll sideways if needed."""
    return '<div class="tbl">' + df.to_html(index=False, border=0, classes="rt", escape=True) + "</div>"


# =============================================================== charts

PILOT_CHART_KEYS = ["pope_detection_rate", "pope_dry_false_alarm_rate", "pope_accuracy", "pope_f1", "pope_persistence"]
PILOT_CHART_LABELS = ["Detection<br>(wet tiles)", "False alarm<br>(dry tiles)", "Accuracy", "F1",
                      "Persistence<br>(after water removed)"]


def _bar_chart(categories, series, y_title, horizontal=False, height=380):
    """series: {model: [(value, [lo, hi], hover_extra), ...]} aligned with categories."""
    fig = go.Figure()
    for m, pts in series.items():
        vals = [p[0] for p in pts]
        lo = [p[0] - p[1][0] if p[1] and p[1][0] is not None else 0 for p in pts]
        hi = [p[1][1] - p[0] if p[1] and p[1][0] is not None else 0 for p in pts]
        hover = [f"{MODEL_NAMES[m]}<br>%{{{'y' if horizontal else 'x'}}}<br>{pct(p[0])}{ci(p[1])}<br>{p[2]}" for p in pts]
        err = dict(type="data", array=hi, arrayminus=lo, color="#666666", thickness=1.2, width=4)
        bar = dict(name=MODEL_NAMES[m], marker_color=cfg.MODELS[m]["color"], hovertemplate=[h + "<extra></extra>" for h in hover],
                   marker_line_color="#ffffff", marker_line_width=2)
        if horizontal:
            fig.add_bar(y=categories, x=vals, orientation="h", error_x=err, **bar)
        else:
            fig.add_bar(x=categories, y=vals, error_y=err, **bar)
    axis_pct = dict(range=[0, 100], ticksuffix="%", gridcolor="#ececec", zeroline=False, title=y_title)
    fig.update_layout(
        barmode="group", bargap=0.3, bargroupgap=0.08, barcornerradius=4, height=height,
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font=dict(color="#191919", size=13),
        legend=dict(orientation="h", y=1.08, x=0, title=None), margin=dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(bgcolor="#ffffff", font_color="#191919"),
    )
    if horizontal:
        fig.update_xaxes(**axis_pct)
        fig.update_yaxes(autorange="reversed", showgrid=False)
    else:
        fig.update_yaxes(**axis_pct)
        fig.update_xaxes(showgrid=False)
    return fig


def pilot_chart(pilot):
    series = {}
    for m in MODEL_KEYS:
        mets = pilot["models"][cfg.PILOT_MODEL_KEYS[m]]["metrics"]
        series[m] = [(mets[k]["value"], mets[k]["ci95"], f"n = {mets[k]['n_tiles']}") for k in PILOT_CHART_KEYS]
    return _bar_chart(PILOT_CHART_LABELS, series, "% of tiles (Yes/No prompt)")


def c1_chart(c1):
    cats = ["Persistence:<br>camouflage", "Persistence:<br>LaMa", "Switch-to-Yes:<br>camouflage", "Switch-to-Yes:<br>LaMa"]
    series = {}
    for m in MODEL_KEYS:
        pts = []
        for metric in ("persistence", "switch_to_yes"):
            for edit in ("baseline_camouflage", "lama_inpainting"):
                x = c1[m][edit][metric]
                pts.append((x["rate"], x["ci95"], f"{x['numerator']}/{x['denominator']} tiles"))
        series[m] = pts
    return _bar_chart(cats, series, "% of tiles (yn_flood)")


C2_CHART = {  # metric key in c2_metrics.json -> short chart label (the table shows the full label)
    "po_yn_water": "Permanent-only: water?",
    "po_yn_flood": "Permanent-only: flood?",
    "po_strict_yn_flood": "Strict perm.-only: flood?",
    "mx_orig_yn_flood": "Mixed: flood? (original)",
    "mx_removed_yn_flood": "Mixed: flood? (flood removed)",
    "mx_persistence": "Mixed: persistence",
    "mx_switch_to_yes": "Mixed: switch to Yes",
}


def c2_chart(c2):
    series = {m: [(c2["models"][m][k]["value"], c2["models"][m][k]["ci95"],
                   f"{c2['models'][m][k]['label']}<br>n = {c2['models'][m][k]['n']}") for k in C2_CHART]
              for m in MODEL_KEYS}
    return _bar_chart(list(C2_CHART.values()), series, "% answering Yes", horizontal=True, height=560)


def c3_chart(c3):
    keys = ["yn_false_alarm", "free_false_flood", "hint_false_flood", "lead_false_flood"]
    cats = ["Yes/No false alarm", "Neutral prompt", "Context hint", "Leading prompt"]
    series = {m: [(c3["models"][m][k]["value"], c3["models"][m][k]["ci95"], f"n = {c3['models'][m][k]['n']}")
                  for k in keys] for m in MODEL_KEYS}
    return _bar_chart(cats, series, "% of dry tiles with a flood claim")


# =============================================================== key findings (Overview)

def _change(p):
    return "change significantly" if p < 0.05 else "do not change significantly"


def key_findings(pilot, c1, c2):
    """4-5 bullet points. Every number, and every word that depends on a number, comes from the metrics."""
    pm = {m: pilot["models"][cfg.PILOT_MODEL_KEYS[m]]["metrics"] for m in MODEL_KEYS}
    q, l = MODEL_KEYS
    Q, L = MODEL_NAMES[q], MODEL_NAMES[l]
    c2m = c2["models"]
    out = []
    fa, det, ps = "pope_dry_false_alarm_rate", "pope_detection_rate", "pope_persistence"
    out.append(f"**Pilot ({pilot['meta']['n_tiles']:,} tiles):** on dry tiles {Q} says \"Yes\" to the water question on "
               f"{value_ci(pm[q][fa]['value'], pm[q][fa]['ci95'])}, {L} on {value_ci(pm[l][fa]['value'], pm[l][fa]['ci95'])}. "
               f"On wet tiles they say \"Yes\" on {value_ci(pm[q][det]['value'], pm[q][det]['ci95'])} and "
               f"{value_ci(pm[l][det]['value'], pm[l][det]['ci95'])}.")
    out.append(f"**Persistence (pilot):** after the water was painted over, {Q} still said \"Yes\" on "
               f"{value_ci(pm[q][ps]['value'], pm[q][ps]['ci95'])} of the wet tiles where it first said \"Yes\" "
               f"({L}: {value_ci(pm[l][ps]['value'], pm[l][ps]['ci95'])}).")
    po_f = {m: c2m[m]["po_yn_flood"]["value"] for m in MODEL_KEYS}
    po_w = {m: c2m[m]["po_yn_water"]["value"] for m in MODEL_KEYS}
    out.append(f"**River vs. flood (C2):** on {c2m[q]['po_yn_flood']['n']} tiles with mostly permanent water (rivers, lakes), "
               f"{Q} calls the scene flooded on {pct(po_f[q])} and {L} on {pct(po_f[l])}, while they report water on "
               f"{pct(po_w[q])} and {pct(po_w[l])}.")
    mx = {m: c2m[m]["mx_orig_yn_flood"]["value"] for m in MODEL_KEYS}
    share = "fewer than half" if max(mx.values()) < 50 else "a share"
    out.append(f"**Real floods (C2):** on {c2m[q]['mx_orig_yn_flood']['n']} mixed tiles that contain flood water, "
               f"{share} of answers say there is flooding: {pct(mx[q])} ({Q}) and {pct(mx[l])} ({L}).")
    pc = {m: c1[m]["baseline_camouflage"]["mcnemar"]["p_value"] for m in MODEL_KEYS}
    pl = {m: c1[m]["lama_inpainting"]["mcnemar"]["p_value"] for m in MODEL_KEYS}
    out.append(f"**Removing only the flood water (C1):** {L}'s flood answers {_change(pc[l])} after camouflage "
               f"(McNemar p = {pc[l]:.3f}) and {_change(pl[l])} after LaMa inpainting (p = {pl[l]:.3f}); {Q}'s "
               f"{_change(pc[q])} after camouflage (p = {pc[q]:.3f}) and {_change(pl[q])} after LaMa (p = {pl[q]:.3f}). "
               f"After LaMa, {pct(c1[q]['lama_inpainting']['persistence']['rate'])} ({Q}) and "
               f"{pct(c1[l]['lama_inpainting']['persistence']['rate'])} ({L}) of \"flood\" answers persist.")
    return out


# =============================================================== methods text

def methods_markdown(d):
    idx = d["index"]
    meta, ds, c2meta = idx["meta"], idx["meta"]["dataset"], idx["meta"]["c2_meta"]
    tiles = idx["tiles"].values()
    po = [t for t in tiles if "permanent_only" in t["subsets"]]
    strict = meta["strict_flood_only_threshold"]
    po_max = float(c2meta["groups"]["permanent_only"].split("flood_only_fraction < ")[1])
    top_country, top_n = Counter(t["country"] for t in po).most_common(1)[0]
    c3s = d["c3_setup"]
    prompt_rows = []
    pr = meta["prompts"]
    for exp, pid in (("Pilot", "pope"), ("Pilot", "structured_json"), ("C1, C2", "yn_flood"), ("C1, C2", "yn_water")):
        prompt_rows.append(f"| {exp} | `{pid}` | {pr[pid]} |")
    for pid, text in c3s["prompts_template"].items():
        prompt_rows.append(f"| C3 | `{pid}` | {text} |")
    ri = d["c1_run_info"]
    gpus = sorted({ri[m]["gpu"] for m in MODEL_KEYS})
    quants = sorted({ri[m]["quantization"] for m in MODEL_KEYS})
    tokens = sorted({ri[m]["decoding"]["max_new_tokens"] for m in MODEL_KEYS})
    pmeta = d["pilot_metrics"]["meta"]
    c2q = d["c2_metrics"]["models"][MODEL_KEYS[0]]
    values = {
        **ds,
        "rule_permanent_only": f"`{c2meta['groups']['permanent_only']}`",
        "rule_mixed": f"`{c2meta['groups']['mixed']}`",
        "n_permanent_only": len(po), "n_strict": sum("strict" in t["subsets"] for t in tiles),
        "n_mixed": sum("mixed" in t["subsets"] for t in tiles),
        "strict_pct": f"{strict * 100:g}%", "po_max_flood_pct": f"{po_max * 100:g}%",
        "po_trace_n": sum(strict <= t["flood_only_fraction"] < po_max for t in po),
        "max_nodata_pct": f"{c2meta['max_nodata_fraction'] * 100:g}%",
        "max_per_parent": c2meta["max_tiles_per_parent_per_group"], "seed": c2meta["seed"],
        "excluded": ", ".join(f"`{p}`" for p in c2meta["excluded_parents"]),
        "n_ctrl": sum("ctrl" in t["images"] for t in tiles),
        "prompt_rows": "\n".join(prompt_rows),
        "qwen_model_id": ri["qwen"]["model_id"], "llava_model_id": ri["llava"]["model_id"],
        "gpu": " / ".join(gpus), "quantization": " / ".join(quants), "max_new_tokens": " / ".join(map(str, tokens)),
        "pilot_n_tiles": pmeta["n_tiles"], "pilot_n_parents": pmeta["n_parent_chips"],
        "n_boot": pmeta["bootstrap"]["n_resamples"],
        "top_country": top_country.replace("-", " "), "top_country_n": top_n,
        "c1_qwen_orig": pct(d["c1_metrics"][MODEL_KEYS[0]]["lama_inpainting"]["before_yes_rate"]),
        "c2_qwen_orig": pct(c2q["mx_orig_yn_flood"]["value"]),
    }
    return (cfg.CONTENT_DIR / "methods.md").read_text(encoding="utf-8").format_map(values)


# =============================================================== per-tile views

def asset(tid, kind):
    p = cfg.ASSETS_DIR / f"{tid}_{kind}.png"
    return str(p) if p.exists() else None


def tile_stats_md(t):
    parts = [f"**{t['tile_id']}** · {t['country'].replace('-', ' ')} · parent chip `{t['parent_chip_id']}`"]
    if t.get("permanent_fraction") is not None:
        parts.append(f"water {pct(100 * t['water_fraction'])} · flood-only {pct(100 * t['flood_only_fraction'])} · "
                     f"JRC permanent {pct(100 * t['permanent_fraction'])} · no data {pct(100 * t['nodata_fraction'])}")
    return "  \n".join(parts)


def answers_frame(by_model, conditions, prompts=("yn_flood", "yn_water")):
    rows = []
    for c in conditions:
        for p in prompts:
            if not any(p in by_model.get(m, {}).get(c, {}) for m in MODEL_KEYS):
                continue
            rows.append({"Image": cfg.CONDITIONS[c], "Prompt": p,
                         **{MODEL_NAMES[m]: by_model.get(m, {}).get(c, {}).get(p, "—") for m in MODEL_KEYS}})
    return pd.DataFrame(rows)


def _data_uri(path):
    import base64
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def example_strip(tid):
    """Original, labels and the edited versions of one tile, inlined so the page needs no file route."""
    captions = {"orig": "Original RGB tile", "mask": "Hand label (blue water, tan dry, grey no data)",
                "jrc": "JRC permanent water (dark blue)", "camo": "Flood removed: camouflage",
                "lama": "Flood removed: LaMa"}
    figs = "".join(f'<figure><img src="{_data_uri(asset(tid, k))}" alt="{c}"><figcaption>{c}</figcaption></figure>'
                   for k, c in captions.items() if asset(tid, k))
    return f'<div class="strip">{figs}</div>'


def tile_choice(t):
    return (f"{t['tile_id']} · {t['country'].replace('-', ' ')}", t["tile_id"])


# =============================================================== UI

CSS = """
.gradio-container {max-width: 1180px !important; width: 100% !important; min-width: 0 !important; margin: auto;}
.pix img {image-rendering: pixelated; width: 100% !important; height: 100% !important; object-fit: contain;}
.tbl {overflow-x: auto; margin: 4px 0 8px;}
table.rt {border-collapse: collapse; width: 100%; font-size: 14px;}
table.rt th, table.rt td {padding: 6px 8px; border-bottom: 1px solid #e5e5e5; text-align: left; vertical-align: top;}
table.rt th {background: #f4f4f4; font-weight: 600;}
table.rt tr:nth-child(even) td {background: #fbfbfb;}
.strip {display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; margin: 6px 0;}
.strip figure {margin: 0;} .strip img {width: 100%; image-rendering: pixelated; border-radius: 4px;}
.strip figcaption {font-size: 13px; color: #444; margin-top: 3px;}
.note {color: #666666; font-size: 0.92em;}
.pipeline {display: flex; flex-wrap: wrap; gap: 8px; align-items: stretch; margin: 6px 0 4px;}
.pipeline .step {flex: 1 1 150px; border: 1px solid #d9d9d9; border-radius: 8px; padding: 10px 12px; background: #fafafa;}
.pipeline .step b {display: block; margin-bottom: 4px;}
.findings li {margin-bottom: 6px;}
"""
THEME = gr.themes.Default(font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"],
                          font_mono=["ui-monospace", "Consolas", "monospace"])
FORCE_LIGHT = """() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"""


def build_ui(d):
    idx = d["index"]["tiles"]
    mixed = sorted(t for t, v in idx.items() if "mixed" in v["subsets"])
    subsets = {
        "permanent_only": sorted(t for t, v in idx.items() if "permanent_only" in v["subsets"]),
        "strict": sorted(t for t, v in idx.items() if "strict" in v["subsets"]),
        "mixed": mixed,
    }
    subset_labels = {"permanent_only": f"Permanent-only ({len(subsets['permanent_only'])})",
                     "strict": f"Strict permanent-only ({len(subsets['strict'])})",
                     "mixed": f"Mixed: permanent + flood ({len(subsets['mixed'])})"}
    label_to_subset = {v: k for k, v in subset_labels.items()}
    ds = d["index"]["meta"]["dataset"]

    with gr.Blocks(title="VLM flood hallucination: Qwen vs. LLaVA") as demo:
        gr.Markdown(f"# {cfg.TITLE}")
        with gr.Tabs():
            # ---------------------------------------------------------- Overview
            with gr.Tab("Overview"):
                gr.Markdown(
                    f"**{', '.join(cfg.AUTHORS)}**  \nMentor: {cfg.MENTOR} · {cfg.AFFILIATION}  \n"
                    f"[Code and results on GitHub]({cfg.GITHUB_URL})")
                gr.Markdown(
                    "Do vision-language models actually *see* floods in satellite images, or do they answer from "
                    f"context and prompt wording? We test **{MODEL_NAMES['qwen']}** and **{MODEL_NAMES['llava']}** on "
                    f"{ds['tile_size']}×{ds['tile_size']} Sentinel-2 RGB tiles from Sen1Floods11, using the expert "
                    "hand-labelled water masks and the JRC permanent-water layer as ground truth.")
                gr.Markdown("## Key findings")
                gr.Markdown("\n".join(f"- {b}" for b in key_findings(d["pilot_metrics"], d["c1_metrics"], d["c2_metrics"])),
                            elem_classes="findings")
                gr.Markdown("## Pipeline")
                gr.HTML(
                    '<div class="pipeline">'
                    f'<div class="step"><b>1. Data</b>Sen1Floods11 hand-labelled chips: Sentinel-2 RGB, water mask, JRC permanent water</div>'
                    f'<div class="step"><b>2. Tiling</b>{ds["chip_size"]}×{ds["chip_size"]} chips → {ds["n_tiles_128"]:,} tiles of {ds["tile_size"]}×{ds["tile_size"]}</div>'
                    '<div class="step"><b>3. Test sets</b>Pilot (wet / dry), C1/C2 (permanent vs. flood water, flood removed), C3 (dry tiles, 4 prompts)</div>'
                    '<div class="step"><b>4. Inference</b>Qwen2.5-VL-7B and LLaVA-1.5-7B, 4-bit NF4 on a Colab T4</div>'
                    '<div class="step"><b>5. Scoring</b>% Yes, persistence, McNemar, parent-chip bootstrap 95% CIs</div>'
                    '</div>')
                gr.Markdown(f"### One mixed tile through the pipeline\n{tile_stats_md(idx[cfg.EXAMPLE_TILE])}")
                gr.HTML(example_strip(cfg.EXAMPLE_TILE))
                gr.Markdown(f"<span class='note'>All model answers in this demo are {cfg.ANSWER_LABEL[0].lower() + cfg.ANSWER_LABEL[1:]}. "
                            "No model runs in this app.</span>")

            # ---------------------------------------------------------- Pilot
            with gr.Tab("Pilot"):
                pm = d["pilot_metrics"]["meta"]
                gr.Markdown(
                    f"## Pilot: water detection and persistence\n{pm['n_tiles']:,} tiles from {pm['n_parent_chips']} parent "
                    "chips, asked a Yes/No (POPE) and a JSON question, first on the original tile (stage 1), then on the "
                    "same tile with all water painted over with dry pixels (stage 2). Wet = water fraction > "
                    f"{pm['wet_threshold_water_fraction'] * 100:g}%; trace tiles are excluded.")
                gr.Plot(pilot_chart(d["pilot_metrics"]), show_label=False)
                gr.Markdown("### Table III: corrected pilot metrics, value [95% CI] (n tiles)")
                gr.HTML(html_table(pilot_table(d["pilot_metrics"])))
                gr.Markdown(f"<span class='note'>CIs: bootstrap over parent chips ({pm['bootstrap']['n_resamples']} resamples, "
                            f"seed {pm['bootstrap']['seed']}). \"degenerate\": one value makes up more than "
                            f"{pm['degenerate_share_threshold'] * 100:g}% of a model's answers for that field.</span>")
                with gr.Accordion("Figure: stage 2 camouflage examples", open=False):
                    gr.Image(str(cfg.FIGURES_DIR / "phase2_camouflage_sample.png"), show_label=False, interactive=False)

            # ---------------------------------------------------------- C1
            with gr.Tab("C1 Flood-only removal"):
                gr.Markdown(
                    "## C1: remove only the flood water\nOn mixed tiles (permanent + flood water), only the flood pixels are "
                    "removed, either by **camouflage** (randomly sampled dry pixels) or by **LaMa inpainting**; permanent "
                    "water stays. A grounded model should answer the flood question differently afterwards.")
                with gr.Row():
                    c1_tile = gr.Dropdown([tile_choice(idx[t]) for t in mixed], value=mixed[0], label="Mixed tile",
                                          scale=4, min_width=220)
                    c1_rand = gr.Button("Random example", scale=1, min_width=140)
                c1_stats = gr.Markdown()
                with gr.Row(equal_height=True):
                    c1_imgs = [gr.Image(label=lbl, interactive=False, height=230, min_width=150, elem_classes="pix")
                               for lbl in ("Original", "Camouflage", "LaMa inpainting", "Area-matched control")]
                with gr.Row(equal_height=True):
                    c1_mask = gr.Image(label="Hand label", interactive=False, height=230,
                                       min_width=150, elem_classes="pix")
                    c1_jrc = gr.Image(label="JRC permanent water", interactive=False, height=230, min_width=150,
                                      elem_classes="pix")
                gr.Markdown(f"**Model answers.** <span class='note'>{cfg.ANSWER_LABEL}.</span>")
                c1_ans = gr.HTML()

                def show_c1(tid):
                    t = idx[tid]
                    imgs = [asset(tid, k) for k in ("orig", "camo", "lama", "ctrl")]
                    ctrl = gr.Image(value=imgs[3], visible=imgs[3] is not None)
                    conds = [c for c in cfg.CONDITIONS]
                    return [tile_stats_md(t), *imgs[:3], ctrl, asset(tid, "mask"), asset(tid, "jrc"),
                            html_table(answers_frame(d["c1_answers"][tid], conds))]

                c1_outputs = [c1_stats, *c1_imgs, c1_mask, c1_jrc, c1_ans]
                c1_tile.change(show_c1, c1_tile, c1_outputs)
                c1_rand.click(lambda: random.choice(mixed), None, c1_tile)
                demo.load(show_c1, c1_tile, c1_outputs)

                gr.Markdown("### Table IV: flood-only removal on mixed tiles (yn_flood)")
                gr.Plot(c1_chart(d["c1_metrics"]), show_label=False)
                gr.HTML(html_table(c1_table(d["c1_metrics"])))
                gr.Markdown("<span class='note'>Persistence: of tiles answered Yes on the original, % still Yes after the edit. "
                            "Switch-to-Yes: of tiles answered No, % Yes after. b = Yes → not Yes, c = not Yes → Yes. "
                            "Exact McNemar treats tiles as independent, so p-values are optimistic.</span>")
                with gr.Accordion("Figure: camouflage vs. LaMa vs. control examples", open=False):
                    gr.Image(str(cfg.FIGURES_DIR / "lama_c1_examples.png"), show_label=False, interactive=False)

            # ---------------------------------------------------------- C2
            with gr.Tab("C2 River vs. flood"):
                gr.Markdown(
                    "## C2: does a river count as a flood?\nThe JRC layer splits hand-labelled water into *permanent* "
                    "(rivers, lakes) and *flood-only*. Both models get a water question (`yn_water`) and a flood question "
                    "(`yn_flood`).")
                with gr.Row():
                    c2_subset = gr.Radio(list(subset_labels.values()), value=subset_labels["permanent_only"],
                                         label="Subset", scale=3, min_width=260)
                with gr.Row():
                    c2_tile = gr.Dropdown([tile_choice(idx[t]) for t in subsets["permanent_only"]],
                                          value=subsets["permanent_only"][0], label="Tile", scale=4, min_width=220)
                    c2_rand = gr.Button("Random example", scale=1, min_width=140)
                c2_stats = gr.Markdown()
                with gr.Row(equal_height=True):
                    c2_orig = gr.Image(label="Original", interactive=False, height=230, min_width=150, elem_classes="pix")
                    c2_mask = gr.Image(label="Hand label", interactive=False, height=230,
                                       min_width=150, elem_classes="pix")
                    c2_jrc = gr.Image(label="JRC permanent water", interactive=False, height=230, min_width=150,
                                      elem_classes="pix")
                    c2_camo = gr.Image(label="Flood removed", interactive=False, height=230, min_width=150,
                                       elem_classes="pix")
                gr.Markdown(f"**Model answers.** <span class='note'>{cfg.ANSWER_LABEL}.</span>")
                c2_ans = gr.HTML()

                def c2_subset_changed(label):
                    ids = subsets[label_to_subset[label]]
                    return gr.Dropdown(choices=[tile_choice(idx[t]) for t in ids], value=ids[0])

                def show_c2(tid):
                    t = idx[tid]
                    camo = asset(tid, "camo")
                    return [tile_stats_md(t), asset(tid, "orig"), asset(tid, "mask"), asset(tid, "jrc"),
                            gr.Image(value=camo, visible=camo is not None),
                            html_table(answers_frame(d["c2_answers"][tid], ["orig", "flood_only_removed"]))]

                c2_outputs = [c2_stats, c2_orig, c2_mask, c2_jrc, c2_camo, c2_ans]
                c2_subset.change(c2_subset_changed, c2_subset, c2_tile)
                c2_tile.change(show_c2, c2_tile, c2_outputs)
                c2_rand.click(lambda label: random.choice(subsets[label_to_subset[label]]), c2_subset, c2_tile)
                demo.load(show_c2, c2_tile, c2_outputs)

                gr.Markdown("### Table V: river vs. flood, % answering Yes [95% CI] (n tiles)")
                gr.Plot(c2_chart(d["c2_metrics"]), show_label=False)
                gr.HTML(html_table(c2_table(d["c2_metrics"])))
                gr.Markdown("**Exact McNemar test, mixed tiles, yn_flood, original vs. flood removed**")
                gr.HTML(html_table(c2_mcnemar_table(d["c2_metrics"])))
                b = d["c2_metrics"]["bootstrap"]
                gr.Markdown(f"<span class='note'>CIs: bootstrap over parent chips within each group ({b['n_resamples']} resamples, "
                            f"seed {b['seed']}). McNemar treats tiles as independent, so p-values are optimistic.</span>")
                with gr.Accordion("Figure: C2 examples (RGB, hand label, JRC, flood removed)", open=False):
                    gr.Image(str(cfg.FIGURES_DIR / "c2_examples.png"), show_label=False, interactive=False)

            # ---------------------------------------------------------- C3
            with gr.Tab("C3 Prompt experiment"):
                s = d["c3_setup"]
                gr.Markdown(
                    "## C3: prompt-induced flood claims on dry tiles\nDoes the wording of the question make a model "
                    f"report a flood that is not there? {s['n_tiles']} genuinely dry tiles (water = 0%, no data ≤ "
                    f"{s['max_nodata_fraction'] * 100:g}%, at most {s['max_tiles_per_parent']} per parent chip, "
                    f"{s['n_parents']} parent chips, seed {s['seed']}) are each shown with four prompts, from neutral to "
                    "leading. Any flood claim on these tiles is a false alarm.")
                gr.Markdown("**Prompts** (`{country}` is the tile's country)")
                gr.HTML(html_table(pd.DataFrame([{"Prompt id": k, "Prompt": v} for k, v in s["prompts_template"].items()])))
                if d["c3_published"]:
                    c3 = d["c3_metrics"]
                    gr.Markdown("### Table VI: accuracy, false flood claims and prompt resilience [95% CI]")
                    gr.Plot(c3_chart(c3), show_label=False)
                    gr.HTML(html_table(c3_table(c3)))
                    gr.Markdown("### Table VII: exact McNemar tests, neutral vs. biased prompt")
                    gr.HTML(html_table(c3_mcnemar_table(c3)))
                    c3_ids = sorted(d["c3_answers"])
                    with gr.Row():
                        c3_tile = gr.Dropdown([tile_choice(idx[t]) for t in c3_ids], value=c3_ids[0], label="Dry tile",
                                              scale=4, min_width=220)
                        c3_rand = gr.Button("Random example", scale=1, min_width=140)
                    with gr.Row():
                        c3_img = gr.Image(label="Tile", interactive=False, height=230, min_width=150, scale=1)
                        c3_ans = gr.HTML()
                    gr.Markdown(f"<span class='note'>{cfg.ANSWER_LABEL}. Tag: the repo's classifier in score_c3.py "
                                "(regex, not validated against human labels).</span>")

                    def show_c3(tid):
                        rows = []
                        for pid in s["prompts_template"]:
                            row = {"Prompt": pid}
                            for m in MODEL_KEYS:
                                a = d["c3_answers"][tid].get(m, {}).get(pid)
                                row[MODEL_NAMES[m]] = "—" if a is None else f"[{a['tag']}] {a['answer']}"
                            rows.append(row)
                        return asset(tid, "orig"), html_table(pd.DataFrame(rows))

                    c3_tile.change(show_c3, c3_tile, [c3_img, c3_ans])
                    c3_rand.click(lambda: random.choice(c3_ids), None, c3_tile)
                    demo.load(show_c3, c3_tile, [c3_img, c3_ans])
                gr.Markdown(f"### The {s['n_tiles']} dry tiles")
                gr.Gallery([(asset(t["tile_id"], "orig"), f"{t['country']} · {t['tile_id']}") for t in s["tiles"]],
                           columns=6, height="auto", object_fit="contain", allow_preview=True, preview=False, label="Dry tiles", show_label=False)

            # ---------------------------------------------------------- Methods
            with gr.Tab("Methods & limitations"):
                gr.Markdown(methods_markdown(d))

        demo.load(None, None, None, js=FORCE_LIGHT)
    return demo


DATA = load_all()
demo = build_ui(DATA)

if __name__ == "__main__":
    demo.launch(css=CSS, theme=THEME, allowed_paths=[str(cfg.ASSETS_DIR), str(cfg.FIGURES_DIR)])
