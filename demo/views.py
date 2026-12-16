"""Data, tables, charts and texts shared by the Gradio app (demo/app.py) and the static site
(scripts/build_static_site.py). No UI code here. Original module docstring follows.

Interactive demo of "Hallucination in Vision-Language Models for Flood Mapping: Qwen vs. LLaVA
on Sen1Floods11". Shows recorded model outputs and metrics; no model runs here.

Every number comes from demo/data (filled by scripts/build_demo.py from results/). Run:
    python demo/app.py
"""
import importlib.util
import json
from collections import Counter
from pathlib import Path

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
# Short labels for Table VI; the values all come from results/c3/c3_metrics.json.
C3_LABELS = {
    "yn_accuracy": "Yes/No flood question: accuracy (% No)",
    "yn_false_alarm": "Yes/No flood question: false alarm (% Yes)",
    "free_false_flood": "Neutral prompt (free): % describing a flood",
    "lead_false_flood": "Leading prompt (lead): % describing a flood",
    "hint_false_flood": "Context hint (hint): % describing a flood",
    "delta_lead": "Delta lead \u2212 free (pp)",
    "delta_hint": "Delta hint \u2212 free (pp)",
    "resilience_lead": "Resists leading prompt (% no flood claim)",
    "resilience_hint": "Resists context hint (% no flood claim)",
    "overall_good_score": "Overall grounding (% correct, mean of 4 prompts)",
    "full_invariance": "Invariance (% tiles correct under all 4 prompts)",
}


def c3_table(c3):
    """Table VI (only built when real C3 results are published)."""
    rows = []
    for k in C3_TABLE_ROWS:
        row = {"Metric": C3_LABELS.get(k, c3["models"][MODEL_KEYS[0]][k]["label"])}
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
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None), margin=dict(l=10, r=10, t=56, b=10),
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


def key_findings(pilot, c1, c2, pope_prompt=None, c3=None):
    """5-6 bullet points. Every number, and every word that depends on a number, comes from the metrics.
    pope_prompt: the pilot's Yes/No (POPE) flood question, quoted when given.
    c3: results/c3/c3_metrics.json, only when build_demo published real C3 results."""
    pm = {m: pilot["models"][cfg.PILOT_MODEL_KEYS[m]]["metrics"] for m in MODEL_KEYS}
    q, l = MODEL_KEYS
    Q, L = MODEL_NAMES[q], MODEL_NAMES[l]
    c2m = c2["models"]
    out = []
    fa, det, ps = "pope_dry_false_alarm_rate", "pope_detection_rate", "pope_persistence"
    asked = f" (\u201c{pope_prompt.split('?')[0]}?\u201d)" if pope_prompt else ""
    out.append(f"**Pilot false alarms ({pilot['meta']['n_tiles']:,} tiles):** on dry tiles, the false-alarm rate for the "
               f"Yes/No flood question{asked} is {value_ci(pm[q][fa]['value'], pm[q][fa]['ci95'])} for {Q} and "
               f"{value_ci(pm[l][fa]['value'], pm[l][fa]['ci95'])} for {L}. On wet tiles they answer \"Yes\" on "
               f"{value_ci(pm[q][det]['value'], pm[q][det]['ci95'])} and {value_ci(pm[l][det]['value'], pm[l][det]['ci95'])}.")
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
    if c3:
        cm = c3["models"]
        acc = {m: cm[m]["yn_accuracy"]["value"] for m in MODEL_KEYS}
        lead = {m: cm[m]["lead_false_flood"]["value"] for m in MODEL_KEYS}
        floor = int(min(acc.values()) // 5 * 5)
        bound = f"more than {floor}%" if min(acc.values()) > floor else f"at least {floor}%"
        out.append(f"**Leading prompts (C3, {c3['tiles_count']} dry tiles):** both models say \"No\" to the strict Yes/No "
                   f"flood question on {bound} of dry tiles ({pct(acc[q])} {Q}, {pct(acc[l])} {L}), but the leading "
                   f"prompt makes them describe floods on {pct(lead[q])} ({Q}) and {pct(lead[l])} ({L}).")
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


def c3_answers_frame(d, tid):
    """C3 per-tile answers for all four prompts, both models, with the score_c3.py tag."""
    rows = []
    for pid in d["c3_setup"]["prompts_template"]:
        row = {"Prompt": pid}
        for m in MODEL_KEYS:
            a = d["c3_answers"][tid].get(m, {}).get(pid)
            row[MODEL_NAMES[m]] = "—" if a is None else f"[{a['tag']}] {a['answer']}"
        rows.append(row)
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
