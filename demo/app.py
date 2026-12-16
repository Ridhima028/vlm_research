"""Interactive demo of "Hallucination in Vision-Language Models for Flood Mapping: Qwen vs. LLaVA
on Sen1Floods11" (Gradio version, for local use; the public site is the static build of the same
views, see scripts/build_static_site.py). Shows recorded model outputs; no model runs here.

    python demo/app.py
"""
import importlib.util
import random
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

_spec = importlib.util.spec_from_file_location("demo_views", Path(__file__).resolve().parent / "views.py")
views = importlib.util.module_from_spec(_spec)
sys.modules["demo_views"] = views
_spec.loader.exec_module(views)
from demo_views import *  # noqa: E402,F401,F403  (tables, charts, texts, cfg, load_all, ...)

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
                gr.Markdown("\n".join(f"- {b}" for b in key_findings(d["pilot_metrics"], d["c1_metrics"], d["c2_metrics"], d["index"]["meta"]["prompts"]["pope"],
                                              d["c3_metrics"] if d["c3_published"] else None)),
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
                        return asset(tid, "orig"), html_table(c3_answers_frame(d, tid))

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
