# Demo: Hallucination in VLMs for Flood Mapping (Qwen vs. LLaVA on Sen1Floods11)

Public site: https://huggingface.co/spaces/ridhi02/vlm-flood-hallucination (a free static Space).

| Path | What it is |
| :--- | :--- |
| `views.py` | All tables, charts, key findings and methods text, built from `data/`. Shared by both front ends and covered by `tests/test_demo_numbers.py`. |
| `config.py` | Every path, label and setting (Space id, models, example tile). |
| `data/`, `assets/`, `figures/` | Filled by `scripts/build_demo.py` from `results/` (and, with `--export-assets`, from `data/`). |
| `content/methods.md` | Methods & limitations text; its numbers are placeholders filled from `data/`. |
| `static/` | CSS and JavaScript of the public static site (`scripts/build_static_site.py` writes `site/`). |
| `app.py` | The same views as a Gradio app, for local use: `python demo/app.py`. |

All model answers are recorded outputs from our experiments (Google Colab T4, 4-bit NF4, greedy
decoding); no model runs in the demo. See `docs/UPDATING_RESULTS.md` to add new results.
