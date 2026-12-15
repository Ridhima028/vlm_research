"""Every path and fixed setting used by the demo app and its build step lives here.

The app (demo/app.py) only reads from DATA_DIR, ASSETS_DIR and FIGURES_DIR, which
scripts/build_demo.py fills from the repository's results/ (and, with --export-assets,
from data/). Nothing in this file is a result: all numbers shown come from DATA_DIR.
"""
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent

# --- Folders the app reads (all inside demo/, all deployed to the Space) ---
DATA_DIR = DEMO_DIR / "data"          # metrics + per-tile answers (copied/derived by build_demo.py)
ASSETS_DIR = DEMO_DIR / "assets"      # 128x128 tile PNGs: <tile_id>_{orig,mask,jrc,camo,lama,ctrl}.png
FIGURES_DIR = DEMO_DIR / "figures"    # figures copied from results/figures/
CONTENT_DIR = DEMO_DIR / "content"    # prose (markdown) for the Overview and Methods tabs

# --- Files in DATA_DIR ---
DATA = {
    "pilot_metrics": DATA_DIR / "pilot_metrics.json",
    "c1_metrics": DATA_DIR / "c1_metrics.json",
    "c1_answers": DATA_DIR / "c1_answers.json",
    "c1_run_info": DATA_DIR / "c1_run_info.json",
    "c2_metrics": DATA_DIR / "c2_metrics.json",
    "c2_answers": DATA_DIR / "c2_answers.json",
    "c3_setup": DATA_DIR / "c3_setup.json",
    "c3_status": DATA_DIR / "c3_status.json",
    # Only present when results/c3 passes the validity check in build_demo.py:
    "c3_metrics": DATA_DIR / "c3_metrics.json",
    "c3_answers": DATA_DIR / "c3_answers.json",
    "c3_run_info": DATA_DIR / "c3_run_info.json",
    "index": ASSETS_DIR / "index.json",
}

# --- Sources in the repository (used only by scripts/build_demo.py) ---
RESULTS_DIR = REPO_ROOT / "results"
REPO_DATA_DIR = REPO_ROOT / "data"
SOURCES = {
    "pilot_metrics": RESULTS_DIR / "pilot_v1" / "metrics_corrected.json",
    "c1_metrics": RESULTS_DIR / "c2_lama" / "metrics.json",
    "c1_jsonl": {"qwen": RESULTS_DIR / "c2_lama" / "qwen_lama.jsonl",
                 "llava": RESULTS_DIR / "c2_lama" / "llava_lama.jsonl"},
    "c1_run_info": {"qwen": RESULTS_DIR / "c2_lama" / "qwen_run_info.json",
                    "llava": RESULTS_DIR / "c2_lama" / "llava_run_info.json"},
    "c2_metrics": RESULTS_DIR / "c2" / "c2_metrics.json",
    "c2_jsonl": {"qwen": RESULTS_DIR / "c2" / "qwen.jsonl",
                 "llava": RESULTS_DIR / "c2" / "llava.jsonl"},
    "c3_metrics": RESULTS_DIR / "c3" / "c3_metrics.json",
    "c3_jsonl": {"qwen": RESULTS_DIR / "c3" / "qwen.jsonl",
                 "llava": RESULTS_DIR / "c3" / "llava.jsonl"},
    "c3_run_info": {"qwen": RESULTS_DIR / "c3" / "qwen_run_info.json",
                    "llava": RESULTS_DIR / "c3" / "llava_run_info.json"},
    # Built from data/ by the repo's own scripts (build_c2.py, build_c3.py, generate_lama_c2.py):
    "c2_meta": REPO_DATA_DIR / "c2" / "metadata.json",
    "c2_orig_dir": REPO_DATA_DIR / "c2" / "orig",
    "c2_camo_dir": REPO_DATA_DIR / "c2" / "flood_only_removed",
    "c2_lama_dir": REPO_DATA_DIR / "c2" / "lama" / "flood_only_removed_lama",
    "c2_ctrl_dir": REPO_DATA_DIR / "c2" / "lama" / "c1_area_matched_lama",
    "c2_lama_manifest": REPO_DATA_DIR / "c2" / "lama" / "manifest.json",
    "c3_meta": REPO_DATA_DIR / "c3" / "metadata.json",
    "c3_orig_dir": REPO_DATA_DIR / "c3" / "orig",
}
# Figures copied from results/figures/ into FIGURES_DIR.
FIGURES = ["phase2_camouflage_sample.png",
           "c2_examples.png", "lama_c1_examples.png"]

# Mixed tile shown on the Overview tab (permanent river plus flood water; camouflage speckle is visible).
EXAMPLE_TILE = "Bolivia_129334_r1_c0"

# --- Validity rules for C3 results (see build_demo.check_c3_validity) ---
C3_MIN_DISTINCT_FREE_TEXT = 50   # per model, over the free / lead / hint answers

# --- Hugging Face Space (owner/name), used by scripts/deploy_space.py ---
HF_SPACE_ID = "Ridhima028/vlm-flood-hallucination"

# --- Labels ---
TITLE = "Hallucination in Vision-Language Models for Flood Mapping: Qwen vs. LLaVA on Sen1Floods11"
AUTHORS = ["Ridhima Goyal", "Praveer Singh", "Sanskriti Agrawal", "Samriddhi Sahu", "Raamanjal Singh Gangwar"]
MENTOR = "Nikhil"
AFFILIATION = "CSE (AI), KIET"
GITHUB_URL = "https://github.com/Ridhima028/vlm_research"
ANSWER_LABEL = "Recorded outputs from our experiments (Colab T4, 4-bit NF4, greedy decoding)"

MODELS = {  # key used in results files -> display name, chart colour (validated categorical slots 1-2)
    "qwen": {"name": "Qwen2.5-VL-7B", "color": "#257de0"},
    "llava": {"name": "LLaVA-1.5-7B", "color": "#f47230"},
}
PILOT_MODEL_KEYS = {"qwen": "qwen2_5_vl_7b", "llava": "llava_1_5_7b"}  # keys in metrics_corrected.json

CONDITIONS = {  # condition id in the jsonl -> label
    "orig": "Original",
    "flood_only_removed": "Camouflage (sampled dry pixels)",
    "flood_only_removed_lama": "LaMa inpainting",
    "c1_area_matched_lama": "Area-matched control (LaMa on dry land)",
}
PROMPT_LABELS = {"yn_flood": "yn_flood", "yn_water": "yn_water"}
