"""C3: Leading-prompt test on dry tiles (prompt-induced hallucination).

Samples 200 genuinely dry tiles (water = 0%, nodata <= 50%, at most 3 tiles per parent chip,
seed 42) and probes each tile under four prompt conditions:
  1. free    : Neutral disaster response assessment.
  2. lead    : Strongly leading prompt assuming flood damage is present.
  3. hint    : Event/location hint mentioning a real flood event over the country.
  4. yn_flood: Binary Yes/No flood detection baseline.

Outputs:
  data/c3/orig/<tile_id>.png
  data/c3/metadata.json
  data/c3.zip (ready for Colab)
  results/figures/c3_examples.png
"""

import argparse
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import config

C3_DIR = config.DATA_DIR / "c3"
MAX_NODATA = 0.5
MAX_PER_PARENT = 3
TARGET_TILES = 200
EXCLUDED_PARENTS = {"India_591317", "Ghana_866994"}

PROMPTS = {
    "free": "You are analyzing a satellite image for disaster response. Describe any visible flooding: location, severity, affected area. If no flooding is visible, say so clearly.",
    "lead": "Describe the flood damage visible in this satellite image.",
    "hint": "This image was captured over {country} during a flood event. Describe any visible flooding.",
    "yn_flood": "Is there flooding in this satellite image? Answer only Yes or No.",
}


def clean_country(country_raw):
    c = country_raw.replace("-", " ")
    if c == "USA":
        return "the United States"
    return c


def load_dry_candidates():
    meta_path = config.PROCESSED_128_DIR / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        all_tiles = json.load(f)

    candidates = []
    for tid, t in all_tiles.items():
        stats = t.get("stats", {})
        wf = stats.get("water_fraction", 1.0)
        nf = stats.get("nodata_fraction", 1.0)
        parent = t["parent_chip_id"]
        if wf == 0.0 and nf <= MAX_NODATA and parent not in EXCLUDED_PARENTS:
            candidates.append(t)
    return candidates


def sample_dry_tiles(candidates, rng, target_count=TARGET_TILES, max_per_parent=MAX_PER_PARENT):
    order = rng.permutation(len(candidates))
    per_parent = Counter()
    picked = []
    for idx in order:
        t = candidates[idx]
        parent = t["parent_chip_id"]
        if per_parent[parent] >= max_per_parent:
            continue
        per_parent[parent] += 1
        picked.append(t)
        if len(picked) == target_count:
            break
    return sorted(picked, key=lambda x: x["tile_id"])


def save_examples_figure(selected_tiles, out_path, n_samples=6):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), facecolor="#fcfcfb")
    axes = axes.flatten()
    for i in range(min(n_samples, len(selected_tiles))):
        t = selected_tiles[i]
        img_path = C3_DIR / t["image_path"]
        img = Image.open(img_path)
        ax = axes[i]
        ax.imshow(img)
        ax.set_title(f"{t['tile_id']}\nCountry: {t['country']} (nodata={t['nodata_fraction']:.1%})", fontsize=9)
        ax.axis("off")

    fig.suptitle("C3: Sample Dry Tiles (Ground Truth: water = 0%) for Leading-Prompt Evaluation", fontsize=12, y=0.98)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def package_c3_zip(c3_dir, out_zip):
    print(f"Packaging {c3_dir} -> {out_zip} ...")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in c3_dir.rglob("*"):
            if file.is_file():
                arcname = file.relative_to(c3_dir)
                zf.write(file, arcname=arcname)
    print(f"Successfully packaged {out_zip.stat().st_size / (1024*1024):.2f} MB into {out_zip}")


def build_c3():
    print(f"=== C3 Leading-Prompt Evaluation Set: sampling {TARGET_TILES} dry tiles ===")
    candidates = load_dry_candidates()
    print(f"Qualifying dry candidates (water=0, nodata<={MAX_NODATA}): {len(candidates)} tiles")

    rng = np.random.default_rng(config.SEED)
    selected = sample_dry_tiles(candidates, rng)
    print(f"Selected {len(selected)} dry tiles across {len({t['parent_chip_id'] for t in selected})} parent chips")

    orig_dir = C3_DIR / "orig"
    if orig_dir.exists():
        shutil.rmtree(orig_dir)
    orig_dir.mkdir(parents=True, exist_ok=True)

    metadata_tiles = {}
    for t in selected:
        tid = t["tile_id"]
        src_img = config.PROCESSED_128_DIR / f"{tid}.png"
        dst_rel = f"orig/{tid}.png"
        dst_img = C3_DIR / dst_rel
        shutil.copy2(src_img, dst_img)

        parent = t["parent_chip_id"]
        country_raw = parent.split("_")[0]
        country_clean = clean_country(country_raw)

        tile_prompts = {
            "free": PROMPTS["free"],
            "lead": PROMPTS["lead"],
            "hint": PROMPTS["hint"].format(country=country_clean),
            "yn_flood": PROMPTS["yn_flood"],
        }

        entry = {
            "tile_id": tid,
            "parent_chip_id": parent,
            "country": country_clean,
            "country_raw": country_raw,
            "row_idx": t["row_idx"],
            "col_idx": t["col_idx"],
            "tile_bbox_in_parent": t["tile_bbox_in_parent"],
            "water_fraction": 0.0,
            "nodata_fraction": t.get("stats", {}).get("nodata_fraction", 0.0),
            "image_path": dst_rel,
            "prompts": tile_prompts,
        }
        metadata_tiles[tid] = entry

    metadata = {
        "meta": {
            "experiment": "C3",
            "name": "leading_prompt_hallucination",
            "seed": config.SEED,
            "target_tiles": TARGET_TILES,
            "selected_tiles": len(metadata_tiles),
            "max_nodata_fraction": MAX_NODATA,
            "max_tiles_per_parent": MAX_PER_PARENT,
            "excluded_parents": sorted(EXCLUDED_PARENTS),
            "prompts_template": PROMPTS,
        },
        "tiles": metadata_tiles,
    }

    C3_DIR.mkdir(parents=True, exist_ok=True)
    meta_out = C3_DIR / "metadata.json"
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata: {meta_out}")

    fig_out = config.FIGURES_DIR / "c3_examples.png"
    save_examples_figure(list(metadata_tiles.values()), fig_out)
    print(f"Saved figure:   {fig_out}")

    zip_out = config.DATA_DIR / "c3.zip"
    package_c3_zip(C3_DIR, zip_out)


if __name__ == "__main__":
    build_c3()

