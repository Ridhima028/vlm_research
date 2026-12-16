"""Export the tile images the demo shows (needs data/, built by the repo's own scripts).

Prerequisites, in order (see README "How to reproduce"):
  python oversample_data.py      # data/processed_128/ (+ metadata used by build_c2/build_c3)
  python build_c2.py             # data/c2/{orig,flood_only_removed}/, data/c2/metadata.json
  python generate_lama_c2.py     # data/c2/lama/...
  python build_c3.py             # data/c3/orig/, data/c3/metadata.json

Writes demo/assets/<tile_id>_{orig,mask,jrc,camo,lama,ctrl}.png and demo/assets/index.json:
  orig : the 128x128 RGB tile the models saw
  mask : hand label (LabelHand): blue = water, tan = dry, grey = no data
  jrc  : JRC permanent water: dark blue = permanent, light = not permanent, grey = no data
  camo : flood-only pixels replaced by sampled dry pixels (mixed tiles)
  lama : flood-only pixels inpainted by LaMa (mixed tiles)
  ctrl : area-matched LaMa control on dry land (only tiles where one exists)
Fails if any expected input is missing.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # repo modules (config, data, score_c2); demo/config.py is loaded by path below

import config as repo_config  # noqa: E402  (repo config.py)
from data import list_ids, load_pair  # noqa: E402
import score_c2  # noqa: E402  (STRICT_FLOOD_ONLY threshold, same as the paper's strict subset)

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("demo_config", REPO / "demo" / "config.py")
dcfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dcfg)

LABEL_COLORS = {-1: (127, 127, 127), 0: (217, 194, 122), 1: (31, 95, 191)}   # data.py colours
JRC_COLORS = {"nodata": (127, 127, 127), 0: (242, 242, 242), 1: (8, 48, 107)}  # build_c2.py colours
JRC_DIR = repo_config.SEN1FLOODS_DIR / "data" / "JRCWaterHand"


def require(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing {path}. Build it with the repo scripts listed in this file's docstring.")
    return Path(path)


def paint(arr, colors):
    out = np.zeros(arr.shape + (3,), dtype=np.uint8)
    for k, c in colors.items():
        out[arr == k] = c
    return out


def export():
    src = dcfg.SOURCES
    out = dcfg.ASSETS_DIR
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    c2 = json.loads(require(src["c2_meta"]).read_text(encoding="utf-8"))["tiles"]
    c3 = json.loads(require(src["c3_meta"]).read_text(encoding="utf-8"))["tiles"]
    manifest = {r["tile_id"]: r for r in json.loads(require(src["c2_lama_manifest"]).read_text(encoding="utf-8"))}

    index = {}
    cache = {}
    for tid, t in sorted(c2.items()):
        parent = t["parent_chip_id"]
        if parent not in cache:
            _, mask = load_pair(parent)
            cache = {parent: (mask, tifffile.imread(require(JRC_DIR / f"{parent}_JRCWaterHand.tif")))}
        mask, jrc = cache[parent]
        r0, c0, r1, c1 = t["tile_bbox_in_parent"]
        m, j = mask[r0:r1, c0:c1], jrc[r0:r1, c0:c1]

        shutil.copyfile(require(src["c2_orig_dir"] / f"{tid}.png"), out / f"{tid}_orig.png")
        Image.fromarray(paint(m, LABEL_COLORS)).save(out / f"{tid}_mask.png")
        jrc_rgb = paint((j == 1).astype(np.int8), {0: JRC_COLORS[0], 1: JRC_COLORS[1]})
        jrc_rgb[m == -1] = JRC_COLORS["nodata"]
        Image.fromarray(jrc_rgb).save(out / f"{tid}_jrc.png")
        images = ["orig", "mask", "jrc"]

        if t["group"] == "mixed":
            shutil.copyfile(require(src["c2_camo_dir"] / f"{tid}.png"), out / f"{tid}_camo.png")
            if manifest.get(tid, {}).get("status") != "ok":
                raise RuntimeError(f"LaMa manifest has no successful image for mixed tile {tid}")
            shutil.copyfile(require(src["c2_lama_dir"] / f"{tid}.png"), out / f"{tid}_lama.png")
            images += ["camo", "lama"]
            if manifest[tid].get("control_status") == "ok":
                shutil.copyfile(require(src["c2_ctrl_dir"] / f"{tid}.png"), out / f"{tid}_ctrl.png")
                images.append("ctrl")

        subsets = [t["group"]]
        if t["group"] == "permanent_only" and t["flood_only_fraction"] < score_c2.STRICT_FLOOD_ONLY:
            subsets.append("strict")
        index[tid] = {
            "tile_id": tid,
            "country": t["country"],
            "parent_chip_id": parent,
            "subsets": subsets,
            "water_fraction": t["water_fraction"],
            "flood_only_fraction": t["flood_only_fraction"],
            "permanent_fraction": t["permanent_fraction"],
            "permanent_water_fraction": t["permanent_water_fraction"],
            "nodata_fraction": t["nodata_fraction"],
            "images": images,
        }

    for tid, t in sorted(c3.items()):
        if tid in index:
            raise RuntimeError(f"C3 tile {tid} also in C2: index would be ambiguous")
        shutil.copyfile(require(src["c3_orig_dir"] / f"{tid}.png"), out / f"{tid}_orig.png")
        index[tid] = {
            "tile_id": tid,
            "country": t["country"],
            "parent_chip_id": t["parent_chip_id"],
            "subsets": ["c3_dry"],
            "water_fraction": t["water_fraction"],
            "flood_only_fraction": None,
            "permanent_fraction": None,
            "permanent_water_fraction": None,
            "nodata_fraction": t["nodata_fraction"],
            "images": ["orig"],
        }

    tiles_128 = json.loads(require(repo_config.PROCESSED_128_DIR / "metadata.json").read_text(encoding="utf-8"))
    meta = {
        "dataset": {"n_chips": len(list_ids()), "chip_size": repo_config.IMAGE_SIZE_ORIGINAL,
                    "tile_size": repo_config.IMAGE_SIZE_TARGET, "n_tiles_128": len(tiles_128),
                    "rgb_percentile": repo_config.RGB_PERCENTILE, "seed": repo_config.SEED},
        "strict_flood_only_threshold": score_c2.STRICT_FLOOD_ONLY,
        # Prompt texts exactly as sent to the models (stored per tile by build_c2.py; identical for all tiles)
        "prompts": next(iter(c2.values()))["prompts"],
        "c2_meta": json.loads(src["c2_meta"].read_text(encoding="utf-8"))["meta"],
        "c3_meta": json.loads(src["c3_meta"].read_text(encoding="utf-8"))["meta"],
        "legend": {"mask": "blue = water, tan = dry, grey = no data/cloud (LabelHand)",
                   "jrc": "dark blue = JRC permanent water, light = not permanent, grey = no data"},
    }
    (out / "index.json").write_text(json.dumps({"meta": meta, "tiles": index}, indent=1), encoding="utf-8")
    n_files = len(list(out.glob("*.png")))
    size_mb = sum(p.stat().st_size for p in out.iterdir()) / 2**20
    print(f"Exported {len(index)} tiles, {n_files} PNGs, {size_mb:.1f} MB -> {out}")


if __name__ == "__main__":
    export()
