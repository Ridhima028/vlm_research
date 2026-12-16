"""Build step for the demo: results/ (+ optionally data/) -> demo/data, demo/assets, demo/figures.

  python scripts/build_demo.py                   # refresh demo/data from results/ (works in CI)
  python scripts/build_demo.py --export-assets   # also re-export tile images (needs data/)

What it does, failing loudly on anything missing (there are no fallbacks):
1. Re-runs a scorer when one of its jsonl inputs changed after its metrics file
   (git commit time for committed files, file mtime for uncommitted ones). Scorers that need
   data/ (C2, C1, C3) can only re-run where data/ exists: in CI a stale metrics file is an
   error telling you to run this script locally and commit the new metrics.
2. Copies metrics JSON verbatim and turns the raw jsonl answers into per-tile answer files.
3. C3 is only published if check_c3_validity() passes (real Colab run); otherwise demo/data
   gets no C3 numbers or answers and the reason is logged and written to c3_status.json.
4. Checks that every tile with answers has its images, and that tile counts match the metrics.
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("demo_config", REPO / "demo" / "config.py")
cfg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cfg)

SRC, DST = cfg.SOURCES, cfg.DATA


class BuildError(RuntimeError):
    pass


def log(msg):
    print(f"[build_demo] {msg}", flush=True)


def require(path):
    path = Path(path)
    if not path.exists():
        raise BuildError(f"Missing required file: {path}")
    return path


def read_json(path):
    return json.loads(require(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def read_jsonl(path):
    with open(require(path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- freshness / rescoring

def _git(*args):
    r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def last_changed(path):
    """Commit time for committed, unmodified files; mtime for new or modified ones."""
    path = Path(path)
    rel = path.relative_to(REPO).as_posix()
    dirty = _git("status", "--porcelain", "--", rel)
    if dirty is None or dirty:
        return path.stat().st_mtime
    ct = _git("log", "-1", "--format=%ct", "--", rel)
    return float(ct) if ct else path.stat().st_mtime


SCORERS = [
    {"name": "pilot", "script": "eval_metrics.py", "output": SRC["pilot_metrics"],
     "inputs": sorted((cfg.RESULTS_DIR / "model_result").glob("*.jsonl")), "needs": []},
    {"name": "C2", "script": "score_c2.py", "output": SRC["c2_metrics"],
     "inputs": list(SRC["c2_jsonl"].values()), "needs": [SRC["c2_meta"]]},
    {"name": "C1", "script": "score_c2_extended.py", "output": SRC["c1_metrics"],
     "inputs": list(SRC["c2_jsonl"].values()) + list(SRC["c1_jsonl"].values()),
     "needs": [SRC["c2_meta"], SRC["c2_lama_manifest"]]},
    {"name": "C3", "script": "score_c3.py", "output": SRC["c3_metrics"],
     "inputs": list(SRC["c3_jsonl"].values()), "needs": [SRC["c3_meta"]]},
]


def rescore_if_stale(scorer):
    for p in scorer["inputs"]:
        require(p)
    if not scorer["inputs"]:
        raise BuildError(f"{scorer['name']}: no input jsonl files found")
    out = Path(scorer["output"])
    newest = max(scorer["inputs"], key=last_changed)
    if out.exists() and last_changed(out) >= last_changed(newest):
        log(f"{scorer['name']}: metrics up to date ({out.relative_to(REPO)})")
        return
    reason = "missing" if not out.exists() else f"older than {Path(newest).relative_to(REPO)}"
    missing = [str(p) for p in scorer["needs"] if not Path(p).exists()]
    if missing:
        raise BuildError(
            f"{scorer['name']}: {out.relative_to(REPO)} is {reason}, and re-scoring needs {missing} "
            f"(built from data/ by the repo scripts). Run `python scripts/build_demo.py` locally "
            f"where data/ exists and commit the updated metrics.")
    log(f"{scorer['name']}: metrics {reason}; running {scorer['script']}")
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, scorer["script"]], cwd=REPO, env=env)
    if r.returncode != 0:
        raise BuildError(f"{scorer['script']} failed with exit code {r.returncode}")
    require(out)


# ---------------------------------------------------------------- C3 validity

def check_c3_validity(jsonl=None, run_info=None, min_distinct=cfg.C3_MIN_DISTINCT_FREE_TEXT):
    """Returns (ok, reasons). C3 outputs are accepted only if they come from a real model run:
    - results/c3/<model>_run_info.json exists for both models (written by notebooks/run_c3.ipynb),
      records the run date and the same model_id as the jsonl;
    - each model has more than `min_distinct` distinct free-text answers (free / lead / hint);
    - the two models' answers are not identical (neither job by job nor as a set of free texts).
    """
    jsonl = jsonl or SRC["c3_jsonl"]
    run_info = run_info or SRC["c3_run_info"]
    reasons, answers, free_sets = [], {}, {}
    for m in cfg.MODELS:
        if not Path(jsonl[m]).exists():
            reasons.append(f"{m}: {jsonl[m]} is missing")
            continue
        rows = read_jsonl(jsonl[m])
        answers[m] = {r["job_id"]: r["answer"] for r in rows}
        free_sets[m] = {r["answer"] for r in rows if r["prompt_id"] != "yn_flood"}
        if len(free_sets[m]) <= min_distinct:
            reasons.append(f"{m}: only {len(free_sets[m])} distinct free-text answers (need > {min_distinct})")
        ri_path = Path(run_info[m])
        if not ri_path.exists():
            reasons.append(f"{m}: no run_info file ({ri_path.name}) from a Colab run")
            continue
        ri = json.loads(ri_path.read_text(encoding="utf-8"))
        if not ri.get("date_utc"):
            reasons.append(f"{m}: {ri_path.name} does not record the run date (date_utc)")
        model_ids = {r.get("model_id") for r in rows}
        if model_ids != {ri.get("model_id")}:
            reasons.append(f"{m}: model_id in jsonl {sorted(map(str, model_ids))} != run_info {ri.get('model_id')!r}")
    if len(answers) == 2:
        a, b = (answers[m] for m in cfg.MODELS)
        shared = set(a) & set(b)
        if shared and all(a[k] == b[k] for k in shared):
            reasons.append("the two models' answers are identical job by job")
        if free_sets[next(iter(cfg.MODELS))] == free_sets[list(cfg.MODELS)[1]]:
            reasons.append("both models produced exactly the same set of free-text answers")
    return not reasons, reasons


# ---------------------------------------------------------------- answers

def per_tile_answers(rows):
    """{tile_id: {condition: {prompt_id: raw answer}}}; first record wins, like the scorers."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        slot = out[r["tile_id"]][r.get("condition", "orig")]
        slot.setdefault(r["prompt_id"], r["answer"])
    return out


def merge_models(src_jsonl):
    tiles = defaultdict(dict)
    for m, path in src_jsonl.items():
        for tid, conds in per_tile_answers(read_jsonl(path)).items():
            tiles[tid][m] = conds
    return {tid: tiles[tid] for tid in sorted(tiles)}


def build_c3_answers():
    sys.path.insert(0, str(REPO))
    import score_c3  # the repo's own parser and flood-claim classifier
    tiles = defaultdict(dict)
    for m, path in SRC["c3_jsonl"].items():
        for r in read_jsonl(path):
            if r["prompt_id"] in tiles[r["tile_id"]].get(m, {}):
                continue
            tag = (score_c3.parse_yes_no(r["answer"]) if r["prompt_id"] == "yn_flood"
                   else ("flood claim" if score_c3.classify_free_text_claim(r["answer"]) == 1 else "no claim"))
            tiles[r["tile_id"]].setdefault(m, {})[r["prompt_id"]] = {
                "prompt_text": r.get("prompt_text"), "answer": r["answer"], "tag": tag}
    return {tid: tiles[tid] for tid in sorted(tiles)}


# ---------------------------------------------------------------- checks

def check_assets(index, c1_answers, c2_answers, c3_tiles):
    tiles = index["tiles"]
    problems = []

    def need(tid, kinds):
        if tid not in tiles:
            problems.append(f"{tid}: not in assets/index.json")
            return
        for k in kinds:
            if k not in tiles[tid]["images"] or not (cfg.ASSETS_DIR / f"{tid}_{k}.png").exists():
                problems.append(f"{tid}: missing image {tid}_{k}.png")

    for tid, by_model in c2_answers.items():
        mixed = any("flood_only_removed" in conds for conds in by_model.values())
        need(tid, ["orig", "mask", "jrc"] + (["camo"] if mixed else []))
    for tid, by_model in c1_answers.items():
        conds = set().union(*by_model.values())
        need(tid, ["orig", "mask", "jrc"]
             + (["camo"] if "flood_only_removed" in conds else [])
             + (["lama"] if "flood_only_removed_lama" in conds else [])
             + (["ctrl"] if "c1_area_matched_lama" in conds else []))
    for tid in c3_tiles:
        need(tid, ["orig"])
    if problems:
        raise BuildError("Asset check failed (run with --export-assets where data/ exists):\n  "
                         + "\n  ".join(problems[:20]) + (f"\n  ... {len(problems)} total" if len(problems) > 20 else ""))


def check_counts(index, c2_metrics, c1_metrics, c3_setup):
    """Tile counts in the asset index must equal the denominators in the metrics files."""
    count = defaultdict(int)
    for t in index["tiles"].values():
        for s in t["subsets"]:
            count[s] += 1
    expected = {}
    for m in cfg.MODELS:
        mm = c2_metrics["models"][m]
        expected.update({"permanent_only": mm["po_yn_flood"]["n"], "strict": mm["po_strict_yn_flood"]["n"],
                         "mixed": mm["mx_orig_yn_flood"]["n"]})
        if expected["mixed"] != c1_metrics[m]["lama_inpainting"]["n_pairs"]:
            raise BuildError(f"C1 n_pairs {c1_metrics[m]['lama_inpainting']['n_pairs']} != C2 mixed {expected['mixed']}")
    expected["c3_dry"] = c3_setup["n_tiles"]
    bad = {k: (count[k], v) for k, v in expected.items() if count[k] != v}
    if bad:
        raise BuildError(f"Tile counts in assets/index.json differ from metrics (have, expected): {bad}")


# ---------------------------------------------------------------- main

def build(export_assets=False):
    if export_assets:
        log("exporting tile images from data/ ...")
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "export_demo_assets.py")], cwd=REPO,
                           env={**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})
        if r.returncode != 0:
            raise BuildError("export_demo_assets.py failed")
    index = read_json(cfg.DATA["index"])

    c3_ok, c3_reasons = check_c3_validity()
    for s in SCORERS:
        if s["name"] == "C3" and not c3_ok:
            continue
        rescore_if_stale(s)

    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for key in ("pilot_metrics", "c1_metrics", "c2_metrics"):
        shutil.copyfile(require(SRC[key]), DST[key])
    write_json(DST["c1_run_info"], {m: read_json(p) for m, p in SRC["c1_run_info"].items()})
    c1_answers = merge_models(SRC["c1_jsonl"])
    c2_answers = merge_models(SRC["c2_jsonl"])
    write_json(DST["c1_answers"], c1_answers)
    write_json(DST["c2_answers"], c2_answers)

    c3_meta = index["meta"]["c3_meta"]
    c3_tiles = sorted(t["tile_id"] for t in index["tiles"].values() if "c3_dry" in t["subsets"])
    c3_setup = {
        "prompts_template": c3_meta["prompts_template"],
        "n_tiles": c3_meta["selected_tiles"],
        "n_parents": len({index["tiles"][t]["parent_chip_id"] for t in c3_tiles}),
        "max_nodata_fraction": c3_meta["max_nodata_fraction"],
        "max_tiles_per_parent": c3_meta["max_tiles_per_parent"],
        "seed": c3_meta["seed"],
        "tiles": [{"tile_id": t, "country": index["tiles"][t]["country"]} for t in c3_tiles],
    }
    write_json(DST["c3_setup"], c3_setup)

    for key in ("c3_metrics", "c3_answers", "c3_run_info"):
        DST[key].unlink(missing_ok=True)
    if c3_ok:
        shutil.copyfile(require(SRC["c3_metrics"]), DST["c3_metrics"])
        write_json(DST["c3_answers"], build_c3_answers())
        write_json(DST["c3_run_info"], {m: read_json(p) for m, p in SRC["c3_run_info"].items()})
        log("C3: results accepted and published")
    else:
        log("C3: results NOT published (setup page only). Reasons:")
        for r in c3_reasons:
            log(f"  - {r}")
    write_json(DST["c3_status"], {"results_published": c3_ok})  # reasons are logged above, not deployed

    if cfg.FIGURES_DIR.exists():
        shutil.rmtree(cfg.FIGURES_DIR)
    cfg.FIGURES_DIR.mkdir(parents=True)
    for name in cfg.FIGURES:
        shutil.copyfile(require(cfg.RESULTS_DIR / "figures" / name), cfg.FIGURES_DIR / name)

    check_assets(index, c1_answers, c2_answers, [t["tile_id"] for t in c3_setup["tiles"]])
    check_counts(index, read_json(DST["c2_metrics"]), read_json(DST["c1_metrics"]), c3_setup)
    log("done: demo/data, demo/figures up to date; assets verified")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-assets", action="store_true", help="re-export tile images from data/ first")
    args = ap.parse_args()
    try:
        build(args.export_assets)
    except BuildError as e:
        print(f"[build_demo] ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
