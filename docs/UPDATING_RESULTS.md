# Updating the results shown in the live demo

The demo (`demo/`) is built from `results/` by `scripts/build_demo.py`, rendered as a static site
by `scripts/build_static_site.py` (into `site/`, not committed) and deployed to the free Static
Space https://huggingface.co/spaces/ridhi02/vlm-flood-hallucination by GitHub Actions (`.github/workflows/deploy_space.yml`) on every push to `main`
that touches `results/`, `demo/` or `scripts/`. The build and the tests must pass before anything
is deployed. Every number on the site is read from the files below, never typed in by hand.

| Tab | Source files |
| :--- | :--- |
| Pilot | `results/pilot_v1/metrics_corrected.json` (from `results/model_result/*.jsonl` via `eval_metrics.py`) |
| C1 Flood-only removal | `results/c2_lama/metrics.json`, `results/c2_lama/{qwen,llava}_lama.jsonl`, `*_run_info.json` |
| C2 River vs. flood | `results/c2/c2_metrics.json`, `results/c2/{qwen,llava}.jsonl` |
| C3 Prompt experiment | `results/c3/c3_metrics.json`, `results/c3/{qwen,llava}.jsonl`, `results/c3/{qwen,llava}_run_info.json` |

## One-time setup (local)

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use .venv/bin/activate elsewhere
pip install -r scripts/requirements-build.txt
```

Re-scoring C1, C2 or C3 needs `data/` (built by `download_data.py`, `oversample_data.py`,
`build_c2.py`, `generate_lama_c2.py`, `build_c3.py`; see the main README). CI has no `data/`.

## Adding or replacing results

1. **Put the new files in `results/`**, with the same names as above. For a new Colab run copy both
   `<model>.jsonl` and `<model>_run_info.json` from Drive.
2. **Build locally:**
   ```bash
   python scripts/build_demo.py
   ```
   If a jsonl file changed after its metrics file, the matching scorer (`eval_metrics.py`,
   `score_c2.py`, `score_c2_extended.py`, `score_c3.py`) is re-run automatically and the metrics in
   `results/` are rewritten. Anything missing stops the build with an error.
3. **Test:** `python -m pytest tests/ -q` (checks every displayed number against `results/`).
4. **Look at it:** `python scripts/build_static_site.py`, then `python -m http.server 8000 -d site`
   and open http://127.0.0.1:8000 (or run the Gradio version: `python demo/app.py`).
5. **Commit and push** the changed `results/` files together with the updated `demo/data/`:
   ```bash
   git add results/ demo/ && git commit -m "Update C3 results" && git push
   ```
   The workflow rebuilds, tests and deploys. Check progress under the repo's **Actions** tab.

If CI fails with "metrics ... older than ... re-scoring needs data/": you pushed new jsonl files
without the re-scored metrics. Run step 2 locally and push the updated metrics.

## C3: when do results appear on the site?

The C3 tab shows only the experiment setup until `build_demo.py` accepts the C3 outputs. They are
accepted only if all of these hold (see `check_c3_validity` in `scripts/build_demo.py`):

- `results/c3/qwen_run_info.json` and `results/c3/llava_run_info.json` exist, record the run date (`date_utc`) and match the
  `model_id` in the jsonl (`notebooks/run_c3.ipynb` writes them);
- each model has more than 50 distinct free-text answers (free / lead / hint);
- the two models' answers are not identical.

When they pass, the build re-scores with `score_c3.py` and the C3 tab gains Tables VI and VII, a
chart and per-tile answers for all four prompts. If they fail, the build log lists the reasons
(`C3: results NOT published ...`). `score_c3.py` never generates answers: it stops with an error
when the jsonl files are missing.

## Tile images

Images in `demo/assets/` come from `data/`. Re-export them only if the tile sets change:

```bash
python scripts/build_demo.py --export-assets
```

## Manual deploy (without GitHub Actions)

```bash
hf auth login                      # paste a write token when asked; never commit it
python scripts/build_demo.py && python -m pytest tests/ -q && python scripts/build_static_site.py
python scripts/deploy_space.py     # uploads site/ to the Space in demo/config.py
```
