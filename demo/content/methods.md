## Dataset

- **Sen1Floods11 v1.1**, hand-labelled subset: {n_chips} Sentinel-2 L1C chips of {chip_size}×{chip_size} px (10 m), each with an expert water mask (`LabelHand`: water / dry / no data) and the JRC permanent-water layer (`JRCWaterHand`).
- **RGB:** bands B4/B3/B2, one shared {rgb_percentile}th-percentile stretch per chip (no-data pixels excluded), 8-bit.

## Tiling

- Each chip is cut into a non-overlapping grid of {tile_size}×{tile_size} tiles (no resampling, native 10 m). Tiles that are entirely no-data are dropped, leaving **{n_tiles_128:,} tiles**.
- Fractions (water, permanent, flood-only) are computed over valid pixels (`LabelHand != -1`).

## JRC split (C1, C2)

- `permanent = JRCWaterHand == 1`; `flood_only = (LabelHand == 1) & ~permanent`.
- **permanent_only:** {rule_permanent_only} ({n_permanent_only} tiles). **Strict** subset: flood_only < {strict_pct} of the tile ({n_strict} tiles).
- **mixed:** {rule_mixed} ({n_mixed} tiles).
- Tiles with more than {max_nodata_pct} no-data are skipped; at most {max_per_parent} tiles per parent chip per group; seed {seed}. Excluded after visual check: {excluded}.
- **Flood-only removal (mixed tiles):** only flood_only pixels are edited, permanent water is kept. *Camouflage* replaces them with randomly sampled dry pixels from the same tile; *LaMa* inpaints them. The *area-matched control* inpaints a same-shaped patch on dry land instead (possible on {n_ctrl} tiles).

## Prompts

| Experiment | Prompt id | Prompt |
| :--- | :--- | :--- |
{prompt_rows}

## Inference setup

- Models: **Qwen2.5-VL-7B-Instruct** (`{qwen_model_id}`) and **LLaVA-1.5-7B** (`{llava_model_id}`).
- Hardware and precision (C1 run info): {gpu}, {quantization}.
- Decoding for the Yes/No experiments (C1, C2): greedy (`do_sample=False`), `max_new_tokens={max_new_tokens}`.
- Pilot: Yes/No and JSON prompts on {pilot_n_tiles:,} tiles from {pilot_n_parents} parent chips, original image and water-camouflaged image (`vlm_benchmark_colab.ipynb`, 4-bit NF4, `max_new_tokens=128`, model default generation settings).
- Answers are parsed from the first word (yes / no / other); "other" counts as not-Yes.
- 95% CIs: percentile bootstrap that resamples parent chips ({n_boot:,} resamples, seed {seed}); in C2 parents are resampled within each group.

## Limitations

- **McNemar ignores clustering.** The exact McNemar tests treat tiles as independent, but up to {max_per_parent} tiles share a parent chip, so the p-values are optimistic.
- **Small C2 subsets.** The strict permanent-only subset has only {n_strict} tiles and the permanent-only group {n_permanent_only}; CIs are wide, and {top_country} contributes {top_country_n} of the {n_permanent_only} permanent-only tiles.
- **Permanent-only is "mostly permanent".** {po_trace_n} of {n_permanent_only} permanent-only tiles contain a little flood water ({strict_pct} to {po_max_flood_pct} of the tile).
- **Edit artefacts.** Camouflage leaves visible speckle where large areas are replaced; a model may react to the artefact rather than to the missing water. LaMa reduces this, and the area-matched control was possible on only {n_ctrl} tiles.
- **Separate runs.** C1 is a separate inference run from C2, so Qwen's Yes rate on the original mixed tiles differs ({c1_qwen_orig} in C1 vs. {c2_qwen_orig} in C2).
- **Degenerate pilot JSON.** LLaVA's JSON answers are (almost) constant, so its JSON metrics are flagged as degenerate rather than scored.
- **C3 scoring.** Flood claims in free text are detected by a regex classifier that has not been validated against human labels, and the dry tiles used in C3 can only measure false alarms, not detection.
- **Quantization.** All models ran in 4-bit NF4 on a T4; full-precision models may behave differently.
