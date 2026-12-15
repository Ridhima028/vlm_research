# C1: Flood-only removal on 150 mixed tiles (camouflage vs. LaMa)

Generated from `results/c2_lama/metrics.json` (C1 run, 1,050 jobs per model). Prompt: `yn_flood`, greedy decoding, 5 new tokens.
Note: this is a new run, so Qwen's original Yes rate is 25.3% here (23.3% in the C2 run).

| Model | Edit | Pairs | Yes % (orig) | Yes % (edit) | Persistence [95% CI] | Switch-to-Yes | b / c | McNemar p |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-VL-7B | Camouflage (sampled dry pixels) | 150 | 25.3% | 29.3% | 57.9% [42.4, 73.7] (22/38) | 19.6% (22/112) | 16 / 22 | 0.418 |
| Qwen2.5-VL-7B | LaMa inpainting | 150 | 25.3% | 22.7% | 60.5% [44.7, 76.9] (23/38) | 9.8% (11/112) | 15 / 11 | 0.557 |
| Qwen2.5-VL-7B | Area-matched control | 6 | 0.0% | 0.0% | n/a | 0.0% (0/6) | 0 / 0 | 1.000 |
| LLaVA-1.5-7B | Camouflage (sampled dry pixels) | 150 | 40.7% | 30.7% | 65.6% [52.4, 78.0] (40/61) | 6.7% (6/89) | 21 / 6 | 0.006 |
| LLaVA-1.5-7B | LaMa inpainting | 150 | 40.7% | 37.3% | 72.1% [59.3, 83.1] (44/61) | 13.5% (12/89) | 17 / 12 | 0.458 |
| LLaVA-1.5-7B | Area-matched control | 6 | 33.3% | 33.3% | 100.0% [100.0, 100.0] (2/2) | 0.0% (0/4) | 0 / 0 | 1.000 |

CIs: bootstrap over parent chips (2,000 resamples, seed 42). Exact McNemar treats tiles as independent, so p-values are optimistic.
The area-matched control was possible on only 6 tiles.
