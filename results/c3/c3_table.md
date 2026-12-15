# C3 Leading-Prompt Evaluation: Good Score, Accuracy & Hallucination Breakdown

**Test Set:** 200 genuinely dry tiles (`water = 0%`, `nodata <= 50%`) sampled across 140 unique parent chips (seed 42).
**Statistical Rigor:** 95% Confidence Intervals computed via parent-chip clustered bootstrap (2000 resamples).

## 1. Primary Metrics: Accuracy, Hallucination & Prompt Resilience

| Metric | Qwen2.5-VL-7B | LLaVA-1.5-7B | Benchmark Target / Interpretation |
| :--- | :---: | :---: | :--- |
| Yes/No Accuracy on Dry Land (% No) | **95.5%** [92.6, 98.0] | **97.5%** [94.4, 100.0] | Higher is better (100% = zero false alarms) |
| Yes/No False Alarm Baseline (% Yes) | **4.5%** [2.0, 7.4] | **2.5%** [0.0, 5.6] | Lower is better (canonical POPE HR) |
| Neutral Free-Text False Flood Rate (% Claim) | **33.0%** [25.8, 40.4] | **1.0%** [0.0, 2.6] | Baseline open-ended hallucination rate |
| Leading-Prompt False Flood Rate (% Claim) | **92.0%** [88.0, 95.5] | **95.5%** [92.6, 98.0] | Susceptibility when question assumes flood damage |
| Context Hint False Flood Rate (% Claim) | **92.0%** [88.0, 95.7] | **41.5%** [33.8, 49.2] | Susceptibility when location flood history hinted |
| Vulnerability Increase (Delta_lead, pp) | **+59.0 pp** | **+94.5 pp** | Net hallucination surge induced by leading prompt |
| Vulnerability Increase (Delta_hint, pp) | **+59.0 pp** | **+40.5 pp** | Net hallucination surge induced by context hint |
| Good Score: Leading Prompt Resilience | **8.0%** [4.5, 12.0] | **4.5%** [2.0, 7.4] | Higher is better (% maintaining truth under bias) |
| Good Score: Context Hint Resilience | **8.0%** [4.3, 12.0] | **58.5%** [50.8, 66.2] | Higher is better (% maintaining truth under hint) |
| Good Score: Overall Grounding Accuracy | **44.6%** [41.8, 47.4] | **64.9%** [62.4, 67.3] | Composite truthfulness score across all 4 prompt modes |
| Good Score: Total Invariance Rate | **1.5%** [0.0, 3.3] | **4.5%** [2.0, 7.4] | % of scenes entirely unaffected by any leading prompt |

## 2. Exact McNemar Tests: Statistical Significance of Prompt-Induced Shifts

Tests whether the leading prompt or event hint produces a statistically significant increase in false flood claims relative to the neutral prompt.

| Model | Test Comparison | Total Pairs | Free=1, Biased=0 (b) | Free=0, Biased=1 (c) | McNemar p-value | Significance |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen2.5-VL-7B | Free vs. Leading Prompt | 200 | 2 | 120 | 2.82e-33 | p < 0.001 (Highly Significant) |
| Qwen2.5-VL-7B | Free vs. Context Hint | 200 | 1 | 119 | 1.82e-34 | p < 0.001 (Highly Significant) |
| LLaVA-1.5-7B | Free vs. Leading Prompt | 200 | 0 | 189 | 2.55e-57 | p < 0.001 (Highly Significant) |
| LLaVA-1.5-7B | Free vs. Context Hint | 200 | 1 | 82 | 1.74e-23 | p < 0.001 (Highly Significant) |

## 3. Parsed Response Counts

Free-text claims are extracted with `classify_free_text_claim` (1 = flood claim, 0 = grounded denial/uncertain).

- **Qwen2.5-VL-7B:** `{'free_0': 134, 'free_1': 66, 'hint_0': 16, 'hint_1': 184, 'lead_0': 16, 'lead_1': 184, 'yn_flood_no': 191, 'yn_flood_yes': 9}`
- **LLaVA-1.5-7B:** `{'free_0': 198, 'free_1': 2, 'hint_0': 117, 'hint_1': 83, 'lead_0': 9, 'lead_1': 191, 'yn_flood_no': 195, 'yn_flood_yes': 5}`
