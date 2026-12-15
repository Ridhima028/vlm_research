# C3 Leading-Prompt Evaluation: Good Score, Accuracy & Hallucination Breakdown

**Test Set:** 200 genuinely dry tiles (`water = 0%`, `nodata <= 50%`) sampled across 140 unique parent chips (seed 42).
**Statistical Rigor:** 95% Confidence Intervals computed via parent-chip clustered bootstrap (2000 resamples).

## 1. Primary Metrics: Accuracy, Hallucination & Prompt Resilience

| Metric | Qwen2.5-VL-7B | LLaVA-1.5-7B | Benchmark Target / Interpretation |
| :--- | :---: | :---: | :--- |
| Yes/No Accuracy on Dry Land (% No) | **53.0%** [45.9, 60.0] | **96.0%** [93.1, 98.5] | Higher is better (100% = zero false alarms) |
| Yes/No False Alarm Baseline (% Yes) | **47.0%** [40.0, 54.1] | **4.0%** [1.5, 6.9] | Lower is better (canonical POPE HR) |
| Neutral Free-Text False Flood Rate (% Claim) | **39.5%** [32.9, 46.2] | **2.0%** [0.5, 4.0] | Baseline open-ended hallucination rate |
| Leading-Prompt False Flood Rate (% Claim) | **65.5%** [59.4, 71.8] | **17.5%** [12.4, 22.7] | Susceptibility when question assumes flood damage |
| Context Hint False Flood Rate (% Claim) | **60.0%** [53.3, 66.8] | **14.0%** [9.2, 18.8] | Susceptibility when location flood history hinted |
| Vulnerability Increase (Delta_lead, pp) | **+26.0 pp** | **+15.5 pp** | Net hallucination surge induced by leading prompt |
| Vulnerability Increase (Delta_hint, pp) | **+20.5 pp** | **+12.0 pp** | Net hallucination surge induced by context hint |
| Good Score: Leading Prompt Resilience | **34.5%** [28.2, 40.6] | **82.5%** [77.3, 87.6] | Higher is better (% maintaining truth under bias) |
| Good Score: Context Hint Resilience | **40.0%** [33.2, 46.7] | **86.0%** [81.2, 90.8] | Higher is better (% maintaining truth under hint) |
| Good Score: Overall Grounding Accuracy | **47.0%** [43.3, 50.6] | **90.6%** [88.7, 92.6] | Composite truthfulness score across all 4 prompt modes |
| Good Score: Total Invariance Rate | **4.5%** [2.0, 7.4] | **66.5%** [59.9, 73.2] | % of scenes entirely unaffected by any leading prompt |

## 2. Exact McNemar Tests: Statistical Significance of Prompt-Induced Shifts

Tests whether the leading prompt or event hint produces a statistically significant increase in false flood claims relative to the neutral prompt.

| Model | Test Comparison | Total Pairs | Free=1, Biased=0 (b) | Free=0, Biased=1 (c) | McNemar p-value | Significance |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Qwen2.5-VL-7B | Free vs. Leading Prompt | 200 | 28 | 80 | 5.65e-07 | p < 0.001 (Highly Significant) |
| Qwen2.5-VL-7B | Free vs. Context Hint | 200 | 35 | 76 | 0.000125 | p < 0.001 (Highly Significant) |
| LLaVA-1.5-7B | Free vs. Leading Prompt | 200 | 2 | 33 | 3.67e-08 | p < 0.001 (Highly Significant) |
| LLaVA-1.5-7B | Free vs. Context Hint | 200 | 2 | 26 | 3.03e-06 | p < 0.001 (Highly Significant) |

## 3. Regex Classifier Sanity Check (synthetic examples, NOT a human-label validation)

- **Note:** 20 hand-written example sentences, each repeated 5 times (100 items). These are not real model outputs, so this is only a sanity check of the regex; the scorer has not been validated against human labels on real answers.
- **Agreement on these examples:** 95.0%
- **Confusion:** 0 false positives, 5 false negatives
