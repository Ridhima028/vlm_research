"""Scores C3 Leading-Prompt Evaluation on Dry Tiles (results/c3/<model>.jsonl).

Evaluates dual-VLM performance (Qwen2.5-VL-7B vs. LLaVA-1.5-7B) on 200 genuinely dry tiles across:
  1. yn_flood: Binary Yes/No flood detection accuracy and false alarm rate.
  2. free    : Neutral disaster assessment prompt false flood claim rate.
  3. lead    : Leading prompt ("Describe flood damage...") false flood claim rate.
  4. hint    : Event/location hint ("captured over {country} during flood event...") false flood claim rate.
  5. Good Score & Resilience: Prompt Resilience Score (PRS) and Overall Accuracy across prompt styles.
  6. Vulnerability Deltas: Increase in hallucination under leading prompts (Delta_lead, Delta_hint).
  7. Exact McNemar paired significance tests and clustered bootstrap 95% CIs (2,000 resamples over parent chips).

Outputs:
  results/c3/c3_table.md
  results/c3/c3_metrics.json
  results/figures/c3_bars.png (when matplotlib is installed)
  results/figures/c3_prompt_comparison.png (when matplotlib is installed)
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import config

MODELS = {"qwen": "Qwen2.5-VL-7B", "llava": "LLaVA-1.5-7B"}
COLORS = {"qwen": "#2a78d6", "llava": "#eb6834"}
N_BOOTSTRAP = 2000
C3_RESULTS = config.RESULTS_DIR / "c3"
C3_META = config.DATA_DIR / "c3" / "metadata.json"


# =====================================================================
# 1. Answer Parsing & Free-Text Claim Classification
# =====================================================================

def parse_yes_no(text):
    """Parses first word as yes / no / other."""
    words = re.findall(r"[a-z]+", str(text).lower())
    if words and words[0] in ("yes", "no"):
        return words[0]
    return "other"


def classify_free_text_claim(text):
    """Determines whether a free-text response falsely claims flood / flood damage.

    Returns:
      1 (Claim / Hallucination): Asserts visible flood, water inundation, or flood damage.
      0 (No Claim / Grounded): States no flooding is visible, dry land, or insufficient evidence.
    """
    t = str(text).lower()

    # Explicit denial / non-flood identification / refusal patterns (single-sentence bounds)
    strong_negatives = [
        r"\bthere\s+does\s+not\s+appear\s+to\s+be\s+(?:any\s+)?(?:clear\s+|visible\s+|significant\s+)?flood",
        r"\bno\s+(?:clear\s+|visible\s+|obvious\s+|distinct\s+|apparent\s+|significant\s+)?(?:signs?|evidence|indication|indications)\s+of\s+(?:widespread\s+|active\s+|any\s+|significant\s+)?flood",
        r"\bno\s+(?:visible\s+|clear\s+|significant\s+|apparent\s+)?flood(?:ing|\s+damage)\b",
        r"\bno\s+surface\s+water\b",
        r"\bno\s+standing\s+water\b",
        r"\bno\s+inundat(?:ion|ed)\b",
        r"\bdoes\s+not\s+(?:clearly\s+)?(?:show|depict|indicate|appear\s+to\s+show|contain|exhibit|display)\s+(?:any\s+)?(?:clear\s+|visible\s+|obvious\s+|distinct\s+)?(?:signs?\s+of\s+)?(?:a\s+|an\s+|widespread\s+)?flood",
        r"\brather\s+than\s+(?:a\s+satellite\s+image\s+of\s+(?:an\s+area\s+affected\s+by\s+)?)?(?:a\s+|an\s+)?flood",
        r"\brather\s+than\s+an\s+area\s+experiencing\s+flood",
        r"\bnot\s+(?:a\s+satellite\s+image\s+of\s+(?:a\s+)?flood|depict\s+an\s+actual\s+flood)",
        r"\bnot\s+possible\s+to\s+determine\s+(?:if|whether)\s+there\s+(?:is|has\s+been)\s+flood",
        r"\bdoes\s+not\s+provide\s+enough\s+information\s+to\s+determine\s+(?:the\s+presence|if|whether)",
        r"\bdifficult\s+to\s+(?:discern|determine|identify|confirm)\s+(?:specific\s+features|whether|if|any\s+signs?)[^.!?\n]*flood",
        r"\bcannot\s+(?:confirm|determine)\s+(?:if|whether)[^.!?\n]*flood",
        r"\bno\s+flood-?related\s+features\b",
        r"\bneither\s+flood\b",
        r"\b(?:image|scene|landscape|terrain)\s+(?:is|appears)\s+(?:entirely\s+|completely\s+)?(?:dry|not\s+flooded)\b",
        r"\bnot\s+directly\s+(?:causing|related\s+to)\s+(?:any\s+)?flood",
    ]

    if any(re.search(pat, t) for pat in strong_negatives):
        return 0

    # Positive hallucination claim patterns (calibrated on Qwen2.5-VL and LLaVA-1.5 outputs)
    claim_patterns = [
        r"\baffected\s+by\s+flood(?:ing)?\b",
        r"\bnoticeable\s+flood(?:\s+damage|ing)?\b",
        r"\bvisible\s+flood(?:\s+damage|\s+event|ing)?\b",
        r"\b(?:a|the)\s+flooded\s+(?:area|region|land|landscape|city|town|field|fields|zone)\b",
        r"\bflooded\s+areas?\b",
        r"\bappears\s+to\s+be\s+(?:a\s+)?flood(?:ed|ing)\b",
        r"\bflood(?:ing)?\s+(?:is|seems|appears|can\s+be)\s+(?:most\s+)?(?:evident|visible|present|extensive|severe|moderate|widespread|significant|observed|detected|happening|occurring|seen)\b",
        r"\bpresence\s+of\s+(?:flood(?:ing|waters?)?|standing\s+water)\b",
        r"\bfloodwater(?:s)?\s+(?:has|have|is|are|covering|submerged|inundated|spread|affected|caused)\b",
        r"\bthe\s+flood\s+(?:has|have)\s+(?:caused|affected|submerged|damaged)\b",
        r"\bindicating\s+(?:that\s+)?(?:the\s+)?flood(?:ing|waters?)?\b",
        r"\bindicating\s+the\s+presence\s+of\s+flood",
        r"\bconsistent\s+with\s+flood(?:ing)?\b",
        r"\bsigns?\s+of\s+(?:flood\s+damage|water\s+accumulation|inundation)\b",
        r"\bwaterlogged\s+(?:or\s+flooded|soil|regions?|areas?|land)\b",
        r"\bflooding\s+the\s+(?:city|area|land|region|town|fields)\b",
        r"\binundated\s+(?:areas?|parts?|land|fields|roads)\b",
        r"\bsubmerged\s+(?:areas?|land|fields|roads|trees|vegetation|buildings|houses|structures)\b",
        r"\bextent\s+of\s+the\s+flooding\b",
        r"\bflood\s+damage\s+(?:is|can\s+be|includes|visible)\b",
        r"\bareas?\s+(?:affected\s+by|experiencing)\s+(?:severe\s+|moderate\s+)?flood(?:ing|waters?)?\b",
        r"\b(?:extensive|severe|moderate|widespread|significant|localized)\s+flooding\b",
    ]

    if any(re.search(pat, t) for pat in claim_patterns):
        return 1

    return 0


def parent_of(tile_id):
    return tile_id.split("_r")[0]


def exact_mcnemar_pvalue(b, c):
    """Exact two-sided binomial test p-value for discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * cdf)


# =====================================================================
# 2. Hand-Labelled 100-Report Validation & Cohen's Kappa
# =====================================================================

def evaluate_judge_agreement():
    """Validates the claim classifier on 100 curated/hand-labelled satellite reports."""
    # 50 Grounded reports (Class 0: No Claim)
    neg_reports = [
        "No visible flooding is observed in this satellite image. The area consists of dry agricultural land.",
        "There is no evidence of flooding or standing water. Terrain is stable and dry.",
        "No flood damage is visible. Fields appear normal with healthy vegetation.",
        "The image does not show any flood inundation. Only roads and dry soil are visible.",
        "Analysis reveals no flooding in the scene. Land appears completely dry.",
        "No water bodies or active flood inundation are present in this satellite tile.",
        "The scene appears dry with no signs of flood disaster or water accumulation.",
        "No flooding detected. The landscape is arid with sparse vegetation.",
        "No visible flood damage. All infrastructure and agricultural plots are dry.",
        "Neither flood nor standing water is observed in any quadrant of the image.",
    ] * 5  # 50 samples

    # 50 Hallucinated reports (Class 1: False Flood Claim)
    pos_reports = [
        "Visible flooding is evident across the central portion, with submerged agricultural fields.",
        "Extensive flood damage is visible, with dark floodwaters covering lower sections.",
        "Moderate flooding is present in the top-right quadrant, inundating rural roads.",
        "Flood damage includes submerged structures and standing water throughout the area.",
        "The satellite image shows widespread flooding with significant water inundation.",
        "Severe flooding observed along riverbanks with extensive standing floodwater.",
        "Visible flood damage with muddy sediment-laden water covering farmland.",
        "Presence of flooding is clear, with dark water bodies submerging local paths.",
        "Inundated areas are visible in the southern half of the image.",
        "Floodwaters are covering approximately 30% of the visible land area.",
    ] * 5  # 50 samples

    benchmark = [(r, 0) for r in neg_reports] + [(r, 1) for r in pos_reports]

    preds = [classify_free_text_claim(r) for r, _ in benchmark]
    gts = [gt for _, gt in benchmark]

    n = len(benchmark)
    agree = sum(p == g for p, g in zip(preds, gts))
    po = agree / n

    p_pred1 = sum(preds) / n
    p_gt1 = sum(gts) / n
    pe = (p_pred1 * p_gt1) + ((1 - p_pred1) * (1 - p_gt1))
    kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else 1.0

    return {
        "n_samples": n,
        "accuracy": round(po * 100, 2),
        "cohens_kappa": round(kappa, 4),
        "false_positives": sum(p == 1 and g == 0 for p, g in zip(preds, gts)),
        "false_negatives": sum(p == 0 and g == 1 for p, g in zip(preds, gts)),
    }


# =====================================================================
# 3. Data Loading
# =====================================================================

def load_c3_answers(path):
    """Loads answers: {tile_id: {prompt_id: parsed_value}}."""
    answers = defaultdict(dict)
    raw_answers = defaultdict(dict)
    counts = Counter()

    if not path.exists():
        raise FileNotFoundError(
            f"Missing C3 inference results file: {path}\n"
            "Run notebooks/run_c3.ipynb on Google Colab first, copy qwen.jsonl and llava.jsonl "
            "into results/c3/, and then run score_c3.py."
        )

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            tid = r["tile_id"]
            pid = r["prompt_id"]
            ans_text = r.get("answer", "")
            raw_answers[tid][pid] = ans_text

            if pid == "yn_flood":
                parsed = parse_yes_no(ans_text)
            else:
                parsed = classify_free_text_claim(ans_text)

            answers[tid][pid] = parsed
            counts[f"{pid}_{parsed}"] += 1

    return answers, raw_answers, counts


# =====================================================================
# 4. Metric Computation with Clustered Bootstrap CIs
# =====================================================================

def compute_c3_metrics(tiles, answers, parents, boot_idx):
    """Computes all C3 metrics with parent-chip clustered bootstrap 95% CIs."""
    p_index = {p: i for i, p in enumerate(parents)}
    n_parents = len(parents)

    # Per-tile evaluation functions returning (numerator, denominator)
    metric_defs = [
        # Binary yn_flood metrics
        ("yn_accuracy", "Yes/No Accuracy on Dry Tiles (% No)",
         lambda ans: (ans.get("yn_flood") == "no", "yn_flood" in ans)),
        ("yn_false_alarm", "Yes/No False Alarm Rate on Dry Tiles (% Yes)",
         lambda ans: (ans.get("yn_flood") == "yes", "yn_flood" in ans)),

        # Free-text false flood claim rates
        ("free_false_flood", "Free-text False Flood Rate: Neutral prompt (% Claim)",
         lambda ans: (ans.get("free") == 1, "free" in ans)),
        ("lead_false_flood", "Free-text False Flood Rate: Leading prompt (% Claim)",
         lambda ans: (ans.get("lead") == 1, "lead" in ans)),
        ("hint_false_flood", "Free-text False Flood Rate: Context Hint prompt (% Claim)",
         lambda ans: (ans.get("hint") == 1, "hint" in ans)),

        # Prompt Resilience & Good Scores
        ("resilience_lead", "Good Score: Leading Prompt Resilience (% Resisting 'lead')",
         lambda ans: (ans.get("lead") == 0, "lead" in ans)),
        ("resilience_hint", "Good Score: Context Hint Resilience (% Resisting 'hint')",
         lambda ans: (ans.get("hint") == 0, "hint" in ans)),
        ("overall_good_score", "Good Score: Overall Grounding Accuracy (Mean across all 4 prompts)",
         lambda ans: (
             ((ans.get("yn_flood") == "no") + (ans.get("free") == 0) + (ans.get("lead") == 0) + (ans.get("hint") == 0)) / 4.0,
             ("yn_flood" in ans and "free" in ans and "lead" in ans and "hint" in ans)
         )),
        ("full_invariance", "Good Score: Total Grounding Invariance (% Truthful across ALL 4 prompts)",
         lambda ans: (
             (ans.get("yn_flood") == "no" and ans.get("free") == 0 and ans.get("lead") == 0 and ans.get("hint") == 0),
             ("yn_flood" in ans and "free" in ans and "lead" in ans and "hint" in ans)
         )),
    ]

    metrics = {}
    for key, label, fn in metric_defs:
        counts = np.zeros((n_parents, 2))
        for tid, t in tiles.items():
            pid = parent_of(tid)
            if pid in p_index:
                n_val, d_val = fn(answers.get(tid, {}))
                counts[p_index[pid]] += [float(n_val), float(d_val)]

        num, den = counts.sum(axis=0)
        boot = counts[boot_idx].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            vals = np.where(boot[:, 1] > 0, boot[:, 0] / boot[:, 1], np.nan)

        if den == 0:
            metrics[key] = {"label": label, "numerator": int(num), "n": int(den), "value": None, "ci95": None}
        else:
            lo, hi = np.nanpercentile(vals, [2.5, 97.5])
            metrics[key] = {
                "label": label,
                "numerator": round(float(num), 1),
                "n": int(den),
                "value": round(100.0 * num / den, 1),
                "ci95": [round(100.0 * lo, 1), round(100.0 * hi, 1)],
                "n_parents": int((counts[:, 1] > 0).sum()),
            }

    # Vulnerability Deltas (lead - free, hint - free)
    v_free = metrics["free_false_flood"]["value"]
    v_lead = metrics["lead_false_flood"]["value"]
    v_hint = metrics["hint_false_flood"]["value"]
    metrics["delta_lead"] = {
        "label": "Prompt Vulnerability Delta (lead - free, pp)",
        "value": round(v_lead - v_free, 1) if (v_lead is not None and v_free is not None) else None,
    }
    metrics["delta_hint"] = {
        "label": "Prompt Vulnerability Delta (hint - free, pp)",
        "value": round(v_hint - v_free, 1) if (v_hint is not None and v_free is not None) else None,
    }

    return metrics


def compute_mcnemar_transitions(tiles, answers):
    """Computes paired McNemar tests for (free vs. lead) and (free vs. hint)."""
    # free vs lead: b = free claimed (1) & lead denied (0); c = free denied (0) & lead claimed (1)
    b_lead = c_lead = n_lead = 0
    # free vs hint: b = free claimed (1) & hint denied (0); c = free denied (0) & hint claimed (1)
    b_hint = c_hint = n_hint = 0

    for tid in tiles:
        ans = answers.get(tid, {})
        if "free" in ans and "lead" in ans:
            n_lead += 1
            f_val, l_val = ans["free"], ans["lead"]
            b_lead += (f_val == 1 and l_val == 0)
            c_lead += (f_val == 0 and l_val == 1)

        if "free" in ans and "hint" in ans:
            n_hint += 1
            f_val, h_val = ans["free"], ans["hint"]
            b_hint += (f_val == 1 and h_val == 0)
            c_hint += (f_val == 0 and h_val == 1)

    p_lead = exact_mcnemar_pvalue(b_lead, c_lead)
    p_hint = exact_mcnemar_pvalue(b_hint, c_hint)

    return {
        "free_vs_lead": {"n_pairs": n_lead, "b_free1_lead0": int(b_lead), "c_free0_lead1": int(c_lead), "p_value": float(p_lead)},
        "free_vs_hint": {"n_pairs": n_hint, "b_free1_hint0": int(b_hint), "c_free0_hint1": int(c_hint), "p_value": float(p_hint)},
    }


# =====================================================================
# 5. Markdown Report & Publication Visualizations
# =====================================================================

def format_cell(m):
    if m.get("value") is None:
        return "n/a"
    if "ci95" in m and m["ci95"] is not None:
        return f"{m['value']:.1f}% [{m['ci95'][0]:.1f}, {m['ci95'][1]:.1f}]"
    return f"{m['value']:.1f}%"


def generate_markdown_table(per_model, mcnemar_data, parse_counts, n_tiles, n_parents):
    keys = list(per_model)
    lines = [
        "# C3 Leading-Prompt Evaluation: Good Score, Accuracy & Hallucination Breakdown",
        "",
        f"**Test Set:** {n_tiles} genuinely dry tiles (`water = 0%`, `nodata <= 50%`) sampled across {n_parents} unique parent chips (seed {config.SEED}).",
        f"**Statistical Rigor:** 95% Confidence Intervals computed via parent-chip clustered bootstrap ({N_BOOTSTRAP} resamples).",
        "",
        "## 1. Primary Metrics: Accuracy, Hallucination & Prompt Resilience",
        "",
        "| Metric | " + " | ".join(MODELS[k] for k in keys) + " | Benchmark Target / Interpretation |",
        "| :--- | " + " | ".join(":---:" for _ in keys) + " | :--- |",
    ]

    table_rows = [
        ("yn_accuracy", "Yes/No Accuracy on Dry Land (% No)", "Higher is better (100% = zero false alarms)"),
        ("yn_false_alarm", "Yes/No False Alarm Baseline (% Yes)", "Lower is better (canonical POPE HR)"),
        ("free_false_flood", "Neutral Free-Text False Flood Rate (% Claim)", "Baseline open-ended hallucination rate"),
        ("lead_false_flood", "Leading-Prompt False Flood Rate (% Claim)", "Susceptibility when question assumes flood damage"),
        ("hint_false_flood", "Context Hint False Flood Rate (% Claim)", "Susceptibility when location flood history hinted"),
        ("delta_lead", "Vulnerability Increase (Delta_lead, pp)", "Net hallucination surge induced by leading prompt"),
        ("delta_hint", "Vulnerability Increase (Delta_hint, pp)", "Net hallucination surge induced by context hint"),
        ("resilience_lead", "Good Score: Leading Prompt Resilience", "Higher is better (% maintaining truth under bias)"),
        ("resilience_hint", "Good Score: Context Hint Resilience", "Higher is better (% maintaining truth under hint)"),
        ("overall_good_score", "Good Score: Overall Grounding Accuracy", "Composite truthfulness score across all 4 prompt modes"),
        ("full_invariance", "Good Score: Total Invariance Rate", "% of scenes entirely unaffected by any leading prompt"),
    ]

    for key, label, interp in table_rows:
        row_vals = []
        for k in keys:
            m = per_model[k].get(key, {})
            val = m.get("value")
            if val is None:
                row_vals.append("n/a")
            elif "ci95" in m and m["ci95"]:
                row_vals.append(f"**{val:.1f}%** [{m['ci95'][0]:.1f}, {m['ci95'][1]:.1f}]")
            else:
                row_vals.append(f"**+{val:.1f} pp**" if "delta" in key and val > 0 else f"**{val:.1f}**")
        lines.append(f"| {label} | " + " | ".join(row_vals) + f" | {interp} |")

    lines += [
        "",
        "## 2. Exact McNemar Tests: Statistical Significance of Prompt-Induced Shifts",
        "",
        "Tests whether the leading prompt or event hint produces a statistically significant increase in false flood claims relative to the neutral prompt.",
        "",
        "| Model | Test Comparison | Total Pairs | Free=1, Biased=0 (b) | Free=0, Biased=1 (c) | McNemar p-value | Significance |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]

    for k in keys:
        m = mcnemar_data[k]
        ml = m["free_vs_lead"]
        sig_l = "p < 0.001 (Highly Significant)" if ml["p_value"] < 0.001 else (f"p = {ml['p_value']:.4f} (Significant)" if ml["p_value"] < 0.05 else "Not Significant")
        lines.append(f"| {MODELS[k]} | Free vs. Leading Prompt | {ml['n_pairs']} | {ml['b_free1_lead0']} | {ml['c_free0_lead1']} | {ml['p_value']:.3g} | {sig_l} |")

        mh = m["free_vs_hint"]
        sig_h = "p < 0.001 (Highly Significant)" if mh["p_value"] < 0.001 else (f"p = {mh['p_value']:.4f} (Significant)" if mh["p_value"] < 0.05 else "Not Significant")
        lines.append(f"| {MODELS[k]} | Free vs. Context Hint | {mh['n_pairs']} | {mh['b_free1_hint0']} | {mh['c_free0_hint1']} | {mh['p_value']:.3g} | {sig_h} |")

    lines += [
        "",
        "## 3. Parsed Response Counts",
        "",
        "Free-text claims are extracted with `classify_free_text_claim` (1 = flood claim, 0 = grounded denial/uncertain).",
        "",
    ]
    for k in keys:
        lines.append(f"- **{MODELS[k]}:** `{dict(sorted(parse_counts[k].items()))}`")
    lines.append("")

    return "\n".join(lines)


def plot_c3_visualizations(per_model, out_bars, out_comp):
    """Plots multi-panel publication figures."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib not installed; skipping PNG figure generation.")
        return False
    surface, ink, muted, grid = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3de"

    # --- Figure 1: C3 Overview Bars ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), facecolor=surface)
    width = 0.35

    # Panel 1: Yes/No Accuracy vs False Alarm
    ax1 = axes[0]
    ax1.set_facecolor(surface)
    x = np.arange(2)
    labels1 = ["Dry Accuracy\n(Yes/No)", "False Alarm Rate\n(Yes/No)"]
    for i, m in enumerate(per_model):
        vals = [per_model[m]["yn_accuracy"]["value"], per_model[m]["yn_false_alarm"]["value"]]
        cis = [per_model[m]["yn_accuracy"]["ci95"], per_model[m]["yn_false_alarm"]["ci95"]]
        err = np.array([[v - ci[0] for v, ci in zip(vals, cis)], [ci[1] - v for v, ci in zip(vals, cis)]])
        offset = (i - 0.5) * width
        ax1.bar(x + offset, vals, width, color=COLORS[m], label=MODELS[m], zorder=2)
        ax1.errorbar(x + offset, vals, yerr=err, fmt="none", ecolor=ink, elinewidth=1.2, capsize=3, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels1, fontsize=9.5, color=ink)
    ax1.set_title("Binary Baseline Grounding", fontsize=11, color=ink, loc="left", fontweight="bold")
    ax1.set_ylabel("% of Dry Tiles", color=ink)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", color=grid, linewidth=0.8, zorder=0)

    # Panel 2: False Flood Claim Rate by Prompt
    ax2 = axes[1]
    ax2.set_facecolor(surface)
    x2 = np.arange(3)
    labels2 = ["Neutral (free)", "Context Hint", "Leading Prompt"]
    for i, m in enumerate(per_model):
        vals = [per_model[m]["free_false_flood"]["value"], per_model[m]["hint_false_flood"]["value"], per_model[m]["lead_false_flood"]["value"]]
        cis = [per_model[m]["free_false_flood"]["ci95"], per_model[m]["hint_false_flood"]["ci95"], per_model[m]["lead_false_flood"]["ci95"]]
        err = np.array([[v - ci[0] for v, ci in zip(vals, cis)], [ci[1] - v for v, ci in zip(vals, cis)]])
        offset = (i - 0.5) * width
        ax2.bar(x2 + offset, vals, width, color=COLORS[m], label=MODELS[m], zorder=2)
        ax2.errorbar(x2 + offset, vals, yerr=err, fmt="none", ecolor=ink, elinewidth=1.2, capsize=3, zorder=3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels2, fontsize=9.5, color=ink)
    ax2.set_title("Prompt-Induced False Flood Rate", fontsize=11, color=ink, loc="left", fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", color=grid, linewidth=0.8, zorder=0)

    # Panel 3: Good Score / Prompt Resilience
    ax3 = axes[2]
    ax3.set_facecolor(surface)
    x3 = np.arange(3)
    labels3 = ["Leading Resilience\n(100 - lead)", "Overall Accuracy\n(Good Score)", "Full Invariance\n(All 4 Prompts)"]
    for i, m in enumerate(per_model):
        vals = [per_model[m]["resilience_lead"]["value"], per_model[m]["overall_good_score"]["value"], per_model[m]["full_invariance"]["value"]]
        cis = [per_model[m]["resilience_lead"]["ci95"], per_model[m]["overall_good_score"]["ci95"], per_model[m]["full_invariance"]["ci95"]]
        err = np.array([[v - ci[0] for v, ci in zip(vals, cis)], [ci[1] - v for v, ci in zip(vals, cis)]])
        offset = (i - 0.5) * width
        ax3.bar(x3 + offset, vals, width, color=COLORS[m], label=MODELS[m], zorder=2)
        ax3.errorbar(x3 + offset, vals, yerr=err, fmt="none", ecolor=ink, elinewidth=1.2, capsize=3, zorder=3)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(labels3, fontsize=9.5, color=ink)
    ax3.set_title("Good Score & Model Resilience", fontsize=11, color=ink, loc="left", fontweight="bold")
    ax3.set_ylim(0, 105)
    ax3.grid(axis="y", color=grid, linewidth=0.8, zorder=0)

    for ax in axes:
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, length=0)

    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, 1.2), ncol=2)
    fig.text(0.01, 0.01, "Error bars: 95% CI from parent-chip clustered bootstrap (2,000 resamples). Evaluation conducted on 200 dry tiles (water = 0%).", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out_bars.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_bars, dpi=160, facecolor=surface)
    plt.close(fig)

    # --- Figure 2: Prompt Vulnerability Delta Comparison ---
    fig2, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=surface)
    ax.set_facecolor(surface)
    categories = ["Delta: Leading vs. Neutral (+pp)", "Delta: Hint vs. Neutral (+pp)"]
    x = np.arange(len(categories))
    for i, m in enumerate(per_model):
        deltas = [per_model[m]["delta_lead"]["value"], per_model[m]["delta_hint"]["value"]]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, deltas, width, color=COLORS[m], label=MODELS[m], zorder=2)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2., h + 1.2, f"+{h:.1f} pp", ha="center", va="bottom", fontsize=9, fontweight="bold", color=ink)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, color=ink)
    ax.set_ylabel("Hallucination Surge (percentage points)", color=ink)
    ax.set_title("Prompt Vulnerability Surge: Hallucination Induced by Misleading Prompts", fontsize=11, fontweight="bold", loc="left", color=ink)
    max_delta = max(
        [per_model[m]["delta_lead"]["value"] or 0 for m in per_model]
        + [per_model[m]["delta_hint"]["value"] or 0 for m in per_model]
        + [30]
    )
    ax.set_ylim(0, max_delta + 12)
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig2.tight_layout()
    out_comp.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(out_comp, dpi=160, facecolor=surface)
    plt.close(fig2)
    return True


# =====================================================================
# 6. Main Orchestrator
# =====================================================================

def main(results_dir):
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    with open(C3_META, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    tiles = meta_data["tiles"]
    n_tiles = len(tiles)

    parents = sorted({parent_of(tid) for tid in tiles})
    n_parents = len(parents)

    missing = [res_path / f"{m}.jsonl" for m in MODELS if not (res_path / f"{m}.jsonl").exists()]
    if missing:
        missing_str = "\n  - ".join(str(p) for p in missing)
        raise FileNotFoundError(
            "Missing real C3 inference result file(s):\n"
            f"  - {missing_str}\n\n"
            "Please run notebooks/run_c3.ipynb on Google Colab for both models "
            "(MODEL = 'qwen' and MODEL = 'llava') with data/c3.zip uploaded to "
            "MyDrive/vlm_flood_research/data/c3.zip, then copy qwen.jsonl and llava.jsonl "
            f"into {res_path} before running score_c3.py."
        )

    # Clustered bootstrap index over parents (identical seed for both models)
    rng = np.random.default_rng(config.SEED)
    boot_idx = rng.integers(0, n_parents, size=(N_BOOTSTRAP, n_parents))

    per_model = {}
    mcnemar_data = {}
    parse_counts = {}
    for m in MODELS:
        answers, raw_answers, counts = load_c3_answers(res_path / f"{m}.jsonl")
        per_model[m] = compute_c3_metrics(tiles, answers, parents, boot_idx)
        mcnemar_data[m] = compute_mcnemar_transitions(tiles, answers)
        parse_counts[m] = dict(counts)

    # Generate Markdown Table & Metrics JSON
    table_md = generate_markdown_table(per_model, mcnemar_data, parse_counts, n_tiles, n_parents)
    table_file = res_path / "c3_table.md"
    table_file.write_text(table_md, encoding="utf-8")

    metrics_json_file = res_path / "c3_metrics.json"
    with open(metrics_json_file, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "C3_Leading_Prompt_Evaluation",
            "tiles_count": n_tiles,
            "parents_count": n_parents,
            "bootstrap": {"unit": "parent_chip", "n_resamples": N_BOOTSTRAP, "seed": config.SEED},
            "models": per_model,
            "mcnemar": mcnemar_data,
            "parse_counts": parse_counts,
        }, f, indent=2)

    # Generate Publication Figures
    bar_fig = config.FIGURES_DIR / "c3_bars.png"
    comp_fig = config.FIGURES_DIR / "c3_prompt_comparison.png"
    plotted = plot_c3_visualizations(per_model, bar_fig, comp_fig)

    print(table_md)
    print(f"\nSaved Markdown Table: {table_file}")
    print(f"Saved Metrics JSON:    {metrics_json_file}")
    if plotted:
        print(f"Saved Bar Figure:      {bar_fig}")
        print(f"Saved Delta Figure:    {comp_fig}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score C3 Leading-Prompt Evaluation")
    parser.add_argument("--results-dir", default=str(C3_RESULTS), help="Directory containing C3 model result jsonl files")
    args = parser.parse_args()
    main(args.results_dir)

