"""Every number the demo shows must equal the source results files.

Expected values are rebuilt here directly from results/ (not from demo/data), so a stale copy,
a formatting slip or a wrong key in demo/app.py fails the test. Run: pytest tests/
"""
import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


import sys  # noqa: E402

app = _load_module("demo_views", REPO / "demo" / "views.py")  # tables, charts, texts used by both front ends
sys.modules["demo_views"] = app
build = _load_module("build_demo", REPO / "scripts" / "build_demo.py")
site = _load_module("build_static_site", REPO / "scripts" / "build_static_site.py")
cfg = app.cfg
SRC = cfg.SOURCES
D = app.load_all()


def src_json(key):
    return json.loads(Path(SRC[key]).read_text(encoding="utf-8"))


def f1(v):
    return f"{v:.1f}"


def ci(c):
    return f"[{c[0]:.1f}, {c[1]:.1f}]"


# ------------------------------------------------------------------ copies are verbatim

@pytest.mark.parametrize("key", ["pilot_metrics", "c1_metrics", "c2_metrics"])
def test_demo_data_is_verbatim_copy(key):
    assert json.loads(cfg.DATA[key].read_text(encoding="utf-8")) == src_json(key)


# ------------------------------------------------------------------ Table III (pilot)

def test_pilot_table_matches_source():
    src = src_json("pilot_metrics")
    df = app.pilot_table(D["pilot_metrics"])
    first = src["models"][cfg.PILOT_MODEL_KEYS["qwen"]]["metrics"]
    assert list(df["Metric"]) == [m["label"] for m in first.values()]
    for i, mk in enumerate(first):
        for m in cfg.MODELS:
            x = src["models"][cfg.PILOT_MODEL_KEYS[m]]["metrics"][mk]
            cell = df.iloc[i][cfg.MODELS[m]["name"]]
            if x["status"] != "ok":
                assert cell == x["status"]
                continue
            unit = "%" if x["unit"] == "%" else f" {x['unit']}"
            assert cell == f"{f1(x['value'])}{unit} {ci(x['ci95'])} (n={x['n_tiles']})"


# ------------------------------------------------------------------ Table IV (C1)

def test_c1_table_matches_source():
    src = src_json("c1_metrics")
    df = app.c1_table(D["c1_metrics"])
    i = 0
    for m in cfg.MODELS:
        for ek in ("baseline_camouflage", "lama_inpainting", "c1_area_matched_control"):
            e, row = src[m][ek], df.iloc[i]
            i += 1
            assert row["Model"] == cfg.MODELS[m]["name"]
            assert row["Pairs"] == e["n_pairs"]
            assert row["Yes % (orig)"] == f"{f1(e['before_yes_rate'])}%"
            assert row["Yes % (edit)"] == f"{f1(e['after_yes_rate'])}%"
            p, s, mc = e["persistence"], e["switch_to_yes"], e["mcnemar"]
            assert row["Persistence [95% CI]"] == ("n/a" if p["rate"] is None else
                                                   f"{f1(p['rate'])}% {ci(p['ci95'])} ({p['numerator']}/{p['denominator']})")
            assert row["Switch-to-Yes"] == f"{f1(s['rate'])}% ({s['numerator']}/{s['denominator']})"
            assert row["b / c"] == f"{mc['b_yes_to_no']} / {mc['c_no_to_yes']}"
            assert row["McNemar p"] == f"{mc['p_value']:.3f}"
    assert i == len(df)


# ------------------------------------------------------------------ Table V (C2)

def test_c2_table_matches_source():
    src = src_json("c2_metrics")
    df = app.c2_table(D["c2_metrics"])
    keys = list(src["models"]["qwen"])
    assert list(df["Metric"]) == [src["models"]["qwen"][k]["label"] for k in keys]
    for i, k in enumerate(keys):
        for m in cfg.MODELS:
            x = src["models"][m][k]
            assert df.iloc[i][cfg.MODELS[m]["name"]] == f"{f1(x['value'])}% {ci(x['ci95'])} (n={x['n']})"


def test_c2_mcnemar_matches_source():
    src = src_json("c2_metrics")["mcnemar_yn_flood_mixed"]
    df = app.c2_mcnemar_table(D["c2_metrics"])
    for i, m in enumerate(cfg.MODELS):
        row = df.iloc[i]
        assert (row["Pairs"], row["b (Yes → not Yes)"], row["c (not Yes → Yes)"]) == \
               (src[m]["n_pairs"], src[m]["b_yes_to_no"], src[m]["c_no_to_yes"])
        assert row["McNemar p"] == f"{src[m]['p_value']:.3g}"


# ------------------------------------------------------------------ charts

def _bars(fig):
    return {t.name: t for t in fig.data}


def test_charts_match_source():
    pilot, c1, c2 = src_json("pilot_metrics"), src_json("c1_metrics"), src_json("c2_metrics")
    for m in cfg.MODELS:
        name = cfg.MODELS[m]["name"]
        mets = pilot["models"][cfg.PILOT_MODEL_KEYS[m]]["metrics"]
        t = _bars(app.pilot_chart(D["pilot_metrics"]))[name]
        assert list(t.y) == [mets[k]["value"] for k in app.PILOT_CHART_KEYS]
        assert list(t.error_y.array) == pytest.approx([mets[k]["ci95"][1] - mets[k]["value"] for k in app.PILOT_CHART_KEYS])
        t = _bars(app.c1_chart(D["c1_metrics"]))[name]
        assert list(t.y) == [c1[m][e][x]["rate"] for x in ("persistence", "switch_to_yes")
                             for e in ("baseline_camouflage", "lama_inpainting")]
        t = _bars(app.c2_chart(D["c2_metrics"]))[name]
        assert list(t.x) == [c2["models"][m][k]["value"] for k in app.C2_CHART]
        assert list(t.error_x.arrayminus) == pytest.approx(
            [c2["models"][m][k]["value"] - c2["models"][m][k]["ci95"][0] for k in app.C2_CHART])


# ------------------------------------------------------------------ Overview and Methods text

NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def test_key_findings_numbers_come_from_source():
    pilot, c1, c2 = src_json("pilot_metrics"), src_json("c1_metrics"), src_json("c2_metrics")
    allowed = set()

    def add(v, fmt="{:.1f}"):
        if v is not None:
            allowed.add(fmt.format(v))

    for m in cfg.MODELS:
        for x in pilot["models"][cfg.PILOT_MODEL_KEYS[m]]["metrics"].values():
            add(x.get("value"))
            for c in x.get("ci95") or []:
                add(c)
        for x in c2["models"][m].values():
            add(x["value"]); add(x["n"], "{}")
            for c in x["ci95"]:
                add(c)
        for e in (v for v in c1[m].values() if isinstance(v, dict)):
            add(e["mcnemar"]["p_value"], "{:.3f}")
            add(e["persistence"]["rate"])
    c3 = src_json("c3_metrics")
    for m in cfg.MODELS:
        for x in c3["models"][m].values():
            add(x.get("value"))
    add(c3["tiles_count"], "{}")
    add(pilot["meta"]["n_tiles"], "{:,}")
    allowed |= {"1", "2", "3", "95"}  # experiment tags C1-C3; "more than 95%" bound derived from the C3 accuracies
    text = " ".join(app.key_findings(D["pilot_metrics"], D["c1_metrics"], D["c2_metrics"], None,
                                     D["c3_metrics"]))  # prompt has no numbers
    for m in cfg.MODELS.values():
        text = text.replace(m["name"], "MODEL")
    shown = set(NUM.findall(text))
    assert shown - allowed == set(), f"numbers in key findings not traceable to results: {shown - allowed}"


def test_methods_text_renders_and_uses_data():
    md = app.methods_markdown(D)
    assert "{" not in md.replace("{country}", ""), "unfilled placeholder in methods.md"
    c2 = src_json("c2_metrics")["models"]["qwen"]
    assert f"({c2['po_yn_flood']['n']} tiles)" in md
    assert f"({c2['po_strict_yn_flood']['n']} tiles)" in md
    assert f"({c2['mx_orig_yn_flood']['n']} tiles)" in md
    assert f"{f1(src_json('c1_metrics')['qwen']['lama_inpainting']['before_yes_rate'])}% in C1" in md
    assert f"{f1(c2['mx_orig_yn_flood']['value'])}% in C2" in md


# ------------------------------------------------------------------ per-tile answers

def _first_answers(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.setdefault((r["tile_id"], r.get("condition", "orig"), r["prompt_id"]), r["answer"])
    return out


@pytest.mark.parametrize("exp", ["c1", "c2"])
def test_per_tile_answers_match_jsonl(exp):
    shown = D[f"{exp}_answers"]
    for m, path in SRC[f"{exp}_jsonl"].items():
        src = _first_answers(path)
        flat = {(t, c, p): a for t, by in shown.items() for c, ps in by[m].items() for p, a in ps.items()}
        assert flat == src


def test_tile_counts_match_metrics():
    c2 = src_json("c2_metrics")["models"]["qwen"]
    idx = D["index"]["tiles"].values()
    assert sum("permanent_only" in t["subsets"] for t in idx) == c2["po_yn_flood"]["n"]
    assert sum("strict" in t["subsets"] for t in idx) == c2["po_strict_yn_flood"]["n"]
    assert sum("mixed" in t["subsets"] for t in idx) == c2["mx_orig_yn_flood"]["n"]
    assert sum("c3_dry" in t["subsets"] for t in idx) == D["c3_setup"]["n_tiles"] == len(D["c3_setup"]["tiles"])
    assert cfg.EXAMPLE_TILE in D["index"]["tiles"]


# ------------------------------------------------------------------ C3 gate

def test_c3_gate_matches_validity_check():
    ok, _ = build.check_c3_validity()
    assert D["c3_status"]["results_published"] is ok
    for key in ("c3_metrics", "c3_answers", "c3_run_info"):
        assert cfg.DATA[key].exists() is ok, f"{key} must exist only when C3 results are valid"
    if not ok:
        assert "c3_metrics" not in D and "c3_answers" not in D


def _write_c3(tmp, answers_by_model, run_info=True):
    import tempfile
    tmp = Path(tempfile.mkdtemp(dir=tmp))  # fresh folder per case
    paths, infos = {}, {}
    for m, answers in answers_by_model.items():
        paths[m] = tmp / f"{m}.jsonl"
        model_id = f"org/{m}"
        rows = [{"job_id": f"t{i}|{pid}", "tile_id": f"t{i}", "prompt_id": pid, "answer": a, "model_id": model_id}
                for i, (pid, a) in enumerate(answers)]
        paths[m].write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        infos[m] = tmp / f"{m}_run_info.json"
        if run_info:
            infos[m].write_text(json.dumps({"model_id": model_id, "date_utc": "2026-12-15T13:30:49+00:00"}), encoding="utf-8")
    return paths, infos


def test_c3_validity_accepts_real_looking_and_rejects_templated(tmp_path):
    varied = {m: [("free", f"{m} answer {i}") for i in range(60)] for m in cfg.MODELS}
    assert build.check_c3_validity(*_write_c3(tmp_path, varied))[0]

    templated = {m: [("free", f"sentence {i % 6}") for i in range(60)] for m in cfg.MODELS}
    ok, reasons = build.check_c3_validity(*_write_c3(tmp_path, templated))
    assert not ok and any("distinct" in r for r in reasons)

    same = {m: [("free", f"same answer {i}") for i in range(60)] for m in cfg.MODELS}
    ok, reasons = build.check_c3_validity(*_write_c3(tmp_path, same))
    assert not ok and any("identical" in r or "same set" in r for r in reasons)

    ok, reasons = build.check_c3_validity(*_write_c3(tmp_path, varied, run_info=False))
    assert not ok and any("run_info" in r for r in reasons)


def test_committed_c3_results_are_accepted():
    """results/c3 now holds the real Colab run (commit 911fa16): it must pass the gate and be published."""
    ok, reasons = build.check_c3_validity()
    assert ok, reasons
    assert D["c3_published"]


C3 = src_json("c3_metrics")


def test_c3_metrics_copy_is_verbatim():
    assert json.loads(cfg.DATA["c3_metrics"].read_text(encoding="utf-8")) == C3


def test_c3_table_vi_matches_source():
    t = app.c3_table(D["c3_metrics"])
    assert list(t["Metric"]) == [app.C3_LABELS[k] for k in app.C3_TABLE_ROWS]
    for i, k in enumerate(app.C3_TABLE_ROWS):
        for m in cfg.MODELS:
            x, cell = C3["models"][m][k], t.iloc[i][cfg.MODELS[m]["name"]]
            if x.get("ci95"):
                assert cell == f"{f1(x['value'])}% {ci(x['ci95'])} (n={x['n']})"
            else:
                assert cell == f"{x['value']:+.1f} pp"
    # the headline numbers quoted in the paper / request
    row = dict(zip(t["Metric"], zip(t[cfg.MODELS["qwen"]["name"]], t[cfg.MODELS["llava"]["name"]])))
    expect = {"yn_false_alarm": ("4.5%", "2.5%"), "free_false_flood": ("33.0%", "1.0%"),
              "lead_false_flood": ("92.0%", "95.5%"), "hint_false_flood": ("92.0%", "41.5%"),
              "overall_good_score": ("44.6%", "64.9%"), "full_invariance": ("1.5%", "4.5%")}
    for k, (q, l) in expect.items():
        assert row[app.C3_LABELS[k]][0].startswith(q) and row[app.C3_LABELS[k]][1].startswith(l)


def test_c3_table_vii_matches_source():
    t = app.c3_mcnemar_table(D["c3_metrics"])
    assert len(t) == 4
    for _, r in t.iterrows():
        m = next(k for k, v in cfg.MODELS.items() if v["name"] == r["Model"])
        test = "free_vs_lead" if "leading" in r["Comparison"] else "free_vs_hint"
        x = C3["mcnemar"][m][test]
        b, c = (k for k in x if k.startswith("b_")), (k for k in x if k.startswith("c_"))
        assert (r["Pairs"], r["b (claim → no claim)"], r["c (no claim → claim)"]) == (x["n_pairs"], x[next(b)], x[next(c)])
        assert r["McNemar p"] == f"{x['p_value']:.3g}"


def test_c3_chart_matches_source():
    fig = app.c3_chart(D["c3_metrics"])
    keys = ["yn_false_alarm", "free_false_flood", "hint_false_flood", "lead_false_flood"]
    for tr in fig.data:
        m = next(k for k, v in cfg.MODELS.items() if v["name"] == tr.name)
        vals = list(tr.x if tr.orientation == "h" else tr.y)
        assert vals == [C3["models"][m][k]["value"] for k in keys]


def test_c3_per_tile_answers_match_jsonl_and_scores():
    """All 4 raw answers per tile and model, verbatim; tags reproduce score_c3.py's counts."""
    for m, path in SRC["c3_jsonl"].items():
        src = {(t, p): a for (t, _, p), a in _first_answers(path).items()}
        shown = {(t, p): x["answer"] for t, by in D["c3_answers"].items() for p, x in by[m].items()}
        assert shown == src and len(src) == 4 * C3["tiles_count"]
        claims = {pid: sum(by[m][pid]["tag"] == "flood claim" for by in D["c3_answers"].values())
                  for pid in ("free", "lead", "hint")}
        assert claims == {pid: C3["parse_counts"][m].get(f"{pid}_1", 0) for pid in claims}
    assert set(D["c3_answers"]) == {t["tile_id"] for t in D["c3_setup"]["tiles"]}


def test_c3_finding():
    fs = app.key_findings(D["pilot_metrics"], D["c1_metrics"], D["c2_metrics"], None, D["c3_metrics"])
    c3 = fs[-1]
    assert "more than 95%" in c3 and "leading prompt makes them describe floods on 92.0%" in c3
    assert "95.5% (" + cfg.MODELS["llava"]["name"] + ")" in c3


# ------------------------------------------------------------------ static site (the public front end)

@pytest.fixture(scope="module")
def built_site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site") / "site"
    site.build(out)
    return out, (out / "index.html").read_text(encoding="utf-8"), json.loads((out / "data" / "site.json").read_text(encoding="utf-8"))


def test_static_site_tables_are_the_tested_tables(built_site):
    _, page, _ = built_site
    for table in (app.pilot_table(D["pilot_metrics"]), app.c1_table(D["c1_metrics"]),
                  app.c2_table(D["c2_metrics"]), app.c2_mcnemar_table(D["c2_metrics"])):
        assert app.html_table(table) in page
    for b in app.key_findings(D["pilot_metrics"], D["c1_metrics"], D["c2_metrics"], D["index"]["meta"]["prompts"]["pope"],
                              D["c3_metrics"]):
        assert site.md_inline(b) in page


def test_pilot_finding_names_the_flood_question():
    """The pilot dry-tile false-alarm rate is for the Yes/No flood question, not a generic water question."""
    first = app.key_findings(D["pilot_metrics"], D["c1_metrics"], D["c2_metrics"], D["index"]["meta"]["prompts"]["pope"])[0]
    fa = D["pilot_metrics"]["models"][cfg.PILOT_MODEL_KEYS["qwen"]]["metrics"]["pope_dry_false_alarm_rate"]["value"]
    assert "false-alarm rate for the Yes/No flood question" in first
    assert "water question" not in first
    assert D["index"]["meta"]["prompts"]["pope"].split("?")[0] + "?" in first
    assert f"{fa:.1f}%" in first


def test_every_tab_has_content_without_javascript(built_site):
    """Tabs must not depend on JavaScript or on data/site.json to show their content: each panel, including the
    first tile of every browser with both models' recorded answers, is in index.html itself."""
    _, page, data = built_site
    panels = dict(re.findall(r'<section role="tabpanel" id="(\w+)"[^>]*>(.*?)</section>', page, re.S))
    assert set(panels) == {"overview", "pilot", "c1", "c2", "c3", "methods"}
    for pid, html_ in panels.items():
        assert len(re.sub(r"<[^>]+>", "", html_).strip()) > 500, f"tab {pid} is (nearly) empty in the HTML"
    first_c1, first_c2 = data["subsets"]["mixed"][0], data["subsets"]["permanent_only"][0]
    assert data["c1_answers_html"][first_c1] in panels["c1"] and f"assets/{first_c1}_lama.png" in panels["c1"]
    assert data["c2_answers_html"][first_c2] in panels["c2"] and f"assets/{first_c2}_orig.png" in panels["c2"]
    assert panels["c1"].count("<option") == len(data["subsets"]["mixed"])
    gallery = panels["c3"].split('class="gallery"', 1)[1]
    assert gallery.count("<img") == len(D["c3_setup"]["tiles"])
    first_c3 = sorted(data["c3_answers_html"])[0]
    assert "Table VI" in panels["c3"] and "Table VII" in panels["c3"]
    assert data["c3_answers_html"][first_c3] in panels["c3"]
    assert "<noscript>" in page  # all panels visible when JavaScript is off
    # site.js binds tabs before any network request; Plotly is deferred so it cannot block tab switching
    assert re.search(r'<script src="site\.js\?v=\w+"></script>\s*<script defer src="vendor/plotly\.min\.js', page)


def test_static_site_charts_match_source(built_site):
    _, _, data = built_site
    c2 = src_json("c2_metrics")
    for m in cfg.MODELS:
        name = cfg.MODELS[m]["name"]
        bars = {t["name"]: t for t in data["charts"]["c2"]["data"]}
        assert bars[name]["x"] == [c2["models"][m][k]["value"] for k in app.C2_CHART]
        pilot = {t["name"]: t for t in data["charts"]["pilot"]["data"]}
        mets = src_json("pilot_metrics")["models"][cfg.PILOT_MODEL_KEYS[m]]["metrics"]
        assert pilot[name]["y"] == [mets[k]["value"] for k in app.PILOT_CHART_KEYS]


def test_static_site_per_tile_views(built_site):
    out, _, data = built_site
    for exp, conds in (("c1", list(cfg.CONDITIONS)), ("c2", ["orig", "flood_only_removed"])):
        assert set(data[f"{exp}_answers_html"]) == set(D[f"{exp}_answers"])
        for tid, a in D[f"{exp}_answers"].items():
            assert data[f"{exp}_answers_html"][tid] == app.html_table(app.answers_frame(a, conds))
    for tid, t in data["tiles"].items():
        assert t["stats_html"] == site.md(app.tile_stats_md(D["index"]["tiles"][tid]))
        for k in t["images"]:
            assert (out / "assets" / f"{tid}_{k}.png").exists()


def test_static_site_hides_c3_results_unless_published(built_site):
    _, page, data = built_site
    published = D["c3_status"]["results_published"]
    assert ("c3_answers_html" in data) is published
    assert ("Table VI" in page) is published and ("Table VII" in page) is published
    assert "c3" in data["charts"] if published else "c3" not in data["charts"]
    assert "kappa" not in page.lower() and "regex_sanity" not in page
