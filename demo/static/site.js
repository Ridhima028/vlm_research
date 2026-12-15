// Interactivity for the static demo. All text, numbers and tables are pre-rendered by
// scripts/build_static_site.py into index.html and data/site.json; this file only switches
// tabs, swaps tiles and draws the Plotly figures it is given.
(async function () {
  const site = await (await fetch("data/site.json")).json();
  const $ = (sel) => document.querySelector(sel);
  const drawn = new Set();

  // ------------------------------------------------------------ charts (drawn when visible)
  function drawCharts(panel) {
    panel.querySelectorAll(".chart").forEach((el) => {
      if (drawn.has(el.id)) return;
      const fig = site.charts[el.dataset.chart];
      Plotly.newPlot(el, fig.data, fig.layout, { responsive: true, displayModeBar: false });
      drawn.add(el.id);
    });
  }

  // ------------------------------------------------------------ tabs
  const tabs = [...document.querySelectorAll('nav.tabs button[role="tab"]')];
  function showTab(id, push) {
    tabs.forEach((b) => {
      const on = b.dataset.tab === id;
      b.setAttribute("aria-selected", on);
      b.tabIndex = on ? 0 : -1;
      document.getElementById(b.dataset.tab).hidden = !on;
    });
    const panel = document.getElementById(id);
    drawCharts(panel);
    panel.querySelectorAll(".chart").forEach((el) => Plotly.Plots.resize(el));
    if (push) history.replaceState(null, "", "#" + id);
  }
  tabs.forEach((b, i) => {
    b.addEventListener("click", () => showTab(b.dataset.tab, true));
    b.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      const next = tabs[(i + d + tabs.length) % tabs.length];
      next.focus();
      showTab(next.dataset.tab, true);
    });
  });

  // ------------------------------------------------------------ per-tile views
  function figure(src, caption) {
    return `<figure><img src="${src}" alt="${caption}" loading="lazy"><figcaption>${caption}</figcaption></figure>`;
  }
  function renderTile(prefix, tid, kinds, answers) {
    const t = site.tiles[tid];
    $(`#${prefix}-stats`).innerHTML = t.stats_html;
    $(`#${prefix}-imgs`).innerHTML = kinds
      .filter((k) => t.images.includes(k))
      .map((k) => figure(`assets/${tid}_${k}.png`, site.image_captions[k]))
      .join("");
    $(`#${prefix}-ans`).innerHTML = answers[tid];
  }
  function fillSelect(sel, ids) {
    sel.innerHTML = ids.map((id) => `<option value="${id}">${site.tiles[id].choice}</option>`).join("");
  }
  const pick = (ids) => ids[Math.floor(Math.random() * ids.length)];

  // C1
  const c1Sel = $("#c1-tile");
  fillSelect(c1Sel, site.subsets.mixed);
  const c1 = () => renderTile("c1", c1Sel.value, ["orig", "camo", "lama", "ctrl", "mask", "jrc"], site.c1_answers_html);
  c1Sel.addEventListener("change", c1);
  $("#c1-rand").addEventListener("click", () => { c1Sel.value = pick(site.subsets.mixed); c1(); });
  c1();

  // C2
  const c2Sel = $("#c2-tile");
  const subset = () => document.querySelector('input[name="c2-subset"]:checked').value;
  const c2 = () => renderTile("c2", c2Sel.value, ["orig", "mask", "jrc", "camo"], site.c2_answers_html);
  document.querySelectorAll('input[name="c2-subset"]').forEach((r) =>
    r.addEventListener("change", () => { fillSelect(c2Sel, site.subsets[subset()]); c2(); }));
  fillSelect(c2Sel, site.subsets[subset()]);
  c2Sel.addEventListener("change", c2);
  $("#c2-rand").addEventListener("click", () => { c2Sel.value = pick(site.subsets[subset()]); c2(); });
  c2();

  // C3 (per-tile answers only exist when real results were published)
  const c3Sel = $("#c3-tile");
  if (c3Sel && site.c3_answers_html) {
    const ids = Object.keys(site.c3_answers_html);
    fillSelect(c3Sel, ids);
    const c3 = () => renderTile("c3", c3Sel.value, ["orig"], site.c3_answers_html);
    c3Sel.addEventListener("change", c3);
    $("#c3-rand").addEventListener("click", () => { c3Sel.value = pick(ids); c3(); });
    c3();
  }

  const start = location.hash.slice(1);
  showTab(tabs.some((b) => b.dataset.tab === start) ? start : tabs[0].dataset.tab, false);
})();
