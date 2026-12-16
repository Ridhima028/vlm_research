// Interactivity for the static demo. All text, numbers, tables and the first tile of every browser are
// pre-rendered by scripts/build_static_site.py into index.html, so every tab has content without JavaScript.
// This file switches tabs at once (it waits for nothing), then, independently and each in its own try/catch,
// loads data/site.json to swap tiles and draws the Plotly charts once vendor/plotly.min.js (deferred) is there.
(function () {
  "use strict";
  var V = window.SITE_VERSION || "dev";
  var site = null;
  var drawn = {};
  function $(sel) { return document.querySelector(sel); }
  function log(where, e) { if (window.console) console.error("[demo] " + where + ":", e); }

  // ------------------------------------------------------------ charts (drawn when visible and ready)
  function drawCharts(panel) {
    if (!panel || !site || !window.Plotly) return;
    var els = panel.querySelectorAll(".chart");
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      try {
        if (!drawn[el.id]) {
          var fig = site.charts[el.getAttribute("data-chart")];
          if (!fig) continue;
          window.Plotly.newPlot(el, fig.data, fig.layout, { responsive: true, displayModeBar: false });
          drawn[el.id] = true;
        } else {
          window.Plotly.Plots.resize(el);
        }
      } catch (e) { log("chart " + el.id, e); }
    }
  }
  function currentPanel() {
    var b = document.querySelector('nav.tabs button[aria-selected="true"]');
    return b ? document.getElementById(b.getAttribute("data-tab")) : null;
  }

  // ------------------------------------------------------------ tabs (bound immediately)
  var tabs = Array.prototype.slice.call(document.querySelectorAll('nav.tabs button[role="tab"]'));
  function showTab(id, push) {
    tabs.forEach(function (b) {
      var on = b.getAttribute("data-tab") === id;
      b.setAttribute("aria-selected", on ? "true" : "false");
      b.tabIndex = on ? 0 : -1;
      var p = document.getElementById(b.getAttribute("data-tab"));
      if (p) p.hidden = !on;
    });
    if (push) {
      try { history.replaceState(null, "", "#" + id); } catch (e) { /* sandboxed frames may refuse */ }
    }
    drawCharts(document.getElementById(id));
  }
  tabs.forEach(function (b, i) {
    b.addEventListener("click", function () { showTab(b.getAttribute("data-tab"), true); });
    b.addEventListener("keydown", function (e) {
      var d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      var next = tabs[(i + d + tabs.length) % tabs.length];
      next.focus();
      showTab(next.getAttribute("data-tab"), true);
    });
  });
  var start = location.hash.slice(1);
  var known = tabs.some(function (b) { return b.getAttribute("data-tab") === start; });
  if (tabs.length) showTab(known ? start : tabs[0].getAttribute("data-tab"), false);

  // ------------------------------------------------------------ per-tile views (need data/site.json)
  function figure(src, caption) {
    return '<figure><img src="' + src + '" alt="' + caption + '" loading="lazy"><figcaption>' + caption +
      "</figcaption></figure>";
  }
  function renderTile(prefix, tid, kinds, answers) {
    var t = site.tiles[tid];
    if (!t) return;
    $("#" + prefix + "-stats").innerHTML = t.stats_html;
    $("#" + prefix + "-imgs").innerHTML = kinds
      .filter(function (k) { return t.images.indexOf(k) >= 0; })
      .map(function (k) { return figure("assets/" + tid + "_" + k + ".png", site.image_captions[k]); })
      .join("");
    $("#" + prefix + "-ans").innerHTML = answers[tid] || "";
  }
  function fillSelect(sel, ids) {
    sel.innerHTML = ids.map(function (id) {
      return '<option value="' + id + '">' + site.tiles[id].choice + "</option>";
    }).join("");
  }
  function pick(ids) { return ids[Math.floor(Math.random() * ids.length)]; }

  function setupBrowser(prefix, getIds, kinds, answers, subsetRadios) {
    var sel = $("#" + prefix + "-tile");
    if (!sel || !answers) return;
    var render = function () { renderTile(prefix, sel.value, kinds, answers); };
    sel.addEventListener("change", render);
    $("#" + prefix + "-rand").addEventListener("click", function () {
      var ids = getIds(), cur = sel.value, next = cur;
      for (var k = 0; k < 5 && next === cur && ids.length > 1; k++) next = pick(ids);
      sel.value = next;
      render();
    });
    if (subsetRadios) {
      subsetRadios.forEach(function (r) {
        r.addEventListener("change", function () { fillSelect(sel, getIds()); render(); });
      });
    }
    // Browsers may restore a previous radio/select state on reload: re-sync the list and the shown tile.
    var keep = sel.value, ids = getIds();
    fillSelect(sel, ids);
    sel.value = ids.indexOf(keep) >= 0 ? keep : ids[0];
    render();
  }

  function setupAll() {
    try {
      setupBrowser("c1", function () { return site.subsets.mixed; }, ["orig", "camo", "lama", "ctrl", "mask", "jrc"],
        site.c1_answers_html);
    } catch (e) { log("C1 browser", e); }
    try {
      var radios = Array.prototype.slice.call(document.querySelectorAll('input[name="c2-subset"]'));
      var subset = function () {
        var c = document.querySelector('input[name="c2-subset"]:checked');
        return c ? c.value : "permanent_only";
      };
      setupBrowser("c2", function () { return site.subsets[subset()]; }, ["orig", "mask", "jrc", "camo"],
        site.c2_answers_html, radios);
    } catch (e) { log("C2 browser", e); }
    try {
      if (site.c3_answers_html) {
        setupBrowser("c3", function () { return Object.keys(site.c3_answers_html); }, ["orig"], site.c3_answers_html);
      }
    } catch (e) { log("C3 browser", e); }
    drawCharts(currentPanel());
  }

  // Until site.json arrives the browsing controls cannot swap tiles, so they stay disabled (the first tile shows).
  var controls = document.querySelectorAll(".controls select, .controls button, input[name='c2-subset']");
  function setControls(off) { for (var c = 0; c < controls.length; c++) controls[c].disabled = off; }
  setControls(true);

  fetch("data/site.json?v=" + V)
    .then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.json(); })
    .then(function (data) { site = data; setControls(false); setupAll(); })
    .catch(function (e) { log("loading data/site.json", e); });

  // Plotly is loaded with defer, after this file: draw once it (and the page) is ready.
  function onReady() { drawCharts(currentPanel()); }
  window.addEventListener("DOMContentLoaded", onReady);
  window.addEventListener("load", onReady);
})();
