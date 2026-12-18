/* VirtualCell3D outputs results site — vanilla JS, no external dependencies. */
(function () {
  "use strict";

  var D = window.VCELL_SITE_DATA;
  if (!D) {
    return;
  }

  var SVG_NS = "http://www.w3.org/2000/svg";

  /* ------------------------------------------------------------ helpers */
  function $(sel, root) {
    return (root || document).querySelector(sel);
  }

  function applyAttrs(node, attrs) {
    if (!attrs) {
      return;
    }
    Object.keys(attrs).forEach(function (k) {
      var v = attrs[k];
      if (v === null || v === undefined || v === false) {
        return;
      }
      if (k === "class") {
        node.setAttribute("class", v);
      } else if (k === "text") {
        node.textContent = String(v);
      } else if (k === "html") {
        node.innerHTML = v;
      } else if (k.indexOf("on") === 0 && typeof v === "function") {
        node.addEventListener(k.slice(2), v);
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    });
  }

  function appendChildren(node, children) {
    for (var i = 0; i < children.length; i++) {
      var c = children[i];
      if (c === null || c === undefined || c === false) {
        continue;
      }
      if (Array.isArray(c)) {
        appendChildren(node, c);
      } else if (typeof c === "string" || typeof c === "number") {
        node.appendChild(document.createTextNode(String(c)));
      } else if (c instanceof Node) {
        node.appendChild(c);
      }
    }
  }

  function h(tag, attrs) {
    var node = document.createElement(tag);
    applyAttrs(node, attrs);
    appendChildren(node, Array.prototype.slice.call(arguments, 2));
    return node;
  }

  function svg(tag, attrs) {
    var node = document.createElementNS(SVG_NS, tag);
    applyAttrs(node, attrs);
    appendChildren(node, Array.prototype.slice.call(arguments, 2));
    return node;
  }

  function clear(node) {
    if (!node) {
      return;
    }
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function isNum(v) {
    return typeof v === "number" && isFinite(v);
  }

  function fmt(v, d) {
    if (v === null || v === undefined || (typeof v === "number" && !isFinite(v))) {
      return "—";
    }
    if (typeof v === "string") {
      var n = Number(v);
      if (v.trim() === "" || isNaN(n)) {
        return v;
      }
      v = n;
    }
    if (typeof v !== "number") {
      return String(v);
    }
    if (d === "int") {
      return String(Math.round(v));
    }
    if (d === "pct") {
      return (v * 100).toFixed(1) + "%";
    }
    if (d === "pval") {
      return v < 0.001 ? v.toExponential(2) : v.toFixed(3);
    }
    var digits = d === undefined || d === null ? 3 : d;
    return v.toFixed(digits);
  }

  function signed(v, d) {
    if (!isNum(v)) {
      return "—";
    }
    var s = v.toFixed(d === undefined ? 4 : d);
    if (v > 0 && Number(s) !== 0) {
      return "+" + s;
    }
    return s === "-" + Math.abs(v).toFixed(d === undefined ? 4 : d) ? s : s;
  }

  function signedShort(v, d) {
    if (!isNum(v)) {
      return "—";
    }
    var digits = d === undefined ? 3 : d;
    var abs = Math.abs(v).toFixed(digits);
    if (Number(abs) === 0) {
      return (0).toFixed(digits);
    }
    return (v > 0 ? "+" : "−") + abs;
  }

  function signedAbs(v, d) {
    if (!isNum(v)) {
      return "—";
    }
    var digits = d === undefined ? 3 : d;
    var abs = Math.abs(v).toFixed(digits);
    if (Number(abs) === 0) {
      return (0).toFixed(digits);
    }
    return (v > 0 ? "+" : "-") + abs;
  }

  function ci(a, b, d) {
    if (!isNum(a) || !isNum(b)) {
      return "";
    }
    return "[" + a.toFixed(d === undefined ? 4 : d) + ", " + b.toFixed(d === undefined ? 4 : d) + "]";
  }

  function humanBytes(n) {
    if (!isNum(n)) {
      return "";
    }
    if (n < 1024) {
      return n + " B";
    }
    if (n < 1024 * 1024) {
      return (n / 1024).toFixed(1) + " KB";
    }
    return (n / (1024 * 1024)).toFixed(2) + " MB";
  }

  function pill(text, kind, cls) {
    return h("span", { class: "pill " + (kind || "neutral") + (cls ? " " + cls : ""), text: text });
  }

  function passPill(ok, yes, no) {
    return pill(ok ? (yes || "PASS") : (no || "FAIL"), ok ? "pass" : "fail", "sm");
  }

  function kvGrid(container, pairs) {
    clear(container);
    pairs.forEach(function (p) {
      container.appendChild(
        h(
          "div",
          { class: "kv-item" },
          h("span", { class: "k", text: p.k }),
          p.node ? h("span", { class: "v" }, p.node) : h("span", { class: "v", text: p.v === null || p.v === undefined ? "—" : String(p.v) })
        )
      );
    });
  }

  function buildTable(container, cols, rows, opts) {
    opts = opts || {};
    clear(container);
    var table = h("table");
    var thead = h("thead");
    var trh = h("tr");
    cols.forEach(function (c) {
      trh.appendChild(h("th", { class: c.num ? "num" : "", text: c.label }));
    });
    thead.appendChild(trh);
    table.appendChild(thead);
    var tbody = h("tbody");
    if (!rows || !rows.length) {
      tbody.appendChild(h("tr", null, h("td", { class: "tbl-note", colspan: cols.length, text: opts.empty || "No rows." })));
    } else {
      rows.forEach(function (row, i) {
        var tr = h("tr", { class: opts.rowClass ? opts.rowClass(row, i) : null });
        cols.forEach(function (c) {
          var content;
          if (c.render) {
            content = c.render(row[c.key], row, i);
          } else {
            var v = row[c.key];
            if (typeof c.fmt === "function") {
              content = c.fmt(v, row);
            } else if (isNum(v)) {
              content = fmt(v, c.digits === undefined ? 3 : c.digits);
            } else if (typeof v === "boolean") {
              content = v ? "yes" : "no";
            } else if (v === null || v === undefined) {
              content = "—";
            } else {
              content = String(v);
            }
          }
          var classes = [];
          if (c.num) classes.push("num");
          if (c.wrap) classes.push("wrap");
          if (c.mono) classes.push("mono");
          var td = h("td", { class: classes.join(" ") });
          if (content instanceof Node) {
            td.appendChild(content);
          } else {
            td.textContent = content === null || content === undefined ? "—" : String(content);
          }
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    }
    table.appendChild(tbody);
    container.appendChild(table);
    if (opts.caption) {
      container.appendChild(h("div", { class: "tbl-note", text: opts.caption }));
    }
  }

  function renderCards(container, items) {
    clear(container);
    items.forEach(function (it) {
      var cls = it.pass === true ? " pass" : it.pass === false ? " fail" : "";
      var card = h("div", { class: "verdict-card" + cls });
      card.appendChild(h("div", { class: "vc-label", text: it.label }));
      var valueText = it.value !== undefined && it.value !== null ? it.value : it.pass === true ? "PASS" : it.pass === false ? "FAIL" : "";
      card.appendChild(h("div", { class: "vc-value", text: valueText }));
      if (it.text) {
        card.appendChild(h("div", { class: "vc-text", text: it.text }));
      }
      container.appendChild(card);
    });
  }

  function segment(container, options, active, onChange) {
    clear(container);
    options.forEach(function (opt) {
      container.appendChild(
        h("button", {
          type: "button",
          class: opt.value === active ? "active" : "",
          text: opt.label,
          onclick: function () {
            onChange(opt.value);
          }
        })
      );
    });
  }

  function makeChart(width, height) {
    return svg("svg", { viewBox: "0 0 " + width + " " + height, role: "img" });
  }

  function legendItem(color, label, dashed) {
    var sw = h("span", { class: "swatch" });
    sw.style.background = color;
    if (dashed) {
      sw.style.background = "transparent";
      sw.style.border = "1px dashed " + color;
    }
    return h("span", null, sw, label);
  }

  function niceTicks(lo, hi, n) {
    if (!(hi > lo)) {
      hi = lo + 1;
    }
    var step = (hi - lo) / n;
    var ticks = [];
    for (var i = 0; i <= n; i++) {
      ticks.push(lo + step * i);
    }
    return ticks;
  }

  /* ---------------------------------------------------------- overview */
  function renderOverview() {
    renderCards($("#verdict-badges"), D.verdicts || []);

    var p = D.provenance || {};
    var splits = p.splits || {};
    kvGrid($("#provenance-line"), [
      { k: "dataset", v: p.dataset_version },
      { k: "checkpoint", v: p.checkpoint_hash },
      { k: "seed", v: p.seed },
      { k: "synthetic fixture", v: p.is_fixture === undefined ? "—" : p.is_fixture ? "yes (deterministic)" : "no" },
      { k: "genes / perturbations", v: (p.n_genes || "—") + " / " + (p.n_perturbations || "—") },
      { k: "splits (by perturbation)", v: "train " + splits.train + " · val " + splits.val + " · calib " + splits.calib + " · test " + splits.test },
      { k: "calibration", v: p.calibration ? "scale x" + fmt(p.calibration.scale, 3) + " · level " + fmt(p.calibration.level, 2) + " · calib coverage " + fmt(p.calibration.calibrated_coverage_calib, 3) : "—" },
      { k: "summary generated", v: D.meta ? D.meta.generated_at : "—" },
      { k: "site generated", v: D.meta ? D.meta.site_generated_at : "—" },
      { k: "runtime (build outputs)", v: D.meta && isNum(D.meta.runtime_sec) ? D.meta.runtime_sec.toFixed(1) + " s" : "—" }
    ]);

    var rubricHost = $("#rubric-cards");
    clear(rubricHost);
    (D.rubric || []).forEach(function (r) {
      var card = h("div", { class: "rubric-card" });
      card.appendChild(
        h("div", { class: "rubric-head" }, h("span", { class: "rubric-title", text: r.title }), h("span", { class: "rubric-points", text: r.points + " pts" }))
      );
      card.appendChild(h("div", { class: "rubric-criteria", text: r.criteria }));
      var res = h("div", { class: "rubric-result" });
      (r.result || []).forEach(function (kv) {
        res.appendChild(h("span", { class: "kv-chip", text: kv }));
      });
      card.appendChild(res);
      var ev = h("div", { class: "rubric-evidence" });
      (r.evidence || []).forEach(function (e) {
        if (e.charAt(e.length - 1) === "/") {
          ev.appendChild(h("span", { class: "kv-chip", text: e }));
        } else {
          ev.appendChild(h("a", { href: "/outputs-files/" + e, text: e }));
        }
      });
      card.appendChild(ev);
      rubricHost.appendChild(card);
    });

    var caveatHost = $("#caveats-list");
    clear(caveatHost);
    (D.caveats || []).forEach(function (c) {
      caveatHost.appendChild(h("li", { text: c }));
    });

    var fg = $("#footer-generated");
    if (fg && D.meta) {
      fg.textContent = "Generated " + D.meta.site_generated_at + " from outputs/summary.json (" + D.meta.generated_at + ")";
    }
  }

  /* ------------------------------------------------------------ stage 1 */
  var MODELS = [
    { id: "ensemble-v1", label: "Deep ensemble (headline)", color: "#f97316" },
    { id: "baseline_mean", label: "Perturbation-Mean", color: "#94a3b8" },
    { id: "baseline_ridge", label: "Ridge-Linear", color: "#38bdf8" },
    { id: "baseline_knn", label: "kNN", color: "#a78bfa" }
  ];

  var STAGE1_METRICS = [
    { key: "pds_l1", label: "PDS (pds_l1) — higher is better" },
    { key: "de_wilcoxon_overlap", label: "DE overlap (Wilcoxon) — higher is better" },
    { key: "expr_mae", label: "Expression MAE — lower is better" }
  ];

  function stage1BarChart() {
    var rows = (D.stage1 && D.stage1.aggregate) || [];
    var byModel = {};
    rows.forEach(function (r) {
      byModel[r.model_id] = r;
    });
    var W = 900;
    var H = 310;
    var root = makeChart(W, H);
    var panelW = W / STAGE1_METRICS.length;
    var baseY = 255;
    var topY = 42;
    STAGE1_METRICS.forEach(function (m, mi) {
      var x0 = mi * panelW;
      var maxV = 0;
      MODELS.forEach(function (mod) {
        var r = byModel[mod.id];
        if (r && isNum(r[m.key]) && r[m.key] > maxV) {
          maxV = r[m.key];
        }
      });
      maxV = maxV > 0 ? maxV * 1.18 : 1;
      root.appendChild(svg("text", { x: x0 + panelW / 2, y: 20, "text-anchor": "middle", class: "axis-label", text: m.label }));
      root.appendChild(svg("line", { x1: x0 + 14, x2: x0 + panelW - 14, y1: baseY, y2: baseY, class: "tick-line" }));
      root.appendChild(svg("line", { x1: x0 + 14, x2: x0 + panelW - 14, y1: topY, y2: topY, stroke: "#1e293b", "stroke-dasharray": "3 3", "stroke-width": 1 }));
      root.appendChild(svg("text", { x: x0 + 16, y: topY - 4, text: fmt(maxV, 2) }));
      root.appendChild(svg("text", { x: x0 + 16, y: baseY + 12, text: "0" }));
      var groupW = 4 * 46;
      var gx = x0 + (panelW - groupW) / 2;
      MODELS.forEach(function (mod, i) {
        var r = byModel[mod.id];
        var v = r && isNum(r[m.key]) ? r[m.key] : 0;
        var hgt = Math.max(1.5, ((baseY - topY) * v) / maxV);
        var bx = gx + i * 46;
        root.appendChild(
          svg(
            "rect",
            { x: bx, y: baseY - hgt, width: 38, height: hgt, rx: 3, fill: mod.color, "fill-opacity": i === 0 ? 0.95 : 0.78 },
            svg("title", { text: mod.label + " · " + m.label + ": " + fmt(v, 4) })
          )
        );
        root.appendChild(svg("text", { x: bx + 19, y: baseY - hgt - 5, "text-anchor": "middle", "font-size": 9, "font-family": "ui-monospace, monospace", fill: "#cbd5e1", text: fmt(v, 3) }));
      });
    });
    return root;
  }

  function renderStage1() {
    var s1 = D.stage1;
    if (!s1) {
      return;
    }
    var v = s1.verdict || {};
    var badgeRow = $("#stage1-verdict");
    clear(badgeRow);
    badgeRow.appendChild(pill(v.pass ? "STAGE 1 PASS" : "STAGE 1 FAIL", v.pass ? "pass" : "fail"));
    if (v.engine) {
      badgeRow.appendChild(pill("engine: " + v.engine + " · split: " + v.split, "neutral"));
    }
    Object.keys(v.checks || {}).forEach(function (k) {
      badgeRow.appendChild(pill(k + ": " + (v.checks[k] ? "pass" : "FAIL"), v.checks[k] ? "pass" : "fail", "sm"));
    });

    var chartHost = $("#chart-stage1");
    clear(chartHost);
    chartHost.appendChild(stage1BarChart());
    var leg = $("#legend-stage1");
    clear(leg);
    MODELS.forEach(function (m) {
      leg.appendChild(legendItem(m.color, m.label));
    });

    var ceCols = [
      { key: "model_id", label: "Model", mono: true, render: function (v) {
          var m = MODELS.filter(function (x) { return x.id === v; })[0];
          return m ? m.label : v;
        } },
      { key: "pds_l1", label: "PDS L1 ↑", num: true, digits: 4 },
      { key: "pds_l2", label: "PDS L2 ↑", num: true, digits: 4 },
      { key: "pds_cosine", label: "PDS cosine ↑", num: true, digits: 4 },
      { key: "de_wilcoxon_overlap", label: "DE overlap ↑", num: true, digits: 4 },
      { key: "de_wilcoxon_precision", label: "DE precision ↑", num: true, digits: 4 },
      { key: "expr_mae", label: "Expr MAE ↓", num: true, digits: 4 },
      { key: "delta_mae", label: "Delta MAE ↓", num: true, digits: 4 },
      { key: "delta_pearson", label: "Delta Pearson ↑", num: true, digits: 4 }
    ];
    buildTable($("#table-ce-aggregate"), ceCols, s1.aggregate || [], {
      rowClass: function (r) {
        return r.model_id === "ensemble-v1" ? "highlight" : "";
      }
    });

    var cmpCols = [
      { key: "baseline", label: "Baseline", mono: true },
      { key: "metric", label: "Metric", mono: true },
      { key: "headline_mean", label: "Headline ↑/↓", num: true, digits: 4 },
      { key: "baseline_mean", label: "Baseline", num: true, digits: 4 },
      { key: "delta", label: "Delta", num: true, digits: 4 },
      { key: "ci_low", label: "95% CI low", num: true, digits: 4 },
      { key: "ci_high", label: "95% CI high", num: true, digits: 4 },
      { key: "improved_with_95ci", label: "Improved w/ 95% CI", render: function (v2) { return passPill(Boolean(v2), "yes", "no"); } },
      { key: "strictly_better_mean", label: "Strictly better", render: function (v2) { return passPill(Boolean(v2), "yes", "no"); } }
    ];
    buildTable($("#table-ce-comparisons"), cmpCols, s1.comparisons || [], {
      rowClass: function (r) {
        return r.baseline === "baseline_mean" && r.metric === "pds_l1" ? "highlight" : "";
      }
    });

    var intCols = [
      { key: "label", label: "Model", wrap: true },
      { key: "n_heldout", label: "Held-out", num: true, digits: "int" },
      { key: "pearson_top100_mean", label: "Pearson@100", num: true, digits: 4 },
      { key: "pearson_top100_ci_low", label: "CI low", num: true, digits: 4 },
      { key: "pearson_top100_ci_high", label: "CI high", num: true, digits: 4 },
      { key: "pearson_top500_mean", label: "Pearson@500", num: true, digits: 4 },
      { key: "direction_concordance_mean", label: "Direction concord.", num: true, digits: 4 },
      { key: "recall_at_1_mean", label: "Recall@1", num: true, digits: 3 },
      { key: "coverage_90_raw_mean", label: "Cov@90 raw", num: true, digits: 3 },
      { key: "coverage_90_calibrated_mean", label: "Cov@90 calibrated", num: true, digits: 3 }
    ];
    buildTable($("#table-internal"), intCols, s1.internal_models || [], {
      rowClass: function (r) {
        return r.model_id === "ensemble-v1" ? "highlight" : "";
      }
    });

    var cal = s1.calibration || {};
    var cc = cal.calibration || {};
    kvGrid($("#stage1-calibration"), [
      { k: "status", v: cal.calibration_status },
      { k: "method", v: cc.method },
      { k: "scale", v: cc.scale !== undefined ? "x" + fmt(cc.scale, 4) : "—" },
      { k: "level / z", v: (cc.level !== undefined ? fmt(cc.level, 2) : "—") + " / " + fmt(cc.z_value, 4) },
      { k: "raw coverage (calib)", v: fmt(cc.raw_coverage_calib, 4) },
      { k: "calibrated coverage (calib)", v: fmt(cc.calibrated_coverage_calib, 4) },
      { k: "n pairs", v: cc.n_pairs },
      { k: "note", v: cal.note }
    ]);
  }

  /* ------------------------------------------------------------ stage 2 */
  var CURVE_SERIES = [
    { key: "adaptive", label: "Adaptive (V-optimal)", color: "#f97316" },
    { key: "random", label: "Uniform Random", color: "#94a3b8" },
    { key: "linear", label: "Ridge-Linear", color: "#38bdf8" }
  ];

  var stage2Line = "K562";

  function curvesChart(line) {
    var curves = (D.stage2 && D.stage2.curves && D.stage2.curves[line]) || {};
    var W = 860;
    var H = 380;
    var ml = 62;
    var mr = 20;
    var mt = 18;
    var mb = 46;
    var iw = W - ml - mr;
    var ih = H - mt - mb;
    var root = makeChart(W, H);
    var rounds = [];
    CURVE_SERIES.forEach(function (s) {
      ((curves[s.key] || [])).forEach(function (p) {
        if (rounds.indexOf(p.round) < 0) {
          rounds.push(p.round);
        }
      });
    });
    rounds.sort(function (a, b) {
      return a - b;
    });
    if (!rounds.length) {
      root.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle", text: "No curve data" }));
      return root;
    }
    var ymin = Infinity;
    var ymax = -Infinity;
    CURVE_SERIES.forEach(function (s) {
      (curves[s.key] || []).forEach(function (p) {
        [p.mean, p.lo, p.hi].forEach(function (v) {
          if (isNum(v)) {
            if (v < ymin) ymin = v;
            if (v > ymax) ymax = v;
          }
        });
      });
    });
    var pad = (ymax - ymin) * 0.08 || 0.02;
    ymin -= pad;
    ymax += pad;
    var rmin = rounds[0];
    var rmax = rounds[rounds.length - 1];
    function X(r) {
      return ml + ((r - rmin) / (rmax - rmin || 1)) * iw;
    }
    function Y(v) {
      return mt + ih - ((v - ymin) / (ymax - ymin || 1)) * ih;
    }
    niceTicks(ymin, ymax, 5).forEach(function (t) {
      root.appendChild(svg("line", { x1: ml, x2: ml + iw, y1: Y(t), y2: Y(t), class: "tick-line" }));
      root.appendChild(svg("text", { x: ml - 8, y: Y(t) + 3, "text-anchor": "end", text: t.toFixed(3) }));
    });
    rounds.forEach(function (r) {
      root.appendChild(svg("line", { x1: X(r), x2: X(r), y1: mt + ih, y2: mt + ih + 4, class: "tick-line" }));
      root.appendChild(svg("text", { x: X(r), y: mt + ih + 16, "text-anchor": "middle", text: String(r) }));
    });
    root.appendChild(svg("text", { x: ml + iw / 2, y: H - 8, "text-anchor": "middle", class: "axis-label", text: "Active-learning round (batch size 20)" }));
    root.appendChild(
      svg("text", { x: 15, y: mt + ih / 2, "text-anchor": "middle", class: "axis-label", transform: "rotate(-90 15 " + (mt + ih / 2) + ")", text: "Probe Pearson@top100" })
    );

    var adaptive = curves.adaptive || [];
    if (adaptive.length > 1) {
      var pts = adaptive.map(function (p) {
        return X(p.round) + "," + Y(p.hi);
      });
      adaptive
        .slice()
        .reverse()
        .forEach(function (p) {
          pts.push(X(p.round) + "," + Y(p.lo));
        });
      root.appendChild(svg("polygon", { points: pts.join(" "), fill: "#f97316", "fill-opacity": 0.14 }));
    }
    CURVE_SERIES.forEach(function (s, si) {
      var arr = curves[s.key] || [];
      if (!arr.length) {
        return;
      }
      root.appendChild(
        svg("polyline", {
          points: arr
            .map(function (p) {
              return X(p.round) + "," + Y(p.mean);
            })
            .join(" "),
          fill: "none",
          stroke: s.color,
          "stroke-width": si === 0 ? 2.6 : 2,
          "stroke-linejoin": "round"
        })
      );
      arr.forEach(function (p) {
        root.appendChild(
          svg(
            "circle",
            { cx: X(p.round), cy: Y(p.mean), r: si === 0 ? 4 : 3.2, fill: s.color, stroke: "#070b12", "stroke-width": 1 },
            svg("title", {
              text:
                s.label +
                " · round " +
                p.round +
                " (budget " +
                p.budget +
                "): Pearson@100 " +
                fmt(p.mean, 4) +
                " · 95% CI " +
                ci(p.lo, p.hi, 4) +
                " · " +
                p.n_seeds +
                " seeds"
            })
          )
        );
      });
    });
    return root;
  }

  function renderStage2() {
    var s2 = D.stage2;
    if (!s2) {
      return;
    }
    var lineHost = $("#stage2-lines");
    if (lineHost) {
      segment(
        lineHost,
        [
          { value: "K562", label: "K562" },
          { value: "RPE1", label: "RPE1" }
        ],
        stage2Line,
        function (v) {
          stage2Line = v;
          renderStage2();
        }
      );
    }
    $("#stage2-seed-note").textContent = "Official blind_seed=" + s2.blind_seed + " · " + s2.n_seeds + " replicate seeds (" + D.stage2.blind_seeds + ") · synthetic K562/RPE1 screens";

    var chartHost = $("#chart-curves");
    clear(chartHost);
    chartHost.appendChild(curvesChart(stage2Line));
    var leg = $("#legend-curves");
    clear(leg);
    CURVE_SERIES.forEach(function (s) {
      leg.appendChild(legendItem(s.color, s.label));
    });
    leg.appendChild(legendItem("#f97316", "Adaptive 95% CI band", true));

    var pl = (s2.per_line || {})[stage2Line] || {};
    var unc = ((D.uncertainty || {}).per_line || {})[stage2Line] || {};
    renderCards($("#stage2-cards"), [
      {
        label: "Stage 2 verdict — " + stage2Line,
        pass: Boolean(pl.stage2_pass),
        text: "Adaptive ALC " + fmt(pl.adaptive_alc, 4) + " vs Random " + fmt(pl.random_alc, 4) + " vs Linear " + fmt(pl.linear_alc, 4)
      },
      {
        label: "Adaptive − Uniform Random",
        value: signedAbs(pl.adaptive_minus_random, 4),
        text: "95% CI " + ci((pl.adaptive_minus_random_ci || [])[0], (pl.adaptive_minus_random_ci || [])[1], 4) + " · ahead in rounds: " + ((pl.beats_random_rounds || []).join(", ") || "none")
      },
      {
        label: "Adaptive − Ridge-Linear",
        value: signedAbs(pl.adaptive_minus_linear, 4),
        text: "95% CI " + ci((pl.adaptive_minus_linear_ci || [])[0], (pl.adaptive_minus_linear_ci || [])[1], 4)
      },
      {
        label: "Uncertainty tracks OOD error — " + stage2Line,
        pass: Boolean(pl.uncertainty_pass),
        text: "Spearman ρ " + fmt(unc.spearman, 3) + " (95% CI " + ci((unc.spearman_ci || [])[0], (unc.spearman_ci || [])[1], 3) + "), coverage@90 " + fmt(unc.coverage_90_final_mean, 3)
      }
    ]);

    var alcCols = [
      { key: "cell_line", label: "Line" },
      { key: "policy", label: "Policy", mono: true },
      { key: "label", label: "Label", wrap: true },
      { key: "n_seeds", label: "Seeds", num: true, digits: "int" },
      { key: "alc_auc_pearson_top100_mean", label: "ALC-AUC", num: true, digits: 4 },
      { key: "alc_auc_pearson_top100_ci_low", label: "CI low", num: true, digits: 4 },
      { key: "alc_auc_pearson_top100_ci_high", label: "CI high", num: true, digits: 4 },
      { key: "final_pearson_top100_mean", label: "Final round Pearson@100", num: true, digits: 4 },
      { key: "final_coverage_90_mean", label: "Final coverage@90", num: true, digits: 3 },
      { key: "unc_spearman", label: "Uncertainty Spearman", num: true, digits: 3 }
    ];
    buildTable($("#table-stage2-alc"), alcCols, s2.alc_rows || [], {
      rowClass: function (r) {
        return r.policy === "adaptive" ? "highlight" : "";
      }
    });

    var compCols = [
      { key: "cell_line", label: "Line" },
      { key: "policy", label: "Policy", mono: true },
      { key: "baseline", label: "Baseline", mono: true },
      { key: "metric", label: "Metric", mono: true },
      { key: "delta", label: "Delta", num: true, digits: 4 },
      { key: "ci_low", label: "CI low", num: true, digits: 4 },
      { key: "ci_high", label: "CI high", num: true, digits: 4 },
      { key: "improved", label: "Improved", render: function (v) { return passPill(Boolean(v), "yes", "no"); } },
      { key: "strictly_greater", label: "Strictly greater", render: function (v) { return passPill(Boolean(v), "yes", "no"); } }
    ];
    buildTable($("#table-stage2-comparisons"), compCols, s2.comparisons || []);

    renderRoundDeltaTable();

    var verdictHost = $("#stage2-verdicts");
    clear(verdictHost);
    ["K562", "RPE1"].forEach(function (ln) {
      var checks = (((s2.verdicts || {})[ln] || {}).checks) || {};
      Object.keys(checks).forEach(function (k) {
        var val = checks[k];
        var node = Array.isArray(val) ? pill("rounds " + val.join(", "), val.length ? "pass" : "fail", "sm") : passPill(Boolean(val), "yes", "no");
        verdictHost.appendChild(h("div", { class: "kv-item" }, h("span", { class: "k", text: ln + " · " + k }), h("span", { class: "v" }, node)));
      });
    });
    var ov = (s2.verdicts || {}).overall || {};
    Object.keys(ov).forEach(function (k) {
      var val = ov[k];
      if (typeof val === "boolean" || typeof val === "number" || typeof val === "string") {
        verdictHost.appendChild(h("div", { class: "kv-item" }, h("span", { class: "k", text: "overall · " + k }), h("span", { class: "v", text: String(val) })));
      }
    });
  }

  function renderRoundDeltaTable() {
    var rows = (D.stage2 && D.stage2.round_delta) || [];
    var filtered = rows.filter(function (r) {
      return r.cell_line === stage2Line && r.policy === "adaptive";
    });
    var byRound = {};
    filtered.forEach(function (r) {
      byRound[r.round] = byRound[r.round] || { round: r.round };
      byRound[r.round][r.baseline] = r;
    });
    var list = Object.keys(byRound)
      .map(function (k) {
        return byRound[k];
      })
      .sort(function (a, b) {
        return a.round - b.round;
      })
      .filter(function (x) {
        return x.round >= 1;
      });
    var cols = [
      { key: "round", label: "Round", num: true, digits: "int" },
      { key: "random", label: "Δ vs Random", num: true, render: function (v) { return v ? signedAbs(v.delta_mean, 4) : "—"; } },
      { key: "random_ci", label: "95% CI (Random)", num: true, render: function (v, row) { var r = row.random; return r ? ci(r.delta_ci_low, r.delta_ci_high, 4) : "—"; } },
      { key: "random_win", label: "Ahead of Random", render: function (v, row) { var r = row.random; return passPill(r && r.delta_mean > 0, "yes", "no"); } },
      { key: "linear", label: "Δ vs Linear", num: true, render: function (v, row) { return v ? signedAbs(v.delta_mean, 4) : "—"; } },
      { key: "linear_ci", label: "95% CI (Linear)", num: true, render: function (v, row) { var r = row.linear; return r ? ci(r.delta_ci_low, r.delta_ci_high, 4) : "—"; } },
      { key: "linear_win", label: "Ahead of Linear", render: function (v, row) { var r = row.linear; return passPill(r && r.delta_mean > 0, "yes", "no"); } }
    ];
    buildTable($("#table-stage2-rounds"), cols, list, { caption: "Showing " + stage2Line + " adaptive policy vs baselines (round 0 is the shared initial state and is omitted)." });
  }

  /* -------------------------------------------------------- uncertainty */
  var uncLine = "K562";
  var uncPolicy = "adaptive";

  function uncertaintyScatter(line, policy) {
    var pts = ((D.uncertainty || {}).points || {})[line] || {};
    var p = pts[policy] || { x: [], y: [] };
    var W = 640;
    var H = 380;
    var ml = 58;
    var mr = 18;
    var mt = 16;
    var mb = 46;
    var iw = W - ml - mr;
    var ih = H - mt - mb;
    var root = makeChart(W, H);
    var xs = p.x || [];
    var ys = p.y || [];
    if (!xs.length) {
      root.appendChild(svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle", text: "No points" }));
      return root;
    }
    var xmin = Math.min.apply(null, xs);
    var xmax = Math.max.apply(null, xs);
    var ymin = Math.min.apply(null, ys);
    var ymax = Math.max.apply(null, ys);
    var xp = (xmax - xmin) * 0.06 || 0.01;
    var yp = (ymax - ymin) * 0.06 || 0.01;
    xmin -= xp;
    xmax += xp;
    ymin = Math.max(0, ymin - yp);
    ymax += yp;
    function X(v) {
      return ml + ((v - xmin) / (xmax - xmin || 1)) * iw;
    }
    function Y(v) {
      return mt + ih - ((v - ymin) / (ymax - ymin || 1)) * ih;
    }
    niceTicks(ymin, ymax, 4).forEach(function (t) {
      root.appendChild(svg("line", { x1: ml, x2: ml + iw, y1: Y(t), y2: Y(t), class: "tick-line" }));
      root.appendChild(svg("text", { x: ml - 8, y: Y(t) + 3, "text-anchor": "end", text: t.toFixed(2) }));
    });
    niceTicks(xmin, xmax, 4).forEach(function (t) {
      root.appendChild(svg("line", { x1: X(t), x2: X(t), y1: mt + ih, y2: mt + ih + 4, class: "tick-line" }));
      root.appendChild(svg("text", { x: X(t), y: mt + ih + 16, "text-anchor": "middle", text: t.toFixed(2) }));
    });
    root.appendChild(
      svg("text", { x: ml + iw / 2, y: H - 8, "text-anchor": "middle", class: "axis-label", text: "PREDICTED uncertainty — per-probe RMS calibrated SD (round 10)" })
    );
    root.appendChild(
      svg("text", { x: 15, y: mt + ih / 2, "text-anchor": "middle", class: "axis-label", transform: "rotate(-90 15 " + (mt + ih / 2) + ")", text: "OBSERVED error — per-probe RMSE" })
    );
    var color = policy === "adaptive" ? "#f97316" : policy === "random" ? "#94a3b8" : "#38bdf8";
    for (var i = 0; i < xs.length; i++) {
      root.appendChild(
        svg(
          "circle",
          { cx: X(xs[i]), cy: Y(ys[i]), r: 3.2, fill: color, "fill-opacity": 0.62, stroke: "#070b12", "stroke-width": 0.4 },
          svg("title", { text: "Predicted RMS SD " + fmt(xs[i], 4) + " · actual RMSE " + fmt(ys[i], 4) + " · probe #" + (i + 1) })
        )
      );
    }
    return root;
  }

  function renderUncertainty() {
    var u = D.uncertainty;
    if (!u) {
      return;
    }
    var lineHost = $("#unc-lines");
    if (lineHost) {
      segment(
        lineHost,
        [
          { value: "K562", label: "K562" },
          { value: "RPE1", label: "RPE1" }
        ],
        uncLine,
        function (v) {
          uncLine = v;
          renderUncertainty();
        }
      );
    }
    var sel = $("#unc-policy");
    if (sel && !sel.options.length) {
      [
        { v: "adaptive", l: "Adaptive (primary)" },
        { v: "random", l: "Uniform Random" },
        { v: "linear", l: "Ridge-Linear" }
      ].forEach(function (o) {
        sel.appendChild(h("option", { value: o.v, text: o.l }));
      });
      sel.value = uncPolicy;
      sel.addEventListener("change", function (e) {
        uncPolicy = e.target.value;
        renderUncertainty();
      });
    }
    if (sel && sel.value !== uncPolicy) {
      sel.value = uncPolicy;
    }
    var host = $("#chart-uncertainty");
    clear(host);
    host.appendChild(uncertaintyScatter(uncLine, uncPolicy));
    var leg = $("#legend-uncertainty");
    clear(leg);
    var col = uncPolicy === "adaptive" ? "#f97316" : uncPolicy === "random" ? "#94a3b8" : "#38bdf8";
    leg.appendChild(legendItem(col, uncLine + " · " + uncPolicy + " · 192 held-out probes × " + (((D.stage2 || {}).n_seeds) || 6) + " seeds = " + (((u.points || {})[uncLine] || {})[uncPolicy] || { x: [] }).x.length + " points"));

    var calRows = u.calibration || [];
    var row = calRows.filter(function (r) {
      return r.cell_line === uncLine && r.policy === uncPolicy;
    })[0];
    var pairs = [];
    if (row) {
      pairs = [
        { k: "cell line / policy", v: row.cell_line + " / " + row.policy },
        { k: "n points", v: row.n },
        { k: "Pearson r", v: fmt(row.pearson, 4) + " · 95% CI " + ci(row.pearson_ci_low, row.pearson_ci_high, 4) + " · p=" + fmt(row.pearson_p, "pval") },
        { k: "Spearman ρ", v: fmt(row.spearman, 4) + " · 95% CI " + ci(row.spearman_ci_low, row.spearman_ci_high, 4) + " · p=" + fmt(row.spearman_p, "pval") },
        { k: "coverage@90 (final)", v: fmt(row.coverage_90_final_mean, 4) + " · 95% CI " + ci(row.coverage_90_final_ci_low, row.coverage_90_final_ci_high, 4) },
        { k: "per-seed Spearman", v: row.per_seed_spearman },
        { k: "positive correlation", node: passPill(Boolean(row.tracks_error_positive), "yes", "no") },
        { k: "95% CI excludes 0", node: passPill(Boolean(row.tracks_error_ci95), "yes", "no") }
      ];
    } else {
      pairs = [{ k: "status", v: "No calibration row" }];
    }
    kvGrid($("#unc-stats"), pairs);

    var cols = [
      { key: "cell_line", label: "Line" },
      { key: "policy", label: "Policy", mono: true },
      { key: "n", label: "n", num: true, digits: "int" },
      { key: "pearson", label: "Pearson r", num: true, digits: 4 },
      { key: "pearson_ci_low", label: "CI low", num: true, digits: 4 },
      { key: "pearson_ci_high", label: "CI high", num: true, digits: 4 },
      { key: "spearman", label: "Spearman ρ", num: true, digits: 4 },
      { key: "spearman_ci_low", label: "CI low", num: true, digits: 4 },
      { key: "spearman_ci_high", label: "CI high", num: true, digits: 4 },
      { key: "spearman_p", label: "Spearman p", num: true, digits: "pval" },
      { key: "coverage_90_final_mean", label: "Coverage@90", num: true, digits: 4 },
      { key: "tracks_error_ci95", label: "Tracks error (CI95)", render: function (v) { return passPill(Boolean(v), "yes", "no"); } }
    ];
    buildTable($("#table-unc-calibration"), cols, calRows, {
      rowClass: function (r) {
        return r.policy === "adaptive" ? "highlight" : "";
      }
    });
  }

  /* ------------------------------------------------------- unseen / swap */
  function renderUnseen() {
    var u = D.unseen;
    if (!u) {
      return;
    }
    renderCards($("#unseen-summary"), [
      { label: "Fresh single-seed runs", value: String(u.fresh_single_seed_runs), text: "blind seeds: " + ((u.unseen_seeds || []).join(", ")) + " × K562/RPE1" },
      { label: "Full pass (Stage 2 + uncertainty)", value: u.fresh_pass_count + " / " + u.fresh_single_seed_runs, text: "honest count — single seeds are noisy" },
      { label: "Stage 2 pass (adaptive > random)", value: u.fresh_stage2_pass_count + " / " + u.fresh_single_seed_runs, text: "strict ALC-AUC margin over Uniform Random" },
      { label: "Uncertainty pass", value: u.fresh_uncertainty_pass_count + " / " + u.fresh_single_seed_runs, text: "Spearman SD vs RMSE, 95% CI excludes 0" },
      { label: "Beats Random (strict / CI95)", value: u.fresh_adaptive_beats_random_strict_count + " / " + u.fresh_adaptive_beats_random_ci95_count + " of " + u.fresh_single_seed_runs, text: "all runs reported, no cherry-picking" },
      { label: "K562 ↔ RPE1 screens differ", value: u.cell_line_swap_all_screens_differ ? "yes" : "no", text: "live cell-line swap verified" }
    ]);

    var runCols = [
      { key: "cell_line", label: "Line" },
      { key: "blind_seed", label: "Blind seed", num: true, digits: "int" },
      { key: "adaptive_alc", label: "Adaptive ALC", num: true, digits: 4 },
      { key: "random_alc", label: "Random ALC", num: true, digits: 4 },
      { key: "linear_alc", label: "Linear ALC", num: true, digits: 4 },
      { key: "adaptive_minus_random", label: "Δ vs Random", num: true, render: function (v, r) { return signedAbs(r.adaptive_minus_random, 4) + " " + ci(r.adaptive_minus_random_ci_low, r.adaptive_minus_random_ci_high, 4); } },
      { key: "beats_random_rounds", label: "Ahead rounds", render: function (v) { return v ? String(v).split(";").join(", ") : "none"; } },
      { key: "uncertainty_spearman", label: "Uncertainty Spearman", num: true, digits: 3 },
      { key: "coverage_90_final", label: "Coverage@90", num: true, digits: 3 },
      { key: "stage2_pass", label: "Stage 2", render: function (v) { return passPill(Boolean(v)); } },
      { key: "uncertainty_pass", label: "Uncertainty", render: function (v) { return passPill(Boolean(v)); } },
      { key: "pass", label: "Full pass", render: function (v) { return passPill(Boolean(v)); } }
    ];
    buildTable($("#table-unseen-runs"), runCols, u.rows || [], {
      rowClass: function (r) {
        return r.pass ? "highlight" : "";
      }
    });

    var swapCols = [
      { key: "blind_seed", label: "Blind seed", num: true, digits: "int" },
      { key: "n_seeds", label: "Seeds", num: true, digits: "int" },
      { key: "K562_generative_seed", label: "K562 gen. seed", num: true, digits: "int" },
      { key: "RPE1_generative_seed", label: "RPE1 gen. seed", num: true, digits: "int" },
      { key: "K562_network_seed", label: "K562 net. seed", num: true, digits: "int" },
      { key: "RPE1_network_seed", label: "RPE1 net. seed", num: true, digits: "int" },
      { key: "K562_adaptive_alc", label: "K562 adaptive ALC", num: true, digits: 4 },
      { key: "RPE1_adaptive_alc", label: "RPE1 adaptive ALC", num: true, digits: 4 },
      { key: "K562_uncertainty_spearman", label: "K562 unc. ρ", num: true, digits: 3 },
      { key: "RPE1_uncertainty_spearman", label: "RPE1 unc. ρ", num: true, digits: 3 },
      { key: "K562_pass", label: "K562 pass", render: function (v) { return passPill(Boolean(v)); } },
      { key: "RPE1_pass", label: "RPE1 pass", render: function (v) { return passPill(Boolean(v)); } }
    ];
    buildTable($("#table-swap"), swapCols, u.swap_rows || []);
  }

  /* ---------------------------------------------------------- ablations */
  function renderAblations() {
    var a = D.ablations;
    if (!a) {
      return;
    }
    var s1Cols = [
      { key: "variant", label: "Variant", mono: true },
      { key: "description", label: "Description", wrap: true },
      { key: "internal_pearson_top100_mean", label: "Internal Pearson@100", num: true, render: function (v, r) { return fmt(r.internal_pearson_top100_mean, 4) + " " + ci(r.internal_pearson_top100_ci_low, r.internal_pearson_top100_ci_high, 3); } },
      { key: "ce_pds_l1", label: "cell-eval2 PDS L1", num: true, digits: 4 },
      { key: "ce_de_wilcoxon_overlap", label: "DE overlap", num: true, digits: 4 },
      { key: "ce_expr_mae", label: "Expr MAE ↓", num: true, digits: 4 },
      { key: "pds_vs_mean", label: "ΔPDS vs Mean", num: true, render: function (v, r) { return signedAbs(r.ce_pds_l1_minus_baseline_mean, 3) + " " + ci(r.ce_pds_l1_minus_baseline_mean_ci_low, r.ce_pds_l1_minus_baseline_mean_ci_high, 3); } },
      { key: "pds_vs_ridge", label: "ΔPDS vs Ridge", num: true, render: function (v, r) { return signedAbs(r.ce_pds_l1_minus_baseline_ridge, 3) + " " + ci(r.ce_pds_l1_minus_baseline_ridge_ci_low, r.ce_pds_l1_minus_baseline_ridge_ci_high, 3); } },
      { key: "ce_stage1_pass", label: "Stage 1 pass", render: function (v) { return passPill(Boolean(v)); } }
    ];
    buildTable($("#table-ablation-stage1"), s1Cols, a.stage1_rows || [], {
      rowClass: function (r) {
        return r.variant === "production" ? "highlight" : "";
      }
    });

    var s2Cols = [
      { key: "cell_line", label: "Line" },
      { key: "variant", label: "Variant", mono: true },
      { key: "description", label: "Description", wrap: true },
      { key: "kind", label: "Kind", mono: true },
      { key: "alpha", label: "Ridge α", num: true, render: function (v) { return v === null || v === undefined ? "—" : fmt(v, 2); } },
      { key: "alc_auc_mean", label: "ALC-AUC", num: true, render: function (v, r) { return fmt(r.alc_auc_mean, 4) + " " + ci(r.alc_auc_ci_low, r.alc_auc_ci_high, 3); } },
      { key: "final_round_pearson_mean", label: "Final round Pearson@100", num: true, digits: 4 },
      { key: "delta_vs_random", label: "Δ vs Random", num: true, render: function (v, r) { return signedAbs(r.delta_vs_random_mean, 4) + " " + ci(r.delta_vs_random_ci_low, r.delta_vs_random_ci_high, 3); } },
      { key: "improved_vs_random", label: "Improves vs Random", render: function (v) { return passPill(Boolean(v), "yes", "no"); } },
      { key: "delta_vs_linear", label: "Δ vs Linear", num: true, render: function (v, r) { return signedAbs(r.delta_vs_linear_mean, 4) + " " + ci(r.delta_vs_linear_ci_low, r.delta_vs_linear_ci_high, 3); } },
      { key: "improved_vs_linear", label: "Improves vs Linear", render: function (v) { return passPill(Boolean(v), "yes", "no"); } }
    ];
    buildTable($("#table-ablation-stage2"), s2Cols, a.stage2_rows || [], {
      rowClass: function (r) {
        return r.variant === "adaptive_production" ? "highlight" : "";
      }
    });
  }

  /* -------------------------------------------------------- gene activity */
  var gaState = { pertId: null, mode: "predicted", search: "", heldoutOnly: false };

  function hexToRgb(rgb) {
    return rgb;
  }

  function mixRgb(a, b, t) {
    return [
      Math.round(a[0] + (b[0] - a[0]) * t),
      Math.round(a[1] + (b[1] - a[1]) * t),
      Math.round(a[2] + (b[2] - a[2]) * t)
    ];
  }

  function rgbStr(c) {
    return "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
  }

  function divergingColor(t) {
    var neg = hexToRgb([59, 130, 246]);
    var mid = hexToRgb([226, 232, 240]);
    var pos = hexToRgb([239, 68, 68]);
    if (t < 0) {
      return rgbStr(mixRgb(mid, neg, Math.max(-1, Math.min(1, -t))));
    }
    return rgbStr(mixRgb(mid, pos, Math.max(-1, Math.min(1, t))));
  }

  function sequentialColor(t) {
    return rgbStr(mixRgb([51, 65, 85], [251, 191, 36], Math.max(0, Math.min(1, t))));
  }

  function gaMetaById(id) {
    var list = D.gene_activity.perturbations || [];
    for (var i = 0; i < list.length; i++) {
      if (list[i].perturbation_id === id) {
        return list[i];
      }
    }
    return null;
  }

  function gaActivityById(id) {
    var list = D.gene_activity.activity || [];
    for (var i = 0; i < list.length; i++) {
      if (list[i].p === id) {
        return list[i];
      }
    }
    return null;
  }

  function populateGaSelect() {
    var ga = D.gene_activity;
    var sel = $("#ga-select");
    if (!sel) {
      return;
    }
    var list = (ga.perturbations || []).filter(function (p) {
      if (gaState.heldoutOnly && !p.is_held_out) {
        return false;
      }
      if (!gaState.search) {
        return true;
      }
      var s = (String(p.perturbation_id) + " " + String(p.target_symbol)).toUpperCase();
      return s.indexOf(gaState.search) >= 0;
    });
    clear(sel);
    if (!list.length) {
      sel.appendChild(h("option", { value: "", text: "No matching perturbations" }));
      gaState.pertId = "";
      return;
    }
    var found = false;
    list.forEach(function (p) {
      if (p.perturbation_id === gaState.pertId) {
        found = true;
      }
      sel.appendChild(
        h("option", {
          value: p.perturbation_id,
          text: p.perturbation_id + " → " + p.target_symbol + " · " + p.split + (p.is_held_out ? " · OBSERVED available" : "")
        })
      );
    });
    if (!found) {
      var preferred =
        list.filter(function (p) {
          return p.is_test;
        })[0] || list[0];
      gaState.pertId = preferred.perturbation_id;
    }
    sel.value = gaState.pertId;
  }

  function renderGaDetail(meta) {
    var host = $("#ga-detail");
    clear(host);
    host.appendChild(h("div", { class: "pert-title", text: meta.perturbation_id }));
    var sub = h("div", { class: "pert-sub" }, "target " + meta.target_symbol + " (gene id " + meta.target_gene_id + ") · split " + meta.split + " ");
    sub.appendChild(meta.is_held_out ? pill("OBSERVED available (held-out)", "observed", "sm") : pill("train (PREDICTED only)", "neutral", "sm"));
    host.appendChild(sub);
    var z = ((D.gene_activity || {}).thresholds || {}).z90 || 1.6448536269514722;
    var pairs = [
      { k: "PREDICTED target Δ", v: fmt(meta.predicted_target_activity, 3) + " · SD " + fmt(meta.predicted_target_sd_calibrated, 3) + " · 90% CI [" + fmt(meta.predicted_target_ci90_low, 3) + ", " + fmt(meta.predicted_target_ci90_high, 3) + "]" },
      { k: "PREDICTED effect norm", v: fmt(meta.predicted_effect_norm, 3) },
      { k: "PREDICTED responders", v: (meta.predicted_n_responders === undefined ? "—" : meta.predicted_n_responders) + " (up " + meta.predicted_n_up_responders + " / down " + meta.predicted_n_down_responders + ")" },
      { k: "PREDICTED top up", v: meta.predicted_top_up_symbol + " (" + signedAbs(meta.predicted_top_up_activity, 3) + ")" },
      { k: "PREDICTED top down", v: meta.predicted_top_down_symbol + " (" + signedAbs(meta.predicted_top_down_activity, 3) + ")" },
      { k: "Most uncertain gene", v: meta.most_uncertain_symbol + " (SD " + fmt(meta.most_uncertain_sd_calibrated, 3) + ")" },
      { k: "Mean uncertainty SD", v: fmt(meta.mean_uncertainty_sd, 3) }
    ];
    if (meta.is_held_out) {
      pairs.push({ k: "OBSERVED target Δ", v: fmt(meta.observed_target_activity, 3) });
      pairs.push({ k: "OBSERVED effect norm", v: fmt(meta.observed_effect_norm, 3) });
      pairs.push({ k: "OBSERVED Pearson@100", v: fmt(meta.observed_pearson_top100, 3) });
    }
    var kvHost = h("div", { class: "kv-grid" });
    host.appendChild(kvHost);
    kvGrid(kvHost, pairs);
    var dl = $("#ga-download");
    clear(dl);
    dl.appendChild(document.createTextNode("Row data for all 192 genes: "));
    dl.appendChild(h("a", { href: "/outputs-files/gene_activity/per_perturbation/" + meta.perturbation_id + ".csv", text: meta.perturbation_id + ".csv" }));
    void z;
  }

  function renderCellBody(meta, act, mode) {
    var ga = D.gene_activity;
    var host = $("#cell-body");
    clear(host);
    var genes = ga.genes || [];
    var n = genes.length;
    var values = new Array(n);
    var maxAbs = 0;
    var vmin = Infinity;
    var vmax = -Infinity;
    for (var i = 0; i < n; i++) {
      var v;
      if (mode === "observed") {
        v = act.o[i];
      } else if (mode === "uncertainty") {
        v = act.sd[i];
      } else {
        v = act.a[i];
      }
      values[i] = v;
      if (isNum(v)) {
        if (mode === "uncertainty") {
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
        } else if (Math.abs(v) > maxAbs) {
          maxAbs = Math.abs(v);
        }
      }
    }
    var diverging = mode !== "uncertainty";
    var scale = diverging ? Math.max(0.5, Math.min(3.0, maxAbs || 0.5)) : Math.max(0.05, vmax - vmin || 0.05);
    var z = (ga.thresholds || {}).z90 || 1.6448536269514722;
    var respThresh = (ga.thresholds || {}).responder || 0.5;
    var root = svg("svg", { viewBox: "-1.25 -1.25 2.5 2.5", role: "img", "aria-label": "Schematic cell body with gene activity for " + meta.perturbation_id });

    // schematic cell, shells, nucleus
    root.appendChild(svg("circle", { cx: 0, cy: 0, r: 1, fill: "#0a1120", stroke: "#334155", "stroke-width": 0.014 }));
    (ga.shells || []).slice(0, -1).forEach(function (s) {
      root.appendChild(svg("circle", { cx: 0, cy: 0, r: s.max_r, fill: "none", stroke: "#1e293b", "stroke-width": 0.007, "stroke-dasharray": "0.03 0.025" }));
    });
    root.appendChild(svg("circle", { cx: 0, cy: 0, r: 0.26, fill: "#0d1a2f", stroke: "#243352", "stroke-width": 0.008 }));

    // order genes by |value| ascending so the strongest are drawn on top
    var order = [];
    for (var j = 0; j < n; j++) {
      order.push(j);
    }
    order.sort(function (a, b) {
      var va = isNum(values[a]) ? Math.abs(values[a]) : 0;
      var vb = isNum(values[b]) ? Math.abs(values[b]) : 0;
      return va - vb;
    });

    var labelCandidates = [];
    order.forEach(function (idx) {
      var g = genes[idx];
      var v = values[idx];
      if (!isNum(v)) {
        v = 0;
      }
      var mag = diverging ? Math.min(1, Math.abs(v) / scale) : Math.max(0, Math.min(1, (v - vmin) / scale));
      var norm = diverging ? Math.min(1, Math.abs(v) / scale) : mag;
      var r = 0.016 + 0.06 * norm;
      var color = diverging ? divergingColor(v / scale) : sequentialColor(mag);
      var isTarget = g.id === meta.target_gene_id;
      var responder = diverging && Math.abs(v) >= respThresh;
      var sdVal = act.sd[idx];
      var obsVal = act.o[idx];
      var tip =
        g.symbol +
        " · " +
        g.region +
        "\n" +
        (mode === "uncertainty" ? "PREDICTED SD: " + fmt(v, 3) : "PREDICTED Δ: " + fmt(act.a[idx], 3)) +
        "\ncalibrated SD ±" +
        fmt(sdVal, 3) +
        " · 90% CI [" +
        fmt(act.a[idx] - z * sdVal, 3) +
        ", " +
        fmt(act.a[idx] + z * sdVal, 3) +
        "]" +
        "\nOBSERVED Δ: " +
        (isNum(obsVal) ? fmt(obsVal, 3) : "not available (training perturbation)");
      root.appendChild(
        svg(
          "circle",
          {
            cx: g.x,
            cy: -g.y,
            r: r,
            fill: color,
            "fill-opacity": 0.94,
            stroke: isTarget ? "#facc15" : responder ? "#f8fafc" : "none",
            "stroke-width": isTarget ? 0.024 : responder ? 0.009 : 0
          },
          svg("title", { text: tip })
        )
      );
      if (isTarget) {
        labelCandidates.push({ idx: idx, abs: 1e9 });
      } else if (Math.abs(v) > 0.05) {
        labelCandidates.push({ idx: idx, abs: Math.abs(v) });
      }
    });

    labelCandidates.sort(function (a, b) {
      return b.abs - a.abs;
    });
    labelCandidates.slice(0, 7).forEach(function (cand) {
      var g = genes[cand.idx];
      root.appendChild(
        svg("text", {
          x: g.x + 0.035,
          y: -g.y - 0.028,
          "font-size": 0.072,
          "font-family": "ui-monospace, monospace",
          "font-weight": 600,
          fill: "#f8fafc",
          stroke: "#070b12",
          "stroke-width": 0.016,
          "paint-order": "stroke",
          text: g.symbol
        })
      );
    });

    root.appendChild(
      svg("text", {
        x: 0,
        y: 1.16,
        "text-anchor": "middle",
        "font-size": 0.066,
        fill: "#8494ab",
        text: meta.perturbation_id + " → " + meta.target_symbol + " · schematic cell body (not subcellular localization)"
      })
    );
    host.appendChild(root);

    var leg = $("#legend-activity");
    clear(leg);
    if (diverging) {
      var bar = h("span", { class: "bar" });
      bar.style.background = "linear-gradient(90deg, rgb(59,130,246), rgb(226,232,240), rgb(239,68,68))";
      leg.appendChild(h("span", { class: "gradient-bar" }, "−" + scale.toFixed(2), bar, "+" + scale.toFixed(2)));
      leg.appendChild(
        legendItem("rgb(226,232,240)", mode === "observed" ? "OBSERVED Δ (standardized)" : "PREDICTED Δ (standardized)")
      );
    } else {
      var bar2 = h("span", { class: "bar" });
      bar2.style.background = "linear-gradient(90deg, rgb(51,65,85), rgb(251,191,36))";
      leg.appendChild(h("span", { class: "gradient-bar" }, vmin.toFixed(2), bar2, vmax.toFixed(2)));
      leg.appendChild(legendItem("rgb(251,191,36)", "PREDICTED calibrated SD"));
    }
    leg.appendChild(legendItem("#facc15", "target gene (yellow ring)"));
    leg.appendChild(legendItem("#f8fafc", "responder |Δ| ≥ " + respThresh + " (white ring)"));
  }

  function renderTopGenes(meta, act) {
    var ga = D.gene_activity;
    var z = (ga.thresholds || {}).z90 || 1.6448536269514722;
    var resp = (ga.thresholds || {}).responder || 0.5;
    var genes = ga.genes || [];
    var order = genes
      .map(function (g, i) {
        return i;
      })
      .sort(function (a, b) {
        return Math.abs(act.a[b] || 0) - Math.abs(act.a[a] || 0);
      })
      .slice(0, 15);
    var rows = order.map(function (i, rank) {
      var g = genes[i];
      var a = act.a[i];
      var sd = act.sd[i];
      var o = act.o[i];
      return {
        rank: rank + 1,
        symbol: g.symbol,
        region: g.region,
        predicted: a,
        sd: sd,
        ci_low: a - z * sd,
        ci_high: a + z * sd,
        responder: Math.abs(a) >= resp,
        observed: o,
        is_target: g.id === meta.target_gene_id
      };
    });
    var cols = [
      { key: "rank", label: "#", num: true, digits: "int" },
      { key: "symbol", label: "Gene", mono: true, render: function (v, r) { return r.is_target ? v + " (target)" : v; } },
      { key: "predicted", label: "PREDICTED Δ", num: true, render: function (v) { return signedAbs(v, 3); } },
      { key: "sd", label: "calibrated SD", num: true, digits: 3 },
      { key: "ci90", label: "90% CI", num: true, render: function (v, r) { return "[" + r.ci_low.toFixed(3) + ", " + r.ci_high.toFixed(3) + "]"; } },
      { key: "responder", label: "Responder", render: function (v) { return passPill(Boolean(v), "yes", "no"); } },
      { key: "region", label: "Region", mono: true },
      { key: "observed", label: "OBSERVED Δ", num: true, render: function (v, r) { return isNum(r.observed) ? signedAbs(r.observed, 3) : "— (not held-out)"; } }
    ];
    buildTable($("#table-top-genes"), cols, rows, {
      rowClass: function (r) {
        return r.is_target ? "highlight" : "";
      }
    });
  }

  function renderPerturbation() {
    var ga = D.gene_activity;
    if (!ga || !gaState.pertId) {
      return;
    }
    var meta = gaMetaById(gaState.pertId);
    var act = gaActivityById(gaState.pertId);
    if (!meta || !act) {
      return;
    }
    if (gaState.mode === "observed" && !meta.is_held_out) {
      gaState.mode = "predicted";
      var sel = $("#ga-mode");
      if (sel) {
        sel.value = "predicted";
      }
    }
    renderGaDetail(meta);
    renderCellBody(meta, act, gaState.mode);
    renderTopGenes(meta, act);
  }

  function renderHotspots() {
    var ga = D.gene_activity;
    var rows = (ga.hotspots || []).slice(0, 25);
    var cols = [
      { key: "hotspot_rank", label: "Rank", num: true, digits: "int" },
      { key: "symbol", label: "Gene", mono: true },
      { key: "schematic_region", label: "Region", mono: true },
      { key: "mean_predicted_activity", label: "Mean PRED. Δ", num: true, render: function (v) { return signedAbs(v, 3); } },
      { key: "mean_abs_activity", label: "Mean |Δ|", num: true, digits: 3 },
      { key: "max_abs_activity", label: "Max |Δ|", num: true, digits: 3 },
      { key: "max_abs_target_symbol", label: "Top perturbation", mono: true, render: function (v, r) { return r.max_abs_perturbation_id + " → " + r.max_abs_target_symbol; } },
      { key: "fraction_responder", label: "Responder frac.", num: true, digits: "pct" },
      { key: "mean_uncertainty_sd", label: "Mean SD", num: true, digits: 3 }
    ];
    buildTable($("#table-hotspots"), cols, rows);
  }

  function renderRegions() {
    var ga = D.gene_activity;
    var cols = [
      { key: "schematic_region", label: "Region", mono: true },
      { key: "n_genes", label: "Genes", num: true, digits: "int" },
      { key: "n_rows", label: "Gene×perturbation rows", num: true, digits: "int" },
      { key: "mean_abs_activity", label: "Mean |Δ|", num: true, digits: 4 },
      { key: "max_abs_activity", label: "Max |Δ|", num: true, digits: 4 },
      { key: "mean_uncertainty_sd", label: "Mean SD", num: true, digits: 4 },
      { key: "responder_events", label: "Responder events", num: true, digits: "int" }
    ];
    buildTable($("#table-regions"), cols, ga.regions || []);
  }

  function renderHeldoutTable() {
    var ga = D.gene_activity;
    var cols = [
      { key: "perturbation_id", label: "Perturbation", mono: true },
      { key: "target_symbol", label: "Target", mono: true },
      { key: "effect_norm", label: "Effect norm", num: true, digits: 3 },
      { key: "pearson_top100", label: "Pearson@100", num: true, digits: 4 },
      { key: "pearson_top500", label: "Pearson@500", num: true, digits: 4 },
      { key: "direction_concordance_top100", label: "Direction concord.", num: true, digits: 3 },
      { key: "mae_all", label: "MAE ↓", num: true, digits: 4 },
      { key: "rmse_all", label: "RMSE ↓", num: true, digits: 4 },
      { key: "predicted_target_activity", label: "PRED. target Δ", num: true, render: function (v) { return signedAbs(v, 3); } },
      { key: "observed_target_activity", label: "OBS. target Δ", num: true, render: function (v) { return signedAbs(v, 3); } },
      { key: "coverage_90_calibrated", label: "Coverage@90", num: true, digits: 3 }
    ];
    buildTable($("#table-heldout"), cols, ga.heldout || []);
  }

  function initGeneActivity() {
    var ga = D.gene_activity;
    if (!ga || !ga.perturbations || !ga.perturbations.length) {
      var host = $("#cell-body");
      if (host) {
        host.textContent = "Gene activity outputs not available.";
      }
      return;
    }
    var defaultPert =
      ga.perturbations.filter(function (p) {
        return p.is_test;
      })[0] || ga.perturbations[0];
    gaState.pertId = defaultPert.perturbation_id;
    populateGaSelect();

    var search = $("#ga-search");
    if (search) {
      search.addEventListener("input", function (e) {
        gaState.search = e.target.value.trim().toUpperCase();
        populateGaSelect();
        renderPerturbation();
      });
    }
    var held = $("#ga-heldout-only");
    if (held) {
      held.addEventListener("change", function (e) {
        gaState.heldoutOnly = e.target.checked;
        populateGaSelect();
        renderPerturbation();
      });
    }
    var sel = $("#ga-select");
    if (sel) {
      sel.addEventListener("change", function (e) {
        gaState.pertId = e.target.value;
        renderPerturbation();
      });
    }
    var mode = $("#ga-mode");
    if (mode) {
      mode.addEventListener("change", function (e) {
        gaState.mode = e.target.value;
        renderPerturbation();
      });
    }
    renderHotspots();
    renderRegions();
    renderHeldoutTable();
    renderPerturbation();
  }

  /* ---------------------------------------------------------- correctness */
  function renderCorrectness() {
    var c = D.correctness;
    if (!c) {
      return;
    }
    var s = c.summary || {};
    var host = $("#correctness-summary");
    clear(host);
    host.appendChild(pill(s.all_passed ? "ALL CHECKS PASSED" : "CHECKS FAILED", s.all_passed ? "pass" : "fail"));
    host.appendChild(pill(s.n_passed + " / " + s.n_checks + " checks passed", "neutral"));
    if (s.n_failed) {
      host.appendChild(pill(s.n_failed + " failed", "fail", "sm"));
    }
    var cols = [
      { key: "check_id", label: "Check", mono: true },
      { key: "category", label: "Category", mono: true },
      { key: "description", label: "Description", wrap: true },
      { key: "passed", label: "Result", render: function (v) { return passPill(Boolean(v)); } },
      { key: "evidence", label: "Evidence (truncated; full JSON in download)", wrap: true, mono: true, render: function (v) { var t = String(v === null || v === undefined ? "" : v); return t.length > 150 ? t.slice(0, 150) + "…" : t; } }
    ];
    buildTable($("#table-audit"), cols, c.checks || [], {
      rowClass: function (r) {
        return r.passed ? "" : "muted";
      }
    });
  }

  /* ------------------------------------------------------------ downloads */
  function renderDownloads() {
    var host = $("#downloads-list");
    if (!host) {
      return;
    }
    clear(host);
    (D.downloads || []).forEach(function (group) {
      var det = h("details", group.group === "top-level" ? { open: true } : null);
      det.appendChild(
        h("summary", null, group.group, h("span", { class: "count", text: group.files.length + " files · " + humanBytes(group.bytes) }))
      );
      var ul = h("ul");
      group.files.forEach(function (f) {
        ul.appendChild(h("li", null, h("a", { href: "/outputs-files/" + f.path, text: f.path }), h("span", { class: "size", text: humanBytes(f.bytes) })));
      });
      det.appendChild(ul);
      host.appendChild(det);
    });
  }

  /* ----------------------------------------------------------- workbench link */
  function fixWorkbenchLink() {
    var wb = $("#workbench-link");
    if (!wb) {
      return;
    }
    try {
      // The workbench is served at the origin root, both by the Vite dev server
      // (which proxies /outputs-site to the API) and by the API itself on :8000.
      var u = new URL(window.location.href);
      u.pathname = "/";
      u.search = "";
      u.hash = "";
      wb.href = u.toString();
    } catch (e) {
      /* keep default */
    }
  }

  /* ------------------------------------------------------------------ init */
  function init() {
    fixWorkbenchLink();
    try {
      renderOverview();
    } catch (e) {
      if (window.console) console.error("overview", e);
    }
    try {
      renderStage1();
    } catch (e) {
      if (window.console) console.error("stage1", e);
    }
    try {
      renderStage2();
    } catch (e) {
      if (window.console) console.error("stage2", e);
    }
    try {
      renderUncertainty();
    } catch (e) {
      if (window.console) console.error("uncertainty", e);
    }
    try {
      renderUnseen();
    } catch (e) {
      if (window.console) console.error("unseen", e);
    }
    try {
      renderAblations();
    } catch (e) {
      if (window.console) console.error("ablations", e);
    }
    try {
      initGeneActivity();
    } catch (e) {
      if (window.console) console.error("gene activity", e);
    }
    try {
      renderCorrectness();
    } catch (e) {
      if (window.console) console.error("correctness", e);
    }
    try {
      renderDownloads();
    } catch (e) {
      if (window.console) console.error("downloads", e);
    }
  }

  init();
})();
