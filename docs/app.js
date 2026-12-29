/* ==========================================================================
   Analysis of Daughter (EIM-1) — Interactive Explorer Controller
   Consumes window.DAUGHTER_ATLAS (data.js) & window.DaughterCharts (charts.js)
   Classic synchronous script — works seamlessly over file:// and HTTP.
   ========================================================================== */

(function () {
  "use strict";

  var ATLAS = window.DAUGHTER_ATLAS;
  if (!ATLAS) {
    console.error("window.DAUGHTER_ATLAS is missing. Ensure ./data.js is loaded before ./app.js.");
    return;
  }

  // -------------------- State --------------------
  var state = {
    selectedNodeId: "l1h0",
    descMetric: "delta_all_nll",
    selectedDimId: 48,
    descBlockFilter: "all",
    descSearch: "",
    descSortKey: "id",
    descSortDir: "asc",
    provCorpus: "generated_200",
    shapleyDataset: "generated_punct",
    splitKeyCorpus: "generated_200",
    selfRepairRef: "gen_ref",
    culturalSuite: "all",
    selectedBigram: "女兒",
    sourceCategory: "All",
    sourceSearch: "",
    lastScrollBeforeSourceJump: null,
  };

  // Lookup maps
  var sourceById = {};
  ATLAS.sources.forEach(function (s) { sourceById[s.id] = s; });

  var nodeById = {};
  ATLAS.architecture_nodes.forEach(function (n) { nodeById[n.id] = n; });

  var dimById = {};
  ATLAS.descriptor_atlas.dims.forEach(function (d) { dimById[d.id] = d; });

  var allBigrams = ATLAS.charts_data.cultural_controls.eim1_bigrams.concat(
    ATLAS.charts_data.cultural_controls.classical_controls
  );
  var bigramByKey = {};
  allBigrams.forEach(function (b) { bigramByKey[b.bigram] = b; });

  // -------------------- Utilities --------------------
  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtInt(n) {
    if (n === null || n === undefined || isNaN(n)) return "—";
    return Number(n).toLocaleString("en-US");
  }

  function fmtSigned(n, digits) {
    if (n === null || n === undefined || isNaN(n)) return "—";
    var d = digits === undefined ? 4 : digits;
    var num = Number(n);
    var prefix = num > 0 ? "+" : "";
    return prefix + num.toFixed(d);
  }

  function fmtFixed(n, digits) {
    if (n === null || n === undefined || isNaN(n)) return "—";
    return Number(n).toFixed(digits === undefined ? 4 : digits);
  }

  function fmtPct(frac, digits) {
    if (frac === null || frac === undefined || isNaN(frac)) return "—";
    return (Number(frac) * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function displayChar(ch) {
    if (ch === "\n") return "\\n";
    if (ch === " ") return "␣";
    return ch;
  }

  function provenanceBadge(prov) {
    if (prov === "frozen") return '<span class="badge badge-amber">Frozen Prior</span>';
    if (prov === "hybrid") return '<span class="badge badge-teal">Hybrid (Frozen + Learned)</span>';
    return '<span class="badge badge-indigo">Learned Weights</span>';
  }

  function blockLabel(block) {
    var map = {
      semantic_binary: "Semantic (0..95)",
      rhyme_final: "Rhyme (96..114)",
      initial_medial: "Init/Med (115..122)",
      tone: "Tone (123..126)",
      non_han: "Non-Han (127)",
    };
    return map[block] || block;
  }

  function blockBadgeClass(block) {
    if (block === "semantic_binary") return "badge-indigo";
    if (block === "rhyme_final") return "badge-teal";
    if (block === "initial_medial") return "badge-slate";
    if (block === "tone") return "badge-amber";
    return "badge-rose";
  }

  function renderSourcePills(sourceIds) {
    if (!sourceIds || !sourceIds.length) return "";
    var html = '<span class="source-pill-group">';
    sourceIds.forEach(function (sid) {
      var s = sourceById[sid];
      if (!s) return;
      html +=
        '<button type="button" class="source-pill" data-jump-source="' +
        esc(sid) +
        '" title="' +
        esc(s.title) +
        '">[' +
        esc(s.short_cite) +
        "]</button>";
    });
    html += "</span>";
    return html;
  }

  function safeRenderChart(methodName, el, opts) {
    if (!el) return;
    var charts = window.DaughterCharts;
    if (!charts || typeof charts[methodName] !== "function") {
      el.innerHTML =
        '<div class="chart-fallback">Chart renderer <code>DaughterCharts.' +
        esc(methodName) +
        "</code> is not loaded yet. Verify <code>./charts.js</code> is present alongside <code>index.html</code>.</div>";
      return;
    }
    try {
      el.innerHTML = "";
      charts[methodName](el, opts);
    } catch (err) {
      console.error("Error rendering " + methodName + ":", err);
      el.innerHTML =
        '<div class="chart-fallback">Could not render <code>' +
        esc(methodName) +
        "</code>: " +
        esc(err && err.message ? err.message : String(err)) +
        "</div>";
    }
  }

  // -------------------- Citation Jump & Return Toast --------------------
  var toastEl = document.getElementById("return-toast");
  var toastBtn = document.getElementById("return-toast-btn");
  var toastClose = document.getElementById("return-toast-close");

  function jumpToSource(sourceId) {
    if (!sourceById[sourceId]) return;
    state.lastScrollBeforeSourceJump = window.scrollY;

    // Ensure the source is visible (reset filters if filtered out)
    if (state.sourceCategory !== "All" || state.sourceSearch !== "") {
      state.sourceCategory = "All";
      state.sourceSearch = "";
      var searchInput = document.getElementById("source-search");
      if (searchInput) searchInput.value = "";
      renderSourceFilterPills();
      renderSourcesLedger();
    }

    var target = document.getElementById("source-" + sourceId);
    if (!target) return;

    target.scrollIntoView({ behavior: "smooth", block: "center" });

    // Re-trigger golden pulse animation cleanly
    target.classList.remove("is-highlighted");
    void target.offsetWidth;
    target.classList.add("is-highlighted");

    if (toastEl) {
      toastEl.hidden = false;
    }
  }

  if (toastBtn) {
    toastBtn.addEventListener("click", function () {
      if (state.lastScrollBeforeSourceJump !== null) {
        window.scrollTo({ top: state.lastScrollBeforeSourceJump, behavior: "smooth" });
      }
      if (toastEl) toastEl.hidden = true;
    });
  }

  if (toastClose) {
    toastClose.addEventListener("click", function () {
      if (toastEl) toastEl.hidden = true;
    });
  }

  // Global delegated click handler for all [Source] citation pills
  document.addEventListener("click", function (e) {
    var pill = e.target.closest("[data-jump-source]");
    if (pill) {
      e.preventDefault();
      jumpToSource(pill.getAttribute("data-jump-source"));
    }
  });

  // -------------------- 1. OVERVIEW SECTION --------------------
  function renderOverview() {
    var m = ATLAS.meta;
    var titleEl = document.getElementById("hero-title");
    var subEl = document.getElementById("hero-subtitle");
    var tagEl = document.getElementById("hero-tagline");
    if (titleEl) titleEl.textContent = m.title;
    if (subEl) subEl.textContent = m.subtitle;
    if (tagEl) tagEl.textContent = m.tagline;

    var metaStrip = document.getElementById("hero-meta-strip");
    if (metaStrip) {
      metaStrip.innerHTML =
        '<span class="meta-pill">Checkpoint SHA-256: ' + esc(m.checkpoint_sha256.slice(0, 16)) + "…</span>" +
        '<span class="meta-pill">CDN Parity: 638,976 / 638,976 f32 exact</span>' +
        '<span class="meta-pill">Vocab: ' + m.vocab_size + " · Context: " + m.context_len + " · 2L / 2H / 128-MLP + Pointer</span>" +
        renderSourcePills(["src_openai_eim1", "src_checkpoint"]);
    }

    var kpis = [
      {
        label: "Total Parameters",
        value: fmtInt(m.total_floats),
        note: fmtInt(m.trainable_floats) + " learned + " + fmtInt(m.frozen_floats) + " frozen across 31 tensors",
        accent: "",
      },
      {
        label: "Frozen Buffer Payload",
        value: (m.frozen_symbolic_bytes / 1000).toFixed(2) + " KB",
        note: "Reconstructs 590 KB frozen floats within ≤9.54×10⁻⁷ f32 tol.",
        accent: "accent-amber",
      },
      {
        label: "Reconstructed Corpus",
        value: fmtInt(m.corpus_excerpts_laplace1) + " excerpts",
        note: m.corpus_utf8_kb_laplace1 + " KB stats from static bias · 2 unseen tokens (貓, 幸)",
        accent: "accent-teal",
      },
      {
        label: "Inherited Input Var",
        value: fmtPct(ATLAS.charts_data.inherited_vs_acquired.variance_shares.in_meaning, 1),
        note: "Frozen descriptors outweigh word overrides 2.25×–7.44× on Han",
        accent: "accent-amber",
      },
      {
        label: "Pointer Induction",
        value: ATLAS.charts_data.split_key_and_l1h1.pointer_induction.ptr_share_pct + "%",
        note: "Single-layer :64 split-key copy share · 4.89×–6.59× vocab-wide lift",
        accent: "",
      },
      {
        label: "int4 Quantized Payload",
        value: m.int4_total_kb + " KB",
        note: "+0.013 nats Gen-200 / +0.051 Archival A+B · 0/256 dead MLP",
        accent: "accent-teal",
      },
    ];

    var kpiGrid = document.getElementById("kpi-grid");
    if (kpiGrid) {
      kpiGrid.innerHTML = kpis
        .map(function (k) {
          return (
            '<div class="kpi-card ' + k.accent + '">' +
            '<div class="kpi-label">' + esc(k.label) + "</div>" +
            '<div class="kpi-value">' + esc(k.value) + "</div>" +
            '<div class="kpi-note">' + esc(k.note) + "</div>" +
            "</div>"
          );
        })
        .join("");
    }

    var calib = document.getElementById("epistemic-calibration");
    if (calib) {
      calib.innerHTML =
        '<div class="calib-card calib-proven">' +
        '<div class="calib-head"><h3>What Held Up Under Independent Checks</h3><span class="badge badge-teal">Reproduced &amp; Audited</span></div>' +
        '<ul class="calib-list">' +
        "<li><strong>Frozen buffer reconstruction:</strong> all 147,456 frozen floats reconstruct within <code>≤9.54×10⁻⁷</code> float32 tolerance (descriptors <code>≤1.19×10⁻⁷</code>, bias <code>≤2.38×10⁻⁷</code>, positions <code>≤9.54×10⁻⁷</code>) from a 4,061-byte serialized payload upper bound.</li>" +
        "<li><strong>Exact 128-coalition Shapley &amp; Pointer trade-off:</strong> zero sampling error; 78.98% of L1H1's sign flip sits in sparse <code>k ≤ 2</code> coalitions; Pointer delivers 4.89×–6.59× counterbalanced copy lift with a −1.531-nat <code>d=0</code> adjacent exception.</li>" +
        "<li><strong>Observed functional contributions &amp; Step-400 coupling:</strong> <code>L1H1</code> supports clause openings (+0.212 Gen / +0.262 clean S→T Classical); <code>L0H0 → L1H0</code> punctuation coupling replicates on 200 fresh unseen poems (+0.242 <code>C_A_p</code>, +0.0235 ΔAUROC vs clamped, −0.0258 vs intact; 64%–69% rowwise contraction; <code>H1</code> random <code>L1H0</code> recovers 0.2% vs 40.9%); <code>dim 48</code> (+6.54 / +10.39 pp) and <code>債 ∈ dim 44</code> act causally.</li>" +
        "<li><strong>Negative controls &amp; bug fixes:</strong> generic float32 decay clears bit-0 steganography, <code>貓–幸</code> is negative softmax drift, EIM-1 bigrams match classical controls (<em>p</em>=0.897), and 6 earlier Part 2 pipeline/control bugs were fixed cleanly.</li>" +
        "</ul>" +
        "</div>" +
        '<div class="calib-card calib-open">' +
        '<div class="calib-head"><h3>Bounded Scope &amp; Still Open</h3><span class="badge badge-amber">Honest Limits</span></div>' +
        '<ul class="calib-list">' +
        "<li><strong>Single-checkpoint scope (N=1, Step 400):</strong> <code>L0H0 → L1H0</code> results characterize conditional short-clause punctuation coupling on this checkpoint—not general self-repair or training-time backup selection.</li>" +
        "<li><strong>Provisional English descriptor labels:</strong> the binary membership structure is recovered numerically (1,245 ones), but all 96 English tag names remain unblinded guesses pending fluent Chinese linguist review.</li>" +
        "<li><strong>Narrowed claims after controls:</strong> Han-only <code>E_word</code> twin separation is null (<em>p</em>=0.133; driven by 11 non-Han punct pairs), <code>All-RMS-Frozen</code> is retired as standalone proof, and <code>int4</code> degrades 4× more on Archival A+B (+0.051 nats).</li>" +
        "<li><strong>Missing archival inputs &amp; training runs:</strong> original agent scripts/logs, Jianing's 20 matched quadruplets, and from-scratch replica training remain outside this zero-training study.</li>" +
        "</ul>" +
        "</div>";
    }

    var footMeta = document.getElementById("footer-meta");
    if (footMeta) {
      footMeta.textContent =
        "Canonical f32 SHA-256: " +
        m.canonical_weights_f32_sha256.slice(0, 16) +
        "… · 13 Nodes · 128 Dims · " + ATLAS.sources.length + " Sources";
    }

    // Wire featured "Search 貓 in descriptor explorer" button
    document.querySelectorAll("[data-explore-cat]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var q = btn.getAttribute("data-explore-cat") || "貓";
        state.descBlockFilter = "all";
        state.descSearch = q;
        var inp = document.getElementById("desc-search");
        if (inp) inp.value = q;
        var fp = document.getElementById("desc-filter-pills");
        if (fp) {
          fp.querySelectorAll(".filter-pill").forEach(function (p) {
            p.classList.toggle("is-active", p.getAttribute("data-block") === "all");
          });
        }
        selectDescriptorDim(88);
        var sec = document.getElementById("descriptors");
        if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  }

  // -------------------- 2. ARCHITECTURE EXPLORER --------------------
  function selectArchitectureNode(nodeInput, scrollToInspector) {
    var nid = typeof nodeInput === "string" ? nodeInput : (nodeInput && nodeInput.id ? nodeInput.id : null);
    if (!nid || !nodeById[nid]) return;
    state.selectedNodeId = nid;
    renderArchitectureSection();
    if (scrollToInspector) {
      var drawer = document.getElementById("arch-inspector");
      if (drawer) {
        drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    }
  }

  function renderArchitectureSection() {
    var pillsEl = document.getElementById("arch-quick-pills");
    if (pillsEl) {
      pillsEl.innerHTML = ATLAS.architecture_nodes
        .map(function (n) {
          var cls = n.id === state.selectedNodeId ? "node-chip is-selected" : "node-chip";
          return (
            '<button type="button" class="' + cls + '" data-arch-node="' + esc(n.id) + '">' +
            '<span class="node-dot ' + esc(n.provenance) + '"></span>' +
            esc(n.short_label) +
            "</button>"
          );
        })
        .join("");
    }

    var mapEl = document.getElementById("chart-architecture-map");
    safeRenderChart("renderArchitectureMap", mapEl, {
      selectedId: state.selectedNodeId,
      onSelectNode: function (nodeOrId) {
        selectArchitectureNode(nodeOrId, false);
      },
    });

    renderArchitectureInspector();
  }

  function renderArchitectureInspector() {
    var drawer = document.getElementById("arch-inspector");
    if (!drawer) return;
    var node = nodeById[state.selectedNodeId];
    if (!node) return;

    drawer.className = "inspector-drawer is-" + node.provenance;

    var tensorsHtml =
      node.tensors && node.tensors.length
        ? '<div class="tensor-chip-list">' +
          node.tensors
            .map(function (t) {
              return '<span class="tensor-chip">' + esc(t) + "</span>";
            })
            .join("") +
          "</div>"
        : '<div class="tensor-chip-list"><span class="tensor-chip">Zero-parameter architectural stage</span></div>';

    var metricsHtml = (node.key_metrics || [])
      .map(function (km) {
        return (
          '<div class="mini-metric">' +
          '<div class="mini-metric-label">' + esc(km.label) + "</div>" +
          '<div class="mini-metric-val">' + esc(km.value) + "</div>" +
          "</div>"
        );
      })
      .join("");

    var mechanicsHtml = (node.how_it_works || [])
      .map(function (item) {
        return "<li>" + esc(item) + "</li>";
      })
      .join("");

    var interactionsHtml = (node.interactions || [])
      .map(function (ix) {
        var targetNode = nodeById[ix.target_id];
        var targetLabel = targetNode ? targetNode.short_label : ix.target_id;
        return (
          '<button type="button" class="interaction-btn" data-arch-jump="' + esc(ix.target_id) + '">' +
          '<div class="interaction-top">' +
          '<span class="interaction-target">→ ' + esc(targetLabel) + "</span>" +
          '<span class="interaction-rel">' + esc(ix.label) + "</span>" +
          "</div>" +
          '<div class="interaction-detail">' + esc(ix.detail) + "</div>" +
          "</button>"
        );
      })
      .join("");

    var paramShare =
      node.param_count > 0
        ? fmtInt(node.param_count) + " floats (" + ((100 * node.param_count) / ATLAS.meta.total_floats).toFixed(1) + "%)"
        : "0 parameters";

    drawer.innerHTML =
      '<div class="inspector-head">' +
      "<div>" +
      '<h3 class="inspector-title">' + esc(node.name) + "</h3>" +
      tensorsHtml +
      "</div>" +
      '<div class="inspector-badges">' +
      provenanceBadge(node.provenance) +
      '<span class="badge badge-slate">Stage: ' + esc(node.layer_group) + "</span>" +
      '<span class="badge badge-slate num">' + esc(paramShare) + "</span>" +
      "</div>" +
      "</div>" +
      '<div class="inspector-metrics">' + metricsHtml + "</div>" +
      '<div class="inspector-body-grid">' +
      '<div class="inspector-col">' +
      "<h4>Plain-Language Summary &amp; Exact Mechanics</h4>" +
      '<p class="inspector-summary">' + esc(node.summary) + "</p>" +
      '<ul class="mechanics-list">' + mechanicsHtml + "</ul>" +
      "</div>" +
      '<div class="interactions-box">' +
      "<h4>Inter-Layer Interactions (Click to Jump)</h4>" +
      interactionsHtml +
      "</div>" +
      "</div>" +
      '<div class="inspector-foot">' +
      '<span class="muted-small">Verified evidence for <strong>' + esc(node.short_label) + "</strong>:</span>" +
      renderSourcePills(node.source_ids) +
      "</div>";
  }

  document.addEventListener("click", function (e) {
    var archChip = e.target.closest("[data-arch-node]");
    if (archChip) {
      selectArchitectureNode(archChip.getAttribute("data-arch-node"), false);
      return;
    }
    var archJump = e.target.closest("[data-arch-jump]");
    if (archJump) {
      selectArchitectureNode(archJump.getAttribute("data-arch-jump"), false);
    }
  });

  // -------------------- 3. DESCRIPTOR ATLAS (128-D) --------------------
  function renderDescriptorBlockStrip() {
    var el = document.getElementById("desc-block-strip");
    if (!el) return;
    var ba = ATLAS.descriptor_atlas.block_ablations;
    var items = [
      { title: "Semantic (0..95)", val: fmtSigned(ba.semantic_0_95.delta_all_nll, 3) + " nats", sub: "Line-final: " + fmtSigned(ba.semantic_0_95.delta_line_final_nll, 3) },
      { title: "Rhyme (96..114)", val: fmtSigned(ba.rhyme_96_114.delta_all_nll, 3) + " nats", sub: "Line-final: " + fmtSigned(ba.rhyme_96_114.delta_line_final_nll, 3) },
      { title: "Init/Med (115..122)", val: fmtSigned(ba.initial_medial_115_122.delta_all_nll, 3) + " nats", sub: "Line-final: " + fmtSigned(ba.initial_medial_115_122.delta_line_final_nll, 3) },
      { title: "Tone (123..126)", val: fmtSigned(ba.tone_123_126.delta_all_nll, 3) + " nats", sub: "375 / 376 exact pinyin match" },
      { title: "Punct Core {0,1,127}", val: fmtSigned(ba.punctuation_core_0_1_127.delta_punct_nll, 3) + " punct", sub: "All-token: " + fmtSigned(ba.punctuation_core_0_1_127.delta_all_nll, 3) },
    ];
    el.innerHTML = items
      .map(function (it) {
        return (
          '<div class="block-stat">' +
          '<div class="block-stat-title">' + esc(it.title) + "</div>" +
          '<div class="block-stat-val">' + esc(it.val) + "</div>" +
          '<div class="block-stat-sub">' + esc(it.sub) + "</div>" +
          "</div>"
        );
      })
      .join("");
  }

  function selectDescriptorDim(dimInput) {
    var id = typeof dimInput === "number" || typeof dimInput === "string"
      ? Number(dimInput)
      : (dimInput && dimInput.id !== undefined ? Number(dimInput.id) : NaN);
    if (isNaN(id) || !dimById[id]) return;
    state.selectedDimId = id;
    renderDescriptorChart();
    renderDescriptorTable();
    renderDescriptorInspector();
  }

  function renderDescriptorChart() {
    var el = document.getElementById("chart-descriptor-overview");
    safeRenderChart("renderDescriptorOverview", el, {
      metric: state.descMetric,
      selectedDimId: state.selectedDimId,
      onSelectDim: function (dimOrId) {
        selectDescriptorDim(dimOrId);
      },
    });
  }

  function getFilteredSortedDims() {
    var q = state.descSearch.trim().toLowerCase();
    var rows = ATLAS.descriptor_atlas.dims.filter(function (d) {
      if (state.descBlockFilter === "review") {
        if (!d.needs_review) return false;
      } else if (state.descBlockFilter !== "all") {
        if (d.block !== state.descBlockFilter) return false;
      }
      if (!q) return true;
      if (String(d.id) === q || ("dim " + d.id) === q) return true;
      if (d.label.toLowerCase().indexOf(q) !== -1) return true;
      if (d.members_chars && d.members_chars.join("").indexOf(q) !== -1) return true;
      if (d.sample_glosses && d.sample_glosses.join(" ").toLowerCase().indexOf(q) !== -1) return true;
      return false;
    });

    var k = state.descSortKey;
    var dir = state.descSortDir === "asc" ? 1 : -1;
    rows.sort(function (a, b) {
      var va = a[k];
      var vb = b[k];
      if (typeof va === "string" && typeof vb === "string") {
        return va.localeCompare(vb) * dir;
      }
      return ((Number(va) || 0) - (Number(vb) || 0)) * dir;
    });
    return rows;
  }

  function renderDescriptorTable() {
    var tbody = document.getElementById("desc-table-body");
    var countEl = document.getElementById("desc-count-label");
    if (!tbody) return;
    var rows = getFilteredSortedDims();
    if (countEl) {
      countEl.textContent = "Showing " + rows.length + " of 128 dimensions";
    }

    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted-small" style="padding:20px;text-align:center;">No descriptor dimensions match that filter.</td></tr>';
      return;
    }

    tbody.innerHTML = rows
      .map(function (d) {
        var selCls = d.id === state.selectedDimId ? "is-selected" : "";
        var preview = (d.members_chars || []).slice(0, 8).map(displayChar).join(" ");
        var reviewTag = d.needs_review ? ' <span class="badge badge-rose" style="font-size:0.65rem;padding:1px 6px;">REVIEW</span>' : "";
        return (
          '<tr class="' + selCls + '" data-dim-row="' + d.id + '">' +
          '<td class="dim-id-cell">d' + d.id + "</td>" +
          "<td>" +
          '<span class="dim-label-main">' + esc(d.label.replace(" [REVIEW]", "")) + reviewTag + "</span>" +
          '<span class="dim-preview-chars">' + esc(preview) + (d.members_chars && d.members_chars.length > 8 ? " …" : "") + "</span>" +
          "</td>" +
          '<td class="num">' + fmtInt(d.n_members) + "</td>" +
          '<td class="num ' + (d.delta_all_nll > 0.005 ? "val-pos" : d.delta_all_nll < -0.005 ? "val-neg" : "") + '">' + fmtSigned(d.delta_all_nll, 4) + "</td>" +
          '<td class="num ' + (d.delta_punct_nll > 0.01 ? "val-pos" : d.delta_punct_nll < -0.01 ? "val-neg" : "") + '">' + fmtSigned(d.delta_punct_nll, 4) + "</td>" +
          '<td class="num">' + fmtSigned(d.delta_line_final_nll, 4) + "</td>" +
          '<td class="num">' + fmtFixed(d.in_eff_energy, 4) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function renderDescriptorInspector() {
    var el = document.getElementById("desc-inspector");
    if (!el) return;
    var d = dimById[state.selectedDimId];
    if (!d) return;

    var specialHtml = "";
    if (d.id === 48) {
      specialHtml =
        '<div class="special-callout"><strong>Phase 2 Probe 1 (dim 48 Resolved):</strong> <code>dim 48</code> contains 22 Han characters and zero punctuation, yet acts as a <strong>100% input-side clause-termination trigger</strong>: local injection boosts <code>P(punct)</code> by <strong>+6.54 pp</strong> on 40/40 characters (char-clustered <em>p</em> = 1.82×10⁻¹²) and <strong>+10.39 pp</strong> on 4 brand-new prefixes (#2/91 dims behind dim 69, BH-FDR <em>q</em> = 5.52×10⁻¹¹), orthogonal to <code>{0,1,127}</code>.</div>';
    } else if (d.id === 44) {
      specialHtml =
        '<div class="special-callout"><strong>Phase 2 Probe 2 (債 ∈ dim 44):</strong> Removing <code>債</code> ("debt") from this warmth/wine/joy cluster slashes <code>P(債)</code> by 51%–82% after warm cues (<strong>0.176×</strong> after <code>~歡</code>) while raising it <strong>1.821×</strong> after commerce cue <code>~還</code> ("repay").</div>';
    } else if (d.id === 94) {
      specialHtml =
        '<div class="special-callout"><strong>Phase 2 Probe 2 (dim 94):</strong> Functions primarily as an input-side contextual predictor for <em>non-dim-94</em> target tokens (<code>prev∈d94 → other</code> ΔNLL = <strong>+0.0569</strong> input-only vs +0.0141 output-only).</div>';
    } else if (d.id === 0 || d.id === 1 || d.id === 127) {
      specialHtml =
        '<div class="special-callout"><strong>Boundary Core {0, 1, 127} (Additive):</strong> Jointly removing dims <code>{0, 1, 127}</code> from input descriptors reduces <code>L0H0 → L1H0</code> QK punctuation coupling by <strong>~86%</strong> (0/30 matched random triplets); the 2³ factorial shows an additive hierarchy (<code>d0 &gt; d1 &gt;&gt; d127</code>, interactions ≤ 0.005).</div>';
    } else if (d.block === "tone") {
      specialHtml =
        '<div class="special-callout"><strong>Mandarin Tone Audit (375 / 376 exact):</strong> Dims 123..126 cleanly partition all 376 Han characters into Tones 1–4 + Neutral. The sole mismatch is heteronym <code>重</code>, encoded as Tone 2 <em>chóng</em> ("repeat/again") rather than default dictionary Tone 4 <em>zhòng</em> ("heavy").</div>';
    }

    var charsHtml = (d.members_chars || [])
      .map(function (ch) {
        var hl = (d.id === 44 && ch === "債") || (d.id === 123 && ch === "重") ? " is-highlight" : "";
        return '<span class="cjk-chip' + hl + '">' + esc(displayChar(ch)) + "</span>";
      })
      .join("");

    var glossHtml = (d.sample_glosses || [])
      .map(function (g) {
        return '<span class="gloss-pill">' + esc(g) + "</span>";
      })
      .join("");

    el.innerHTML =
      '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:8px;">' +
      '<span class="badge ' + blockBadgeClass(d.block) + '">dim ' + d.id + " · " + esc(blockLabel(d.block)) + "</span>" +
      (d.needs_review ? '<span class="badge badge-rose">Flagged [REVIEW]</span>' : (d.block === "semantic_binary" ? '<span class="badge badge-amber">Provisional Label</span>' : '<span class="badge badge-teal">Phonology Exact</span>')) +
      "</div>" +
      '<h3 style="font-family:var(--font-serif);font-size:1.18rem;margin:0 0 12px;">' + esc(d.label) + "</h3>" +
      '<div class="two-col-grid" style="gap:10px;margin-bottom:14px;">' +
      '<div class="mini-metric"><div class="mini-metric-label">All-Token ΔNLL</div><div class="mini-metric-val ' + (d.delta_all_nll > 0.005 ? "val-pos" : "") + '">' + fmtSigned(d.delta_all_nll, 5) + "</div></div>" +
      '<div class="mini-metric"><div class="mini-metric-label">Punct ΔNLL</div><div class="mini-metric-val ' + (d.delta_punct_nll > 0.01 ? "val-pos" : "") + '">' + fmtSigned(d.delta_punct_nll, 5) + "</div></div>" +
      '<div class="mini-metric"><div class="mini-metric-label">Line-Final ΔNLL</div><div class="mini-metric-val">' + fmtSigned(d.delta_line_final_nll, 5) + "</div></div>" +
      '<div class="mini-metric"><div class="mini-metric-label">Other Content ΔNLL</div><div class="mini-metric-val">' + fmtSigned(d.delta_other_content_nll, 5) + "</div></div>" +
      "</div>" +
      '<div style="display:flex;flex-wrap:wrap;gap:12px;font-size:0.79rem;color:var(--ink-muted);margin-bottom:14px;padding:8px 10px;background:var(--bg-subtle);border-radius:8px;border:1px solid var(--border);" class="num">' +
      "<span>RMS: <strong>" + fmtFixed(d.d_row_rms, 4) + "</strong></span>" +
      "<span>In Energy: <strong>" + fmtFixed(d.in_eff_energy, 4) + "</strong></span>" +
      "<span>Out Energy: <strong>" + fmtFixed(d.out_eff_energy, 4) + "</strong></span>" +
      (d.total_corpus_count !== null && d.total_corpus_count !== undefined
        ? "<span>Corpus Count: <strong>" + fmtInt(d.total_corpus_count) + "</strong></span>"
        : "") +
      "</div>" +
      '<div style="margin-bottom:14px;">' +
      '<div class="mini-metric-label">Member Characters (' + (d.members_chars ? d.members_chars.length : 0) + ")</div>" +
      '<div class="char-grid">' + charsHtml + "</div>" +
      "</div>" +
      (glossHtml
        ? '<div><div class="mini-metric-label">Glosses / Pinyin Sample</div><div class="gloss-list">' + glossHtml + "</div></div>"
        : "") +
      specialHtml +
      '<div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border);">' +
      renderSourcePills(d.id === 48 ? ["src_track_b", "src_probe1_dim48"] : d.id === 44 || d.id === 94 ? ["src_track_b", "src_probe2_quirky"] : ["src_track_b", "src_track_a"]) +
      "</div>";
  }

  function renderToneAndTwinsCards() {
    var toneCard = document.getElementById("tone-crosstab-card");
    if (toneCard) {
      var tc = ATLAS.descriptor_atlas.tone_crosstab;
      var rows = [
        { vec: "[1, 1, 1, 0]", label: "Tone 1 (陰平)", counts: tc.matrix["(1, 1, 1, 0)"] || {} },
        { vec: "[1, 0, 0, 0]", label: "Tone 2 (陽平)", counts: tc.matrix["(1, 0, 0, 0)"] || {} },
        { vec: "[0, 0, 1, 0]", label: "Tone 3 (上聲)", counts: tc.matrix["(0, 0, 1, 0)"] || {} },
        { vec: "[0, 1, 0, 0]", label: "Tone 4 (去聲)", counts: tc.matrix["(0, 1, 0, 0)"] || {} },
        { vec: "[0, 0, 0, 1]", label: "Neutral (輕聲)", counts: tc.matrix["(0, 0, 0, 1)"] || {} },
      ];
      var mm = tc.mismatches[0];
      var tableHtml = rows
        .map(function (r) {
          return (
            "<tr>" +
            '<td><code>' + esc(r.vec) + "</code></td>" +
            "<td><strong>" + esc(r.label) + "</strong></td>" +
            '<td class="num">' + (r.counts["1"] || "·") + "</td>" +
            '<td class="num">' + (r.counts["2"] || "·") + "</td>" +
            '<td class="num">' + (r.counts["3"] || "·") + "</td>" +
            '<td class="num">' + (r.counts["4"] ? (r.vec === "[1, 0, 0, 0]" ? '<span class="val-pos">1 (重)</span>' : r.counts["4"]) : "·") + "</td>" +
            '<td class="num">' + (r.counts["5"] || "·") + "</td>" +
            "</tr>"
          );
        })
        .join("");

      toneCard.innerHTML =
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">' +
        '<h3 class="sub-card-title" style="margin:0;">Mandarin Tone Audit: 375 / 376 Exact Match</h3>' +
        '<span class="badge badge-teal">Dims 123..126</span>' +
        "</div>" +
        '<p class="sub-card-lead">Cross-tabulation of Daughter\'s 4 frozen tone coordinates against Mandarin pinyin across all 376 Han characters.</p>' +
        '<div class="table-scroll" style="max-height:none;">' +
        '<table class="data-table"><thead><tr><th>Vector (123..126)</th><th>Encoded Tone</th><th class="num">T1</th><th class="num">T2</th><th class="num">T3</th><th class="num">T4</th><th class="num">T5</th></tr></thead>' +
        "<tbody>" + tableHtml + "</tbody></table></div>" +
        '<div class="special-callout" style="margin-top:12px;"><strong>Sole Heteronym (' + esc(mm.char) + ", id " + mm.id + "):</strong> Dictionary default is Tone 4 <em>zhòng</em> ('heavy'), but Daughter's descriptor vector <code>[1,0,0,0]</code> explicitly encodes Tone 2 <em>chóng</em> ('repeat / again') — consistent with poetic repetition.</div>";
    }

    var twinsCard = document.getElementById("twins-card");
    if (twinsCard) {
      var ts = ATLAS.descriptor_atlas.semantic_twin_summary;
      var groups = [
        {
          title: "Group 1 · Sentence & Verse Terminators (5 tokens)",
          chars: ["~", "。", "\n", "？", "！"],
          note: "All 10 pairs share max_abs_diff = 0.000000 across all 128 frozen coordinates.",
        },
        {
          title: "Group 2 · Intra-Line Pauses (2 tokens)",
          chars: ["，", " "],
          note: "Exact 128-d twins; training pushes them strongly apart in input.word (cos = −0.491).",
        },
        {
          title: "Group 3 · Traditional Orthographic Variants (2 Han chars)",
          chars: ["裏", "裡"],
          note: "Exact 128-d twins (lǐ, 'inside') with identical semantic & phonological vectors.",
        },
      ];
      var sampleSem = ATLAS.descriptor_atlas.semantic_twins.slice(0, 8).map(function (g) {
        var charsStr = Array.isArray(g.chars) ? g.chars.map(displayChar).join(" · ") : String(g.chars || "");
        var dimsStr = Array.isArray(g.shared_dims) ? " [d" + g.shared_dims.join(",") + "]" : "";
        return '<span class="gloss-pill">' + esc(charsStr + dimsStr) + "</span>";
      }).join("");

      twinsCard.innerHTML =
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">' +
        '<h3 class="sub-card-title" style="margin:0;">Exact 128-D Twin Groups &amp; Semantic Collisions</h3>' +
        '<span class="badge badge-amber">3 Exact · ' + ts.n_groups + " Sem Groups</span>" +
        "</div>" +
        '<p class="sub-card-lead"><strong>' + ts.n_chars + " characters (25.8% of vocab)</strong> share identical 96-d semantic tags, and <strong>3 groups (9 tokens)</strong> are bit-identical across all 128 frozen dimensions. Repulsion in learned <code>word</code> space is driven by the 11 non-Han punct/control pairs (<code>E_word −0.143</code>); Han-only <code>E_word</code> separation is null under vertex permutation (<em>p</em> = 0.133).</p>" +
        groups
          .map(function (g) {
            return (
              '<div class="prompt-compare-row">' +
              '<div class="prompt-compare-head"><strong style="font-size:0.84rem;">' + esc(g.title) + '</strong><span class="badge badge-slate">diff = 0.0</span></div>' +
              '<div class="char-grid" style="margin-top:4px;margin-bottom:6px;">' +
              g.chars.map(function (c) { return '<span class="cjk-chip cjk-chip-sm is-highlight">' + esc(displayChar(c)) + "</span>"; }).join("") +
              "</div>" +
              '<div class="muted-small">' + esc(g.note) + "</div>" +
              "</div>"
            );
          })
          .join("") +
        '<div style="margin-top:10px;"><div class="mini-metric-label">Sample Semantic-Only Twin Clusters (Identical Dims 0..95)</div><div class="gloss-list">' +
        sampleSem +
        "</div></div>";
    }
  }

  function setupDescriptorControls() {
    var metricToggle = document.getElementById("desc-metric-toggle");
    if (metricToggle) {
      metricToggle.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-metric]");
        if (!btn) return;
        state.descMetric = btn.getAttribute("data-metric");
        metricToggle.querySelectorAll(".seg-btn").forEach(function (b) {
          b.classList.toggle("is-active", b === btn);
        });
        renderDescriptorChart();
      });
    }

    var filterPills = document.getElementById("desc-filter-pills");
    if (filterPills) {
      filterPills.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-block]");
        if (!btn) return;
        state.descBlockFilter = btn.getAttribute("data-block");
        filterPills.querySelectorAll(".filter-pill").forEach(function (b) {
          b.classList.toggle("is-active", b === btn);
        });
        renderDescriptorTable();
      });
    }

    var searchInput = document.getElementById("desc-search");
    if (searchInput) {
      searchInput.addEventListener("input", function () {
        state.descSearch = searchInput.value || "";
        renderDescriptorTable();
      });
    }

    var thead = document.getElementById("desc-table-head");
    if (thead) {
      thead.addEventListener("click", function (e) {
        var th = e.target.closest("th[data-sort]");
        if (!th) return;
        var key = th.getAttribute("data-sort");
        if (state.descSortKey === key) {
          state.descSortDir = state.descSortDir === "asc" ? "desc" : "asc";
        } else {
          state.descSortKey = key;
          state.descSortDir = key === "id" || key === "label" ? "asc" : "desc";
        }
        thead.querySelectorAll("th[data-sort]").forEach(function (h) {
          h.classList.remove("is-sorted-asc", "is-sorted-desc");
        });
        th.classList.add(state.descSortDir === "asc" ? "is-sorted-asc" : "is-sorted-desc");
        renderDescriptorTable();
      });
    }

    var tbody = document.getElementById("desc-table-body");
    if (tbody) {
      tbody.addEventListener("click", function (e) {
        var tr = e.target.closest("tr[data-dim-row]");
        if (!tr) return;
        selectDescriptorDim(Number(tr.getAttribute("data-dim-row")));
      });
    }
  }

  // -------------------- 4. MECHANISM LABS (1 – 5) --------------------
  function renderLab1() {
    var srcEl = document.getElementById("lab1-sources");
    if (srcEl) srcEl.innerHTML = renderSourcePills(["src_track_a", "src_track_c", "src_probe2_quirky"]);

    safeRenderChart("renderProvenanceStorage", document.getElementById("chart-provenance-storage"), {
      corpus: state.provCorpus,
    });
    safeRenderChart("renderInheritedVsAcquired", document.getElementById("chart-inherited-vs-acquired"));

    // Counterfactual Conflict Table
    var confEl = document.getElementById("conflict-table-wrap");
    if (confEl) {
      var cc = ATLAS.charts_data.inherited_vs_acquired.counterfactual_conflicts;
      var rowsHtml = (cc.cases || [])
        .map(function (c) {
          return (
            "<tr>" +
            "<td><strong>" + esc(c.prompt) + "</strong></td>" +
            '<td class="num"><span class="cjk-chip cjk-chip-sm">' + esc(c.top1_clean_cue) + "</span></td>" +
            '<td class="num"><span class="cjk-chip cjk-chip-sm">' + esc(c.top1_clean_donor) + "</span></td>" +
            '<td class="num"><span class="cjk-chip cjk-chip-sm is-highlight">' + esc(c.top1_donor_desc_plus_cue_word) + "</span></td>" +
            '<td class="num"><span class="cjk-chip cjk-chip-sm">' + esc(c.top1_cue_desc_plus_donor_word) + "</span></td>" +
            '<td class="num" style="color:var(--amber);font-weight:700;">' + fmtPct(c.desc_share_of_shift, 1) + "</td>" +
            '<td class="num" style="color:var(--indigo);font-weight:600;">' + fmtPct(c.word_share_of_shift, 1) + "</td>" +
            "</tr>"
          );
        })
        .join("");

      confEl.innerHTML =
        '<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px;">' +
        '<div><h4 class="sub-card-title" style="margin:0;">Counterfactual Donor-Descriptor vs. Cue-Word Conflict Prompts (Pointer ON, High-Span n=' + (cc.n_high_span || (cc.cases || []).length) + ')</h4>' +
        '<p class="sub-card-lead" style="margin:2px 0 0;">Across the ' + (cc.n_high_span || (cc.cases || []).length) + ' clean high-span prompts (span ≥ 2.0, Pointer enabled), frozen descriptors and learned <code>input.word</code> vectors are roughly balanced: <strong>' +
        fmtPct(cc.mean_descriptor_share_of_log_odds_shift, 1) + "</strong> descriptor share vs. <strong>" +
        fmtPct(cc.mean_word_share_of_log_odds_shift, 1) + "</strong> word share (descriptive; small n).</p></div>" +
        '<span class="badge badge-amber">' + fmtPct(cc.mean_descriptor_share_of_log_odds_shift, 1) + ' Desc vs ' + fmtPct(cc.mean_word_share_of_log_odds_shift, 1) + ' Word</span>' +
        "</div>" +
        '<div class="table-scroll" style="max-height:none;">' +
        '<table class="data-table"><thead><tr><th>Prompt [Cue → Donor]</th><th class="num">Clean Cue</th><th class="num">Clean Donor</th><th class="num">Donor Desc + Cue Word</th><th class="num">Cue Desc + Donor Word</th><th class="num">Desc Share</th><th class="num">Word Share</th></tr></thead>' +
        "<tbody>" + rowsHtml + "</tbody></table></div>";
    }

    // Zero-Shot Unseen Fossils (貓 & 幸)
    var zsEl = document.getElementById("zero-shot-cards");
    if (zsEl) {
      var cat = ATLAS.charts_data.dim48_and_quirky.zero_shot_cat;
      var luck = ATLAS.charts_data.dim48_and_quirky.zero_shot_luck;

      function buildZeroShotCard(obj, title, subtitle) {
        var rows = (obj.examples || [])
          .map(function (ex) {
            return (
              '<div class="prompt-compare-row">' +
              '<div class="prompt-compare-head"><span class="prompt-cjk">' + esc(ex.prompt) + '</span><span class="badge badge-slate">count = 0</span></div>' +
              '<div class="dist-grid">' +
              '<div><div class="dist-col-title">Intact (With Descriptors)</div><div class="tok-prob-pills">' +
              ex.top5_intact.map(function (t) { return '<span class="tok-prob-pill">' + esc(t) + "</span>"; }).join("") +
              "</div></div>" +
              '<div><div class="dist-col-title">No Descriptors Ablated</div><div class="tok-prob-pills">' +
              ex.top5_no_desc.map(function (t) { return '<span class="tok-prob-pill">' + esc(t) + "</span>"; }).join("") +
              "</div></div>" +
              "</div></div>"
            );
          })
          .join("");

        return (
          '<div class="card">' +
          '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">' +
          '<h4 class="sub-card-title" style="margin:0;">' + esc(title) + "</h4>" +
          '<span class="badge badge-indigo">Zero-Shot Fossil</span>' +
          "</div>" +
          '<p class="sub-card-lead">' + esc(subtitle) + "</p>" +
          rows +
          "</div>"
        );
      }

      zsEl.innerHTML =
        buildZeroShotCard(
          cat,
          "Zero-Shot Fossil 貓 ('cat', id 258)",
          "Never seen once in training, yet frozen descriptors let ~貓 predict spatial locatives (上/中/裡) and ~家裡的貓 predict diminutive 兒 (0.054), which vanish when descriptors are removed."
        ) +
        buildZeroShotCard(
          luck,
          "Zero-Shot Fossil 幸 ('fortune', id 376)",
          "Also corpus count 0; descriptors steer ~今夜的幸 cleanly toward clause termination (。 0.501, ， 0.192) and grammatical particles rather than generic fallback nouns."
        );
    }
  }

  function renderLab2() {
    var srcEl = document.getElementById("lab2-sources");
    if (srcEl) srcEl.innerHTML = renderSourcePills(["src_paper1", "src_daughter_review", "src_audit_ledger"]);

    safeRenderChart("renderShapleySensitivity", document.getElementById("chart-shapley-sensitivity"), {
      dataset: state.shapleyDataset,
    });

    var panel = document.getElementById("shapley-coalition-panel");
    if (panel) {
      var cb = ATLAS.charts_data.shapley_sensitivity.coalition_k_breakdown;
      var l1z = cb.components.L1H1.zero;
      var l1g = cb.components.L1H1.global;
      var diffs = cb.l1h1_zero_minus_global_diffs;

      var kRows = cb.k_values
        .map(function (k, i) {
          var isTiny = k <= 2;
          return (
            "<tr" + (isTiny ? ' style="background:var(--amber-soft);"' : "") + ">" +
            '<td class="mono"><strong>k = ' + k + (isTiny ? " (sparse)" : "") + "</strong></td>" +
            '<td class="num">' + fmtSigned(l1z.k0_to_k6[i], 4) + "</td>" +
            '<td class="num">' + fmtSigned(l1g.k0_to_k6[i], 4) + "</td>" +
            '<td class="num" style="font-weight:700;color:' + (isTiny ? "var(--amber)" : "var(--ink-secondary)") + ';">' + fmtSigned(diffs[i], 4) + "</td>" +
            "</tr>"
          );
        })
        .join("");

      panel.innerHTML =
        '<div class="two-col-grid">' +
        "<div>" +
        '<h4 class="sub-card-title">Why L1H1 Flips Sign &amp; Why 78.98% Comes From Sparse Coalitions</h4>' +
        '<p style="font-size:0.89rem;color:var(--ink-secondary);margin:0 0 10px;">In an intact model (<code>k = 6</code>), ablating <code>L1H1</code> barely moves generated punctuation NLL under either baseline (<strong>' +
        fmtSigned(l1z.intact_minus_ablated, 4) + " Zero</strong> vs. <strong>" + fmtSigned(l1g.intact_minus_ablated, 4) + " Global Mean</strong>). Yet its Shapley value swings by <strong>+" +
        cb.l1h1_zero_minus_global_shapley.toFixed(4) + " nats</strong> (+0.176 → −0.053).</p>" +
        '<p style="font-size:0.89rem;color:var(--ink-secondary);margin:0 0 10px;">Decomposing all 128 coalitions by active size <code>k = 0..6</code> reveals why: <strong>' +
        cb.l1h1_k_le_2_share_pct + "%</strong> of the Zero-vs-Mean gap originates in crippled 0-, 1-, and 2-component networks where zeroing out other components removes their mean DC offset, letting <code>L1H1</code> rescue calibration artificially.</p>" +
        '<div class="special-callout" style="margin-top:8px;"><strong>Pointer Game Subtlety:</strong> On 563 external content repeats, Pointer ranks #1 in all three games (<strong>+1.170</strong> Mean / <strong>+1.310</strong> Zero / <strong>+0.170</strong> All-7 Symmetric). The gap between +1.170 and +0.170 is structural: replacing Pointer logits with <code>-inf</code> disables copying completely, whereas mean Pointer logits still scatter copy mass onto actual context characters.</div>' +
        "</div>" +
        "<div>" +
        '<h4 class="sub-card-title">Exact L1H1 Marginal Contribution by Coalition Size (k = 0..6)</h4>' +
        '<div class="table-scroll" style="max-height:none;">' +
        '<table class="data-table"><thead><tr><th>Active Set Size</th><th class="num">Zero Baseline</th><th class="num">Global Mean</th><th class="num">Zero − Global</th></tr></thead>' +
        "<tbody>" + kRows + "</tbody></table></div>" +
        "</div></div>";
    }
  }

  function renderLab3() {
    var srcEl = document.getElementById("lab3-sources");
    if (srcEl) srcEl.innerHTML = renderSourcePills(["src_paper1", "src_daughter_review", "src_probe3_l1h1", "src_track_e"]);

    safeRenderChart("renderSplitKeyAndL1H1", document.getElementById("chart-splitkey-l1h1"), {
      corpus: state.splitKeyCorpus,
    });

    var insEl = document.getElementById("splitkey-insights");
    if (insEl) {
      var pi = ATLAS.charts_data.split_key_and_l1h1.pointer_induction;
      var adjRows = (pi.adjacent_vs_gapped_4203 || [])
        .map(function (r) {
          var neg = r.no_ptr_shift_nll < 0;
          return (
            "<tr" + (neg ? ' style="background:var(--teal-soft);"' : "") + ">" +
            "<td><strong>" + esc(r.category) + "</strong></td>" +
            '<td class="num ' + (neg ? "val-neg" : "val-pos") + '">' + fmtSigned(r.no_ptr_shift_nll, 3) + "</td>" +
            '<td class="num">' + fmtSigned(r.no_ptr_nll, 3) + "</td>" +
            "</tr>"
          );
        })
        .join("");

      insEl.innerHTML =
        '<div class="card">' +
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">' +
        '<h4 class="sub-card-title" style="margin:0;">Pointer Hardware Induction &amp; The d=0 Adjacent Exception</h4>' +
        '<span class="badge badge-indigo">' + pi.ptr_share_pct + "% Share</span>" +
        "</div>" +
        '<p class="sub-card-lead">Disabling only the Pointer\'s <code>:64</code> key shift accounts for <strong>' +
        pi.ptr_share_pct + "%</strong> (+" + pi.ptr_delta_nats + " / +" + pi.both_delta_nats + " nats) of synthetic motif loss and delivers <strong>14.74×</strong> rare-char copy lift—yet on 4,203 external sequences, immediate adjacent repeats flip sign (<strong>−1.531 nats</strong>) because unshifting unlocks the <code>d=0</code> self-copy slot (1.34% → 9.89%).</p>" +
        '<div class="table-scroll" style="max-height:none;">' +
        '<table class="data-table"><thead><tr><th>4,203 External Sequences Subset</th><th class="num">No-Ptr-Shift ΔNLL</th><th class="num">No-Pointer ΔNLL</th></tr></thead>' +
        "<tbody>" + adjRows + "</tbody></table></div>" +
        "</div>" +
        '<div class="card">' +
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;">' +
        '<h4 class="sub-card-title" style="margin:0;">L1H1 Solved: Long-Range Parallel Clause-Opening Head</h4>' +
        '<span class="badge badge-teal">68.3% :64 Energy (#1)</span>' +
        "</div>" +
        '<p class="sub-card-lead">L1H1 packs more QK bilinear energy into shifted previous-token keys (<code>:64</code>) than any other head—even the Pointer (62.7%)—because it attends back to prior clause boundaries (<code>。/，/\\n</code>) to launch parallel verse openings.</p>' +
        '<ul class="mechanics-list">' +
        "<li><strong>Clause-opening damage:</strong> disabling L1H1's split-key shift degrades non-repeated clause openings by <strong>+0.2115 nats</strong> (Gen-200) and <strong>+0.2615 nats</strong> (clean shuffled S→T Classical-200).</li>" +
        "<li><strong>Pure :64 previous-key effect:</strong> zeroing <code>:64</code> hurts clause openings (+0.036 Gen / +0.056 Classical), whereas zeroing <code>64:</code> has near-zero effect (−0.002 / +0.002).</li>" +
        "<li><strong>Bigram repeat boost:</strong> complements the Pointer inside residual space (+0.115 nats Gen-200 bigram repeats).</li>" +
        "<li><strong>Why it looked negative on punctuation:</strong> a clause-opening head actively suppresses premature punctuation (mean ablation improves Classical punctuation NLL by −0.0493).</li>" +
        "</ul>" +
        "</div>";
    }
  }

  function renderLab4() {
    var srcEl = document.getElementById("lab4-sources");
    if (srcEl) {
      srcEl.innerHTML = renderSourcePills([
        "src_self_repair",
        "src_init_priors",
        "src_final_mech",
        "src_probe4_meter",
        "src_probe1_dim48",
      ]);
    }

    safeRenderChart("renderSelfRepairMeter", document.getElementById("chart-self-repair-meter"), {
      refMode: state.selfRepairRef,
    });

    var grid = document.getElementById("selfrepair-proof-grid");
    if (grid) {
      var sr = ATLAS.charts_data.self_repair_and_meter;
      var dq = ATLAS.charts_data.dim48_and_quirky;
      var none = sr.descriptor_surgery_gen600.none;
      var tri = sr.descriptor_surgery_gen600.k0_k1_k127;
      var dropPct = (100 * (1 - tri.C_A / none.C_A)).toFixed(1);
      var ortho = sr.dim48_vs_01127_orthogonality;

      var debtWarm = (dq.debt_in_dim44.p_debt_after_warm_contexts || []).slice(0, 4);
      var debtComm = (dq.debt_in_dim44.p_debt_after_commerce_contexts || []).slice(0, 4);

      grid.innerHTML =
        // Card 1: Pre-Softmax Mechanism, Scale Contraction & H1 Control
        '<div class="card">' +
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">' +
        '<h4 class="sub-card-title" style="margin:0;">Pre-Softmax Mechanism &amp; H1 Control</h4>' +
        '<span class="badge badge-teal">64%–69% Contraction</span>' +
        "</div>" +
        '<ul class="mechanics-list">' +
        "<li><strong>Passive contraction + direction:</strong> intact <code>L1H0</code> favors non-Han (−1.504); <code>L0H0</code> pos-mean ablation contracts QK std by 31.9% and relaxes the gap to −0.633. Pure rowwise std contraction reproduces <strong>64.4% / 69.4%</strong> of <code>C_A_p</code> (Gen / Fresh) alongside directional rotation (<strong>78.9% / 69.9%</strong>); <code>RMSNorm1</code>-only freeze survives (+1.051), while All-RMS-Frozen is retired.</li>" +
        "<li><strong>Trained weights needed (Step 400):</strong> <code>H1</code> random <code>L1H0</code> inside trained Daughter (larger damage <code>D_init_p=+0.679</code>) recovers <strong>0.2%</strong> vs <strong>40.9%</strong>; removing <code>{0,1,127}</code> additively (<code>d0&gt;d1&gt;&gt;d127</code>) drops <code>C_A</code> by <strong>" + dropPct + "%</strong>.</li>" +
        "<li><strong>Zero-OOV cadence limits (two conditions):</strong> under phase-jittered ref, AUROC lift is positive on short regular 2–3 char clauses and weakens on 4–7 char clauses — both in the chart above (<code>len=48</code> spliced: <strong>+0.060 / +0.083 → +0.006 / −0.018 / −0.018</strong>) and on zero-splicing within-poem <code>len=28</code> streams (<strong>+0.060 / +0.078 → −0.003 / −0.016 / −0.017</strong>), while irregular spacing matched for punctuation count drops to <strong>−0.001 to −0.006</strong>.</li>" +
        "</ul>" +
        "</div>" +

        // Card 2: dim 48 orthogonality
        '<div class="card">' +
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">' +
        '<h4 class="sub-card-title" style="margin:0;">dim 48: Orthogonal Clause-End Trigger</h4>' +
        '<span class="badge badge-amber">+6.54 / +10.39 pp</span>' +
        "</div>" +
        '<ul class="mechanics-list">' +
        "<li><strong>Local causal injection:</strong> turning on <code>dim 48</code> raises <code>P(punct)</code> by <strong>+6.54 pp</strong> on 40/40 characters (char-clustered <em>p</em> = 1.82×10⁻¹²); removing it drops <strong>−10.13 pp</strong>.</li>" +
        "<li><strong>Fresh unseen prefixes (91-dim FDR):</strong> across 4 brand-new prefixes × 40 fresh chars, <code>dim 48</code> raises <code>P(punct)</code> by <strong>+10.39 pp</strong> (40/40 chars, <em>q</em> = 5.52×10⁻¹¹, rank <strong>#2/91</strong> behind <code>dim 69</code>).</li>" +
        "<li><strong>Orthogonal to {0,1,127}:</strong> removing <code>dim 48</code> leaves <code>L1H0</code> coupling intact (<code>C_A: " +
        fmtSigned(ortho.intact.C_A_punct, 4) + " → " + fmtSigned(ortho.remove_dim48_only.C_A_punct, 4) +
        "</code>, d=1 shift 9.39 → 9.43 pp), whereas removing <code>{0,1,127}</code> collapses it.</li>" +
        "</ul>" +
        "</div>" +

        // Card 3: 債 ∈ dim 44 & dim 94
        '<div class="card">' +
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;">' +
        '<h4 class="sub-card-title" style="margin:0;">Quirky Tags: 債 ∈ dim 44 &amp; dim 94</h4>' +
        '<span class="badge badge-rose">0.176× vs 1.821×</span>' +
        "</div>" +
        '<p style="font-size:0.83rem;color:var(--ink-secondary);margin:0 0 10px;">Removing <code>債</code> ("debt") from warmth/wine cluster <code>dim 44</code> cuts <code>P(債)</code> after warm cues while <em>increasing</em> it after commerce cues:</p>' +
        '<div class="table-scroll" style="max-height:none;margin-bottom:10px;">' +
        '<table class="data-table"><thead><tr><th>Warm Cue</th><th class="num">No-44 / Intact</th><th>Commerce</th><th class="num">No-44 / Intact</th></tr></thead><tbody>' +
        debtWarm
          .map(function (w, idx) {
            var c = debtComm[idx];
            return (
              "<tr>" +
              "<td><strong>" + esc(w.prompt) + "</strong></td>" +
              '<td class="num val-pos">' + w.ratio_no44_over_intact.toFixed(3) + "×</td>" +
              "<td><strong>" + esc(c.prompt) + "</strong></td>" +
              '<td class="num val-neg">' + c.ratio_no44_over_intact.toFixed(3) + "×</td>" +
              "</tr>"
            );
          })
          .join("") +
        "</tbody></table></div>" +
        '<p class="muted-small"><strong>dim 94:</strong> acts as an input-side predictor of non-dim-94 targets (<code>+0.0569</code> input-only vs <code>+0.0141</code> output-only).</p>' +
        "</div>";
    }
  }

  function selectBigram(bigramInput) {
    var key = typeof bigramInput === "string"
      ? bigramInput
      : (bigramInput && bigramInput.bigram ? bigramInput.bigram : null);
    if (!key || !bigramByKey[key]) return;
    state.selectedBigram = key;
    renderCulturalChartAndInspector();
  }

  function renderCulturalChartAndInspector() {
    safeRenderChart("renderCulturalControls", document.getElementById("chart-cultural-controls"), {
      suite: state.culturalSuite,
      selectedBigram: state.selectedBigram,
      onSelectBigram: function (b) {
        selectBigram(b);
      },
    });

    var featured = ["女兒", "餘聲", "知音", "玉花", "姊妹", "相思", "明月", "春風", "青山", "故人"];
    var pillsEl = document.getElementById("bigram-quick-pills");
    if (pillsEl) {
      pillsEl.innerHTML =
        '<span class="muted-small" style="align-self:center;margin-right:4px;">Quick inspect:</span>' +
        featured
          .filter(function (k) { return !!bigramByKey[k]; })
          .map(function (k) {
            var active = k === state.selectedBigram ? " is-active" : "";
            return '<button type="button" class="bigram-pill' + active + '" data-bigram-pick="' + esc(k) + '">' + esc(k) + "</button>";
          })
          .join("");
    }

    var insp = document.getElementById("bigram-inspector");
    var b = bigramByKey[state.selectedBigram] || allBigrams[0];
    if (!insp || !b) return;

    var mc = b.mechanistic || {};
    var maxP = Math.max(mc.intact || 0.0001, mc.no_descriptors || 0, mc.no_word || 0, mc.no_attention || 0, mc.no_mlp || 0, 0.001);
    var mechRows = [
      { label: "Intact Model", val: mc.intact, base: true },
      { label: "No Descriptors", val: mc.no_descriptors },
      { label: "No Word Override", val: mc.no_word },
      { label: "No Attention", val: mc.no_attention },
      { label: "No MLPs", val: mc.no_mlp },
    ]
      .map(function (r) {
        var pctW = Math.max(2, Math.min(100, (100 * (r.val || 0)) / maxP));
        var barCls = r.base ? "" : (r.val < mc.intact * 0.7 ? " is-drop" : r.val > mc.intact * 1.15 ? " is-gain" : "");
        return (
          '<div class="mech-bar-row">' +
          "<span>" + esc(r.label) + "</span>" +
          '<div class="mech-bar-track"><div class="mech-bar-fill' + barCls + '" style="width:' + pctW.toFixed(1) + '%;"></div></div>' +
          '<span class="num" style="text-align:right;font-weight:600;">' + fmtPct(r.val, 2) + "</span>" +
          "</div>"
        );
      })
      .join("");

    var mem = ATLAS.charts_data.cultural_controls.memory_cohesion;
    var suiteBadge = b.suite === "eim1_documented"
      ? '<span class="badge badge-indigo">EIM-1 Documented</span>'
      : '<span class="badge badge-teal">Classical Control</span>';

    insp.innerHTML =
      '<div class="two-col-grid">' +
      "<div>" +
      '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px;">' +
      '<span style="font-family:var(--font-serif);font-size:1.5rem;font-weight:700;">' + esc(b.bigram) + "</span>" +
      suiteBadge +
      '<span class="badge ' + (b.bh_fdr_q < 0.05 ? "badge-teal" : "badge-slate") + '">FDR q = ' + fmtFixed(b.bh_fdr_q, 3) + "</span>" +
      "</div>" +
      '<p style="font-size:0.86rem;color:var(--ink-secondary);margin:0 0 10px;">' + esc(b.note) + "</p>" +
      '<div style="display:flex;flex-wrap:wrap;gap:12px;font-size:0.8rem;color:var(--ink-secondary);margin-bottom:10px;" class="num">' +
      "<span>Corpus c(x)/c(y): <strong>" + fmtInt(b.count_x) + " / " + fmtInt(b.count_y) + "</strong></span>" +
      "<span>Rank: <strong>#" + b.rank_384 + " / 384</strong></span>" +
      "<span>Excess Lift: <strong>" + fmtSigned(b.excess_lift, 2) + "</strong></span>" +
      "<span>Gen-1000 Obs: <strong>" + fmtInt(b.gen1000_obs) + "</strong></span>" +
      "</div>" +
      '<div class="muted-small"><strong>Memory Cohesion Control:</strong> Frozen <code>D_full</code> perm <em>p</em> = ' + mem.D_full.perm_p + " (cos " + fmtSigned(mem.D_full.observed_mean_cos, 3) + ") vs. learned <code>E_word</code> <em>p</em> = " + mem.E_word.perm_p + ", <code>U_word</code> <em>p</em> = " + mem.U_word.perm_p + ".</div>" +
      "</div>" +
      "<div>" +
      '<div class="mini-metric-label" style="margin-bottom:8px;">Mechanistic Ablation of P(y | ~x)</div>' +
      mechRows +
      "</div>" +
      "</div>";
  }

  function renderLab5() {
    var srcEl = document.getElementById("lab5-sources");
    if (srcEl) srcEl.innerHTML = renderSourcePills(["src_track_d", "src_track_e", "src_track_f"]);

    renderCulturalChartAndInspector();
    safeRenderChart("renderForensics", document.getElementById("chart-forensics"));
    safeRenderChart("renderCapacityCurves", document.getElementById("chart-capacity-curves"));

    var fCall = document.getElementById("forensics-callouts");
    if (fCall) {
      var ac = ATLAS.charts_data.forensics.adamw_control;
      var fa = ATLAS.charts_data.forensics.fossil_audit;
      var integ = ATLAS.charts_data.forensics.integrity;
      fCall.innerHTML =
        '<div class="callout-tile"><strong>Zero Integrity Anomalies</strong>' +
        integ.total_nans + " NaNs · " + integ.total_infs + " Infs · " + integ.total_subnormals + " subnormals · " +
        integ.dead_mlp_neurons + " / " + integ.total_mlp_neurons + " dead MLP neurons across all " + integ.total_tensors + " tensors.</div>" +
        '<div class="callout-tile"><strong>Float32 Weight-Decay Bit-0 Control</strong>' +
        "Daughter trainable bit-0 = <strong>" + fmtPct(ac.daughter_bit0, 2) + "</strong> (<em>z</em> = " + ac.daughter_bit0_z +
        "); 20-step float32 iterative decay/updates reproduce <strong>" + fmtPct(ac.synth_adamw_bit0, 2) + "</strong> vs. Gaussian " + fmtPct(ac.gaussian_bit0, 2) + " via IEEE-754 tie-to-even rounding (clears steganography without uniquely identifying one optimizer).</div>" +
        '<div class="callout-tile"><strong>貓–幸 Fossil Resolved (+0.757 cos)</strong>' +
        "Both zero-count tokens align with negative softmax drift <code>−mean(h_final)</code>: cos(貓) = <strong>+" +
        fa.cat_cos_neg_mean_h.toFixed(3) + "</strong>, cos(幸) = <strong>+" + fa.luck_cos_neg_mean_h.toFixed(3) + "</strong>.</div>";
    }

    var cCall = document.getElementById("capacity-callouts");
    if (cCall) {
      var cap = ATLAS.charts_data.capacity_curves;
      var stages = cap.activation_dimensionality;
      var firstPR = stages[0];
      var lastPR = stages[stages.length - 1];
      cCall.innerHTML =
        '<div class="callout-tile"><strong>~250 KB int4 Payload (ID vs Archival)</strong>' +
        "int4 trainable (245.8 KB) + 4.06 KB serialized frozen rules = <strong>" + ATLAS.meta.int4_total_kb +
        " KB</strong> adds <strong>+0.0126 nats</strong> on Gen-200 (+0.0143 Fresh-200), but degrades 4× more (<strong>+0.0509 nats</strong>) on Archival EIM-1 Passages A+B.</div>" +
        '<div class="callout-tile"><strong>Out-of-Sample MLP Redundancy</strong>' +
        "0 / 256 dead ReLU units; ranked out-of-sample on poems[200:600], pruning 50% of MLP neurons adds only <strong>+0.0150 nats</strong> on Gen-200.</div>" +
        '<div class="callout-tile"><strong>Residual Dimensionality Expansion</strong>' +
        "Participation ratio expands cleanly from <strong>" + firstPR.participation_ratio.toFixed(2) + "</strong> (r95 = " + firstPR.rank_95pct +
        "/128) at input to <strong>" + lastPR.participation_ratio.toFixed(2) + "</strong> (r95 = " + lastPR.rank_95pct + "/128) at final RMSNorm.</div>";
    }
  }

  function setupLabControls() {
    var provToggle = document.getElementById("prov-corpus-toggle");
    if (provToggle) {
      provToggle.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-corpus]");
        if (!btn) return;
        state.provCorpus = btn.getAttribute("data-corpus");
        provToggle.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("is-active", b === btn); });
        safeRenderChart("renderProvenanceStorage", document.getElementById("chart-provenance-storage"), { corpus: state.provCorpus });
      });
    }

    var shapToggle = document.getElementById("shapley-dataset-toggle");
    if (shapToggle) {
      shapToggle.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-dataset]");
        if (!btn) return;
        state.shapleyDataset = btn.getAttribute("data-dataset");
        shapToggle.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("is-active", b === btn); });
        safeRenderChart("renderShapleySensitivity", document.getElementById("chart-shapley-sensitivity"), { dataset: state.shapleyDataset });
      });
    }

    var skToggle = document.getElementById("splitkey-corpus-toggle");
    if (skToggle) {
      skToggle.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-corpus]");
        if (!btn) return;
        state.splitKeyCorpus = btn.getAttribute("data-corpus");
        skToggle.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("is-active", b === btn); });
        safeRenderChart("renderSplitKeyAndL1H1", document.getElementById("chart-splitkey-l1h1"), { corpus: state.splitKeyCorpus });
      });
    }

    var srToggle = document.getElementById("selfrepair-ref-toggle");
    if (srToggle) {
      srToggle.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-refmode]");
        if (!btn) return;
        state.selfRepairRef = btn.getAttribute("data-refmode");
        srToggle.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("is-active", b === btn); });
        safeRenderChart("renderSelfRepairMeter", document.getElementById("chart-self-repair-meter"), { refMode: state.selfRepairRef });
      });
    }

    var cultToggle = document.getElementById("cultural-suite-toggle");
    if (cultToggle) {
      cultToggle.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-suite]");
        if (!btn) return;
        state.culturalSuite = btn.getAttribute("data-suite");
        cultToggle.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.toggle("is-active", b === btn); });
        renderCulturalChartAndInspector();
      });
    }

    document.addEventListener("click", function (e) {
      var pick = e.target.closest("[data-bigram-pick]");
      if (pick) {
        selectBigram(pick.getAttribute("data-bigram-pick"));
      }
    });
  }

  // -------------------- 5. INVESTIGATION CHRONOLOGY --------------------
  function renderChronology() {
    var stepper = document.getElementById("chronology-stepper");
    var timeline = document.getElementById("chronology-timeline");
    if (!stepper || !timeline) return;

    stepper.innerHTML = ATLAS.chronology
      .map(function (p) {
        return (
          '<a href="#' + esc(p.id) + '" class="phase-step-link"><strong>P' +
          p.phase_num + "</strong> " + esc(p.title.split(":")[0].split("(")[0].trim().slice(0, 28)) +
          "</a>"
        );
      })
      .join("");

    timeline.innerHTML = ATLAS.chronology
      .map(function (p) {
        var findingsHtml = (p.key_findings || [])
          .map(function (f) { return "<li>" + esc(f) + "</li>"; })
          .join("");
        return (
          '<article class="timeline-card" id="' + esc(p.id) + '">' +
          '<div class="timeline-node">' + p.phase_num + "</div>" +
          '<div class="timeline-head">' +
          '<span class="timeline-stage">' + esc(p.date_or_stage) + "</span>" +
          '<span class="badge badge-teal">' + esc(p.evidence_level) + "</span>" +
          "</div>" +
          '<h3 class="timeline-title">' + esc(p.title) + "</h3>" +
          '<div class="timeline-question"><strong>Guiding Question:</strong> ' + esc(p.question) + "</div>" +
          '<p class="timeline-narrative">' + esc(p.narrative) + "</p>" +
          '<ul class="timeline-findings">' + findingsHtml + "</ul>" +
          '<div class="timeline-changed"><strong>What Failed, Changed, or Got Corrected:</strong> ' + esc(p.what_failed_or_changed) + "</div>" +
          "<div>" + renderSourcePills(p.source_ids) + "</div>" +
          "</article>"
        );
      })
      .join("");
  }

  // -------------------- 6. FALSIFIED & OPEN QUESTIONS --------------------
  function renderEpistemics() {
    var falsEl = document.getElementById("falsified-list");
    var openEl = document.getElementById("open-questions-list");
    var fo = ATLAS.falsified_and_open;

    if (falsEl) {
      falsEl.innerHTML = fo.falsified_hypotheses
        .map(function (f) {
          return (
            '<article class="epistemic-card">' +
            '<div class="epistemic-card-head">' +
            '<span class="epistemic-id">' + esc(f.id) + "</span>" +
            '<span class="badge badge-rose">' + esc(f.verdict) + "</span>" +
            "</div>" +
            '<h4 class="epistemic-claim">' + esc(f.claim) + "</h4>" +
            '<p class="epistemic-body">' + esc(f.evidence) + "</p>" +
            renderSourcePills(f.source_ids) +
            "</article>"
          );
        })
        .join("");
    }

    if (openEl) {
      openEl.innerHTML = fo.open_questions
        .map(function (o) {
          return (
            '<article class="epistemic-card">' +
            '<div class="epistemic-card-head">' +
            '<span class="epistemic-id">' + esc(o.id) + "</span>" +
            '<span class="badge badge-amber">Open Question</span>' +
            "</div>" +
            '<h4 class="epistemic-claim">' + esc(o.title) + "</h4>" +
            '<p class="epistemic-body"><strong>What is known:</strong> ' + esc(o.what_is_known) + "</p>" +
            '<p class="epistemic-body"><strong>What would resolve it:</strong> ' + esc(o.what_would_resolve) + "</p>" +
            renderSourcePills(o.source_ids) +
            "</article>"
          );
        })
        .join("");
    }
  }

  // -------------------- 7. EVIDENCE & SOURCES LEDGER --------------------
  var sourceCategories = [
    "All",
    "Primary Artifact",
    "Paper I & Audits",
    "Self-Repair & Replication",
    "Provenance & Archaeology",
    "Phase 2 Probes",
  ];

  function renderSourceFilterPills() {
    var el = document.getElementById("source-filter-pills");
    if (!el) return;
    el.innerHTML = sourceCategories
      .map(function (cat) {
        var count = cat === "All"
          ? ATLAS.sources.length
          : ATLAS.sources.filter(function (s) { return s.category === cat; }).length;
        var active = state.sourceCategory === cat ? " is-active" : "";
        return (
          '<button type="button" class="filter-pill' + active + '" data-source-cat="' + esc(cat) + '">' +
          esc(cat) + " (" + count + ")</button>"
        );
      })
      .join("");
  }

  function renderSourcesLedger() {
    var el = document.getElementById("sources-ledger");
    if (!el) return;
    var q = state.sourceSearch.trim().toLowerCase();

    var filtered = ATLAS.sources.filter(function (s) {
      if (state.sourceCategory !== "All" && s.category !== state.sourceCategory) return false;
      if (!q) return true;
      var hay = (s.short_cite + " " + s.title + " " + s.category + " " + s.method_summary + " " + s.path_ref + " " + (s.key_artifacts || []).join(" ")).toLowerCase();
      return hay.indexOf(q) !== -1;
    });

    if (!filtered.length) {
      el.innerHTML = '<div class="card" style="grid-column:1/-1;text-align:center;color:var(--ink-muted);">No source entries match your filter.</div>';
      return;
    }

    var GH_BASE = (ATLAS.meta.github_repo_url || "https://github.com/Tsschmidt1/daughter-slm-analysis") + "/blob/main/";
    function toGitHubHref(pathStr) {
      if (!pathStr) return null;
      if (/^https?:\/\//i.test(pathStr)) return pathStr;
      return GH_BASE + pathStr.replace(/^\.?\//, "");
    }

    el.innerHTML = filtered
      .map(function (s) {
        var catBadge =
          s.category === "Primary Artifact"
            ? "badge-amber"
            : s.category === "Phase 2 Probes"
            ? "badge-teal"
            : s.category === "Paper I & Audits"
            ? "badge-indigo"
            : "badge-slate";

        var artLinks = s.artifact_links && s.artifact_links.length
          ? s.artifact_links
          : (s.key_artifacts || []).map(function (a) { return { label: a, repo_path: null }; });

        var artsHtml = artLinks
          .map(function (a) {
            var href = toGitHubHref(a.repo_path);
            if (href) {
              return (
                '<a class="artifact-chip artifact-chip-link" href="' + esc(href) +
                '" target="_blank" rel="noopener noreferrer" title="Open on GitHub">' +
                esc(a.label) + ' <span aria-hidden="true">↗</span></a>'
              );
            }
            return '<span class="artifact-chip">' + esc(a.label) + "</span>";
          })
          .join("");

        var mainHref = toGitHubHref(s.path_ref);
        var pathHtml = mainHref
          ? '<a class="source-path-link" href="' + esc(mainHref) + '" target="_blank" rel="noopener noreferrer"><code>' + esc(s.path_ref) + '</code> ↗</a>'
          : "<code>" + esc(s.path_ref) + "</code>";

        return (
          '<article class="source-card" id="source-' + esc(s.id) + '">' +
          '<div class="source-card-top">' +
          '<span class="source-short">' + esc(s.short_cite) + "</span>" +
          '<div style="display:flex;gap:6px;flex-wrap:wrap;">' +
          '<span class="badge ' + catBadge + '">' + esc(s.category) + "</span>" +
          '<span class="badge badge-teal">' + esc(s.evidence_level) + "</span>" +
          "</div>" +
          "</div>" +
          '<h3 class="source-title">' + esc(s.title) + "</h3>" +
          '<p class="source-summary">' + esc(s.method_summary) + "</p>" +
          '<div class="source-artifacts">' + artsHtml + "</div>" +
          '<div class="source-verify"><strong>Verified:</strong> ' + esc(s.verified_checksum_or_sample) + "</div>" +
          '<div class="source-path">Primary file: ' + pathHtml + "</div>" +
          "</article>"
        );
      })
      .join("");
  }

  function setupSourceControls() {
    var pills = document.getElementById("source-filter-pills");
    if (pills) {
      pills.addEventListener("click", function (e) {
        var btn = e.target.closest("[data-source-cat]");
        if (!btn) return;
        state.sourceCategory = btn.getAttribute("data-source-cat");
        renderSourceFilterPills();
        renderSourcesLedger();
      });
    }

    var search = document.getElementById("source-search");
    if (search) {
      search.addEventListener("input", function () {
        state.sourceSearch = search.value || "";
        renderSourcesLedger();
      });
    }
  }

  // -------------------- Navigation: Progress Bar, Section Spy & Mobile Menu --------------------
  function setupNavigation() {
    var progressBar = document.getElementById("reading-progress");
    function updateProgress() {
      if (!progressBar) return;
      var doc = document.documentElement;
      var maxScroll = doc.scrollHeight - window.innerHeight;
      var pct = maxScroll > 0 ? Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100)) : 0;
      progressBar.style.width = pct.toFixed(2) + "%";
    }
    window.addEventListener("scroll", updateProgress, { passive: true });
    updateProgress();

    // Mobile toggle
    var toggle = document.getElementById("nav-toggle");
    var navLinks = document.getElementById("nav-links");
    if (toggle && navLinks) {
      toggle.addEventListener("click", function () {
        var open = navLinks.classList.toggle("is-open");
        toggle.setAttribute("aria-expanded", String(open));
      });
      navLinks.addEventListener("click", function (e) {
        if (e.target.closest("a")) {
          navLinks.classList.remove("is-open");
          toggle.setAttribute("aria-expanded", "false");
        }
      });
    }

    // Smooth Section Spy
    var navItems = Array.prototype.slice.call(document.querySelectorAll(".nav-link[data-section]"));
    var sections = navItems
      .map(function (a) { return document.getElementById(a.getAttribute("data-section")); })
      .filter(Boolean);

    function setActiveNav(id) {
      navItems.forEach(function (a) {
        a.classList.toggle("is-active", a.getAttribute("data-section") === id);
      });
    }

    if ("IntersectionObserver" in window && sections.length) {
      var observer = new IntersectionObserver(
        function (entries) {
          var visible = entries
            .filter(function (en) { return en.isIntersecting; })
            .sort(function (a, b) { return b.intersectionRatio - a.intersectionRatio; });
          if (visible.length) {
            setActiveNav(visible[0].target.id);
          }
        },
        { rootMargin: "-18% 0px -62% 0px", threshold: [0, 0.15, 0.4] }
      );
      sections.forEach(function (sec) { observer.observe(sec); });
    }
  }

  // -------------------- Bootstrap --------------------
  function init() {
    renderOverview();
    renderArchitectureSection();

    renderDescriptorBlockStrip();
    setupDescriptorControls();
    renderDescriptorChart();
    renderDescriptorTable();
    renderDescriptorInspector();
    renderToneAndTwinsCards();

    setupLabControls();
    renderLab1();
    renderLab2();
    renderLab3();
    renderLab4();
    renderLab5();

    renderChronology();
    renderEpistemics();

    renderSourceFilterPills();
    renderSourcesLedger();
    setupSourceControls();

    setupNavigation();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
