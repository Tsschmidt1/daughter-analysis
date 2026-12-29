/* ==========================================================================
   Analysis of Daughter (EIM-1) — Margin Companion Rail, Dwell Jargon Explainer &
   Separate Plain-Language Guide Controller
   Works cleanly alongside data.js, charts.js, app.js over file:// and HTTP.
   ========================================================================== */
(function () {
  "use strict";

  var COMP = window.DAUGHTER_COMPANION;
  var ATLAS = window.DAUGHTER_ATLAS;
  if (!COMP || !ATLAS) return;

  var GLOSSARY = COMP.glossary;
  var SUMMARIES = COMP.chapter_summaries;
  var WALKTHROUGH = COMP.walkthrough_sections;

  var sourceById = {};
  ATLAS.sources.forEach(function (s) { sourceById[s.id] = s; });

  var state = {
    viewMode: "technical", // "technical" | "walkthrough"
    activeChapter: "overview",
    railMode: "chapter", // "chapter" | "jargon"
    activeTermId: null,
    pinned: false,
    drawerOpenMobile: false,
    walkthroughRendered: false,
    lastViewBeforeSourceJump: null,
    lastWalkthroughScroll: null
  };

  var dwellTimer = null;
  var revertTimer = null;
  var mouseInsideRail = false;
  var DWELL_MS = 320;
  var REVERT_MS = 650;

  function esc(val) {
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSourcePills(sourceIds, attrName) {
    if (!sourceIds || !sourceIds.length) return "";
    var attr = attrName || "data-wt-source";
    var out = '<span class="source-pill-group">';
    sourceIds.forEach(function (sid) {
      var s = sourceById[sid];
      if (!s) return;
      out += '<button type="button" class="source-pill" ' + attr + '="' + esc(sid) + '" title="' + esc(s.title) + '">[' + esc(s.short_cite) + ']</button>';
    });
    out += "</span>";
    return out;
  }

  // -------------------- 0. Render Architectural Analysis & Design Notes (Chapter 06) --------------------
  function renderDesignAnalysis() {
    var analysis = COMP.design_analysis;
    if (!analysis) return;

    var cardsEl = document.getElementById("analysis-cards");
    if (cardsEl && analysis.cards) {
      cardsEl.innerHTML = analysis.cards.map(function (item) {
        return (
          '<article class="analysis-card" id="design-' + esc(item.id) + '">' +
            '<div class="analysis-card-head">' +
              '<span class="analysis-num">Note ' + esc(item.num) + "</span>" +
              '<span class="badge badge-' + esc(item.tone) + '">' + esc(item.verdict) + "</span>" +
            "</div>" +
            '<h3 class="analysis-card-title">' + esc(item.title) + "</h3>" +
            '<div class="analysis-block">' +
              '<div class="analysis-block-lbl">What Daughter did</div>' +
              "<p>" + esc(item.what_daughter_did) + "</p>" +
            "</div>" +
            '<div class="analysis-block">' +
              '<div class="analysis-block-lbl">What I measured</div>' +
              "<p>" + esc(item.what_we_measured) + "</p>" +
            "</div>" +
            '<div class="analysis-block analysis-block-apply">' +
              '<div class="analysis-block-lbl">How to apply to other SLMs</div>' +
              "<p>" + esc(item.how_to_apply) + "</p>" +
            "</div>" +
            '<div class="analysis-block analysis-block-caveat">' +
              '<div class="analysis-block-lbl">What to change / caveat</div>' +
              "<p>" + esc(item.caveat) + "</p>" +
            "</div>" +
            '<div class="analysis-card-foot">' +
              '<span class="wt-foot-lbl">Grounded in:</span>' +
              renderSourcePills(item.source_ids, "data-jump-source") +
            "</div>" +
          "</article>"
        );
      }).join("");
    }

    var tableEl = document.getElementById("analysis-summary-table");
    if (tableEl && analysis.summary_rows) {
      var rowsHtml = analysis.summary_rows.map(function (r) {
        return (
          "<tr>" +
            "<td><strong>" + esc(r.mechanism) + "</strong></td>" +
            '<td><span class="badge badge-' + esc(r.tone) + '">' + esc(r.status) + "</span></td>" +
            "<td>" + esc(r.evidence) + "</td>" +
            "<td>" + esc(r.recommendation) + "</td>" +
          "</tr>"
        );
      }).join("");

      tableEl.innerHTML =
        '<table class="data-table analysis-table">' +
          "<thead><tr>" +
            "<th>Architectural Choice</th>" +
            "<th>Verdict</th>" +
            "<th>Daughter Evidence (Step 400)</th>" +
            "<th>General SLM Design Takeaway</th>" +
          "</tr></thead>" +
          "<tbody>" + rowsHtml + "</tbody>" +
        "</table>";
    }
  }

  // -------------------- 1. View Mode Switcher (Technical vs Plain-Language Tab) --------------------
  var techWrap = document.getElementById("technical-workspace");
  var wtWrap = document.getElementById("walkthrough-workspace");
  var navLinks = document.getElementById("nav-links");
  var modeTabBtns = document.querySelectorAll("[data-view-mode]");

  function setViewMode(mode, opts) {
    opts = opts || {};
    state.viewMode = mode === "walkthrough" ? "walkthrough" : "technical";
    document.body.setAttribute("data-view-mode", state.viewMode);

    if (techWrap) techWrap.hidden = state.viewMode !== "technical";
    if (wtWrap) wtWrap.hidden = state.viewMode !== "walkthrough";

    modeTabBtns.forEach(function (btn) {
      var isAct = btn.getAttribute("data-view-mode") === state.viewMode;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });

    // Update top nav link visibility cleanly (hide technical chapter links when in Walkthrough tab)
    if (navLinks) {
      navLinks.classList.toggle("is-walkthrough-mode", state.viewMode === "walkthrough");
    }

    if (state.viewMode === "walkthrough" && !state.walkthroughRendered) {
      renderWalkthrough();
    }

    if (!opts.skipHash && typeof history !== "undefined" && history.replaceState) {
      var curHash = window.location.hash || "";
      if (state.viewMode === "walkthrough") {
        if (curHash !== "#walkthrough" && curHash.indexOf("#wt-") !== 0) {
          history.replaceState(null, "", "#walkthrough");
        }
      } else if (curHash === "#walkthrough" || curHash.indexOf("#wt-") === 0) {
        history.replaceState(null, "", opts.targetHash || "#overview");
      }
    }

    if (!opts.skipScroll) {
      window.scrollTo({ top: 0, behavior: opts.instant ? "auto" : "smooth" });
    }
  }

  modeTabBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      setViewMode(btn.getAttribute("data-view-mode"));
    });
  });

  // Brand click returns to top of active mode (or Technical overview)
  var brandEl = document.querySelector(".brand");
  if (brandEl) {
    brandEl.addEventListener("click", function (e) {
      if (state.viewMode === "walkthrough") {
        e.preventDefault();
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
  }

  // -------------------- 2. Right-Side Margin Companion Rail --------------------
  var railEl = document.getElementById("margin-rail");
  var railCardEl = document.getElementById("margin-rail-card");
  var mobileToggleBtn = document.getElementById("margin-mobile-toggle");

  function renderRail() {
    if (!railCardEl) return;

    if (state.railMode === "jargon" && state.activeTermId && GLOSSARY[state.activeTermId]) {
      var g = GLOSSARY[state.activeTermId];
      railCardEl.classList.add("is-jargon-mode");
      railCardEl.innerHTML =
        '<div class="rail-header">' +
          '<span class="rail-kicker rail-kicker-jargon">Jargon Explainer · ' + esc(g.category) + "</span>" +
          '<div class="rail-actions">' +
            '<button type="button" class="rail-mini-btn' + (state.pinned ? " is-pinned" : "") + '" id="rail-pin-btn" title="Pin this explanation">' +
              (state.pinned ? "Pinned" : "Pin") +
            "</button>" +
            '<button type="button" class="rail-mini-btn" id="rail-back-chapter" title="Back to chapter summary">← Summary</button>' +
          "</div>" +
        "</div>" +
        '<h3 class="rail-title">' + esc(g.term) + "</h3>" +
        '<p class="rail-para">' + esc(g.plain) + "</p>" +
        '<div class="rail-callout rail-callout-analogy">' +
          '<div class="rail-callout-lbl">Why it matters</div>' +
          "<p>" + esc(g.analogy) + "</p>" +
        "</div>" +
        '<div class="rail-callout rail-callout-daughter">' +
          '<div class="rail-callout-lbl">In Daughter</div>' +
          "<p>" + esc(g.in_daughter) + "</p>" +
        "</div>" +
        '<div class="rail-footer-hint">Move cursor into this panel to keep reading, or click <strong>Pin</strong>.</div>';

      var pinBtn = document.getElementById("rail-pin-btn");
      if (pinBtn) {
        pinBtn.addEventListener("click", function () {
          state.pinned = !state.pinned;
          renderRail();
        });
      }
      var backBtn = document.getElementById("rail-back-chapter");
      if (backBtn) {
        backBtn.addEventListener("click", function () {
          state.pinned = false;
          state.railMode = "chapter";
          state.activeTermId = null;
          renderRail();
        });
      }
      return;
    }

    // Chapter Plain-Language Summary Mode
    var sum = SUMMARIES[state.activeChapter] || SUMMARIES.overview;
    railCardEl.classList.remove("is-jargon-mode");
    var parasHtml = sum.paragraphs.map(function (p) {
      return '<p class="rail-para">' + esc(p) + "</p>";
    }).join("");

    var termsHtml = "";
    if (sum.terms && sum.terms.length) {
      termsHtml = '<div class="rail-terms"><div class="rail-terms-lbl">Jargon in this chapter (hover or click):</div><div class="rail-term-chips">';
      sum.terms.forEach(function (tid) {
        var termObj = GLOSSARY[tid];
        if (!termObj) return;
        var shortName = termObj.term.split("(")[0].trim();
        termsHtml += '<button type="button" class="rail-term-chip" data-open-term="' + esc(tid) + '">' + esc(shortName) + "</button>";
      });
      termsHtml += "</div></div>";
    }

    railCardEl.innerHTML =
      '<div class="rail-header">' +
        '<span class="rail-kicker">' + esc(sum.kicker) + "</span>" +
        '<button type="button" class="rail-mini-btn rail-close-mobile" id="rail-close-mobile" aria-label="Close companion">×</button>' +
      "</div>" +
      '<h3 class="rail-title">' + esc(sum.title) + "</h3>" +
      parasHtml +
      '<div class="rail-callout rail-callout-takeaway">' +
        '<div class="rail-callout-lbl">Key point</div>' +
        "<p>" + esc(sum.takeaway) + "</p>" +
      "</div>" +
      termsHtml +
      '<div class="rail-walkthrough-cta">' +
        '<button type="button" class="rail-cta-btn" id="rail-jump-walkthrough">Switch to Plain-Language Guide →</button>' +
      "</div>" +
      '<div class="rail-footer-hint">Hold cursor briefly over any <span class="jargon-sample">dotted term</span> in the text to read its definition here.</div>';

    var closeMob = document.getElementById("rail-close-mobile");
    if (closeMob) {
      closeMob.addEventListener("click", function () {
        toggleMobileDrawer(false);
      });
    }
    var jumpWt = document.getElementById("rail-jump-walkthrough");
    if (jumpWt) {
      jumpWt.addEventListener("click", function () {
        toggleMobileDrawer(false);
        setViewMode("walkthrough");
      });
    }
    railCardEl.querySelectorAll("[data-open-term]").forEach(function (chip) {
      chip.addEventListener("click", function () {
        showJargon(chip.getAttribute("data-open-term"), true);
      });
    });
  }

  function showJargon(termId, pinNow) {
    if (!GLOSSARY[termId]) return;
    if (revertTimer) { clearTimeout(revertTimer); revertTimer = null; }
    state.railMode = "jargon";
    state.activeTermId = termId;
    if (pinNow) state.pinned = true;
    renderRail();
    if (window.innerWidth < 1340 && pinNow) {
      toggleMobileDrawer(true);
    }
  }

  function scheduleRevert() {
    if (state.pinned || mouseInsideRail) return;
    if (revertTimer) clearTimeout(revertTimer);
    revertTimer = setTimeout(function () {
      if (!state.pinned && !mouseInsideRail) {
        state.railMode = "chapter";
        state.activeTermId = null;
        renderRail();
      }
    }, REVERT_MS);
  }

  function toggleMobileDrawer(open) {
    state.drawerOpenMobile = open;
    if (railEl) railEl.classList.toggle("is-mobile-open", open);
    if (mobileToggleBtn) mobileToggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  if (railEl) {
    railEl.addEventListener("mouseenter", function () {
      mouseInsideRail = true;
      if (revertTimer) { clearTimeout(revertTimer); revertTimer = null; }
    });
    railEl.addEventListener("mouseleave", function () {
      mouseInsideRail = false;
      if (state.railMode === "jargon" && !state.pinned) {
        scheduleRevert();
      }
    });
  }

  if (mobileToggleBtn) {
    mobileToggleBtn.addEventListener("click", function () {
      toggleMobileDrawer(!state.drawerOpenMobile);
    });
  }

  // -------------------- 3. Scroll-Synced Chapter Tracking --------------------
  function initChapterObserver() {
    var zoneIds = [
      "overview", "findings", "architecture", "descriptors",
      "lab-1", "lab-2", "lab-3", "lab-4", "lab-5",
      "chronology", "epistemics", "analysis", "sources"
    ];
    var zones = zoneIds
      .map(function (id) { return document.getElementById(id); })
      .filter(Boolean);

    if (!zones.length) return;

    function updateActiveFromScroll() {
      if (state.viewMode !== "technical") return;
      var offset = 180;
      var bestId = "overview";
      for (var i = 0; i < zones.length; i++) {
        var rect = zones[i].getBoundingClientRect();
        if (rect.top <= offset) {
          bestId = zones[i].id;
        }
      }
      if (bestId !== state.activeChapter) {
        state.activeChapter = bestId;
        if (state.railMode === "chapter") {
          renderRail();
        }
      }
    }

    var scrollTick = false;
    window.addEventListener("scroll", function () {
      if (!scrollTick) {
        scrollTick = true;
        window.requestAnimationFrame(function () {
          scrollTick = false;
          updateActiveFromScroll();
        });
      }
    }, { passive: true });
    updateActiveFromScroll();
  }

  // -------------------- 4. Smart Jargon Term Annotator & Dwell-Hover Listener --------------------
  // Build longest-first regex across all glossary aliases
  var aliasList = [];
  var aliasToId = {};
  Object.keys(GLOSSARY).forEach(function (gid) {
    GLOSSARY[gid].aliases.forEach(function (al) {
      var low = al.toLowerCase();
      if (!aliasToId[low]) {
        aliasToId[low] = gid;
        aliasList.push(al);
      }
    });
  });
  aliasList.sort(function (a, b) { return b.length - a.length; });

  function escapeRegex(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  // Word-boundary aware pattern for ASCII words, flexible for symbol-prefixed tokens like ΔNLL or [:64] or <unk>
  var patternParts = aliasList.map(function (al) {
    var escAl = escapeRegex(al);
    var startsWord = /^[A-Za-z0-9]/.test(al);
    var endsWord = /[A-Za-z0-9]$/.test(al);
    return (startsWord ? "\\b" : "") + escAl + (endsWord ? "\\b" : "");
  });
  var JARGON_REGEX = new RegExp("(" + patternParts.join("|") + ")", "gi");

  var SKIP_TAGS = {
    SCRIPT: 1, STYLE: 1, CODE: 1, PRE: 1, SVG: 1, BUTTON: 1, A: 1,
    INPUT: 1, TEXTAREA: 1, SELECT: 1, OPTION: 1, H1: 1, H2: 1, H3: 1, H4: 1
  };

  function shouldSkipNode(node) {
    var el = node.parentElement;
    while (el) {
      if (SKIP_TAGS[el.tagName]) return true;
      if (
        el.classList.contains("jargon-term") ||
        el.classList.contains("source-pill") ||
        el.classList.contains("badge") ||
        el.classList.contains("kpi-value") ||
        el.classList.contains("margin-rail") ||
        el.classList.contains("chart-stage")
      ) {
        return true;
      }
      el = el.parentElement;
    }
    return false;
  }

  function annotateContainer(rootEl, maxPerTerm) {
    if (!rootEl) return;
    var limit = maxPerTerm || 2;
    var counts = {};
    var walker = document.createTreeWalker(rootEl, NodeFilter.SHOW_TEXT, null);
    var textNodes = [];
    var cur;
    while ((cur = walker.nextNode())) {
      if (cur.nodeValue && cur.nodeValue.trim().length > 2 && !shouldSkipNode(cur)) {
        textNodes.push(cur);
      }
    }

    textNodes.forEach(function (tn) {
      var text = tn.nodeValue;
      JARGON_REGEX.lastIndex = 0;
      if (!JARGON_REGEX.test(text)) return;
      JARGON_REGEX.lastIndex = 0;

      var frag = document.createDocumentFragment();
      var lastIdx = 0;
      var changed = false;
      var m;
      while ((m = JARGON_REGEX.exec(text)) !== null) {
        var matched = m[0];
        var gid = aliasToId[matched.toLowerCase()];
        if (!gid) continue;
        counts[gid] = (counts[gid] || 0) + 1;
        if (counts[gid] > limit) continue;

        if (m.index > lastIdx) {
          frag.appendChild(document.createTextNode(text.slice(lastIdx, m.index)));
        }
        var span = document.createElement("span");
        span.className = "jargon-term";
        span.setAttribute("data-term-id", gid);
        span.setAttribute("tabindex", "0");
        span.setAttribute("role", "button");
        span.setAttribute("aria-label", "Explain " + GLOSSARY[gid].term);
        span.textContent = matched;
        frag.appendChild(span);
        lastIdx = m.index + matched.length;
        changed = true;
      }
      if (!changed) return;
      if (lastIdx < text.length) {
        frag.appendChild(document.createTextNode(text.slice(lastIdx)));
      }
      if (tn.parentNode) {
        tn.parentNode.replaceChild(frag, tn);
      }
    });
  }

  function annotateAllTechnicalSections() {
    var secIds = [
      "overview", "findings", "architecture", "descriptors",
      "lab-1", "lab-2", "lab-3", "lab-4", "lab-5",
      "chronology", "epistemics", "analysis"
    ];
    secIds.forEach(function (id) {
      annotateContainer(document.getElementById(id), 2);
    });
  }

  // Observe dynamic inspectors so clicking a new node/dim/bigram also annotates its text cleanly
  function observeDynamicInspectors() {
    ["arch-inspector", "desc-inspector", "bigram-inspector"].forEach(function (id) {
      var el = document.getElementById(id);
      if (!el || typeof MutationObserver === "undefined") return;
      var busy = false;
      var mo = new MutationObserver(function () {
        if (busy) return;
        busy = true;
        annotateContainer(el, 2);
        busy = false;
      });
      mo.observe(el, { childList: true });
    });
  }

  // Delegated Dwell-Hover + Click + Keyboard handler on .jargon-term
  var currentDwellingEl = null;

  document.addEventListener("mouseover", function (e) {
    var termEl = e.target.closest(".jargon-term");
    if (!termEl || termEl === currentDwellingEl) return;
    if (dwellTimer) clearTimeout(dwellTimer);
    if (currentDwellingEl) currentDwellingEl.classList.remove("is-dwelling");
    currentDwellingEl = termEl;

    var tid = termEl.getAttribute("data-term-id");
    // If already showing this term, just cancel revert timer
    if (state.railMode === "jargon" && state.activeTermId === tid) {
      if (revertTimer) { clearTimeout(revertTimer); revertTimer = null; }
      return;
    }

    termEl.classList.add("is-dwelling");
    dwellTimer = setTimeout(function () {
      termEl.classList.remove("is-dwelling");
      showJargon(tid, false);
    }, DWELL_MS);
  });

  document.addEventListener("mouseout", function (e) {
    var termEl = e.target.closest(".jargon-term");
    if (!termEl) return;
    if (e.relatedTarget && termEl.contains(e.relatedTarget)) return;
    if (dwellTimer) { clearTimeout(dwellTimer); dwellTimer = null; }
    termEl.classList.remove("is-dwelling");
    if (currentDwellingEl === termEl) currentDwellingEl = null;
    if (state.railMode === "jargon" && !state.pinned) {
      scheduleRevert();
    }
  });

  document.addEventListener("click", function (e) {
    var termEl = e.target.closest(".jargon-term");
    if (!termEl) return;
    e.preventDefault();
    if (dwellTimer) { clearTimeout(dwellTimer); dwellTimer = null; }
    termEl.classList.remove("is-dwelling");
    showJargon(termEl.getAttribute("data-term-id"), true);
  });

  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && (state.railMode === "jargon" || state.drawerOpenMobile)) {
      state.pinned = false;
      state.railMode = "chapter";
      state.activeTermId = null;
      renderRail();
      toggleMobileDrawer(false);
      return;
    }
    if (e.key === "Enter" || e.key === " ") {
      var termEl = document.activeElement && document.activeElement.closest(".jargon-term");
      if (termEl) {
        e.preventDefault();
        showJargon(termEl.getAttribute("data-term-id"), true);
      }
    }
  });

  // -------------------- 5. Separate Plain-Language Walkthrough Tab --------------------
  function renderWalkthrough() {
    var navWrap = document.getElementById("wt-chapter-pills");
    var bodyWrap = document.getElementById("wt-chapters-body");
    if (!bodyWrap) return;

    if (navWrap) {
      navWrap.innerHTML = WALKTHROUGH.map(function (sec) {
        return '<a class="wt-pill" href="#' + esc(sec.id) + '">' + esc(sec.num) + " · " + esc(sec.kicker) + "</a>";
      }).join("");
    }

    bodyWrap.innerHTML = WALKTHROUGH.map(function (sec) {
      var paras = sec.paragraphs.map(function (p) {
        return '<p class="wt-para">' + esc(p) + "</p>";
      }).join("");

      var hl = (sec.highlights || []).map(function (h) {
        return (
          '<div class="wt-stat-card">' +
            '<div class="wt-stat-lbl">' + esc(h.label) + "</div>" +
            '<div class="wt-stat-val num">' + esc(h.value) + "</div>" +
            '<div class="wt-stat-note">' + esc(h.note) + "</div>" +
          "</div>"
        );
      }).join("");

      var vizBlock = "";
      if (sec.visualMethod) {
        vizBlock =
          '<div class="wt-viz-card">' +
            '<div class="wt-viz-head"><h4>' + esc(sec.visualTitle) + "</h4></div>" +
            '<div class="chart-stage wt-chart-stage" id="wt-chart-' + esc(sec.id) + '"></div>' +
            '<p class="wt-viz-caption">' + esc(sec.visualCaption) + "</p>" +
          "</div>";
      }

      var techDetailsBlock = "";
      if (sec.technical_details && sec.technical_details.length) {
        techDetailsBlock =
          '<details class="wt-tech-details">' +
            '<summary>Technical details &amp; numbers</summary>' +
            '<ul>' +
              sec.technical_details.map(function (item) {
                return "<li>" + esc(item) + "</li>";
              }).join("") +
            '</ul>' +
          '</details>';
      }

      return (
        '<article class="wt-chapter" id="' + esc(sec.id) + '">' +
          '<div class="wt-chapter-top">' +
            '<span class="wt-chapter-num">Part ' + esc(sec.num) + " · " + esc(sec.kicker) + "</span>" +
            '<button type="button" class="wt-tech-jump" data-jump-tech="' + esc(sec.techTarget) + '">See Technical Evidence →</button>' +
          "</div>" +
          '<h2 class="wt-chapter-title">' + esc(sec.title) + "</h2>" +
          '<p class="wt-chapter-lead">' + esc(sec.lead) + "</p>" +
          '<div class="wt-prose">' + paras + "</div>" +
          techDetailsBlock +
          vizBlock +
          '<div class="wt-stats-grid">' + hl + "</div>" +
          '<div class="wt-chapter-foot">' +
            '<span class="wt-foot-lbl">Grounded in:</span>' +
            renderSourcePills(sec.sourceIds) +
          "</div>" +
        "</article>"
      );
    }).join("");

    // Render simplified SVG visuals for walkthrough chapters
    var charts = window.DaughterCharts;
    if (charts) {
      WALKTHROUGH.forEach(function (sec) {
        if (sec.visualMethod && typeof charts[sec.visualMethod] === "function") {
          var mount = document.getElementById("wt-chart-" + sec.id);
          if (mount) {
            try {
              charts[sec.visualMethod](mount);
            } catch (err) {
              console.error("Walkthrough visual error:", sec.visualMethod, err);
            }
          }
        }
      });
    }

    state.walkthroughRendered = true;
  }

  // Delegated handlers inside Walkthrough: jump to Technical chapter or Source card
  document.addEventListener("click", function (e) {
    var techBtn = e.target.closest("[data-jump-tech]");
    if (techBtn) {
      e.preventDefault();
      var targetId = techBtn.getAttribute("data-jump-tech");
      setViewMode("technical", { skipScroll: true, targetHash: "#" + targetId });
      setTimeout(function () {
        var el = document.getElementById(targetId);
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 40);
      return;
    }

    var wtSrc = e.target.closest("[data-wt-source]");
    if (wtSrc) {
      e.preventDefault();
      var sid = wtSrc.getAttribute("data-wt-source");
      state.lastViewBeforeSourceJump = "walkthrough";
      state.lastWalkthroughScroll = window.scrollY;
      setViewMode("technical", { skipScroll: true });
      setTimeout(function () {
        var card = document.getElementById("source-" + sid);
        if (card) {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          card.classList.remove("is-highlighted");
          void card.offsetWidth;
          card.classList.add("is-highlighted");
        }
        var toast = document.getElementById("return-toast");
        var tBtn = document.getElementById("return-toast-btn");
        if (toast && tBtn) {
          tBtn.innerHTML = '<span aria-hidden="true">←</span> Back to Plain-Language Guide';
          toast.hidden = false;
        }
      }, 40);
    }
  });

  // Enhance return-toast button so returning from a Walkthrough source jump brings you back to Walkthrough!
  var retBtn = document.getElementById("return-toast-btn");
  if (retBtn) {
    retBtn.addEventListener("click", function () {
      if (state.lastViewBeforeSourceJump === "walkthrough") {
        var y = state.lastWalkthroughScroll || 0;
        state.lastViewBeforeSourceJump = null;
        setViewMode("walkthrough", { skipScroll: true });
        retBtn.innerHTML = '<span aria-hidden="true">←</span> Back to where I was';
        setTimeout(function () {
          window.scrollTo({ top: y, behavior: "smooth" });
        }, 40);
      }
    });
  }

  // -------------------- URL Hash Sync (Restore mode + target in fresh tabs) --------------------
  function syncModeFromHash(isInitial) {
    var h = window.location.hash || "";
    if (h === "#walkthrough" || h.indexOf("#wt-") === 0) {
      var isSection = h.indexOf("#wt-") === 0;
      setViewMode("walkthrough", { instant: !!isInitial, skipScroll: isSection, skipHash: true });
      if (isSection) {
        var targetId = h.slice(1);
        setTimeout(function () {
          var el = document.getElementById(targetId);
          if (el) el.scrollIntoView({ behavior: isInitial ? "auto" : "smooth", block: "start" });
        }, 40);
      }
    } else if (h && state.viewMode === "walkthrough") {
      var techTarget = document.getElementById(h.slice(1));
      if (techTarget) {
        setViewMode("technical", { instant: !!isInitial, skipScroll: true, skipHash: true });
        setTimeout(function () {
          techTarget.scrollIntoView({ behavior: isInitial ? "auto" : "smooth", block: "start" });
        }, 40);
      }
    }
  }

  // -------------------- Boot --------------------
  function boot() {
    renderDesignAnalysis();
    renderRail();
    initChapterObserver();
    // Run jargon annotation right after app.js and renderDesignAnalysis have populated DOM
    annotateAllTechnicalSections();
    observeDynamicInspectors();

    // Restore Plain-Language Guide or specific #wt-* section in fresh tabs
    syncModeFromHash(true);
    window.addEventListener("hashchange", function () {
      syncModeFromHash(false);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
