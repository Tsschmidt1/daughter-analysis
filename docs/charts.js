/*
 * Daughter (EIM-1) Research Portfolio — Interactive SVG Charts & Architecture Map
 * Zero external dependencies. Self-contained vanilla ES2020 reading window.DAUGHTER_ATLAS.
 */
(function (global) {
  'use strict';

  var C = {
    ink: '#1c222b',
    secondary: '#424c5c',
    muted: '#6e7785',
    light: '#959ca8',
    bg: '#ffffff',
    panel: '#f6f5f1',
    panelAlt: '#efede7',
    grid: '#e5e2da',
    axis: '#555f6e',
    indigo: '#46638c',
    indigoSoft: '#edf2f7',
    indigoBorder: '#c8d6e6',
    amber: '#b5743b',
    orange: '#c27a42',
    amberSoft: '#fbf5ec',
    amberBorder: '#e9d5bb',
    teal: '#3e7b76',
    tealSoft: '#eef6f5',
    tealBorder: '#c2dedb',
    rose: '#b5565c',
    roseSoft: '#faf1f1',
    roseBorder: '#e7cbcd',
    blue: '#5e7fa6',
    blueSoft: '#eff4f9',
    blueBorder: '#ccd9e8',
    purple: '#74608c',
    purpleSoft: '#f4f1f8',
    purpleBorder: '#d8cfe3',
    emerald: '#457e70',
    emeraldSoft: '#eef6f3',
    fontSans: '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, "Noto Sans CJK TC", sans-serif',
    fontMono: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace'
  };

  /* -------------------------------------------------------------------------- */
  /* Core Utilities                                                             */
  /* -------------------------------------------------------------------------- */

  function esc(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmt(v, d) {
    if (v === null || v === undefined || isNaN(v)) return '—';
    return Number(v).toFixed(d === undefined ? 3 : d);
  }

  function fmtSigned(v, d) {
    if (v === null || v === undefined || isNaN(v)) return '—';
    var n = Number(v);
    var s = n.toFixed(d === undefined ? 3 : d);
    return n > 0 ? '+' + s : s;
  }

  function fmtPct(v, d) {
    if (v === null || v === undefined || isNaN(v)) return '—';
    return (Number(v) * 100).toFixed(d === undefined ? 1 : d) + '%';
  }

  function fmtBytes(b) {
    if (b >= 1000000) return (b / 1000000).toFixed(2) + ' MB';
    if (b >= 1000) return (b / 1000).toFixed(b >= 10000 ? 0 : 2) + ' KB';
    return b + ' B';
  }

  function prettyChar(ch) {
    if (ch === ' ') return '␣';
    if (ch === '\n') return '↵';
    return ch;
  }

  function prettyPair(pairStr) {
    return String(pairStr)
      .replace(/ /g, '␣')
      .replace(/\n/g, '↵')
      .replace('-', '–');
  }

  function linScale(d0, d1, r0, r1) {
    var span = d1 - d0 || 1;
    return function (x) {
      return r0 + ((x - d0) / span) * (r1 - r0);
    };
  }

  function niceTicks(minVal, maxVal, count) {
    var n = count || 5;
    if (minVal === maxVal) return [minVal];
    var rawStep = (maxVal - minVal) / Math.max(1, n - 1);
    var mag = Math.pow(10, Math.floor(Math.log10(Math.abs(rawStep) || 1)));
    var norm = rawStep / mag;
    var nice;
    if (norm <= 1.2) nice = 1;
    else if (norm <= 2.2) nice = 2;
    else if (norm <= 3.0) nice = 2.5;
    else if (norm <= 5.5) nice = 5;
    else nice = 10;
    var step = nice * mag;
    var start = Math.ceil((minVal - 1e-12) / step) * step;
    var ticks = [];
    for (var v = start; v <= maxVal + 1e-12; v += step) {
      ticks.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toPrecision(10)));
      if (ticks.length > 20) break;
    }
    return ticks;
  }

  function ttHeader(title, badgeText, badgeColor) {
    var badge = badgeText
      ? '<span style="margin-left:8px;padding:1px 6px;border-radius:999px;font-size:10px;font-weight:600;background:' +
        (badgeColor || C.indigoSoft) +
        ';color:' +
        C.ink +
        ';">' +
        esc(badgeText) +
        '</span>'
      : '';
    return (
      '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:5px;padding-bottom:4px;border-bottom:1px solid #e5e2da;font-weight:700;font-size:12px;color:#1c222b;">' +
      '<span>' + esc(title) + '</span>' + badge + '</div>'
    );
  }

  function ttRow(label, val, accent) {
    return (
      '<div style="display:flex;justify-content:space-between;gap:14px;font-size:11.5px;line-height:1.45;">' +
      '<span style="color:#555f6e;">' + esc(label) + '</span>' +
      '<span style="font-family:' + C.fontMono + ';font-weight:600;color:' + (accent || '#1c222b') + ';">' + esc(val) + '</span>' +
      '</div>'
    );
  }

  function ttNote(text) {
    return '<div style="margin-top:5px;padding-top:4px;border-top:1px dashed #e5e2da;font-size:11px;line-height:1.35;color:#555f6e;">' + esc(text) + '</div>';
  }

  /* -------------------------------------------------------------------------- */
  /* Shared Floating Tooltip (#daughter-tooltip)                                */
  /* -------------------------------------------------------------------------- */

  function ensureTooltip() {
    var el = document.getElementById('daughter-tooltip');
    if (!el) {
      el = document.createElement('div');
      el.id = 'daughter-tooltip';
      el.style.cssText = [
        'position:fixed',
        'z-index:99999',
        'pointer-events:none',
        'opacity:0',
        'transition:opacity 0.12s ease',
        'background:rgba(255,255,255,0.98)',
        'color:#1c222b',
        'border:1px solid #cfc9be',
        'border-radius:8px',
        'box-shadow:0 10px 26px rgba(28,34,43,0.14),0 2px 6px rgba(28,34,43,0.06)',
        'padding:9px 11px',
        'max-width:330px',
        'font-family:' + C.fontSans,
        'font-size:12px',
        'line-height:1.4',
        'backdrop-filter:blur(6px)'
      ].join(';');
      document.body.appendChild(el);
    }
    return el;
  }

  function positionTooltip(tip, clientX, clientY) {
    var pad = 14;
    var vw = window.innerWidth || 1200;
    var vh = window.innerHeight || 800;
    var rect = tip.getBoundingClientRect();
    var w = rect.width || 240;
    var h = rect.height || 90;
    var left = clientX + pad;
    var top = clientY + pad;
    if (left + w > vw - 10) left = Math.max(10, clientX - w - pad);
    if (top + h > vh - 10) top = Math.max(10, clientY - h - pad);
    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
  }

  function attachSVGInteractions(svgEl, onClickHandler) {
    var tip = ensureTooltip();
    var activeTarget = null;

    svgEl.addEventListener('mouseover', function (e) {
      var target = e.target && e.target.closest ? e.target.closest('[data-tooltip]') : null;
      if (!target) return;
      activeTarget = target;
      tip.innerHTML = target.getAttribute('data-tooltip');
      tip.style.opacity = '1';
      positionTooltip(tip, e.clientX, e.clientY);
    });

    svgEl.addEventListener('mousemove', function (e) {
      if (!activeTarget) return;
      positionTooltip(tip, e.clientX, e.clientY);
    });

    svgEl.addEventListener('mouseout', function (e) {
      if (!activeTarget) return;
      var related = e.relatedTarget;
      if (related && related.closest && related.closest('[data-tooltip]') === activeTarget) return;
      activeTarget = null;
      tip.style.opacity = '0';
    });

    svgEl.addEventListener('mouseleave', function () {
      activeTarget = null;
      tip.style.opacity = '0';
    });

    if (typeof onClickHandler === 'function') {
      svgEl.addEventListener('click', function (e) {
        onClickHandler(e);
      });
    }
  }

  function mountSVG(containerEl, w, h, bodyHtml, onClickHandler, ariaLabel) {
    if (!containerEl) return null;
    var styleBlock =
      '<style>' +
      '.dc-svg{display:block;width:100%;height:auto;font-family:' + C.fontSans + ';user-select:none;}' +
      '.dc-mono{font-family:' + C.fontMono + ';}' +
      '.dc-hover{transition:opacity 0.14s ease,filter 0.14s ease;}' +
      '.dc-hover:hover{opacity:0.86;}' +
      '.dc-click{cursor:pointer;}' +
      '.dc-node{cursor:pointer;transition:opacity 0.18s ease,transform 0.15s ease;}' +
      '.dc-node:hover .dc-node-box{filter:url(#dc-shadow-hover);}' +
      '.dc-row{cursor:pointer;}' +
      '.dc-row:hover .dc-row-bg{fill:#efede7;}' +
      '</style>';

    var defs =
      '<defs>' +
      '<filter id="dc-shadow" x="-8%" y="-10%" width="116%" height="126%">' +
      '<feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#1c222b" flood-opacity="0.06"/>' +
      '</filter>' +
      '<filter id="dc-shadow-hover" x="-12%" y="-14%" width="124%" height="134%">' +
      '<feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#1c222b" flood-opacity="0.14"/>' +
      '</filter>' +
      '<filter id="dc-shadow-sel" x="-16%" y="-18%" width="132%" height="142%">' +
      '<feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#46638c" flood-opacity="0.26"/>' +
      '</filter>' +
      '<marker id="dc-arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#6e7785"/>' +
      '</marker>' +
      '<marker id="dc-arr-indigo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#46638c"/>' +
      '</marker>' +
      '<marker id="dc-arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#3e7b76"/>' +
      '</marker>' +
      '<marker id="dc-arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#b5743b"/>' +
      '</marker>' +
      '<marker id="dc-arr-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#c27a42"/>' +
      '</marker>' +
      '<marker id="dc-arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">' +
      '<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#74608c"/>' +
      '</marker>' +
      '</defs>';

    containerEl.innerHTML =
      '<svg class="dc-svg" viewBox="0 0 ' + w + ' ' + h + '" width="100%" role="img" aria-label="' + esc(ariaLabel || 'Daughter research visualization') + '">' +
      styleBlock +
      defs +
      '<rect x="0" y="0" width="' + w + '" height="' + h + '" rx="10" fill="' + C.bg + '"/>' +
      bodyHtml +
      '</svg>';

    var svgEl = containerEl.querySelector('svg');
    if (svgEl) attachSVGInteractions(svgEl, onClickHandler);
    return svgEl;
  }

  function panelTitle(x, y, tag, title, subtitle) {
    var html = '';
    if (tag) {
      html += '<rect x="' + x + '" y="' + (y - 12) + '" width="20" height="17" rx="4" fill="' + C.indigoSoft + '" stroke="' + C.indigoBorder + '"/>';
      html += '<text x="' + (x + 10) + '" y="' + (y + 0.5) + '" text-anchor="middle" font-size="10.5" font-weight="700" fill="' + C.indigo + '">' + esc(tag) + '</text>';
    }
    var tx = tag ? x + 27 : x;
    html += '<text x="' + tx + '" y="' + y + '" font-size="13.5" font-weight="700" fill="' + C.ink + '">' + esc(title) + '</text>';
    if (subtitle) {
      html += '<text x="' + tx + '" y="' + (y + 15) + '" font-size="11" fill="' + C.muted + '">' + esc(subtitle) + '</text>';
    }
    return html;
  }

  function getAtlas() {
    return global.DAUGHTER_ATLAS || null;
  }

  /* ========================================================================== */
  /* 1. renderArchitectureMap(containerEl, opts)                                */
  /* ========================================================================== */

  function renderArchitectureMap(containerEl, opts) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;
    opts = opts || {};
    var selectedId = opts.selectedId || null;
    var onSelectNode = opts.onSelectNode;

    var nodes = atlas.architecture_nodes || [];
    var nodeMap = {};
    nodes.forEach(function (n) { nodeMap[n.id] = n; });

    // Determine highlighted neighborhood if selectedId is active
    var connectedSet = null;
    if (selectedId && nodeMap[selectedId]) {
      connectedSet = {};
      connectedSet[selectedId] = true;
      (nodeMap[selectedId].interactions || []).forEach(function (inter) {
        connectedSet[inter.target_id] = true;
      });
      nodes.forEach(function (n) {
        (n.interactions || []).forEach(function (inter) {
          if (inter.target_id === selectedId) connectedSet[n.id] = true;
        });
      });
    }

    // Explicit editorial node coordinates (viewBox 1120 x 476)
    var layout = {
      descriptors:   { x: 184, y: 38,  w: 196, h: 60, sub: '96 bin + 32 phon · 3.47 KB' },
      pos_curves:    { x: 450, y: 38,  w: 232, h: 60, sub: '7 scalars (−2.5 / −0.7 / −0.45 ln d)' },
      input_tok:     { x: 18,  y: 236, w: 134, h: 68, sub: '376 Han + 8 non-Han' },
      word_embed:    { x: 184, y: 236, w: 160, h: 68, sub: '78.2% desc / 21.8% word' },
      l0h0:          { x: 384, y: 170, w: 152, h: 60, sub: '#1 punct · pos.0 (−2.5)' },
      l0h1:          { x: 384, y: 242, w: 152, h: 60, sub: 'Wide context · pos.1' },
      l0mlp:         { x: 384, y: 314, w: 152, h: 60, sub: '128 ReLU · 0 dead' },
      l1h0:          { x: 584, y: 170, w: 152, h: 60, sub: 'QK punct coupling' },
      l1h1:          { x: 584, y: 242, w: 152, h: 60, sub: '68.3% :64 clause open', splitKey: true },
      l1mlp:         { x: 584, y: 314, w: 152, h: 60, sub: '128 ReLU · PR→18.1' },
      unembed_bias:  { x: 786, y: 178, w: 160, h: 70, sub: '74.7% desc + 489 B bias' },
      pointer:       { x: 786, y: 302, w: 160, h: 70, sub: '62.7% :64 · 96.9% copy', splitKey: true },
      joint_softmax: { x: 978, y: 236, w: 124, h: 74, sub: '384 + T≤128 scatter' }
    };

    var out = '';

    // Top band: Frozen Blueprint
    out += '<rect x="16" y="14" width="1088" height="94" rx="10" fill="' + C.amberSoft + '" stroke="' + C.amberBorder + '" stroke-dasharray="5,4" stroke-width="1.2"/>';
    out += '<rect x="28" y="23" width="142" height="20" rx="10" fill="#f5e8d3" stroke="' + C.amberBorder + '"/>';
    out += '<text x="99" y="36.5" text-anchor="middle" font-size="10" font-weight="700" fill="#6b3e19" letter-spacing="0.04em">FROZEN BUFFERS</text>';
    out += '<text x="28" y="59" font-size="11.2" font-weight="700" fill="#6b3e19">147,456 floats → 4.06 KB</text>';
    out += '<text x="28" y="75" font-size="10.2" fill="#7d4d23">Within ≤9.54×10⁻⁷ f32 tol.</text>';
    out += '<text x="28" y="91" font-size="10" fill="#7d4d23">Supplied before step 0</text>';

    // Frozen bias mini-pill in Top Band feeding unembed_bias
    var biasDimmed = connectedSet && !connectedSet.unembed_bias ? 0.25 : 1;
    out += '<g opacity="' + biasDimmed + '">';
    out += '<rect x="794" y="45" width="142" height="44" rx="7" fill="#ffffff" stroke="' + C.amber + '" stroke-dasharray="4,2" stroke-width="1.2"/>';
    out += '<text x="865" y="63" text-anchor="middle" font-size="10.5" font-weight="700" fill="#7d4d23">Frozen Corpus Bias</text>';
    out += '<text x="865" y="78" text-anchor="middle" font-size="9.5" fill="#8c5829">1,689 excerpts · 489 B</text>';
    out += '</g>';

    // Center Band: Residual Stream & Learned Computation
    out += '<rect x="16" y="122" width="1088" height="296" rx="10" fill="' + C.panel + '" stroke="' + C.grid + '" stroke-width="1"/>';
    out += '<text x="28" y="140" font-size="10" font-weight="700" fill="' + C.muted + '" letter-spacing="0.06em">RESIDUAL STREAM (d = 128) &amp; TRAINABLE COMPUTATION (491,520 FLOATS)</text>';

    // Subtle horizontal residual highway line
    out += '<line x1="150" y1="271" x2="978" y2="271" stroke="#e5e2da" stroke-width="6" stroke-linecap="round"/>';

    // Layer 0 & Layer 1 container frames
    out += '<rect x="374" y="149" width="172" height="236" rx="9" fill="#ffffff" stroke="#cfc9be" stroke-width="1"/>';
    out += '<text x="460" y="165" text-anchor="middle" font-size="10" font-weight="700" fill="' + C.secondary + '" letter-spacing="0.06em">LAYER 0</text>';
    out += '<rect x="574" y="149" width="172" height="236" rx="9" fill="#ffffff" stroke="#cfc9be" stroke-width="1"/>';
    out += '<text x="660" y="165" text-anchor="middle" font-size="10" font-weight="700" fill="' + C.secondary + '" letter-spacing="0.06em">LAYER 1</text>';

    // Helper for routing edges with selection emphasis
    function drawEdge(fromId, toId, pathD, color, marker, dashed, labelText, lx, ly, labelBg) {
      var isHot = !connectedSet || (fromId === selectedId || toId === selectedId);
      var op = !connectedSet ? 0.85 : (isHot ? 1.0 : 0.14);
      var sw = connectedSet && isHot ? 2.2 : 1.5;
      var dashAttr = dashed ? ' stroke-dasharray="' + dashed + '"' : '';
      var html = '<g opacity="' + op + '">';
      html += '<path d="' + pathD + '" fill="none" stroke="' + color + '" stroke-width="' + sw + '"' + dashAttr + ' marker-end="url(#' + marker + ')"/>';
      if (labelText) {
        var lw = Math.max(64, labelText.length * 6.0 + 14);
        html += '<rect x="' + (lx - lw / 2) + '" y="' + (ly - 10) + '" width="' + lw + '" height="18" rx="9" fill="' + (labelBg || '#ffffff') + '" stroke="' + color + '" stroke-opacity="0.55" stroke-width="1"/>';
        html += '<text x="' + lx + '" y="' + (ly + 3) + '" text-anchor="middle" font-size="10" font-weight="700" fill="' + color + '">' + esc(labelText) + '</text>';
      }
      html += '</g>';
      return html;
    }

    // Core dataflow edges
    out += drawEdge('input_tok', 'word_embed', 'M 150 271 L 181 271', C.axis, 'dc-arr-slate');
    out += drawEdge('word_embed', 'l0h0', 'M 342 260 C 360 260, 360 202, 383 202', C.indigo, 'dc-arr-indigo');
    out += drawEdge('word_embed', 'l0h1', 'M 342 271 L 383 271', C.indigo, 'dc-arr-indigo');
    out += drawEdge('word_embed', 'l0mlp', 'M 342 282 C 360 282, 360 342, 383 342', C.indigo, 'dc-arr-indigo');

    // Layer 0 -> Layer 1 residual stream
    out += drawEdge('l0h0', 'l1h0', 'M 534 202 L 583 202', C.axis, 'dc-arr-slate');
    out += drawEdge('l0h1', 'l1h1', 'M 534 272 L 583 272', C.axis, 'dc-arr-slate');
    out += drawEdge('l0mlp', 'l1mlp', 'M 534 342 L 583 342', C.axis, 'dc-arr-slate');

    // Layer 1 -> Unembed & Pointer
    out += drawEdge('l1mlp', 'unembed_bias', 'M 746 250 C 764 250, 764 214, 783 214', C.indigo, 'dc-arr-indigo');
    out += drawEdge('l1h1', 'pointer', 'M 746 286 C 764 286, 764 338, 783 338', C.purple, 'dc-arr-purple');

    // Readout -> Joint Softmax
    out += drawEdge('unembed_bias', 'joint_softmax', 'M 944 214 C 962 214, 962 258, 975 258', C.indigo, 'dc-arr-indigo');
    out += drawEdge('pointer', 'joint_softmax', 'M 944 338 C 962 338, 962 286, 975 286', C.purple, 'dc-arr-purple');

    // Frozen Descriptors -> Input Embed & Unembed (teal)
    out += drawEdge('descriptors', 'word_embed', 'M 263 96 L 263 235', C.teal, 'dc-arr-teal', null, 'W_in · 78%', 226, 166, C.tealSoft);
    out += drawEdge('descriptors', 'unembed_bias', 'M 374 68 C 412 68, 412 114, 756 114 C 776 114, 776 196, 783 196', C.teal, 'dc-arr-teal', '4,3', 'W_out · 75%', 746, 114, C.tealSoft);
    out += drawEdge('input_tok', 'descriptors', 'M 84 238 C 84 156, 168 156, 206 99', C.teal, 'dc-arr-teal', '3,3');

    // Frozen Bias -> Unembed
    out += drawEdge('unembed_bias', 'unembed_bias', 'M 865 89 L 865 177', C.amber, 'dc-arr-amber', '4,2', 'log(c+1)', 865, 134, C.amberSoft);

    // Frozen Position Curves -> L0/L1/Pointer (amber)
    out += drawEdge('pos_curves', 'l0h0', 'M 516 96 C 516 126, 460 124, 460 171', C.amber, 'dc-arr-amber', '3,2');
    out += drawEdge('pos_curves', 'l1h0', 'M 612 96 C 612 126, 660 124, 660 171', C.amber, 'dc-arr-amber', '3,2');
    out += drawEdge('pos_curves', 'pointer', 'M 674 74 C 760 74, 766 320, 783 320', C.amber, 'dc-arr-amber', '3,3', 'pos.2', 762, 266, C.amberSoft);

    // Key Mechanistic Arc: L0H0 -> L1H0 QK Punctuation Coupling (dashed orange arc)
    out += drawEdge('l0h0', 'l1h0', 'M 488 174 C 520 132, 600 132, 632 171', C.orange, 'dc-arr-orange', '5,3', 'QK punct coupling (+0.225)', 560, 138, '#fff7ed');

    // Bottom scatter_add_ copy target path: input_tok -> joint_softmax
    out += drawEdge('input_tok', 'joint_softmax', 'M 84 304 L 84 404 L 1040 404 L 1040 313', C.purple, 'dc-arr-purple', '4,3', 'scatter_add_ raw token IDs (copy targets, T ≤ 128)', 562, 404, C.purpleSoft);

    // Render all 13 interactive nodes
    nodes.forEach(function (node) {
      var pos = layout[node.id];
      if (!pos) return;
      var isSel = selectedId === node.id;
      var isNeighbor = connectedSet && connectedSet[node.id] && !isSel;
      var isDim = connectedSet && !connectedSet[node.id];
      var opacity = isDim ? 0.34 : 1.0;

      var fill = '#ffffff';
      var stroke = C.indigo;
      var badgeBg = C.indigoSoft;
      var badgeText = 'LEARNED';
      var badgeColor = C.indigo;

      if (node.provenance === 'frozen') {
        fill = '#ffffff';
        stroke = C.amber;
        badgeBg = C.amberSoft;
        badgeText = node.param_count > 0 ? 'FROZEN' : 'STRUCTURAL';
        badgeColor = '#8c5829';
      } else if (node.provenance === 'hybrid') {
        fill = '#ffffff';
        stroke = C.teal;
        badgeBg = C.tealSoft;
        badgeText = 'HYBRID';
        badgeColor = C.teal;
      }

      var boxStroke = isSel ? C.indigo : (isNeighbor ? stroke : stroke);
      var boxStrokeW = isSel ? 2.8 : (isNeighbor ? 2.1 : 1.35);
      var filterAttr = isSel ? 'url(#dc-shadow-sel)' : 'url(#dc-shadow)';

      // Build rich hover tooltip
      var tip = ttHeader(node.name, badgeText, badgeBg);
      tip += ttRow('Parameters', node.param_count ? node.param_count.toLocaleString() + ' floats' : '0 (zero-param op)', badgeColor);
      if (node.tensors && node.tensors.length) {
        tip += ttRow('Tensors', node.tensors.length === 1 ? node.tensors[0] : node.tensors.length + ' tensors', C.secondary);
      }
      (node.key_metrics || []).slice(0, 2).forEach(function (m) {
        tip += ttRow(m.label, m.value, C.ink);
      });
      tip += ttNote('Click node to inspect full mechanism, interactions & sources');

      out += '<g class="dc-node" data-node-id="' + esc(node.id) + '" data-tooltip="' + esc(tip) + '" opacity="' + opacity + '">';
      if (isSel) {
        out += '<rect x="' + (pos.x - 4) + '" y="' + (pos.y - 4) + '" width="' + (pos.w + 8) + '" height="' + (pos.h + 8) + '" rx="11" fill="none" stroke="' + C.indigo + '" stroke-opacity="0.32" stroke-width="3.5"/>';
      }
      out += '<rect class="dc-node-box" x="' + pos.x + '" y="' + pos.y + '" width="' + pos.w + '" height="' + pos.h + '" rx="8" fill="' + fill + '" stroke="' + boxStroke + '" stroke-width="' + boxStrokeW + '" filter="' + filterAttr + '"/>';

      // Top color accent strip
      out += '<rect x="' + (pos.x + 1) + '" y="' + (pos.y + 1) + '" width="' + (pos.w - 2) + '" height="4.5" rx="3" fill="' + stroke + '"/>';

      // Short label + subtitle (larger & higher contrast for readability)
      out += '<text x="' + (pos.x + pos.w / 2) + '" y="' + (pos.y + 25) + '" text-anchor="middle" font-size="12.2" font-weight="700" fill="' + C.ink + '">' + esc(node.short_label) + '</text>';
      out += '<text x="' + (pos.x + pos.w / 2) + '" y="' + (pos.y + 43) + '" text-anchor="middle" font-size="10.4" font-weight="500" fill="' + C.secondary + '">' + esc(pos.sub) + '</text>';

      // Param count pill at bottom-right if height allows
      if (pos.h >= 66 && node.param_count > 0) {
        out += '<text x="' + (pos.x + pos.w / 2) + '" y="' + (pos.y + 59) + '" text-anchor="middle" class="dc-mono" font-size="9.8" font-weight="600" fill="' + badgeColor + '">' + (node.param_count / 1024).toFixed(0) + 'K floats</text>';
      }

      // Split-Key [:64] purple badge for L1H1 and Pointer
      if (pos.splitKey) {
        out += '<rect x="' + (pos.x + pos.w - 72) + '" y="' + (pos.y - 9) + '" width="70" height="16" rx="8" fill="' + C.purple + '"/>';
        out += '<text x="' + (pos.x + pos.w - 37) + '" y="' + (pos.y + 2) + '" text-anchor="middle" font-size="8.6" font-weight="700" fill="#ffffff">Split-Key [:64]</text>';
      }
      out += '</g>';
    });

    // Legend strip along bottom (y = 446)
    var ly = 450;
    var legends = [
      { x: 24,  color: C.amber,  label: 'Frozen Blueprint (147K → 4.06 KB)' },
      { x: 245, color: C.indigo, label: 'Trainable Learned (492K)' },
      { x: 425, color: C.teal,   label: 'Hybrid / Descriptor Bridge' },
      { x: 605, color: C.orange, label: 'L0H0 → L1H0 QK Coupling', dash: true },
      { x: 785, color: C.purple, label: 'Split-Key [:64] / Copy Path' }
    ];
    legends.forEach(function (lg) {
      if (lg.dash) {
        out += '<line x1="' + lg.x + '" y1="' + (ly - 3) + '" x2="' + (lg.x + 18) + '" y2="' + (ly - 3) + '" stroke="' + lg.color + '" stroke-width="2.2" stroke-dasharray="4,2"/>';
      } else {
        out += '<rect x="' + lg.x + '" y="' + (ly - 8) + '" width="12" height="10" rx="3" fill="' + lg.color + '"/>';
      }
      out += '<text x="' + (lg.x + (lg.dash ? 23 : 17)) + '" y="' + ly + '" font-size="10.5" fill="' + C.secondary + '">' + esc(lg.label) + '</text>';
    });
    out += '<text x="1096" y="' + ly + '" text-anchor="end" font-size="10" fill="' + C.muted + '">Click any of 13 nodes to inspect</text>';

    mountSVG(
      containerEl,
      1120,
      472,
      out,
      function (e) {
        var g = e.target && e.target.closest ? e.target.closest('[data-node-id]') : null;
        if (g && typeof onSelectNode === 'function') {
          onSelectNode(g.getAttribute('data-node-id'));
        }
      },
      'Interactive Daughter EIM-1 full-model architecture map with 13 clickable nodes'
    );
  }

  /* ========================================================================== */
  /* 2. renderProvenanceStorage(containerEl, opts)                              */
  /* ========================================================================== */

  function renderProvenanceStorage(containerEl, opts) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;
    opts = opts || {};
    var corpus = opts.corpus || 'generated_200';

    var ps = atlas.charts_data.provenance_storage;
    var raw = ps.raw_vs_symbolic_bytes;
    var sym = raw.frozen_symbolic_breakdown;
    var compMap = ps.competence_ablations[corpus] || ps.competence_ablations.generated_200;

    var corpusLabels = {
      generated_200: 'Generated-200 Poems',
      archival_eim1_AB: 'Archival EIM-1 (Passages A+B)',
      classical_high_cov_120: 'Classical High-Coverage (120 shuffled S→T)'
    };

    var out = '';

    /* --- Panel A: Raw float32 vs Compact Symbolic Reconstruction (log10) --- */
    out += panelTitle(22, 28, 'A', 'Raw Float32 vs Compact Symbolic Payload', 'Log10 byte scale · 590 KB frozen floats reconstruct in 4.06 KB (≤9.54×10⁻⁷ tol.)');

    var ax0 = 178, ax1 = 492, ay0 = 64, ay1 = 328;
    var logMin = 1; // 10 B
    var logMax = 6.55; // ~3.55 MB
    var xLog = linScale(logMin, logMax, ax0, ax1);

    // Log grid ticks
    var logTicks = [
      { v: 1, lbl: '10 B' },
      { v: 2, lbl: '100 B' },
      { v: 3, lbl: '1 KB' },
      { v: 4, lbl: '10 KB' },
      { v: 5, lbl: '100 KB' },
      { v: 6, lbl: '1 MB' }
    ];
    logTicks.forEach(function (t) {
      var tx = xLog(t.v);
      out += '<line x1="' + tx + '" y1="' + ay0 + '" x2="' + tx + '" y2="' + ay1 + '" stroke="' + C.grid + '" stroke-dasharray="3,3"/>';
      out += '<text x="' + tx + '" y="' + (ay1 + 16) + '" text-anchor="middle" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + t.lbl + '</text>';
    });
    out += '<line x1="' + ax0 + '" y1="' + ay1 + '" x2="' + ax1 + '" y2="' + ay1 + '" stroke="' + C.axis + '" stroke-width="1"/>';

    var storageRows = [
      { label: 'Trainable (26 tensors)', raw: raw.trainable_raw_f32, comp: raw.trainable_zlib, compLbl: 'zlib f32', colorRaw: '#c8d6e6', colorComp: C.indigo, ratio: (raw.trainable_raw_f32 / raw.trainable_zlib).toFixed(2) + '×' },
      { label: 'Frozen Total (5 tensors)', raw: raw.frozen_raw_f32, comp: sym.total_symbolic_zlib_bytes, compLbl: 'symbolic', colorRaw: '#e9d5bb', colorComp: C.teal, ratio: sym.compression_ratio_vs_raw_f32 + '×', highlight: true },
      { label: 'Desc Phon/Tone (96..127)', raw: 49152, comp: sym.descriptors_block2_quant_zlib, compLbl: '2-dec zlib', colorRaw: '#ecd3b7', colorComp: C.amber, ratio: (49152 / sym.descriptors_block2_quant_zlib).toFixed(1) + '×' },
      { label: 'Desc Semantic (0..95)', raw: 147456, comp: sym.descriptors_block1_bitpacked_zlib, compLbl: 'bitpack', colorRaw: '#ecd3b7', colorComp: C.amber, ratio: (147456 / sym.descriptors_block1_bitpacked_zlib).toFixed(1) + '×' },
      { label: 'Frozen Bias (384 ints)', raw: 196608, comp: sym.bias_384_ints_zlib, compLbl: '384 ints', colorRaw: '#e7cbcd', colorComp: C.rose, ratio: (196608 / sym.bias_384_ints_zlib).toFixed(0) + '×' },
      { label: 'Position Curves (0,1,2)', raw: 196608, comp: sym.positions_7_floats, compLbl: '7 scalars', colorRaw: '#d8cfe3', colorComp: C.purple, ratio: (196608 / sym.positions_7_floats).toFixed(0) + '×' }
    ];

    var rowH = (ay1 - ay0) / storageRows.length;
    storageRows.forEach(function (r, idx) {
      var ry = ay0 + idx * rowH;
      var cy = ry + rowH / 2;
      if (r.highlight) {
        out += '<rect x="14" y="' + (ry + 2) + '" width="' + (ax1 - 6) + '" height="' + (rowH - 4) + '" rx="6" fill="' + C.tealSoft + '" stroke="' + C.tealBorder + '" stroke-width="0.9"/>';
      }
      var tip = ttHeader(r.label, r.ratio + ' compression', r.highlight ? C.tealSoft : C.panelAlt);
      tip += ttRow('Raw float32', fmtBytes(r.raw) + ' (' + r.raw.toLocaleString() + ' B)', C.secondary);
      tip += ttRow('Compressed (' + r.compLbl + ')', fmtBytes(r.comp) + ' (' + r.comp.toLocaleString() + ' B)', r.colorComp);
      tip += ttRow('Compression ratio', r.ratio, C.ink);

      var wRaw = Math.max(3, xLog(Math.log10(r.raw)) - ax0);
      var wComp = Math.max(3, xLog(Math.log10(r.comp)) - ax0);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (ax0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="10.5" font-weight="' + (r.highlight ? '700' : '500') + '" fill="' + (r.highlight ? C.ink : C.secondary) + '">' + esc(r.label) + '</text>';
      // Raw bar (upper thin bar)
      out += '<rect x="' + ax0 + '" y="' + (cy - 12) + '" width="' + wRaw + '" height="10" rx="2.5" fill="' + r.colorRaw + '" stroke="' + C.light + '" stroke-width="0.5"/>';
      // Compressed bar (lower vivid bar)
      out += '<rect x="' + ax0 + '" y="' + (cy + 1) + '" width="' + wComp + '" height="11" rx="2.5" fill="' + r.colorComp + '"/>';
      // Labels
      out += '<text x="' + (ax0 + wRaw + 4) + '" y="' + (cy - 4) + '" class="dc-mono" font-size="8.8" fill="' + C.muted + '">' + fmtBytes(r.raw) + '</text>';
      out += '<text x="' + (ax0 + wComp + 4) + '" y="' + (cy + 10) + '" class="dc-mono" font-size="9.2" font-weight="700" fill="' + r.colorComp + '">' + fmtBytes(r.comp) + ' (' + r.ratio + ')</text>';
      out += '</g>';
    });

    // Legend for Panel A
    out += '<rect x="' + ax0 + '" y="356" width="11" height="8" rx="2" fill="#e9d5bb" stroke="' + C.light + '"/>';
    out += '<text x="' + (ax0 + 15) + '" y="363" font-size="10" fill="' + C.secondary + '">Raw float32 storage</text>';
    out += '<rect x="' + (ax0 + 130) + '" y="356" width="11" height="8" rx="2" fill="' + C.teal + '"/>';
    out += '<text x="' + (ax0 + 145) + '" y="363" font-size="10" fill="' + C.secondary + '">Compact symbolic (≤9.54×10⁻⁷) / zlib</text>';

    /* --- Panel B: Predictive Damage ΔNLL on Selected Corpus --- */
    out += '<line x1="528" y1="20" x2="528" y2="370" stroke="' + C.grid + '" stroke-width="1"/>';
    var intact = compMap.full_intact;
    out += panelTitle(
      548,
      28,
      'B',
      'Predictive Damage (ΔNLL) When Removing Source',
      (corpusLabels[corpus] || corpus) + ' · Intact NLL = ' + fmt(intact.nll, 3) + ' · Acc = ' + fmtPct(intact.top1_acc, 1)
    );

    var abItems = [
      { key: 'no_descriptors_all', label: 'No Descriptors (All 128)', color: C.amber },
      { key: 'no_descriptors_semantic_0_95', label: 'No Semantic (dims 0..95)', color: '#c6894d' },
      { key: 'no_bias', label: 'No Frozen Corpus Bias', color: C.rose },
      { key: 'no_learned_word_overrides', label: 'No Learned Word Overrides', color: C.indigo },
      { key: 'no_pointer', label: 'No Pointer Copy Head', color: C.purple },
      { key: 'no_descriptors_phonology_96_126', label: 'No Phonology (96..126)', color: C.teal },
      { key: 'no_descriptors_nonhan_127', label: 'No Non-Han Flag (dim 127)', color: C.muted }
    ].map(function (it) {
      var row = compMap[it.key];
      var delta = row ? row.nll - intact.nll : 0;
      return {
        key: it.key,
        label: it.label,
        color: it.color,
        delta: delta,
        row: row || {}
      };
    });

    var minD = Math.min(0, Math.min.apply(null, abItems.map(function (d) { return d.delta; })));
    var maxD = Math.max(0.25, Math.max.apply(null, abItems.map(function (d) { return d.delta; }))) * 1.16;
    if (minD < 0) minD = minD * 1.3 - 0.02;

    var bx0 = 720, bx1 = 1020, by0 = 66, by1 = 328;
    var xB = linScale(minD, maxD, bx0, bx1);
    var xZero = xB(0);

    niceTicks(minD, maxD, 5).forEach(function (t) {
      var tx = xB(t);
      out += '<line x1="' + tx + '" y1="' + by0 + '" x2="' + tx + '" y2="' + by1 + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.2 : 1) + '"/>';
      out += '<text x="' + tx + '" y="' + (by1 + 16) + '" text-anchor="middle" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + fmtSigned(t, 2) + '</text>';
    });
    out += '<line x1="' + bx0 + '" y1="' + by1 + '" x2="' + bx1 + '" y2="' + by1 + '" stroke="' + C.axis + '"/>';
    out += '<text x="' + ((bx0 + bx1) / 2) + '" y="362" text-anchor="middle" font-size="10.5" fill="' + C.muted + '">ΔNLL (nats, higher = worse loss when ablated)</text>';

    var bRowH = (by1 - by0) / abItems.length;
    abItems.forEach(function (it, idx) {
      var cy = by0 + (idx + 0.5) * bRowH;
      var bh = 20;
      var xVal = xB(it.delta);
      var rx = Math.min(xZero, xVal);
      var rw = Math.max(2, Math.abs(xVal - xZero));

      var tip = ttHeader(it.label, corpusLabels[corpus] || corpus, C.panelAlt);
      tip += ttRow('ΔNLL vs intact', fmtSigned(it.delta, 4) + ' nats', it.delta > 0.05 ? C.rose : C.ink);
      tip += ttRow('Ablated / Intact NLL', fmt(it.row.nll, 3) + ' / ' + fmt(intact.nll, 3), C.secondary);
      tip += ttRow('Top-1 Accuracy', fmtPct(it.row.top1_acc, 1) + ' (intact ' + fmtPct(intact.top1_acc, 1) + ')', C.indigo);
      if (it.row.punct_nll !== null && it.row.punct_nll !== undefined) {
        tip += ttRow('Punct / Content NLL', fmt(it.row.punct_nll, 2) + ' / ' + fmt(it.row.content_nll, 2), C.muted);
      }

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (bx0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="10.5" fill="' + C.secondary + '">' + esc(it.label) + '</text>';
      out += '<rect x="' + rx + '" y="' + (cy - bh / 2) + '" width="' + rw + '" height="' + bh + '" rx="3.5" fill="' + it.color + '"/>';
      var lblX = it.delta >= 0 ? xVal + 5 : rx - 5;
      var anchor = it.delta >= 0 ? 'start' : 'end';
      out += '<text x="' + lblX + '" y="' + (cy + 3.5) + '" text-anchor="' + anchor + '" class="dc-mono" font-size="10" font-weight="600" fill="' + C.ink + '">' + fmtSigned(it.delta, 3) + '</text>';
      out += '</g>';
    });

    mountSVG(containerEl, 1060, 384, out, null, 'Provenance storage compression and predictive ablation damage');
  }

  /* ========================================================================== */
  /* 3. renderDescriptorOverview(containerEl, opts)                             */
  /* ========================================================================== */

  function renderDescriptorOverview(containerEl, opts) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;
    opts = opts || {};
    var metric = opts.metric || 'delta_all_nll';
    var selectedDimId = opts.selectedDimId !== undefined && opts.selectedDimId !== null ? Number(opts.selectedDimId) : null;
    var onSelectDim = opts.onSelectDim;

    var dims = atlas.descriptor_atlas.dims || [];
    var metricMeta = {
      delta_all_nll:        { name: 'All-Token Ablation ΔNLL (nats)', digits: 4 },
      delta_punct_nll:      { name: 'Punctuation Ablation ΔNLL (nats)', digits: 4 },
      delta_line_final_nll: { name: 'Line-Final Ablation ΔNLL (nats)', digits: 4 },
      in_eff_energy:        { name: 'Input Effective Projection Energy (‖W_in · d_i‖)', digits: 4 }
    };
    var mm = metricMeta[metric] || metricMeta.delta_all_nll;

    var x0 = 64, x1 = 1076, y0 = 68, y1 = 314;
    var barSlot = (x1 - x0) / 128;
    var barW = Math.max(4.5, barSlot - 1.5);

    var vals = dims.map(function (d) { return Number(d[metric] || 0); });
    var vMin = Math.min(0, Math.min.apply(null, vals));
    var vMax = Math.max(0.01, Math.max.apply(null, vals)) * 1.18;
    if (vMin < 0) vMin = vMin * 1.18;
    var yScale = linScale(vMin, vMax, y1, y0);
    var yZero = yScale(0);

    var out = '';
    out += panelTitle(22, 26, null, '128-Dimension Frozen Descriptor Causal & Energy Atlas', mm.name + ' · Click any dimension bar to inspect characters & tags');

    // Shaded block regions
    var regions = [
      { d0: 0,   d1: 95,  label: 'Semantic Binary (0..95)', fill: '#edf2f7', stroke: '#c8d6e6', color: C.indigo },
      { d0: 96,  d1: 114, label: 'Rhyme (96..114)',          fill: '#eef6f5', stroke: '#c2dedb', color: C.teal },
      { d0: 115, d1: 122, label: 'Init/Med',                 fill: '#eff4f9', stroke: '#ccd9e8', color: C.blue },
      { d0: 123, d1: 126, label: 'Tone',                     fill: '#fbf5ec', stroke: '#e9d5bb', color: C.amber },
      { d0: 127, d1: 127, label: 'NH',                       fill: '#faf1f1', stroke: '#e7cbcd', color: C.rose }
    ];

    regions.forEach(function (rg) {
      var rx0 = x0 + rg.d0 * barSlot;
      var rx1 = x0 + (rg.d1 + 1) * barSlot;
      out += '<rect x="' + rx0 + '" y="' + y0 + '" width="' + (rx1 - rx0) + '" height="' + (y1 - y0) + '" fill="' + rg.fill + '" opacity="0.65"/>';
      out += '<line x1="' + rx0 + '" y1="' + y0 + '" x2="' + rx0 + '" y2="' + y1 + '" stroke="' + rg.stroke + '" stroke-width="0.9"/>';
      var cx = (rx0 + rx1) / 2;
      out += '<text x="' + cx + '" y="' + (y0 - 6) + '" text-anchor="middle" font-size="9.5" font-weight="700" fill="' + rg.color + '">' + esc(rg.label) + '</text>';
    });

    // Horizontal Y gridlines & ticks
    niceTicks(vMin, vMax, 5).forEach(function (t) {
      var ty = yScale(t);
      out += '<line x1="' + x0 + '" y1="' + ty + '" x2="' + x1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.2 : 0.9) + '"/>';
      out += '<text x="' + (x0 - 8) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + fmt(t, 3) + '</text>';
    });

    var blockColors = {
      semantic_binary: C.indigo,
      rhyme_final: C.teal,
      initial_medial: C.blue,
      tone: C.amber,
      non_han: C.rose
    };

    // Draw 128 bars
    dims.forEach(function (d) {
      var val = Number(d[metric] || 0);
      var bx = x0 + d.id * barSlot + 0.7;
      var yVal = yScale(val);
      var ry = Math.min(yZero, yVal);
      var rh = Math.max(1.5, Math.abs(yVal - yZero));
      var isSel = selectedDimId === d.id;
      var fill = blockColors[d.block] || C.indigo;

      var charsPreview = (d.members_chars || []).slice(0, 16).map(prettyChar).join(' ');
      if ((d.members_chars || []).length > 16) charsPreview += ' …';

      var tip = ttHeader('dim ' + d.id + ' · ' + d.label, d.block.replace('_', ' '), C.panelAlt);
      tip += ttRow(mm.name.split(' (')[0], fmtSigned(val, mm.digits), fill);
      tip += ttRow('Members', d.n_members + ' chars', C.secondary);
      tip += ttRow('ΔAll / ΔPunct / ΔLineEnd', fmtSigned(d.delta_all_nll, 4) + ' / ' + fmtSigned(d.delta_punct_nll, 4) + ' / ' + fmtSigned(d.delta_line_final_nll, 4), C.ink);
      tip += ttRow('Input Eff. Energy', fmt(d.in_eff_energy, 4), C.muted);
      if (charsPreview) tip += ttNote('Chars: ' + charsPreview);

      out += '<g class="dc-click dc-hover" data-dim-id="' + d.id + '" data-tooltip="' + esc(tip) + '">';
      // Invisible full-height hit area so tiny bars are easy to hover/click
      out += '<rect x="' + (x0 + d.id * barSlot) + '" y="' + y0 + '" width="' + barSlot + '" height="' + (y1 - y0) + '" fill="transparent"/>';
      if (isSel) {
        out += '<rect x="' + (x0 + d.id * barSlot) + '" y="' + y0 + '" width="' + barSlot + '" height="' + (y1 - y0) + '" fill="' + C.purple + '" opacity="0.16"/>';
      }
      out += '<rect x="' + bx + '" y="' + ry + '" width="' + barW + '" height="' + rh + '" rx="1.2" fill="' + (isSel ? C.purple : fill) + '" stroke="' + (isSel ? C.ink : 'none') + '" stroke-width="' + (isSel ? 1.4 : 0) + '"/>';
      out += '</g>';
    });

    // Smart non-overlapping callout labels for key dims (d0, d1, d48, d58, d94 + top metric peaks)
    var candidateIds = [0, 1, 48, 58, 94];
    var sortedByMetric = dims.slice().sort(function (a, b) { return Math.abs(b[metric] || 0) - Math.abs(a[metric] || 0); });
    sortedByMetric.slice(0, 4).forEach(function (d) {
      if (candidateIds.indexOf(d.id) === -1) candidateIds.push(d.id);
    });
    if (selectedDimId !== null && candidateIds.indexOf(selectedDimId) === -1) {
      candidateIds.push(selectedDimId);
    }

    var callouts = candidateIds
      .map(function (id) { return dims[id]; })
      .filter(Boolean)
      .sort(function (a, b) { return a.id - b.id; });

    var placedX = [];
    callouts.forEach(function (d) {
      var val = Number(d[metric] || 0);
      var bx = x0 + (d.id + 0.5) * barSlot;
      var by = yScale(val);
      var isPos = val >= 0;
      var lx = bx;
      var ly = isPos ? Math.max(y0 + 13, by - 14) : Math.min(y1 - 8, by + 18);

      // Avoid horizontal collisions with previously placed callout labels
      for (var i = 0; i < placedX.length; i++) {
        if (Math.abs(lx - placedX[i].x) < 34 && Math.abs(ly - placedX[i].y) < 15) {
          if (ly > y0 + 28 && isPos) ly -= 15;
          else lx += 24;
        }
      }
      lx = Math.max(x0 + 16, Math.min(x1 - 18, lx));
      placedX.push({ x: lx, y: ly });

      var tagCol = selectedDimId === d.id ? C.purple : (blockColors[d.block] || C.indigo);
      out += '<line x1="' + bx + '" y1="' + (isPos ? by - 2 : by + 2) + '" x2="' + lx + '" y2="' + (isPos ? ly + 4 : ly - 9) + '" stroke="' + tagCol + '" stroke-width="0.9" stroke-opacity="0.7"/>';
      out += '<rect x="' + (lx - 15) + '" y="' + (ly - 9) + '" width="30" height="14" rx="4" fill="#ffffff" stroke="' + tagCol + '" stroke-width="0.9"/>';
      out += '<text x="' + lx + '" y="' + (ly + 1.5) + '" text-anchor="middle" class="dc-mono" font-size="9" font-weight="700" fill="' + tagCol + '">d' + d.id + '</text>';
    });

    // X-axis ticks
    [0, 16, 32, 48, 64, 80, 96, 115, 123, 127].forEach(function (idx) {
      var tx = x0 + (idx + 0.5) * barSlot;
      out += '<line x1="' + tx + '" y1="' + y1 + '" x2="' + tx + '" y2="' + (y1 + 5) + '" stroke="' + C.axis + '"/>';
      out += '<text x="' + tx + '" y="' + (y1 + 17) + '" text-anchor="middle" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + idx + '</text>';
    });
    out += '<line x1="' + x0 + '" y1="' + y1 + '" x2="' + x1 + '" y2="' + y1 + '" stroke="' + C.axis + '"/>';
    out += '<text x="' + ((x0 + x1) / 2) + '" y="352" text-anchor="middle" font-size="10.5" fill="' + C.muted + '">Descriptor Dimension Index (0..127) · Highlighted key dims: d0 (boundary), d1 (boundary), d48 (clause trigger), d58 (core semantic), d94 (input predictor)</text>';

    mountSVG(
      containerEl,
      1100,
      368,
      out,
      function (e) {
        var g = e.target && e.target.closest ? e.target.closest('[data-dim-id]') : null;
        if (g && typeof onSelectDim === 'function') {
          onSelectDim(Number(g.getAttribute('data-dim-id')));
        }
      },
      '128-dimension frozen descriptor overview bar chart'
    );
  }

  /* ========================================================================== */
  /* 4. renderInheritedVsAcquired(containerEl)                                  */
  /* ========================================================================== */

  function renderInheritedVsAcquired(containerEl) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;

    var iva = atlas.charts_data.inherited_vs_acquired;
    var strata = iva.frequency_stratified_ablation || [];
    var vs = iva.variance_shares;
    var twinSum = iva.twin_separation_summary;
    var allTwins = iva.key_twin_cosines || [];

    var out = '';

    /* --- Panel A: Frequency-Stratified Ablation --- */
    out += panelTitle(
      22,
      28,
      'A',
      'Frequency-Stratified Ablation (Descriptors vs Word)',
      'In var: ' + fmtPct(vs.in_meaning, 1) + ' desc / ' + fmtPct(vs.in_word, 1) + ' word · Out var: ' + fmtPct(vs.out_meaning, 1) + ' / ' + fmtPct(vs.out_word, 1)
    );

    var ax0 = 56, ax1 = 514, ay0 = 76, ay1 = 330;
    var maxY = 1.9;
    var yA = linScale(0, maxY, ay1, ay0);

    niceTicks(0, maxY, 5).forEach(function (t) {
      var ty = yA(t);
      out += '<line x1="' + ax0 + '" y1="' + ty + '" x2="' + ax1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '"/>';
      out += '<text x="' + (ax0 - 8) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" fill="' + C.muted + '">+' + fmt(t, 1) + '</text>';
    });
    out += '<line x1="' + ax0 + '" y1="' + ay1 + '" x2="' + ax1 + '" y2="' + ay1 + '" stroke="' + C.axis + '"/>';

    var strataLabels = {
      rare_1_20: ['Rare', '1–20'],
      low_21_50: ['Low', '21–50'],
      mid_51_150: ['Mid', '51–150'],
      high_151_500: ['High', '151–500'],
      'very_high_501+': ['Top Han', '501+'],
      structural_punct_nonhan: ['Punct /', 'Non-Han']
    };

    var slotW = (ax1 - ax0) / strata.length;
    strata.forEach(function (s, idx) {
      var cx = ax0 + (idx + 0.5) * slotW;
      var bw = 20;
      var gap = 4;
      var yDesc = yA(s.delta_nll_no_desc);
      var yWord = yA(s.delta_nll_no_word);
      var isRev = s.desc_to_word_damage_ratio < 1.0;

      var lbl = strataLabels[s.stratum] || [s.stratum, ''];
      var tip = ttHeader(lbl.join(' '), s.n_targets + ' targets', isRev ? C.roseSoft : C.amberSoft);
      tip += ttRow('Intact NLL', fmt(s.intact_nll, 3) + ' nats', C.secondary);
      tip += ttRow('ΔNLL No Descriptors', '+' + fmt(s.delta_nll_no_desc, 4) + ' nats', C.amber);
      tip += ttRow('ΔNLL No Word Overrides', '+' + fmt(s.delta_nll_no_word, 4) + ' nats', C.indigo);
      tip += ttRow('Desc / Word Ratio', fmt(s.desc_to_word_damage_ratio, 2) + '×', isRev ? C.rose : C.amber);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      if (isRev) {
        out += '<rect x="' + (cx - slotW * 0.45) + '" y="' + (ay0 - 8) + '" width="' + (slotW * 0.9) + '" height="' + (ay1 - ay0 + 8) + '" rx="6" fill="' + C.roseSoft + '" opacity="0.65"/>';
      }
      out += '<rect x="' + (cx - bw - gap / 2) + '" y="' + yDesc + '" width="' + bw + '" height="' + (ay1 - yDesc) + '" rx="3" fill="' + C.amber + '"/>';
      out += '<rect x="' + (cx + gap / 2) + '" y="' + yWord + '" width="' + bw + '" height="' + (ay1 - yWord) + '" rx="3" fill="' + C.indigo + '"/>';

      // Ratio pill badge above taller bar
      var topY = Math.min(yDesc, yWord) - 18;
      var ratioTxt = fmt(s.desc_to_word_damage_ratio, 2) + '×';
      out += '<rect x="' + (cx - 22) + '" y="' + (topY - 10) + '" width="44" height="16" rx="8" fill="' + (isRev ? C.rose : '#f5e8d3') + '" stroke="' + (isRev ? C.rose : C.amberBorder) + '"/>';
      out += '<text x="' + cx + '" y="' + (topY + 1) + '" text-anchor="middle" class="dc-mono" font-size="9.5" font-weight="700" fill="' + (isRev ? '#ffffff' : '#7d4d23') + '">' + ratioTxt + '</text>';

      out += '<text x="' + cx + '" y="' + (ay1 + 15) + '" text-anchor="middle" font-size="10" font-weight="600" fill="' + C.secondary + '">' + esc(lbl[0]) + '</text>';
      out += '<text x="' + cx + '" y="' + (ay1 + 27) + '" text-anchor="middle" font-size="9.5" fill="' + C.muted + '">' + esc(lbl[1]) + '</text>';
      out += '</g>';
    });

    // Legend Panel A
    out += '<rect x="56" y="378" width="11" height="10" rx="2.5" fill="' + C.amber + '"/>';
    out += '<text x="71" y="387" font-size="10.5" fill="' + C.secondary + '">ΔNLL No Descriptors (Frozen)</text>';
    out += '<rect x="242" y="378" width="11" height="10" rx="2.5" fill="' + C.indigo + '"/>';
    out += '<text x="257" y="387" font-size="10.5" fill="' + C.secondary + '">ΔNLL No Word Overrides (Learned)</text>';

    /* --- Panel B: Twin De-Collision Cosines --- */
    out += '<line x1="538" y1="20" x2="538" y2="395" stroke="' + C.grid + '"/>';
    out += panelTitle(
      556,
      28,
      'B',
      'Twin Separation: Non-Han Punct vs Han Semantic Pairs',
      'Non-Han (11 pairs): E_w ' + fmtSigned(twinSum.nonhan_E_word_cos, 3) + ' · Han-only (90 pairs): E_w ' + fmtSigned(twinSum.han_E_word_cos, 3) + ' (n.s., p=' + fmt(twinSum.han_E_word_p, 3) + '), U_w p=' + fmt(twinSum.han_U_word_p, 3)
    );

    // Select 12 illustrative pairs, guaranteeing ，-  and 裏-裡 are included
    var wanted = ['。-\n', '~-。', '，- ', '此-第', '每-萬', '~-！', '手-身', '裏-裡', '買-賣', '醒-睡', '呀-啊', '千-百'];
    var byPair = {};
    allTwins.forEach(function (t) { byPair[t.pair] = t; });
    var shownTwins = [];
    wanted.forEach(function (k) {
      if (byPair[k]) shownTwins.push(byPair[k]);
    });
    if (shownTwins.length < 10) shownTwins = allTwins.slice(0, 12);

    var bx0 = 636, bx1 = 1044, by0 = 66, by1 = 342;
    var xB = linScale(-0.75, 0.45, bx0, bx1);
    var x0B = xB(0);

    [-0.6, -0.4, -0.2, 0, 0.2, 0.4].forEach(function (t) {
      var tx = xB(t);
      out += '<line x1="' + tx + '" y1="' + by0 + '" x2="' + tx + '" y2="' + by1 + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.3 : 0.9) + '"/>';
      out += '<text x="' + tx + '" y="' + (by1 + 15) + '" text-anchor="middle" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + fmtSigned(t, 1) + '</text>';
    });
    out += '<line x1="' + bx0 + '" y1="' + by1 + '" x2="' + bx1 + '" y2="' + by1 + '" stroke="' + C.axis + '"/>';

    var tRowH = (by1 - by0) / shownTwins.length;
    shownTwins.forEach(function (tw, idx) {
      var ry = by0 + idx * tRowH;
      var cy = ry + tRowH / 2;
      var pLabel = prettyPair(tw.pair);
      var isCommaSpace = tw.pair === '，- ';
      var isVariant = tw.pair === '裏-裡';

      if (isCommaSpace || isVariant) {
        out += '<rect x="556" y="' + (ry + 1) + '" width="504" height="' + (tRowH - 2) + '" rx="4" fill="' + (isCommaSpace ? C.roseSoft : C.tealSoft) + '" opacity="0.85"/>';
      }

      var tip = ttHeader('Twin Pair: ' + pLabel, 'Exact same dims 0..95', C.panelAlt);
      tip += ttRow('input.word cosine', fmtSigned(tw.E_word_cos, 4), C.indigo);
      tip += ttRow('output.word cosine', fmtSigned(tw.U_word_cos, 4), C.teal);
      tip += ttRow('Total input cosine', fmtSigned(tw.E_total_cos, 4), C.secondary);
      if (isCommaSpace) tip += ttNote('Punctuation twins actively repelled in output.word (-0.491) to break 128-d ties.');
      if (isVariant) tip += ttNote('True orthographic variants (裏/裡) stay positively aligned (+0.203 in U_word).');

      var xE = xB(tw.E_word_cos);
      var xU = xB(tw.U_word_cos);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (bx0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="11" font-weight="' + (isCommaSpace || isVariant ? '700' : '500') + '" fill="' + C.ink + '">' + esc(pLabel) + '</text>';
      // input.word bar (upper)
      out += '<rect x="' + Math.min(x0B, xE) + '" y="' + (cy - 7) + '" width="' + Math.max(1.5, Math.abs(xE - x0B)) + '" height="6.5" rx="1.8" fill="' + C.indigo + '"/>';
      // output.word bar (lower)
      out += '<rect x="' + Math.min(x0B, xU) + '" y="' + (cy + 0.5) + '" width="' + Math.max(1.5, Math.abs(xU - x0B)) + '" height="6.5" rx="1.8" fill="' + C.teal + '"/>';

      if (isCommaSpace) {
        out += '<text x="' + (xU - 4) + '" y="' + (cy + 6.5) + '" text-anchor="end" class="dc-mono" font-size="9.2" font-weight="700" fill="' + C.rose + '">−0.491</text>';
      }
      if (isVariant) {
        out += '<text x="' + (Math.max(xE, xU) + 5) + '" y="' + (cy + 4) + '" text-anchor="start" class="dc-mono" font-size="9.2" font-weight="700" fill="' + C.teal + '">+0.203 (variants)</text>';
      }
      out += '</g>';
    });

    // Legend Panel B
    out += '<rect x="636" y="378" width="11" height="8" rx="2" fill="' + C.indigo + '"/>';
    out += '<text x="651" y="386" font-size="10.5" fill="' + C.secondary + '">input.word cosine</text>';
    out += '<rect x="780" y="378" width="11" height="8" rx="2" fill="' + C.teal + '"/>';
    out += '<text x="795" y="386" font-size="10.5" fill="' + C.secondary + '">output.word cosine</text>';
    out += '<text x="1044" y="386" text-anchor="end" font-size="9.8" fill="' + C.muted + '">← Repelled | Aligned →</text>';

    mountSVG(containerEl, 1080, 408, out, null, 'Inherited frozen descriptors vs acquired learned word overrides');
  }

  /* ========================================================================== */
  /* 5. renderShapleySensitivity(containerEl, opts)                             */
  /* ========================================================================== */

  function renderShapleySensitivity(containerEl, opts) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;
    opts = opts || {};
    var dataset = opts.dataset || 'generated_punct';

    var ss = atlas.charts_data.shapley_sensitivity;
    var ds = ss[dataset] || ss.generated_punct;
    var zeroArr = ds.zero || [];
    var meanArr = ds.mean || [];
    var coal = ss.coalition_k_breakdown;

    var dsTitle = dataset === 'external_punct'
      ? 'External Classical Punctuation (400 poems)'
      : 'Generated Punctuation (250 poems)';

    var out = '';

    /* --- Panel A: Exact 128-Coalition Zero vs Mean Shapley --- */
    out += panelTitle(22, 28, 'A', 'Exact 128-Coalition Shapley: Zero vs Mean', dsTitle + ' · 95% block-bootstrap CIs');

    var allVals = [];
    zeroArr.forEach(function (d) { allVals.push(d.ci95_lo, d.ci95_hi); });
    meanArr.forEach(function (d) { allVals.push(d.ci95_lo, d.ci95_hi); });
    var minY = Math.min(-0.1, Math.min.apply(null, allVals)) * 1.18;
    var maxY = Math.max(0.45, Math.max.apply(null, allVals)) * 1.15;

    var ax0 = 58, ax1 = 524, ay0 = 66, ay1 = 330;
    var yA = linScale(minY, maxY, ay1, ay0);
    var yZeroA = yA(0);

    niceTicks(minY, maxY, 6).forEach(function (t) {
      var ty = yA(t);
      out += '<line x1="' + ax0 + '" y1="' + ty + '" x2="' + ax1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.25 : 0.9) + '"/>';
      out += '<text x="' + (ax0 - 8) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + fmtSigned(t, 2) + '</text>';
    });

    var slotW = (ax1 - ax0) / zeroArr.length;
    zeroArr.forEach(function (z, idx) {
      var m = meanArr[idx] || { point: 0, ci95_lo: 0, ci95_hi: 0 };
      var cx = ax0 + (idx + 0.5) * slotW;
      var bw = 18;
      var gap = 3;
      var isFlip = z.component === 'L1H1';
      var isShift = z.component === 'L1H0';

      if (isFlip || isShift) {
        out += '<rect x="' + (cx - slotW * 0.44) + '" y="' + (ay0 - 2) + '" width="' + (slotW * 0.88) + '" height="' + (ay1 - ay0 + 4) + '" rx="6" fill="' + (isFlip ? C.roseSoft : C.indigoSoft) + '" opacity="0.65"/>';
      }

      var tip = ttHeader(z.component + ' · Exact 128-Coalition Shapley', dsTitle, C.panelAlt);
      tip += ttRow('Zero Ablation', fmtSigned(z.point, 4) + ' [' + fmtSigned(z.ci95_lo, 3) + ', ' + fmtSigned(z.ci95_hi, 3) + ']', C.orange);
      tip += ttRow('Mean Ablation', fmtSigned(m.point, 4) + ' [' + fmtSigned(m.ci95_lo, 3) + ', ' + fmtSigned(m.ci95_hi, 3) + ']', C.indigo);
      tip += ttRow('Mean − Zero Shift', fmtSigned(m.point - z.point, 4) + ' nats', C.rose);
      if (isFlip) tip += ttNote('Baseline reversal: Zero credits L1H1 in tiny k≤2 coalitions; Mean reveals slight punct suppression.');
      if (isShift) tip += ttNote('Mean baseline exposes L1H0 as a top punctuation contributor (+0.275 Gen / +0.607 Ext).');

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      // Zero bar
      var yZ = yA(z.point);
      out += '<rect x="' + (cx - bw - gap / 2) + '" y="' + Math.min(yZeroA, yZ) + '" width="' + bw + '" height="' + Math.max(1.5, Math.abs(yZ - yZeroA)) + '" rx="2.5" fill="' + C.orange + '"/>';
      // Zero CI whisker
      var zx = cx - bw / 2 - gap / 2;
      out += '<line x1="' + zx + '" y1="' + yA(z.ci95_lo) + '" x2="' + zx + '" y2="' + yA(z.ci95_hi) + '" stroke="' + C.ink + '" stroke-width="1.3"/>';

      // Mean bar
      var yM = yA(m.point);
      out += '<rect x="' + (cx + gap / 2) + '" y="' + Math.min(yZeroA, yM) + '" width="' + bw + '" height="' + Math.max(1.5, Math.abs(yM - yZeroA)) + '" rx="2.5" fill="' + C.indigo + '"/>';
      // Mean CI whisker
      var mx = cx + bw / 2 + gap / 2;
      out += '<line x1="' + mx + '" y1="' + yA(m.ci95_lo) + '" x2="' + mx + '" y2="' + yA(m.ci95_hi) + '" stroke="' + C.ink + '" stroke-width="1.3"/>';

      if (isFlip) {
        out += '<text x="' + cx + '" y="' + (ay0 + 11) + '" text-anchor="middle" font-size="8.8" font-weight="700" fill="' + C.rose + '">' + (dataset === 'generated_punct' ? 'Sign flip!' : '−0.11→−0.27') + '</text>';
      }
      if (isShift) {
        out += '<text x="' + cx + '" y="' + (ay0 + 11) + '" text-anchor="middle" font-size="8.8" font-weight="700" fill="' + C.indigo + '">' + (dataset === 'generated_punct' ? '+0.30 jump' : '+0.61 jump') + '</text>';
      }

      out += '<text x="' + cx + '" y="' + (ay1 + 17) + '" text-anchor="middle" class="dc-mono" font-size="10" font-weight="' + (isFlip || isShift ? '700' : '500') + '" fill="' + (isFlip ? C.rose : C.ink) + '">' + esc(z.component) + '</text>';
      out += '</g>';
    });

    out += '<rect x="58" y="366" width="11" height="10" rx="2.5" fill="' + C.orange + '"/>';
    out += '<text x="73" y="375" font-size="10.5" fill="' + C.secondary + '">Zero Baseline Shapley</text>';
    out += '<rect x="218" y="366" width="11" height="10" rx="2.5" fill="' + C.indigo + '"/>';
    out += '<text x="233" y="375" font-size="10.5" fill="' + C.secondary + '">Mean Baseline Shapley</text>';

    /* --- Panel B: L1H1 Coalition-Size k=0..6 Marginal Curves --- */
    out += '<line x1="546" y1="20" x2="546" y2="386" stroke="' + C.grid + '"/>';
    var l1h1 = coal.components.L1H1;
    out += panelTitle(
      564,
      28,
      'B',
      'L1H1 Marginal Contribution by Coalition Size (k = 0..6)',
      'Zero vs Global Mean gap (+' + fmt(coal.l1h1_zero_minus_global_shapley, 3) + ') is concentrated in tiny k ≤ 2 networks'
    );

    var bx0 = 616, bx1 = 1048, by0 = 66, by1 = 330;
    var xK = linScale(0, 6, bx0 + 14, bx1 - 14);
    var yK = linScale(-0.18, 0.54, by1, by0);
    var yZeroK = yK(0);

    // Shaded k <= 2 zone
    out += '<rect x="' + (xK(0) - 10) + '" y="' + by0 + '" width="' + (xK(2.25) - xK(0) + 10) + '" height="' + (by1 - by0) + '" rx="6" fill="' + C.roseSoft + '" opacity="0.72"/>';
    out += '<line x1="' + xK(2.25) + '" y1="' + by0 + '" x2="' + xK(2.25) + '" y2="' + by1 + '" stroke="' + C.roseBorder + '" stroke-dasharray="4,3"/>';

    // Gridlines
    [-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5].forEach(function (t) {
      var ty = yK(t);
      out += '<line x1="' + bx0 + '" y1="' + ty + '" x2="' + bx1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.25 : 0.9) + '"/>';
      out += '<text x="' + (bx0 - 8) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + fmtSigned(t, 1) + '</text>';
    });

    // Shaded polygon between Zero and Global Mean for k=0..2
    var zArr = l1h1.zero.k0_to_k6;
    var gArr = l1h1.global.k0_to_k6;
    var pArr = l1h1.position.k0_to_k6;

    var polyPts = [];
    for (var k = 0; k <= 2; k++) polyPts.push(xK(k).toFixed(1) + ',' + yK(zArr[k]).toFixed(1));
    for (var k2 = 2; k2 >= 0; k2--) polyPts.push(xK(k2).toFixed(1) + ',' + yK(gArr[k2]).toFixed(1));
    out += '<polygon points="' + polyPts.join(' ') + '" fill="' + C.rose + '" opacity="0.12"/>';

    // Callout badge for 78.98%
    out += '<rect x="' + (xK(0.35)) + '" y="' + (by0 + 8) + '" width="174" height="22" rx="11" fill="#ffffff" stroke="' + C.rose + '" stroke-width="1"/>';
    out += '<text x="' + (xK(0.35) + 87) + '" y="' + (by0 + 22.5) + '" text-anchor="middle" font-size="10" font-weight="700" fill="' + C.rose + '">k ≤ 2: ' + coal.l1h1_k_le_2_share_pct + '% of total gap</text>';

    function drawLineSeries(arr, color, dash, name) {
      var pts = arr.map(function (v, idx) { return xK(idx).toFixed(1) + ',' + yK(v).toFixed(1); }).join(' ');
      out += '<polyline points="' + pts + '" fill="none" stroke="' + color + '" stroke-width="2.3"' + (dash ? ' stroke-dasharray="' + dash + '"' : '') + '/>';
      arr.forEach(function (v, idx) {
        var tip = ttHeader('L1H1 · ' + name + ' (k = ' + idx + ' active others)', 'Coalition size ' + idx + '/6', C.panelAlt);
        tip += ttRow('Marginal gain', fmtSigned(v, 4) + ' nats', color);
        tip += ttRow('Zero − Global at k=' + idx, fmtSigned(zArr[idx] - gArr[idx], 4) + ' nats', C.rose);
        out += '<circle class="dc-hover" cx="' + xK(idx) + '" cy="' + yK(v) + '" r="4.2" fill="#ffffff" stroke="' + color + '" stroke-width="2.2" data-tooltip="' + esc(tip) + '"/>';
      });
    }

    drawLineSeries(zArr, C.orange, null, 'Zero Baseline');
    drawLineSeries(gArr, C.indigo, null, 'Global Mean');
    drawLineSeries(pArr, C.teal, '5,3', 'Position Mean');

    // Intact model annotation at k=6
    out += '<rect x="' + (xK(4.25)) + '" y="' + (yK(0.19)) + '" width="144" height="36" rx="6" fill="#ffffff" stroke="' + C.grid + '"/>';
    out += '<text x="' + (xK(4.25) + 72) + '" y="' + (yK(0.19) + 14) + '" text-anchor="middle" font-size="9.5" font-weight="700" fill="' + C.ink + '">Intact model (k = 6)</text>';
    out += '<text x="' + (xK(4.25) + 72) + '" y="' + (yK(0.19) + 28) + '" text-anchor="middle" class="dc-mono" font-size="9.2" fill="' + C.muted + '">Zero +0.005 · Mean −0.023</text>';
    out += '<line x1="' + (xK(5.35)) + '" y1="' + (yK(0.19) + 36) + '" x2="' + xK(6) + '" y2="' + (yK(zArr[6]) - 6) + '" stroke="' + C.light + '" stroke-dasharray="2,2"/>';

    // X-axis ticks k=0..6
    for (var kx = 0; kx <= 6; kx++) {
      out += '<text x="' + xK(kx) + '" y="' + (by1 + 17) + '" text-anchor="middle" class="dc-mono" font-size="10" fill="' + (kx <= 2 ? C.rose : C.secondary) + '" font-weight="' + (kx <= 2 ? '700' : '500') + '">k=' + kx + '</text>';
    }
    out += '<line x1="' + bx0 + '" y1="' + by1 + '" x2="' + bx1 + '" y2="' + by1 + '" stroke="' + C.axis + '"/>';

    // Legend Panel B
    out += '<line x1="616" y1="371" x2="634" y2="371" stroke="' + C.orange + '" stroke-width="2.5"/>';
    out += '<text x="639" y="375" font-size="10.2" fill="' + C.secondary + '">Zero</text>';
    out += '<line x1="684" y1="371" x2="702" y2="371" stroke="' + C.indigo + '" stroke-width="2.5"/>';
    out += '<text x="707" y="375" font-size="10.2" fill="' + C.secondary + '">Global Mean</text>';
    out += '<line x1="794" y1="371" x2="812" y2="371" stroke="' + C.teal + '" stroke-width="2.5" stroke-dasharray="4,2"/>';
    out += '<text x="817" y="375" font-size="10.2" fill="' + C.secondary + '">Pos Mean</text>';

    mountSVG(containerEl, 1080, 396, out, null, 'Exact 128-coalition Shapley baseline sensitivity and L1H1 coalition-size breakdown');
  }

  /* ========================================================================== */
  /* 6. renderSplitKeyAndL1H1(containerEl, opts)                                */
  /* ========================================================================== */

  function renderSplitKeyAndL1H1(containerEl, opts) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;
    opts = opts || {};
    var corpus = opts.corpus || 'generated_200';

    var sk = atlas.charts_data.split_key_and_l1h1;
    var heads = (sk.head_bilinear_prev_share || []).slice().sort(function (a, b) {
      return b.prev_bilinear_share - a.prev_bilinear_share;
    });
    var pi = sk.pointer_induction;
    var stratMap = corpus === 'classical_200' ? sk.l1h1_stratified_classical200 : sk.l1h1_stratified_gen200;

    var out = '';

    /* --- Panel A: Shifted-Key :64 Bilinear Energy + Pointer Callout --- */
    out += panelTitle(22, 28, 'A', 'Shifted-Key [:64] Bilinear Energy Across All 5 Heads', 'Share of QK Frobenius energy in previous-token [:64] vs current [64:]');

    var ax0 = 94, ax1 = 446, ay0 = 66, ay1 = 248;
    var xP = linScale(0, 1, ax0, ax1);
    var x50 = xP(0.5);

    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (t) {
      var tx = xP(t);
      out += '<line x1="' + tx + '" y1="' + ay0 + '" x2="' + tx + '" y2="' + ay1 + '" stroke="' + (t === 0.5 ? C.axis : C.grid) + '" stroke-dasharray="3,3"/>';
      out += '<text x="' + tx + '" y="' + (ay1 + 15) + '" text-anchor="middle" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + (t * 100) + '%</text>';
    });

    var hRow = (ay1 - ay0) / heads.length;
    heads.forEach(function (h, idx) {
      var cy = ay0 + (idx + 0.5) * hRow;
      var bh = 22;
      var isTop = h.head === 'L1H1' || h.head === 'Pointer';
      var wPrev = xP(h.prev_bilinear_share) - ax0;
      var wCurr = ax1 - xP(h.prev_bilinear_share);
      var colPrev = h.head === 'L1H1' ? C.purple : (h.head === 'Pointer' ? C.indigo : C.teal);

      var tip = ttHeader(h.head + ' Split-Key Half-Space Audit', fmtPct(h.prev_bilinear_share, 1) + ' prev-key', C.purpleSoft);
      tip += ttRow('Prev-Token [:64] Share', fmtPct(h.prev_bilinear_share, 2), colPrev);
      tip += ttRow('Curr-Token [64:] Share', fmtPct(h.curr_bilinear_share, 2), C.muted);
      tip += ttRow('Frobenius (prev / curr)', fmt(h.bilinear_prev_frob, 3) + ' / ' + fmt(h.bilinear_curr_frob, 3), C.secondary);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (ax0 - 10) + '" y="' + (cy + 4) + '" text-anchor="end" class="dc-mono" font-size="11" font-weight="' + (isTop ? '700' : '500') + '" fill="' + (isTop ? C.ink : C.secondary) + '">' + esc(h.head) + '</text>';
      out += '<rect x="' + ax0 + '" y="' + (cy - bh / 2) + '" width="' + wPrev + '" height="' + bh + '" rx="3.5" fill="' + colPrev + '"/>';
      out += '<rect x="' + (ax0 + wPrev + 2) + '" y="' + (cy - bh / 2) + '" width="' + Math.max(2, wCurr - 2) + '" height="' + bh + '" rx="3.5" fill="#e5e2da"/>';
      out += '<text x="' + (ax0 + wPrev - 6) + '" y="' + (cy + 4) + '" text-anchor="end" class="dc-mono" font-size="10" font-weight="700" fill="#ffffff">' + fmtPct(h.prev_bilinear_share, 1) + '</text>';
      out += '<text x="' + (ax1 - 6) + '" y="' + (cy + 4) + '" text-anchor="end" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + fmtPct(h.curr_bilinear_share, 1) + '</text>';
      out += '</g>';
    });

    // Pointer Hardware Induction callout box (bottom of Panel A)
    var cx0 = 22, cy0 = 282, cw = 432, ch = 108;
    out += '<rect x="' + cx0 + '" y="' + cy0 + '" width="' + cw + '" height="' + ch + '" rx="9" fill="' + C.purpleSoft + '" stroke="' + C.purpleBorder + '" stroke-width="1.1"/>';
    out += '<text x="' + (cx0 + 14) + '" y="' + (cy0 + 21) + '" font-size="11.5" font-weight="700" fill="' + C.purple + '">Pointer Hardware Induction &amp; Adjacent Exception</text>';

    var statCards = [
      { x: cx0 + 14,  w: 126, val: pi.ptr_share_pct + '%', lbl: 'of motif copy collapse', sub: '+' + fmt(pi.ptr_delta_nats, 2) + ' / +' + fmt(pi.both_delta_nats, 2) + ' nats', col: C.purple },
      { x: cx0 + 152, w: 126, val: pi.rare_copy_tiers_external.rare_rank_201_383.copy_to_vocab_ratio + '×', lbl: 'rare ext copy/vocab', sub: 'ranks 201–383 (n=126)', col: C.indigo },
      { x: cx0 + 290, w: 128, val: '−1.531', lbl: 'adjacent repeat ΔNLL', sub: 'unshifting unlocks d=0', col: C.rose }
    ];
    statCards.forEach(function (sc) {
      out += '<rect x="' + sc.x + '" y="' + (cy0 + 32) + '" width="' + sc.w + '" height="64" rx="6" fill="#ffffff" stroke="' + C.grid + '"/>';
      out += '<text x="' + (sc.x + sc.w / 2) + '" y="' + (cy0 + 54) + '" text-anchor="middle" class="dc-mono" font-size="15" font-weight="800" fill="' + sc.col + '">' + esc(sc.val) + '</text>';
      out += '<text x="' + (sc.x + sc.w / 2) + '" y="' + (cy0 + 70) + '" text-anchor="middle" font-size="9.5" font-weight="600" fill="' + C.ink + '">' + esc(sc.lbl) + '</text>';
      out += '<text x="' + (sc.x + sc.w / 2) + '" y="' + (cy0 + 84) + '" text-anchor="middle" font-size="8.8" fill="' + C.muted + '">' + esc(sc.sub) + '</text>';
    });

    /* --- Panel B: L1H1 Stratified ΔNoShift & ΔPosMean --- */
    out += '<line x1="474" y1="20" x2="474" y2="394" stroke="' + C.grid + '"/>';
    out += panelTitle(
      492,
      28,
      'B',
      'L1H1 Stratified Circuit Dissection (' + (corpus === 'classical_200' ? 'Classical-200' : 'Generated-200') + ')',
      'Clause openings suffer strongly without [:64] shift; punctuation improves when ablated'
    );

    var classOrder = [
      { key: '6_clause_opening_nonrep', label: 'Clause Opening (non-rep)', highlight: 'pos' },
      { key: '4_bigram_induction_repeat', label: 'Bigram Induction Repeat' },
      { key: '5_other_content_repeat_d>=2', label: 'Content Repeat (d ≥ 2)' },
      { key: '3_adjacent_repeat_d1', label: 'Adjacent Repeat (d = 1)' },
      { key: '7_clause_ending_nonrep', label: 'Clause Ending (non-rep)' },
      { key: '8_mid_clause_nonrep', label: 'Mid-Clause (non-rep)' },
      { key: '0_ALL_VALID', label: 'All Valid Tokens' },
      { key: '1_punctuation', label: 'Punctuation', highlight: 'neg' }
    ];
    if (stratMap['2_newline_start_space']) {
      classOrder.push({ key: '2_newline_start_space', label: 'Newline / Start / Space' });
    }

    var rowsB = classOrder.filter(function (c) { return !!stratMap[c.key]; }).map(function (c) {
      return { meta: c, d: stratMap[c.key] };
    });

    var bVals = [];
    rowsB.forEach(function (r) { bVals.push(r.d.delta_no_shift, r.d.delta_pos_mean); });
    var minX = Math.min(-0.08, Math.min.apply(null, bVals)) * 1.18;
    var maxX = Math.max(0.28, Math.max.apply(null, bVals)) * 1.2;

    var bx0 = 648, bx1 = 1046, by0 = 64, by1 = 352;
    var xB = linScale(minX, maxX, bx0, bx1);
    var x0B = xB(0);

    niceTicks(minX, maxX, 6).forEach(function (t) {
      var tx = xB(t);
      out += '<line x1="' + tx + '" y1="' + by0 + '" x2="' + tx + '" y2="' + by1 + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.25 : 0.9) + '"/>';
      out += '<text x="' + tx + '" y="' + (by1 + 15) + '" text-anchor="middle" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + fmtSigned(t, 2) + '</text>';
    });
    out += '<line x1="' + bx0 + '" y1="' + by1 + '" x2="' + bx1 + '" y2="' + by1 + '" stroke="' + C.axis + '"/>';

    var rHB = (by1 - by0) / rowsB.length;
    rowsB.forEach(function (r, idx) {
      var ry = by0 + idx * rHB;
      var cy = ry + rHB / 2;
      var d = r.d;
      var hi = r.meta.highlight;

      if (hi) {
        out += '<rect x="492" y="' + (ry + 1) + '" width="566" height="' + (rHB - 2) + '" rx="5" fill="' + (hi === 'pos' ? C.purpleSoft : C.roseSoft) + '" opacity="0.8"/>';
      }

      var tip = ttHeader(r.meta.label, 'n = ' + d.n.toLocaleString(), hi === 'pos' ? C.purpleSoft : C.panelAlt);
      tip += ttRow('ΔNoShift (disable :64)', fmtSigned(d.delta_no_shift, 4) + ' nats', C.purple);
      tip += ttRow('ΔPosMean (ablate L1H1)', fmtSigned(d.delta_pos_mean, 4) + ' nats', C.teal);
      tip += ttRow('ΔZero Prev Half (:64)', fmtSigned(d.delta_zero_prev_half, 4) + ' nats', C.indigo);
      tip += ttRow('ΔZero Curr Half (64:)', fmtSigned(d.delta_zero_curr_half, 4) + ' nats', C.muted);
      tip += ttRow('Direct Logit Contrib', fmtSigned(d.mean_direct_logit_contrib, 4), C.secondary);

      var xNS = xB(d.delta_no_shift);
      var xPM = xB(d.delta_pos_mean);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (bx0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="10.2" font-weight="' + (hi ? '700' : '500') + '" fill="' + (hi ? C.ink : C.secondary) + '">' + esc(r.meta.label) + '</text>';
      // ΔNoShift bar (upper)
      out += '<rect x="' + Math.min(x0B, xNS) + '" y="' + (cy - 8.5) + '" width="' + Math.max(1.5, Math.abs(xNS - x0B)) + '" height="8" rx="2" fill="' + C.purple + '"/>';
      // ΔPosMean bar (lower)
      out += '<rect x="' + Math.min(x0B, xPM) + '" y="' + (cy + 0.5) + '" width="' + Math.max(1.5, Math.abs(xPM - x0B)) + '" height="8" rx="2" fill="' + C.teal + '"/>';

      if (hi === 'pos') {
        out += '<text x="' + (xNS + 5) + '" y="' + (cy - 1) + '" class="dc-mono" font-size="9.5" font-weight="700" fill="' + C.purple + '">' + fmtSigned(d.delta_no_shift, 3) + '</text>';
      } else if (hi === 'neg') {
        var leftEdge = Math.min(xNS, xPM);
        out += '<text x="' + (leftEdge - 5) + '" y="' + (cy + 4) + '" text-anchor="end" class="dc-mono" font-size="9.2" font-weight="700" fill="' + C.rose + '">' + fmtSigned(d.delta_no_shift, 3) + ' / ' + fmtSigned(d.delta_pos_mean, 3) + '</text>';
      }
      out += '</g>';
    });

    // Legend Panel B
    out += '<rect x="648" y="380" width="11" height="8" rx="2" fill="' + C.purple + '"/>';
    out += '<text x="663" y="388" font-size="10.2" fill="' + C.secondary + '">ΔNLL No-Shift (disable [:64])</text>';
    out += '<rect x="840" y="380" width="11" height="8" rx="2" fill="' + C.teal + '"/>';
    out += '<text x="855" y="388" font-size="10.2" fill="' + C.secondary + '">ΔNLL Position-Mean Ablation</text>';

    mountSVG(containerEl, 1080, 404, out, null, 'Split-key bilinear energy and L1H1 stratified circuit analysis');
  }

  /* ========================================================================== */
  /* 7. renderSelfRepairMeter(containerEl, opts)                                */
  /* ========================================================================== */

  function renderSelfRepairMeter(containerEl, opts) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;
    opts = opts || {};
    var refMode = opts.refMode || 'gen_ref';

    var sr = atlas.charts_data.self_repair_and_meter;
    var d48 = atlas.charts_data.dim48_and_quirky;
    var meter = sr.meter_surgery_zero_oov || [];
    var unks = sr.unk_placement_controls || {};
    var reps = sr.repetition_controls || {};

    var out = '';

    /* --- Panel A: Probe 4 Zero-<unk> Clause-Length Cadence Sweep + Controls --- */
    out += panelTitle(
      22,
      28,
      'A',
      'Probe 4: Zero-<unk> Clause Cadence Sweep (len=48 Spliced)',
      'Ref: ' + (refMode === 'matched_ref' ? 'Phase-Jittered Ref (0 collinearity)' : 'Daughter Gen Mean Ref') + ' · Short regular 2–3 ch vs 4–7 ch'
    );

    var ax0 = 66, ax1 = 550, ay0 = 66, ay1 = 236;
    var minY = refMode === 'matched_ref' ? -0.032 : -0.06;
    var maxY = refMode === 'matched_ref' ? 0.10 : 0.115;
    var yM = linScale(minY, maxY, ay1, ay0);
    var y0M = yM(0);
    var xM = linScale(0, meter.length - 1, ax0 + 32, ax1 - 32);

    // Positive (teal) and Negative (rose) background tint
    out += '<rect x="' + ax0 + '" y="' + ay0 + '" width="' + (ax1 - ax0) + '" height="' + Math.max(0, y0M - ay0) + '" fill="' + C.tealSoft + '" opacity="0.5"/>';
    out += '<rect x="' + ax0 + '" y="' + y0M + '" width="' + (ax1 - ax0) + '" height="' + Math.max(0, ay1 - y0M) + '" fill="' + C.roseSoft + '" opacity="0.65"/>';

    niceTicks(minY, maxY, 5).forEach(function (t) {
      var ty = yM(t);
      out += '<line x1="' + ax0 + '" y1="' + ty + '" x2="' + ax1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.3 : 0.9) + '"/>';
      out += '<text x="' + (ax0 - 8) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + fmtSigned(t, 2) + '</text>';
    });
    out += '<text x="16" y="' + ((ay0 + ay1) / 2) + '" text-anchor="middle" font-size="10" fill="' + C.muted + '" transform="rotate(-90 16 ' + ((ay0 + ay1) / 2) + ')">AUROC Lift</text>';

    var meterLabels = ['2-char', '3-char', '4-char', '5-char (Tang)', '7-char (Tang)'];
    var polyPts = meter.map(function (m, idx) {
      var d = m[refMode] || m.gen_ref;
      return xM(idx).toFixed(1) + ',' + yM(d.auroc_lift).toFixed(1);
    }).join(' ');
    out += '<polyline points="' + polyPts + '" fill="none" stroke="' + C.indigo + '" stroke-width="2.6"/>';

    meter.forEach(function (m, idx) {
      var d = m[refMode] || m.gen_ref;
      var cx = xM(idx);
      var cy = yM(d.auroc_lift);
      var col = d.auroc_lift >= 0 ? C.teal : C.rose;

      var tip = ttHeader('0%-<unk> Clause Cadence: ' + meterLabels[idx], refMode === 'matched_ref' ? 'phase_jittered_ref' : 'gen_ref', d.auroc_lift >= 0 ? C.tealSoft : C.roseSoft);
      tip += ttRow('AUROC Lift (free vs clamp)', fmtSigned(d.auroc_lift, 4), col);
      tip += ttRow('C_AV / C_A Punct (nats)', fmtSigned(d.C_AV_punct, 3) + ' / ' + fmtSigned(d.C_A_punct, 3), C.indigo);
      tip += ttRow('TP / FP Mass Shift', fmtSigned(d.tp_shift_pp, 2) + ' / ' + fmtSigned(d.fp_shift_pp, 2) + ' pp', C.secondary);
      tip += ttRow('d=1 Attn Shift', fmtSigned(d.d1_shift_pp, 2) + ' pp', C.amber);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<circle cx="' + cx + '" cy="' + cy + '" r="5.5" fill="' + col + '" stroke="#ffffff" stroke-width="2"/>';
      var lblY = d.auroc_lift >= 0 ? cy - 11 : cy + 16;
      out += '<text x="' + cx + '" y="' + lblY + '" text-anchor="middle" class="dc-mono" font-size="9.5" font-weight="700" fill="' + col + '">' + fmtSigned(d.auroc_lift, 3) + '</text>';
      out += '<text x="' + cx + '" y="' + (ay1 + 16) + '" text-anchor="middle" font-size="9.8" font-weight="' + (idx >= 3 ? '700' : '500') + '" fill="' + (idx >= 3 ? C.rose : C.secondary) + '">' + esc(meterLabels[idx]) + '</text>';
      out += '</g>';
    });

    // Bottom of Panel A: <unk> Placement & Repetition Controls (all positive!)
    out += '<text x="22" y="276" font-size="11" font-weight="700" fill="' + C.ink + '">Controls: &lt;unk&gt; Placement &amp; Repetition (All Stay Positive)</text>';
    var ctrlRows = [
      { lbl: '40% <unk> Uniform', d: unks.uniform_40pct, col: C.teal },
      { lbl: '40% <unk> at d=1', d: unks.pre_punct_only_40pct, col: C.teal },
      { lbl: '100% <unk> at d=1', d: unks.pre_punct_only_100pct, col: C.amber },
      { lbl: 'High-Rep Daughter', d: reps.high_rep_gen, col: C.indigo },
      { lbl: 'Low-Rep Daughter', d: reps.low_rep_gen, col: C.indigo }
    ].filter(function (c) { return !!c.d; });

    var cx0 = 152, cx1 = 532, cy0 = 286, cy1 = 408;
    var xC = linScale(0, 0.042, cx0, cx1);
    var cRH = (cy1 - cy0) / ctrlRows.length;
    out += '<line x1="' + cx0 + '" y1="' + cy0 + '" x2="' + cx0 + '" y2="' + cy1 + '" stroke="' + C.axis + '"/>';

    ctrlRows.forEach(function (cr, idx) {
      var cy = cy0 + (idx + 0.5) * cRH;
      var w = Math.max(3, xC(cr.d.auroc_lift) - cx0);
      var tip = ttHeader(cr.lbl, 'AUROC Lift +' + fmt(cr.d.auroc_lift, 4), C.tealSoft);
      tip += ttRow('AUROC Lift', fmtSigned(cr.d.auroc_lift, 4), cr.col);
      tip += ttRow('C_AV Punct', fmtSigned(cr.d.C_AV_punct, 4) + ' nats', C.indigo);
      tip += ttRow('d=1 Shift', fmtSigned(cr.d.d1_shift_pp, 2) + ' pp', C.amber);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (cx0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="10" fill="' + C.secondary + '">' + esc(cr.lbl) + '</text>';
      out += '<rect x="' + cx0 + '" y="' + (cy - 7.5) + '" width="' + w + '" height="15" rx="3" fill="' + cr.col + '"/>';
      out += '<text x="' + (cx0 + w + 5) + '" y="' + (cy + 3.5) + '" class="dc-mono" font-size="9.5" font-weight="700" fill="' + cr.col + '">+' + fmt(cr.d.auroc_lift, 3) + ' (C_AV +' + fmt(cr.d.C_AV_punct, 2) + ')</text>';
      out += '</g>';
    });

    /* --- Panel B: Probe 1 (dim 48) + Probe 2 (債 ∈ dim 44) --- */
    out += '<line x1="576" y1="20" x2="576" y2="414" stroke="' + C.grid + '"/>';

    // B1 Top: Probe 1 dim 48 Causal Injection
    var inj = d48.dim48_injection;
    out += panelTitle(
      594,
      28,
      'B',
      'Probe 1: dim 48 Causal Punctuation Trigger',
      '40/40 chars (char-clustered p=1.8e-12) · fresh prefixes +10.39 pp (#2/91, q=5.5e-11)'
    );

    var bx0 = 724, bx1 = 1064, by0 = 64, by1 = 194;
    var x48 = linScale(-12, 9, bx0, bx1);
    var x048 = x48(0);

    [-10, -5, 0, 5].forEach(function (t) {
      var tx = x48(t);
      out += '<line x1="' + tx + '" y1="' + by0 + '" x2="' + tx + '" y2="' + by1 + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '" stroke-width="' + (t === 0 ? 1.2 : 0.9) + '"/>';
      out += '<text x="' + tx + '" y="' + (by1 + 14) + '" text-anchor="middle" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + fmtSigned(t, 0) + ' pp</text>';
    });

    var p1Bars = [
      { lbl: 'Inject dim 48', val: inj.inject_dim48_mean_pp_shift, col: C.indigo, note: '40/40 chars positive; char-clustered Wilcoxon p=1.82e-12 (fresh prefixes +10.39 pp, #2/91)' },
      { lbl: 'Top Ctrl (dim ' + inj.ctrl_30_dims_max_pp_shift.dim + ')', val: inj.ctrl_30_dims_max_pp_shift.mean_pp_shift, col: C.light, note: 'Highest among 30 matched control dims (n=160)' },
      { lbl: '30 Ctrl Dims Mean', val: inj.ctrl_30_dims_mean_pp_shift, col: C.muted, note: 'Null expectation across 30 matched dims' },
      { lbl: 'Remove dim 48', val: inj.remove_dim48_from_members_mean_pp_shift, col: C.rose, note: 'Removing dim 48 from its 22 Han members; char-clustered p=4.77e-7' }
    ];

    var p1RH = (by1 - by0) / p1Bars.length;
    p1Bars.forEach(function (b, idx) {
      var cy = by0 + (idx + 0.5) * p1RH;
      var xv = x48(b.val);
      var tip = ttHeader('Probe 1 · ' + b.lbl, fmtSigned(b.val, 2) + ' pp', C.panelAlt);
      tip += ttRow('Mean ΔP(punct)', fmtSigned(b.val, 3) + ' pp', b.col);
      tip += ttNote(b.note);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (bx0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="10.2" font-weight="' + (idx === 0 || idx === 3 ? '700' : '500') + '" fill="' + C.secondary + '">' + esc(b.lbl) + '</text>';
      out += '<rect x="' + Math.min(x048, xv) + '" y="' + (cy - 9) + '" width="' + Math.max(2, Math.abs(xv - x048)) + '" height="18" rx="3" fill="' + b.col + '"/>';
      var lx = b.val >= 0 ? xv + 5 : xv - 5;
      var anc = b.val >= 0 ? 'start' : 'end';
      out += '<text x="' + lx + '" y="' + (cy + 3.5) + '" text-anchor="' + anc + '" class="dc-mono" font-size="9.8" font-weight="700" fill="' + (b.col === C.light ? C.muted : b.col) + '">' + fmtSigned(b.val, 2) + ' pp</text>';
      out += '</g>';
    });

    // B2 Bottom: Probe 2 債 ∈ dim 44 Warm vs Commerce Ratio Mini-Chart
    out += '<line x1="594" y1="224" x2="1078" y2="224" stroke="' + C.grid + '"/>';
    out += '<text x="594" y="246" font-size="12" font-weight="700" fill="' + C.ink + '">Probe 2: Removing 債 ("debt") from dim 44 (Warmth / Wine / Joy)</text>';
    out += '<text x="594" y="261" font-size="10.2" fill="' + C.muted + '">Ratio P(債 | no dim 44) / P(債 | intact) · &lt;1× = dim 44 amplified 債; &gt;1× = dim 44 suppressed 債</text>';

    var debt = d48.debt_in_dim44;
    var warmTop = (debt.p_debt_after_warm_contexts || []).slice().sort(function (a, b) {
      return a.ratio_no44_over_intact - b.ratio_no44_over_intact;
    }).slice(0, 5);
    var commTop = (debt.p_debt_after_commerce_contexts || []).slice().sort(function (a, b) {
      return b.ratio_no44_over_intact - a.ratio_no44_over_intact;
    }).slice(0, 5);
    var debtCombined = warmTop.concat(commTop);

    var dx0 = 626, dx1 = 1072, dy0 = 274, dy1 = 382;
    var yD = linScale(0, 2.0, dy1, dy0);
    var y1D = yD(1.0);

    [0, 0.5, 1.0, 1.5, 2.0].forEach(function (t) {
      var ty = yD(t);
      out += '<line x1="' + dx0 + '" y1="' + ty + '" x2="' + dx1 + '" y2="' + ty + '" stroke="' + (t === 1 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 1 ? '4,2' : '2,3') + '" stroke-width="' + (t === 1 ? 1.2 : 0.8) + '"/>';
      out += '<text x="' + (dx0 - 6) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9" fill="' + C.muted + '">' + t.toFixed(1) + '×</text>';
    });

    var dSlot = (dx1 - dx0) / debtCombined.length;
    // Vertical divider between Warm (first 5) and Commerce (last 5)
    var midX = dx0 + 5 * dSlot;
    out += '<line x1="' + midX + '" y1="' + dy0 + '" x2="' + midX + '" y2="' + dy1 + '" stroke="' + C.grid + '" stroke-dasharray="3,2"/>';
    out += '<text x="' + (dx0 + 2.5 * dSlot) + '" y="' + (dy0 - 3) + '" text-anchor="middle" font-size="9.2" font-weight="700" fill="' + C.rose + '">Warm / Joy Cues (drops 51–82%)</text>';
    out += '<text x="' + (dx0 + 7.5 * dSlot) + '" y="' + (dy0 - 3) + '" text-anchor="middle" font-size="9.2" font-weight="700" fill="' + C.teal + '">Commerce Cues (rises up to 1.82×)</text>';

    debtCombined.forEach(function (item, idx) {
      var cx = dx0 + (idx + 0.5) * dSlot;
      var yv = yD(item.ratio_no44_over_intact);
      var isWarm = idx < 5;
      var col = isWarm ? C.rose : C.teal;

      var tip = ttHeader('Prompt ' + item.prompt + ' → 債', isWarm ? 'Warm/Joy Cue' : 'Commerce Cue', isWarm ? C.roseSoft : C.tealSoft);
      tip += ttRow('Ratio (no44 / intact)', fmt(item.ratio_no44_over_intact, 3) + '×', col);
      tip += ttRow('P(債) Intact', (item.p_debt_intact * 1e4).toFixed(2) + ' ×10⁻⁴', C.secondary);
      tip += ttRow('P(債) No dim 44', (item.p_debt_no_dim44 * 1e4).toFixed(2) + ' ×10⁻⁴', col);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<rect x="' + (cx - 12) + '" y="' + Math.min(y1D, yv) + '" width="24" height="' + Math.max(2, Math.abs(yv - y1D)) + '" rx="3" fill="' + col + '"/>';
      var lblY = isWarm ? Math.min(dy1 - 4, yv + 12) : Math.max(dy0 + 10, yv - 5);
      out += '<text x="' + cx + '" y="' + lblY + '" text-anchor="middle" class="dc-mono" font-size="8.6" font-weight="700" fill="' + col + '">' + fmt(item.ratio_no44_over_intact, 2) + '×</text>';
      out += '<text x="' + cx + '" y="' + (dy1 + 14) + '" text-anchor="middle" font-size="10.2" fill="' + C.ink + '">' + esc(item.prompt) + '</text>';
      out += '</g>';
    });

    mountSVG(containerEl, 1100, 424, out, null, 'Self-repair clause meter surgery, dim 48 trigger, and debt in dim 44');
  }

  /* ========================================================================== */
  /* 8. renderCulturalControls(containerEl, opts)                               */
  /* ========================================================================== */

  function renderCulturalControls(containerEl, opts) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;
    opts = opts || {};
    var suite = opts.suite || 'all';
    var onSelectBigram = opts.onSelectBigram;

    var cc = atlas.charts_data.cultural_controls;
    var sc = cc.summary_comparison;
    var eimList = cc.eim1_bigrams || [];
    var clsList = cc.classical_controls || [];

    var rows;
    if (suite === 'eim1') rows = eimList.slice();
    else if (suite === 'classical') rows = clsList.slice();
    else rows = eimList.concat(clsList);

    rows.sort(function (a, b) { return b.excess_lift - a.excess_lift; });

    // Determine active selected bigram (default 女兒 or 記得 or top row)
    var selectedBigram = opts.selectedBigram;
    var activeRow = rows.find(function (r) { return r.bigram === selectedBigram; });
    if (!activeRow) {
      activeRow = rows.find(function (r) { return r.bigram === '女兒'; }) ||
                  rows.find(function (r) { return r.bigram === '記得'; }) ||
                  rows[0];
      selectedBigram = activeRow ? activeRow.bigram : null;
    }

    // Cap visible rows in 'all' mode to 22 (guaranteeing activeRow is included)
    var displayRows = rows;
    var truncatedNote = '';
    if (suite === 'all' && rows.length > 22) {
      displayRows = rows.slice(0, 22);
      if (activeRow && !displayRows.some(function (r) { return r.bigram === activeRow.bigram; })) {
        displayRows[displayRows.length - 1] = activeRow;
      }
      truncatedNote = 'Showing top 22 of 44 · filter by EIM-1 or Classical to inspect all';
    }

    var rowH = 17.5;
    var ay0 = 64;
    var ay1 = ay0 + displayRows.length * rowH;
    var svgH = Math.max(470, ay1 + 56);

    var out = '';

    /* --- Panel A: Ranked Excess Log-Lift Bars --- */
    out += panelTitle(
      22,
      28,
      'A',
      'Frequency-Controlled Cultural Bigrams vs Classical Controls',
      'EIM-1 mean +' + fmt(sc.eim1_mean_excess_lift, 2) + ' vs Classical +' + fmt(sc.classical_mean_excess_lift, 2) + ' (MW p=' + fmt(sc.mannwhitney_p, 3) + ') · * BH-FDR q<0.05'
    );

    var ax0 = 96, ax1 = 568;
    var maxLift = Math.max(6.5, Math.max.apply(null, displayRows.map(function (r) { return r.excess_lift; }))) * 1.12;
    var minLift = Math.min(0, Math.min.apply(null, displayRows.map(function (r) { return r.excess_lift; })));
    var xA = linScale(minLift, maxLift, ax0, ax1);
    var x0A = xA(0);

    niceTicks(minLift, maxLift, 5).forEach(function (t) {
      var tx = xA(t);
      out += '<line x1="' + tx + '" y1="' + ay0 + '" x2="' + tx + '" y2="' + ay1 + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '"/>';
      out += '<text x="' + tx + '" y="' + (ay1 + 15) + '" text-anchor="middle" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + fmtSigned(t, 1) + '</text>';
    });

    // Classical Control Mean vertical reference line
    var xCtrlMean = xA(sc.classical_mean_excess_lift);
    out += '<line x1="' + xCtrlMean + '" y1="' + (ay0 - 6) + '" x2="' + xCtrlMean + '" y2="' + ay1 + '" stroke="' + C.teal + '" stroke-width="1.4" stroke-dasharray="4,3"/>';
    out += '<text x="' + (xCtrlMean + 4) + '" y="' + (ay0 - 7) + '" font-size="9.2" font-weight="700" fill="' + C.teal + '">Classical mean (+' + fmt(sc.classical_mean_excess_lift, 2) + ')</text>';

    displayRows.forEach(function (r, idx) {
      var ry = ay0 + idx * rowH;
      var cy = ry + rowH / 2;
      var isEim = r.suite === 'eim1_documented';
      var isSel = r.bigram === selectedBigram;
      var isSig = r.bh_fdr_q < 0.05;
      var col = isEim ? C.indigo : C.teal;
      var xv = xA(r.excess_lift);

      var tip = ttHeader(r.bigram + (isSig ? ' *' : ''), isEim ? 'EIM-1 Bigram' : 'Classical Control', isEim ? C.indigoSoft : C.tealSoft);
      tip += ttRow('Excess Log-Lift', fmtSigned(r.excess_lift, 3), col);
      tip += ttRow('P(y | ~x) Intact', fmtPct(r.p_intact, 2) + ' (rank #' + r.rank_384 + '/384)', C.ink);
      tip += ttRow('BH-FDR q-value', fmt(r.bh_fdr_q, 4) + (isSig ? ' (sig)' : ' (n.s.)'), isSig ? C.emerald : C.muted);
      tip += ttRow('Corpus counts (x / y)', r.count_x + ' / ' + r.count_y, C.secondary);
      tip += ttNote(r.note + ' · Click row to inspect mechanistic ablation');

      out += '<g class="dc-row" data-bigram="' + esc(r.bigram) + '" data-tooltip="' + esc(tip) + '">';
      out += '<rect class="dc-row-bg" x="20" y="' + ry + '" width="576" height="' + rowH + '" rx="3" fill="' + (isSel ? C.purpleSoft : 'transparent') + '" stroke="' + (isSel ? C.purpleBorder : 'none') + '"/>';
      out += '<text x="' + (ax0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="11" font-weight="' + (isSel ? '800' : '600') + '" fill="' + (isSel ? C.purple : C.ink) + '">' + esc(r.bigram) + '</text>';
      out += '<rect x="' + Math.min(x0A, xv) + '" y="' + (cy - 5.5) + '" width="' + Math.max(2, Math.abs(xv - x0A)) + '" height="11" rx="2.5" fill="' + (isSel ? C.purple : col) + '"/>';
      out += '<text x="' + (Math.max(x0A, xv) + 5) + '" y="' + (cy + 3.5) + '" class="dc-mono" font-size="9" font-weight="' + (isSel ? '700' : '500') + '" fill="' + (isSel ? C.purple : C.secondary) + '">' + fmtSigned(r.excess_lift, 2) + (isSig ? ' *' : '') + '</text>';
      out += '</g>';
    });

    // Legend Panel A
    var legY = ay1 + 36;
    out += '<rect x="96" y="' + (legY - 8) + '" width="10" height="9" rx="2" fill="' + C.indigo + '"/>';
    out += '<text x="110" y="' + legY + '" font-size="10" fill="' + C.secondary + '">EIM-1 Documented</text>';
    out += '<rect x="228" y="' + (legY - 8) + '" width="10" height="9" rx="2" fill="' + C.teal + '"/>';
    out += '<text x="242" y="' + legY + '" font-size="10" fill="' + C.secondary + '">Classical Control</text>';
    if (truncatedNote) {
      out += '<text x="588" y="' + legY + '" text-anchor="end" font-size="9.2" fill="' + C.muted + '">' + esc(truncatedNote) + '</text>';
    }

    /* --- Panel B: Mechanistic Source Ablation for Selected Bigram + Memory Cohesion --- */
    out += '<line x1="612" y1="20" x2="612" y2="' + (svgH - 16) + '" stroke="' + C.grid + '"/>';

    if (activeRow) {
      out += panelTitle(
        630,
        28,
        'B',
        'Mechanistic Ablation: "' + activeRow.bigram + '" (Rank #' + activeRow.rank_384 + '/384)',
        activeRow.note
      );

      var mech = activeRow.mechanistic || {};
      var mBars = [
        { lbl: 'Intact', val: mech.intact || 0, col: C.indigo },
        { lbl: 'No Desc', val: mech.no_descriptors || 0, col: C.amber },
        { lbl: 'No Word', val: mech.no_word || 0, col: C.blue },
        { lbl: 'No Attn', val: mech.no_attention || 0, col: C.teal },
        { lbl: 'No MLP', val: mech.no_mlp || 0, col: C.rose }
      ];

      var maxP = Math.max(0.05, Math.max.apply(null, mBars.map(function (b) { return b.val; }))) * 1.2;
      var bx0 = 674, bx1 = 1072, by0 = 72, by1 = 228;
      var yB = linScale(0, maxP, by1, by0);

      niceTicks(0, maxP, 5).forEach(function (t) {
        var ty = yB(t);
        out += '<line x1="' + bx0 + '" y1="' + ty + '" x2="' + bx1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '"/>';
        out += '<text x="' + (bx0 - 8) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + fmtPct(t, 0) + '</text>';
      });
      out += '<line x1="' + bx0 + '" y1="' + by1 + '" x2="' + bx1 + '" y2="' + by1 + '" stroke="' + C.axis + '"/>';

      var mSlot = (bx1 - bx0) / mBars.length;
      mBars.forEach(function (b, idx) {
        var cx = bx0 + (idx + 0.5) * mSlot;
        var yv = yB(b.val);
        var tip = ttHeader(activeRow.bigram + ' · ' + b.lbl, fmtPct(b.val, 2), C.panelAlt);
        tip += ttRow('P(y | ~x)', fmtPct(b.val, 3), b.col);
        tip += ttRow('vs Intact', fmtSigned((b.val - (mech.intact || 0)) * 100, 2) + ' pp', C.secondary);

        out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
        out += '<rect x="' + (cx - 22) + '" y="' + yv + '" width="44" height="' + Math.max(2, by1 - yv) + '" rx="4" fill="' + b.col + '"/>';
        out += '<text x="' + cx + '" y="' + (yv - 6) + '" text-anchor="middle" class="dc-mono" font-size="9.8" font-weight="700" fill="' + b.col + '">' + fmtPct(b.val, 1) + '</text>';
        out += '<text x="' + cx + '" y="' + (by1 + 16) + '" text-anchor="middle" font-size="10.2" font-weight="600" fill="' + C.secondary + '">' + esc(b.lbl) + '</text>';
        out += '</g>';
      });
    }

    // Sub-panel B2: Memory / Continuity Cohesion Summary Box
    var mc = cc.memory_cohesion || {};
    var my0 = 272;
    out += '<rect x="630" y="' + my0 + '" width="448" height="176" rx="9" fill="' + C.panel + '" stroke="' + C.grid + '"/>';
    out += '<text x="646" y="' + (my0 + 22) + '" font-size="11.8" font-weight="700" fill="' + C.ink + '">Memory / Continuity Vocabulary Cohesion (Permutation Test)</text>';
    out += '<text x="646" y="' + (my0 + 37) + '" font-size="10" fill="' + C.muted + '">Cohesion lives 100% in frozen descriptors (p=0.001) — absent in learned word weights (p&gt;0.63)</text>';

    var cohItems = [
      { key: 'D_full', lbl: 'D_full (Frozen)', d: mc.D_full, col: C.amber },
      { key: 'E_total', lbl: 'E_total (In Emb)', d: mc.E_total, col: C.teal },
      { key: 'U_total', lbl: 'U_total (Out Emb)', d: mc.U_total, col: C.teal },
      { key: 'E_word', lbl: 'E_word (Learned)', d: mc.E_word, col: C.light },
      { key: 'U_word', lbl: 'U_word (Learned)', d: mc.U_word, col: C.light }
    ].filter(function (x) { return !!x.d; });

    var cx0M = 768, cx1M = 994;
    var xMC = linScale(-0.03, 0.16, cx0M, cx1M);
    var x0MC = xMC(0);
    out += '<line x1="' + x0MC + '" y1="' + (my0 + 48) + '" x2="' + x0MC + '" y2="' + (my0 + 164) + '" stroke="' + C.axis + '"/>';

    cohItems.forEach(function (ci, idx) {
      var cy = my0 + 60 + idx * 22;
      var xv = xMC(ci.d.observed_mean_cos);
      var isSig = ci.d.perm_p < 0.05;

      var tip = ttHeader('Memory Cohesion · ' + ci.lbl, isSig ? 'p = ' + ci.d.perm_p : 'n.s. (p = ' + fmt(ci.d.perm_p, 3) + ')', isSig ? C.amberSoft : C.panelAlt);
      tip += ttRow('Observed Mean Cos', fmtSigned(ci.d.observed_mean_cos, 4), ci.col);
      tip += ttRow('Null Mean ± SD', fmtSigned(ci.d.null_mean_cos, 4) + ' ± ' + fmt(ci.d.null_std, 4), C.muted);
      tip += ttRow('Permutation p', fmt(ci.d.perm_p, 4), isSig ? C.emerald : C.muted);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<text x="' + (cx0M - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" font-size="10" font-weight="' + (isSig ? '600' : '500') + '" fill="' + (isSig ? C.ink : C.muted) + '">' + esc(ci.lbl) + '</text>';
      out += '<rect x="' + Math.min(x0MC, xv) + '" y="' + (cy - 6) + '" width="' + Math.max(2, Math.abs(xv - x0MC)) + '" height="12" rx="2.5" fill="' + ci.col + '"/>';
      out += '<text x="1066" y="' + (cy + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" font-weight="' + (isSig ? '700' : '500') + '" fill="' + (isSig ? C.emerald : C.muted) + '">' + fmtSigned(ci.d.observed_mean_cos, 3) + ' (p=' + (ci.d.perm_p < 0.01 ? ci.d.perm_p.toFixed(3) : ci.d.perm_p.toFixed(2)) + ')</text>';
      out += '</g>';
    });

    mountSVG(
      containerEl,
      1100,
      svgH,
      out,
      function (e) {
        var rowEl = e.target && e.target.closest ? e.target.closest('[data-bigram]') : null;
        if (rowEl && typeof onSelectBigram === 'function') {
          onSelectBigram(rowEl.getAttribute('data-bigram'));
        }
      },
      'Cultural bigrams vs classical controls and mechanistic ablation'
    );
  }

  /* ========================================================================== */
  /* 9. renderForensics(containerEl)                                            */
  /* ========================================================================== */

  function renderForensics(containerEl) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;

    var fo = atlas.charts_data.forensics;
    var mpSorted = (fo.trainable_mp_spectra || []).slice().sort(function (a, b) {
      return b.spike_energy_fraction - a.spike_energy_fraction;
    });
    var top10 = mpSorted.slice(0, 10);
    var bot5 = mpSorted.slice(-5);
    var bits = fo.mantissa_bit_planes || [];
    var ac = fo.adamw_control || {};
    var fa = fo.fossil_audit || {};

    var out = '';

    /* --- Panel A: Marchenko-Pastur Spike Energy % (Top 10 + Bottom 5) --- */
    out += panelTitle(
      22,
      28,
      'A',
      'Marchenko–Pastur Spectral Spike Energy (26 Trainable)',
      'Output & Pointer projections are strongly low-rank; V & MLP-first stay diffuse'
    );

    var ax0 = 166, ax1 = 486, ay0 = 62, ay1 = 398;
    var xMP = linScale(0, 1.0, ax0, ax1);

    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (t) {
      var tx = xMP(t);
      out += '<line x1="' + tx + '" y1="' + ay0 + '" x2="' + tx + '" y2="' + ay1 + '" stroke="' + C.grid + '" stroke-dasharray="3,3"/>';
      out += '<text x="' + tx + '" y="' + (ay1 + 15) + '" text-anchor="middle" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + (t * 100) + '%</text>';
    });
    out += '<line x1="' + ax0 + '" y1="' + ay1 + '" x2="' + ax1 + '" y2="' + ay1 + '" stroke="' + C.axis + '"/>';

    function tensorColor(name) {
      if (name.indexOf('pointer') === 0) return C.purple;
      if (name.indexOf('.o') > -1 || name.indexOf('output') === 0 || name.indexOf('second') > -1) return C.indigo;
      return C.teal;
    }

    var rowH = 19.8;
    function drawMPRow(t, yTop) {
      var cy = yTop + rowH / 2;
      var col = tensorColor(t.name);
      var w = Math.max(3, xMP(t.spike_energy_fraction) - ax0);

      var tip = ttHeader(t.name, fmtPct(t.spike_energy_fraction, 1) + ' spike energy', C.panelAlt);
      tip += ttRow('MP Spike Energy', fmtPct(t.spike_energy_fraction, 2) + ' (' + t.n_mp_spikes + ' spikes)', col);
      tip += ttRow('σ_max / MP Edge', fmt(t.s_max_over_mp_edge, 2) + '×', C.ink);
      tip += ttRow('Bit-0 LSB Ones', fmtPct(t.lsb_ones_frac, 2), C.rose);
      tip += ttRow('Elements / zlib', t.numel.toLocaleString() + ' / ' + fmt(t.zlib_ratio, 3), C.muted);

      var html = '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      html += '<text x="' + (ax0 - 8) + '" y="' + (cy + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" fill="' + C.secondary + '">' + esc(t.name) + '</text>';
      html += '<rect x="' + ax0 + '" y="' + (cy - 6.5) + '" width="' + w + '" height="13" rx="2.5" fill="' + col + '"/>';
      html += '<text x="' + (ax0 + w + 5) + '" y="' + (cy + 3.5) + '" class="dc-mono" font-size="9" font-weight="600" fill="' + col + '">' + fmtPct(t.spike_energy_fraction, 1) + '</text>';
      html += '</g>';
      return html;
    }

    top10.forEach(function (t, i) { out += drawMPRow(t, ay0 + i * rowH); });

    // Divider showing skipped 11 mid-range tensors
    var divY = ay0 + 10 * rowH + 6;
    out += '<rect x="' + ax0 + '" y="' + divY + '" width="' + (ax1 - ax0) + '" height="22" rx="4" fill="' + C.panelAlt + '" stroke="' + C.grid + '" stroke-dasharray="3,2"/>';
    out += '<text x="' + ((ax0 + ax1) / 2) + '" y="' + (divY + 14.5) + '" text-anchor="middle" font-size="9.5" fill="' + C.muted + '">··· 11 mid-range Q / K / input.word tensors (35% – 54%) ···</text>';

    bot5.forEach(function (t, i) { out += drawMPRow(t, divY + 28 + i * rowH); });

    /* --- Panel B: IEEE-754 Mantissa Bit-Planes 0..22 + Fossils Callout --- */
    out += '<line x1="534" y1="20" x2="534" y2="416" stroke="' + C.grid + '"/>';
    out += panelTitle(
      552,
      28,
      'B',
      'IEEE-754 Mantissa Bit-Planes (0..22) & Float32 Decay Control',
      'Bit-0 deficit (47.61%, z=−33.45) is replicated by generic 20-step float32 decay/updates (46.3%)'
    );

    var bx0 = 602, bx1 = 1054, by0 = 66, by1 = 266;
    var xBit = linScale(0, 22, bx0 + 10, bx1 - 10);
    var yBit = linScale(0.41, 0.515, by1, by0);

    [0.42, 0.44, 0.46, 0.48, 0.50].forEach(function (t) {
      var ty = yBit(t);
      out += '<line x1="' + bx0 + '" y1="' + ty + '" x2="' + bx1 + '" y2="' + ty + '" stroke="' + C.grid + '" stroke-dasharray="3,3"/>';
      out += '<text x="' + (bx0 - 7) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.2" fill="' + C.muted + '">' + (t * 100).toFixed(0) + '%</text>';
    });

    // Reference lines: Pure Gaussian (50.08%) and Synthetic AdamW bit-0 (46.28%)
    var yGauss = yBit(ac.gaussian_bit0 || 0.50075);
    out += '<line x1="' + bx0 + '" y1="' + yGauss + '" x2="' + bx1 + '" y2="' + yGauss + '" stroke="' + C.teal + '" stroke-width="1.3" stroke-dasharray="5,3"/>';
    out += '<text x="' + (bx1 - 2) + '" y="' + (yGauss - 5) + '" text-anchor="end" font-size="9.2" font-weight="700" fill="' + C.teal + '">Pure Gaussian (' + fmtPct(ac.gaussian_bit0, 2) + ')</text>';

    var yAdam = yBit(ac.synth_adamw_bit0 || 0.46279);
    out += '<line x1="' + bx0 + '" y1="' + yAdam + '" x2="' + (bx0 + 250) + '" y2="' + yAdam + '" stroke="' + C.amber + '" stroke-width="1.4" stroke-dasharray="4,2"/>';
    out += '<text x="' + (bx0 + 66) + '" y="' + (yAdam + 13) + '" font-size="9.5" font-weight="700" fill="' + C.amber + '">Synth 20-step f32 decay/AdamW bit-0 (' + fmtPct(ac.synth_adamw_bit0, 2) + ')</text>';

    // Bit-plane polyline
    var bPts = bits.map(function (b) { return xBit(b.bit).toFixed(1) + ',' + yBit(b.ones_frac).toFixed(1); }).join(' ');
    out += '<polyline points="' + bPts + '" fill="none" stroke="' + C.indigo + '" stroke-width="2.1"/>';

    bits.forEach(function (b) {
      var cx = xBit(b.bit);
      var cy = yBit(b.ones_frac);
      var isBit0 = b.bit === 0;
      var col = isBit0 ? C.rose : (b.bit >= 19 ? C.muted : C.indigo);

      var tip = ttHeader('Mantissa Bit ' + b.bit + (isBit0 ? ' (LSB)' : (b.bit === 22 ? ' (MSB)' : '')), fmtPct(b.ones_frac, 3), isBit0 ? C.roseSoft : C.panelAlt);
      tip += ttRow('Fraction of 1-bits', fmtPct(b.ones_frac, 3), col);
      tip += ttRow('z-score vs 50%', fmtSigned(b.z_score, 2), Math.abs(b.z_score) > 5 ? C.rose : C.secondary);
      if (isBit0) tip += ttNote('Not steganography: generic float32 iterative weight decay/updates reproduce ~46.3% bit-0 via tie-to-even rounding.');
      if (b.bit >= 19) tip += ttNote('Expected Benford / Gaussian exponent-edge MSB decay.');

      out += '<circle class="dc-hover" cx="' + cx + '" cy="' + cy + '" r="' + (isBit0 ? 5.5 : 3.4) + '" fill="' + (isBit0 ? C.rose : '#ffffff') + '" stroke="' + col + '" stroke-width="2" data-tooltip="' + esc(tip) + '"/>';
    });

    // Callout for Bit 0
    out += '<rect x="' + (xBit(1.3)) + '" y="' + (yBit(0.476) - 10) + '" width="154" height="20" rx="5" fill="' + C.roseSoft + '" stroke="' + C.rose + '" stroke-width="0.9"/>';
    out += '<text x="' + (xBit(1.3) + 77) + '" y="' + (yBit(0.476) + 3.5) + '" text-anchor="middle" class="dc-mono" font-size="9.2" font-weight="700" fill="' + C.rose + '">bit 0: ' + fmtPct(ac.daughter_bit0, 2) + ' (z=' + ac.daughter_bit0_z + ')</text>';

    // MSB Gaussian falloff annotation
    out += '<text x="' + xBit(20.5) + '" y="' + (yBit(0.425) - 6) + '" text-anchor="end" font-size="9" fill="' + C.muted + '">Gaussian MSB falloff →</text>';

    [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22].forEach(function (b) {
      out += '<text x="' + xBit(b) + '" y="' + (by1 + 15) + '" text-anchor="middle" class="dc-mono" font-size="9.2" fill="' + (b === 0 ? C.rose : C.muted) + '" font-weight="' + (b === 0 ? '700' : '500') + '">' + b + '</text>';
    });
    out += '<line x1="' + bx0 + '" y1="' + by1 + '" x2="' + bx1 + '" y2="' + by1 + '" stroke="' + C.axis + '"/>';

    // Bottom of Panel B: Zero-Count Fossils (貓 & 幸) & Integrity Card
    var fy0 = 298;
    out += '<rect x="552" y="' + fy0 + '" width="504" height="114" rx="9" fill="' + C.panel + '" stroke="' + C.grid + '"/>';
    out += '<text x="568" y="' + (fy0 + 21) + '" font-size="11.5" font-weight="700" fill="' + C.ink + '">Zero-Count Fossils (貓 &amp; 幸) &amp; Checkpoint Integrity</text>';
    out += '<text x="568" y="' + (fy0 + 37) + '" font-size="10" fill="' + C.secondary + '">Unseen 貓 (cat) &amp; 幸 (fortune) share +0.757 output.word cosine from negative softmax drift:</text>';

    // Mini badges for 貓, 幸, and Integrity
    var fCards = [
      { x: 568, w: 148, title: '貓 (id 258 · count 0)', val: 'cos = +' + fmt(fa.cat_cos_neg_mean_h, 3), sub: 'with −mean(h_final)', col: C.indigo },
      { x: 728, w: 148, title: '幸 (id 376 · count 0)', val: 'cos = +' + fmt(fa.luck_cos_neg_mean_h, 3), sub: 'with −mean(h_final)', col: C.purple },
      { x: 888, w: 152, title: 'Integrity Audit', val: '0 / 256 Dead', sub: '0 NaN · 0 Inf · 254 −0.0', col: C.teal }
    ];
    fCards.forEach(function (fc) {
      out += '<rect x="' + fc.x + '" y="' + (fy0 + 47) + '" width="' + fc.w + '" height="55" rx="6" fill="#ffffff" stroke="' + C.grid + '"/>';
      out += '<text x="' + (fc.x + fc.w / 2) + '" y="' + (fy0 + 62) + '" text-anchor="middle" font-size="9.5" font-weight="600" fill="' + C.secondary + '">' + esc(fc.title) + '</text>';
      out += '<text x="' + (fc.x + fc.w / 2) + '" y="' + (fy0 + 79) + '" text-anchor="middle" class="dc-mono" font-size="12" font-weight="800" fill="' + fc.col + '">' + esc(fc.val) + '</text>';
      out += '<text x="' + (fc.x + fc.w / 2) + '" y="' + (fy0 + 94) + '" text-anchor="middle" font-size="8.8" fill="' + C.muted + '">' + esc(fc.sub) + '</text>';
    });

    mountSVG(containerEl, 1080, 428, out, null, 'Weight forensics: Marchenko-Pastur spectra, mantissa bit-planes, and zero-count fossils');
  }

  /* ========================================================================== */
  /* 10. renderCapacityCurves(containerEl)                                      */
  /* ========================================================================== */

  function renderCapacityCurves(containerEl) {
    var atlas = getAtlas();
    if (!atlas || !containerEl) return;

    var cc = atlas.charts_data.capacity_curves;
    var quant = (cc.quantization || []).slice().sort(function (a, b) { return a.bits_per_weight - b.bits_per_weight; });
    var svd = (cc.svd_low_rank || []).filter(function (s) { return s.param_fraction <= 1.001; }).sort(function (a, b) { return a.param_fraction - b.param_fraction; });
    var prune = (cc.magnitude_pruning || []).slice().sort(function (a, b) { return a.kept_fraction - b.kept_fraction; });
    var descK = (cc.descriptor_top_k || []).slice().sort(function (a, b) { return a.kept_fraction - b.kept_fraction; });
    var mlpP = (cc.mlp_neuron_pareto || []).slice().sort(function (a, b) { return a.kept_fraction - b.kept_fraction; });
    var actDim = cc.activation_dimensionality || [];

    var out = '';

    /* --- Panel A: Functional ΔNLL Compression Curves --- */
    out += panelTitle(
      22,
      28,
      'A',
      'Functional Compression Curves (ΔNLL vs Kept Footprint)',
      'SVD uses true manifold DOF r(m+n−r) · int4 (~250 KB): +0.013 Gen / +0.051 Archival'
    );

    var ax0 = 62, ax1 = 518, ay0 = 66, ay1 = 338;
    var xA = linScale(0, 1.0, ax0, ax1);
    var yA = linScale(0, 1.45, ay1, ay0);

    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (t) {
      var tx = xA(t);
      out += '<line x1="' + tx + '" y1="' + ay0 + '" x2="' + tx + '" y2="' + ay1 + '" stroke="' + C.grid + '" stroke-dasharray="3,3"/>';
      out += '<text x="' + tx + '" y="' + (ay1 + 16) + '" text-anchor="middle" class="dc-mono" font-size="9.5" fill="' + C.muted + '">' + (t * 100) + '%</text>';
    });
    [0, 0.3, 0.6, 0.9, 1.2, 1.4].forEach(function (t) {
      var ty = yA(t);
      out += '<line x1="' + ax0 + '" y1="' + ty + '" x2="' + ax1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '"/>';
      out += '<text x="' + (ax0 - 8) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9.5" fill="' + C.muted + '">+' + t.toFixed(1) + '</text>';
    });
    out += '<line x1="' + ax0 + '" y1="' + ay1 + '" x2="' + ax1 + '" y2="' + ay1 + '" stroke="' + C.axis + '"/>';
    out += '<text x="' + ((ax0 + ax1) / 2) + '" y="372" text-anchor="middle" font-size="10.2" fill="' + C.muted + '">Retained Trainable Parameter / Bit Fraction (%)</text>';
    out += '<text x="16" y="' + ((ay0 + ay1) / 2) + '" text-anchor="middle" font-size="10.2" fill="' + C.muted + '" transform="rotate(-90 16 ' + ((ay0 + ay1) / 2) + ')">ΔNLL (Gen-200 nats)</text>';

    function plotCurve(arr, getX, getY, col, dash, getTip) {
      var pts = arr.map(function (d) { return xA(getX(d)).toFixed(1) + ',' + yA(getY(d)).toFixed(1); }).join(' ');
      out += '<polyline points="' + pts + '" fill="none" stroke="' + col + '" stroke-width="2.4"' + (dash ? ' stroke-dasharray="' + dash + '"' : '') + '/>';
      arr.forEach(function (d) {
        out += '<circle class="dc-hover" cx="' + xA(getX(d)) + '" cy="' + yA(getY(d)) + '" r="4" fill="#ffffff" stroke="' + col + '" stroke-width="2.1" data-tooltip="' + esc(getTip(d)) + '"/>';
      });
    }

    plotCurve(
      svd,
      function (d) { return d.param_fraction; },
      function (d) { return d.delta_gen_nll; },
      C.indigo,
      null,
      function (d) {
        return ttHeader('Low-Rank SVD · rank ' + d.max_rank, fmtPct(d.param_fraction, 1) + ' params', C.indigoSoft) +
          ttRow('ΔNLL (Gen-200)', '+' + fmt(d.delta_gen_nll, 4) + ' nats', C.indigo) +
          ttRow('Top-1 Accuracy', fmtPct(d.gen_acc, 2), C.ink) +
          ttRow('Archival A+B NLL', fmt(d.archival_ab_nll, 3), C.secondary);
      }
    );

    plotCurve(
      prune,
      function (d) { return d.kept_fraction; },
      function (d) { return d.delta_gen_nll; },
      C.teal,
      '5,3',
      function (d) {
        return ttHeader('Magnitude Pruning · ' + Math.round(d.target_sparsity * 100) + '% sparse', fmtPct(d.kept_fraction, 0) + ' kept', C.tealSoft) +
          ttRow('ΔNLL (Gen-200)', '+' + fmt(d.delta_gen_nll, 4) + ' nats', C.teal) +
          ttRow('Top-1 Accuracy', fmtPct(d.gen_acc, 2), C.ink) +
          ttRow('Kept Params', d.kept_trainable_params.toLocaleString(), C.secondary);
      }
    );

    plotCurve(
      quant,
      function (d) { return d.bits_per_weight / 32.0; },
      function (d) { return d.delta_gen_nll; },
      C.purple,
      null,
      function (d) {
        return ttHeader('Quantization · ' + d.format.toUpperCase(), d.bits_per_weight + ' bits/weight', C.purpleSoft) +
          ttRow('ΔNLL (Gen-200)', '+' + fmt(d.delta_gen_nll, 4) + ' nats', C.purple) +
          ttRow('Trainable Payload', fmt(d.trainable_payload_kb, 1) + ' KB (+4.06 KB frozen)', C.ink) +
          ttRow('Archival A+B NLL', fmt(d.archival_ab_nll, 4) + ' (Δ ' + fmtSigned(d.archival_ab_nll - 3.0197, 4) + ')', C.rose) +
          ttRow('Top-1 Accuracy', fmtPct(d.gen_acc, 2), C.emerald);
      }
    );

    // Highlight int4 sweet spot
    var int4 = quant.find(function (q) { return q.format === 'int4'; });
    if (int4) {
      var ix = xA(int4.bits_per_weight / 32.0);
      var iy = yA(int4.delta_gen_nll);
      out += '<circle cx="' + ix + '" cy="' + iy + '" r="7" fill="none" stroke="' + C.purple + '" stroke-width="2" stroke-dasharray="2,2"/>';
      out += '<line x1="' + ix + '" y1="' + (iy - 8) + '" x2="' + (ix + 38) + '" y2="' + (iy - 44) + '" stroke="' + C.purple + '" stroke-width="1.2"/>';
      out += '<rect x="' + (ix + 34) + '" y="' + (iy - 66) + '" width="196" height="34" rx="6" fill="' + C.purpleSoft + '" stroke="' + C.purple + '" stroke-width="1"/>';
      out += '<text x="' + (ix + 132) + '" y="' + (iy - 51) + '" text-anchor="middle" font-size="9.8" font-weight="700" fill="' + C.purple + '">int4: 249.9 KB total payload</text>';
      out += '<text x="' + (ix + 132) + '" y="' + (iy - 38) + '" text-anchor="middle" class="dc-mono" font-size="8.8" fill="' + C.secondary + '">Gen +0.013 · Archival +0.051 nats</text>';
    }

    // Legend Panel A
    out += '<line x1="62" y1="398" x2="80" y2="398" stroke="' + C.purple + '" stroke-width="2.5"/>';
    out += '<text x="85" y="402" font-size="10.2" fill="' + C.secondary + '">Quantization (int3..fp32)</text>';
    out += '<line x1="232" y1="398" x2="250" y2="398" stroke="' + C.indigo + '" stroke-width="2.5"/>';
    out += '<text x="255" y="402" font-size="10.2" fill="' + C.secondary + '">Low-Rank SVD</text>';
    out += '<line x1="352" y1="398" x2="370" y2="398" stroke="' + C.teal + '" stroke-width="2.5" stroke-dasharray="4,2"/>';
    out += '<text x="375" y="402" font-size="10.2" fill="' + C.secondary + '">Magnitude Pruning</text>';

    /* --- Panel B: Pareto Feature Concentration + Activation Dimensionality --- */
    out += '<line x1="544" y1="20" x2="544" y2="414" stroke="' + C.grid + '"/>';

    // B1 Top: Pareto Feature Concentration (Descriptor top-k vs MLP neurons)
    out += panelTitle(
      562,
      28,
      'B',
      'OOS Pareto Concentration: Descriptors vs MLP Neurons',
      'Ranked on poems[200:600], eval [:200] · 50% MLP = +0.015 nats; 0 desc = +1.033'
    );

    var bx0 = 610, bx1 = 1054, by0 = 66, by1 = 216;
    var xB = linScale(0, 1.0, bx0, bx1);
    var yB = linScale(0, 1.15, by1, by0);

    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (t) {
      var tx = xB(t);
      out += '<line x1="' + tx + '" y1="' + by0 + '" x2="' + tx + '" y2="' + by1 + '" stroke="' + C.grid + '" stroke-dasharray="3,3"/>';
      out += '<text x="' + tx + '" y="' + (by1 + 14) + '" text-anchor="middle" class="dc-mono" font-size="9" fill="' + C.muted + '">' + (t * 100) + '%</text>';
    });
    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (t) {
      var ty = yB(t);
      out += '<line x1="' + bx0 + '" y1="' + ty + '" x2="' + bx1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '"/>';
      out += '<text x="' + (bx0 - 7) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9" fill="' + C.muted + '">+' + t.toFixed(2) + '</text>';
    });

    function plotPareto(arr, col, labelPrefix, unitField) {
      var pts = arr.map(function (d) { return xB(d.kept_fraction).toFixed(1) + ',' + yB(d.delta_gen_nll).toFixed(1); }).join(' ');
      out += '<polyline points="' + pts + '" fill="none" stroke="' + col + '" stroke-width="2.3"/>';
      arr.forEach(function (d) {
        var tip = ttHeader(labelPrefix + ': ' + d[unitField] + ' kept (' + fmtPct(d.kept_fraction, 0) + ')', '+' + fmt(d.delta_gen_nll, 4) + ' nats', C.panelAlt);
        tip += ttRow('ΔNLL (Gen-200)', '+' + fmt(d.delta_gen_nll, 4) + ' nats', col);
        tip += ttRow('Top-1 Accuracy', fmtPct(d.gen_acc, 2), C.ink);
        out += '<circle class="dc-hover" cx="' + xB(d.kept_fraction) + '" cy="' + yB(d.delta_gen_nll) + '" r="3.8" fill="#ffffff" stroke="' + col + '" stroke-width="2" data-tooltip="' + esc(tip) + '"/>';
      });
    }

    plotPareto(descK, C.amber, 'Descriptor Top-k', 'k_dims_kept');
    plotPareto(mlpP, C.rose, 'MLP Neurons', 'neurons_kept_of_256');

    out += '<rect x="828" y="72" width="10" height="8" rx="2" fill="' + C.amber + '"/>';
    out += '<text x="842" y="79.5" font-size="9.5" font-weight="600" fill="' + C.secondary + '">Descriptor Top-k (0..128)</text>';
    out += '<rect x="828" y="88" width="10" height="8" rx="2" fill="' + C.rose + '"/>';
    out += '<text x="842" y="95.5" font-size="9.5" font-weight="600" fill="' + C.secondary + '">MLP Neurons (0..256)</text>';

    // B2 Bottom: Residual-Stream Effective Dimensionality Stages (PR 8.3 -> 18.1)
    out += '<line x1="562" y1="246" x2="1062" y2="246" stroke="' + C.grid + '"/>';
    out += '<text x="562" y="266" font-size="12" font-weight="700" fill="' + C.ink + '">Residual-Stream Effective Dimensionality (d = 128)</text>';
    out += '<text x="562" y="280" font-size="10" fill="' + C.muted + '">Participation Ratio (PR: 8.3 → 18.1, bars) &amp; 95%-Variance Rank (r95: 41 → 49 / 128, pills)</text>';

    var stageLabels = {
      '0_embed': 'Embed',
      '1_after_L0_attn': 'L0 Attn',
      '2_after_L0_mlp': 'L0 MLP',
      '3_after_L1_attn': 'L1 Attn',
      '4_after_L1_mlp': 'L1 MLP',
      '5_final_rmsnorm': 'Final Norm'
    };

    var dx0 = 602, dx1 = 1054, dy0 = 294, dy1 = 388;
    var yPR = linScale(0, 21, dy1, dy0);

    [0, 5, 10, 15, 20].forEach(function (t) {
      var ty = yPR(t);
      out += '<line x1="' + dx0 + '" y1="' + ty + '" x2="' + dx1 + '" y2="' + ty + '" stroke="' + (t === 0 ? C.axis : C.grid) + '" stroke-dasharray="' + (t === 0 ? '' : '3,3') + '"/>';
      out += '<text x="' + (dx0 - 7) + '" y="' + (ty + 3.5) + '" text-anchor="end" class="dc-mono" font-size="9" fill="' + C.muted + '">' + t + '</text>';
    });

    var sSlot = (dx1 - dx0) / actDim.length;
    var prLine = actDim.map(function (st, idx) {
      return (dx0 + (idx + 0.5) * sSlot).toFixed(1) + ',' + yPR(st.participation_ratio).toFixed(1);
    }).join(' ');

    actDim.forEach(function (st, idx) {
      var cx = dx0 + (idx + 0.5) * sSlot;
      var yv = yPR(st.participation_ratio);
      var lbl = stageLabels[st.stage] || st.stage;

      var tip = ttHeader('Stage: ' + lbl, 'PR = ' + fmt(st.participation_ratio, 2), C.indigoSoft);
      tip += ttRow('Participation Ratio', fmt(st.participation_ratio, 2) + ' / 128', C.indigo);
      tip += ttRow('95%-Variance Rank (r95)', st.rank_95pct + ' / 128', C.teal);
      tip += ttRow('90% / 99% Rank', st.rank_90pct + ' / ' + st.rank_99pct, C.secondary);
      tip += ttRow('Entropy Eff. Rank', fmt(st.entropy_eff_rank, 2), C.muted);

      out += '<g class="dc-hover" data-tooltip="' + esc(tip) + '">';
      out += '<rect x="' + (cx - 18) + '" y="' + yv + '" width="36" height="' + (dy1 - yv) + '" rx="4" fill="' + C.indigoSoft + '" stroke="' + C.indigo + '" stroke-width="1.2"/>';
      out += '<text x="' + cx + '" y="' + (yv - 5) + '" text-anchor="middle" class="dc-mono" font-size="9.5" font-weight="700" fill="' + C.indigo + '">' + fmt(st.participation_ratio, 1) + '</text>';
      out += '<text x="' + cx + '" y="' + (dy1 - 5) + '" text-anchor="middle" class="dc-mono" font-size="8.6" font-weight="700" fill="' + C.teal + '">r95=' + st.rank_95pct + '</text>';
      out += '<text x="' + cx + '" y="' + (dy1 + 15) + '" text-anchor="middle" font-size="9.8" font-weight="600" fill="' + C.secondary + '">' + esc(lbl) + '</text>';
      out += '</g>';
    });
    out += '<polyline points="' + prLine + '" fill="none" stroke="' + C.indigo + '" stroke-width="1.6" stroke-dasharray="3,2" pointer-events="none"/>';

    mountSVG(containerEl, 1080, 422, out, null, 'Functional compression curves, feature Pareto concentration, and residual dimensionality');
  }

  /* -------------------------------------------------------------------------- */
  /* Plain-Language Walkthrough Simplified Visuals (4 intuitive SVGs)           */
  /* -------------------------------------------------------------------------- */

  function renderPlainArchitectureCartoon(containerEl) {
    var out = '';
    out += '<defs><marker id="pa-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1.5 L8,5 L0,8.5 z" fill="#6e7785"/></marker></defs>';

    var steps = [
      {
        x: 20, w: 220, fill: '#fbf5ec', stroke: '#b5743b', tag: 'STEP 1 · LOOKUP', tagBg: '#f5e8d3', tagCol: '#7d4d23',
        title: 'Cheat Sheet + Override',
        lines: ['75–78% Frozen Dictionary', '(96 yes/no tags + 32 sounds)', '+ 22–25% Learned Adjustment', '(splits identical twins apart)']
      },
      {
        x: 266, w: 236, fill: '#edf2f7', stroke: '#46638c', tag: 'STEP 2 · TWO LAYERS', tagBg: '#e2eaf3', tagCol: '#2f4566',
        title: 'Four Specialists + MLPs',
        lines: ['• L0H0 & L1H0: Short rhythm', '  & clause-ending backup', '• L1H1: Parallel line openings', '• 256 ReLU neurons (0 dead)']
      },
      {
        x: 528, w: 224, fill: '#eef6f5', stroke: '#3e7b76', tag: 'STEP 3 · COPY SHORTCUT', tagBg: '#dcece9', tagCol: '#2a5551',
        title: 'Pointer Copy Head',
        lines: ['Slides half of each Key back', 'by 1 character ("split-key")', 'so a single layer can point at', 'earlier phrases & copy them.']
      },
      {
        x: 778, w: 212, fill: '#faf1f1', stroke: '#b5565c', tag: 'STEP 4 · FINAL VOTE', tagBg: '#f4e2e3', tagCol: '#82393e',
        title: 'Joint Next-Char Vote',
        lines: ['384 vocabulary words', '(anchored by corpus counts)', '+ direct context copies', 'compete in one softmax!']
      }
    ];

    steps.forEach(function (s, idx) {
      out += '<rect x="' + s.x + '" y="22" width="' + s.w + '" height="186" rx="12" fill="' + s.fill + '" stroke="' + s.stroke + '" stroke-width="1.8"/>';
      out += '<rect x="' + (s.x + 14) + '" y="36" width="' + (s.w - 28) + '" height="22" rx="11" fill="' + s.tagBg + '"/>';
      out += '<text x="' + (s.x + s.w / 2) + '" y="51" text-anchor="middle" font-size="9.8" font-weight="700" letter-spacing="0.05em" fill="' + s.tagCol + '">' + esc(s.tag) + '</text>';
      out += '<text x="' + (s.x + 16) + '" y="84" font-size="14" font-weight="700" fill="' + C.ink + '">' + esc(s.title) + '</text>';
      s.lines.forEach(function (ln, li) {
        out += '<text x="' + (s.x + 16) + '" y="' + (110 + li * 21) + '" font-size="11.2" fill="' + C.secondary + '">' + esc(ln) + '</text>';
      });
      if (idx < steps.length - 1) {
        var ax1 = s.x + s.w + 3;
        var ax2 = steps[idx + 1].x - 4;
        out += '<line x1="' + ax1 + '" y1="115" x2="' + ax2 + '" y2="115" stroke="#6e7785" stroke-width="2" marker-end="url(#pa-arr)"/>';
      }
    });

    // Bottom takeaway ribbon
    out += '<rect x="20" y="224" width="970" height="36" rx="8" fill="#f6f5f1" stroke="#e5e2da"/>';
    out += '<text x="505" y="246" text-anchor="middle" font-size="11.5" font-weight="600" fill="' + C.secondary + '">Bottom line: 4.06 KB of pre-loaded rules (upper bound) gives Daughter Chinese meaning &amp; structure; 491K learned weights tune phrasing, punct splitting &amp; copying.</text>';

    mountSVG(containerEl, 1010, 272, out, null, 'Simplified 4-step diagram of how Daughter predicts the next character');
  }

  function renderPlainSizeShrink(containerEl) {
    var out = '';
    out += '<rect x="16" y="14" width="978" height="236" rx="12" fill="#ffffff" stroke="#e5e2da"/>';
    out += '<text x="36" y="42" font-size="14" font-weight="700" fill="' + C.ink + '">How Much of Daughter\'s 2.56 MB File Is Actually Needed?</text>';
    out += '<text x="36" y="60" font-size="11.2" fill="' + C.muted + '">Visual comparison of file footprints (bars drawn to exact proportional scale after the full file).</text>';

    var rows = [
      { label: 'Full checkpoint on disk', size: '2,556 KB', sub: '638,976 float32 numbers (100% raw)', pct: 1.0, col: '#959ca8' },
      { label: 'Frozen cheat sheet (raw f32)', size: '590 KB', sub: '147,456 frozen floats (descriptors + bias + positions)', pct: 590 / 2556, col: '#c6894d' },
      { label: 'Working 4-bit model (int4 + rules)', size: '250 KB', sub: '+0.013 nats Gen-200 (+0.014 Fresh-200), +0.051 nats Archival A+B', pct: 250 / 2556, col: '#3e7b76' },
      { label: 'Serialized frozen cheat sheet', size: '4.06 KB', sub: 'Reconstructs 590 KB within ≤9.54×10⁻⁷ f32 tol. (~5 KB w/ decoder)', pct: Math.max(0.014, 4.06 / 2556), col: '#46638c' }
    ];
    var bx = 260, bwMax = 560;
    rows.forEach(function (r, idx) {
      var y = 84 + idx * 40;
      var w = Math.max(8, r.pct * bwMax);
      out += '<text x="' + (bx - 12) + '" y="' + (y + 14) + '" text-anchor="end" font-size="11.5" font-weight="600" fill="' + C.ink + '">' + esc(r.label) + '</text>';
      out += '<rect x="' + bx + '" y="' + y + '" width="' + bwMax + '" height="20" rx="5" fill="#efede7"/>';
      out += '<rect x="' + bx + '" y="' + y + '" width="' + w.toFixed(1) + '" height="20" rx="5" fill="' + r.col + '"/>';
      out += '<text x="' + (bx + w + 8).toFixed(1) + '" y="' + (y + 14) + '" font-size="11.5" font-weight="700" class="dc-mono" fill="' + r.col + '">' + esc(r.size) + '</text>';
      out += '<text x="' + bx + '" y="' + (y + 33) + '" font-size="10" fill="' + C.muted + '">' + esc(r.sub) + '</text>';
    });
    mountSVG(containerEl, 1010, 264, out, null, 'Proportional comparison of Daughter file size vs 4-bit model and 4.06 KB serialized frozen tables');
  }

  function renderPlainWhoDoesWhat(containerEl) {
    var out = '';
    // Left card: Chinese words vs Punctuation
    out += '<rect x="16" y="14" width="484" height="258" rx="12" fill="#ffffff" stroke="#e5e2da"/>';
    out += '<text x="34" y="40" font-size="13.5" font-weight="700" fill="' + C.ink + '">1. Cheat Sheet vs. Learned Overrides</text>';
    out += '<text x="34" y="57" font-size="10.8" fill="' + C.muted + '">Extra surprise (ΔNLL) when turning each side off — taller = more essential</text>';

    var groups = [
      { lbl: 'Rare Chinese Words', desc: 1.298, word: 0.577, ratio: '2.3× Cheat Sheet' },
      { lbl: 'Common Chinese Words', desc: 1.109, word: 0.149, ratio: '7.4× Cheat Sheet' },
      { lbl: 'Punctuation (。，？！)', desc: 0.301, word: 0.968, ratio: '3.2× Learned!' }
    ];
    var gx0 = 185, gw = 225, maxV = 1.5;
    groups.forEach(function (g, i) {
      var y = 80 + i * 56;
      out += '<text x="' + (gx0 - 10) + '" y="' + (y + 18) + '" text-anchor="end" font-size="11.2" font-weight="600" fill="' + C.ink + '">' + esc(g.lbl) + '</text>';
      var w1 = (g.desc / maxV) * gw;
      var w2 = (g.word / maxV) * gw;
      out += '<rect x="' + gx0 + '" y="' + y + '" width="' + w1.toFixed(1) + '" height="13" rx="3" fill="#c27a42"/>';
      out += '<text x="' + (gx0 + w1 + 6).toFixed(1) + '" y="' + (y + 10) + '" font-size="9.8" font-weight="700" fill="#c27a42">+' + g.desc.toFixed(2) + '</text>';
      out += '<rect x="' + gx0 + '" y="' + (y + 17) + '" width="' + w2.toFixed(1) + '" height="13" rx="3" fill="#5e7fa6"/>';
      out += '<text x="' + (gx0 + w2 + 6).toFixed(1) + '" y="' + (y + 27) + '" font-size="9.8" font-weight="700" fill="#5e7fa6">+' + g.word.toFixed(2) + '</text>';
      out += '<text x="' + (gx0 + gw + 8) + '" y="' + (y + 19) + '" font-size="9.5" font-weight="700" fill="' + (i === 2 ? '#5e7fa6' : '#844b24') + '">' + esc(g.ratio) + '</text>';
    });
    out += '<rect x="36" y="246" width="11" height="9" rx="2" fill="#c27a42"/><text x="52" y="254" font-size="10.2" fill="' + C.secondary + '">Remove Frozen Cheat Sheet</text>';
    out += '<rect x="225" y="246" width="11" height="9" rx="2" fill="#5e7fa6"/><text x="241" y="254" font-size="10.2" fill="' + C.secondary + '">Remove Learned Word Overrides</text>';

    // Right card: dim 48 punctuation switch
    out += '<rect x="516" y="14" width="478" height="258" rx="12" fill="#ffffff" stroke="#e5e2da"/>';
    out += '<text x="534" y="40" font-size="13.5" font-weight="700" fill="' + C.ink + '">2. The dim 48 "End-of-Line" Switch</text>';
    out += '<text x="534" y="57" font-size="10.8" fill="' + C.muted + '">Flipping 1 non-punctuation tag on an ordinary word shifts punctuation odds:</text>';

    var cx = 755, sc = 14;
    out += '<line x1="' + cx + '" y1="78" x2="' + cx + '" y2="212" stroke="#555f6e" stroke-width="1.3"/>';
    var d48Bars = [
      { lbl: 'Turn dim 48 ON (40 chars)', val: 6.54, col: '#b5565c', note: '+6.54 pp (40/40 chars!)' },
      { lbl: 'Avg of 30 other tags', val: 0.495, col: '#959ca8', note: '+0.50 pp (30-dim mean)' },
      { lbl: 'Turn dim 48 OFF (members)', val: -10.13, col: '#3e7b76', note: '-10.13 pp drop' }
    ];
    d48Bars.forEach(function (b, i) {
      var y = 90 + i * 40;
      out += '<text x="534" y="' + (y + 13) + '" font-size="10.8" font-weight="600" fill="' + C.ink + '">' + esc(b.lbl) + '</text>';
      var bw = Math.max(3, Math.abs(b.val) * sc);
      var bx = b.val >= 0 ? cx : (cx - bw);
      out += '<rect x="' + bx.toFixed(1) + '" y="' + y + '" width="' + bw.toFixed(1) + '" height="18" rx="3" fill="' + b.col + '"/>';
      var lx = b.val >= 0 ? (cx + bw + 6) : (cx - bw - 6);
      out += '<text x="' + lx.toFixed(1) + '" y="' + (y + 13) + '" text-anchor="' + (b.val >= 0 ? 'start' : 'end') + '" font-size="9.8" font-weight="700" fill="' + b.col + '">' + esc(b.note) + '</text>';
    });
    out += '<rect x="534" y="224" width="442" height="34" rx="6" fill="#faf1f1" stroke="#e7cbcd"/>';
    out += '<text x="755" y="245" text-anchor="middle" font-size="10.5" font-weight="600" fill="#82393e">100% input-side trigger (+10.39 pp on fresh prefixes, #2/91) — orthogonal to {0,1,127}.</text>';

    mountSVG(containerEl, 1010, 286, out, null, 'Plain-language comparison of frozen descriptors vs learned overrides and dim 48 causal switch');
  }

  function renderPlainMeterStory(containerEl) {
    var out = '';
    // Top visual rhythm comparison
    out += '<rect x="16" y="14" width="978" height="122" rx="12" fill="#ffffff" stroke="#e5e2da"/>';
    out += '<text x="34" y="38" font-size="13.5" font-weight="700" fill="' + C.ink + '">Why Looking 1 Character Back Works on Daughter\'s Poems — But Fails on Tang Poetry</text>';

    // Short rhythm strip
    out += '<text x="34" y="68" font-size="11" font-weight="700" fill="#3e7b76">Daughter\'s Rhythm (2–3 chars):</text>';
    var shortToks = ['花', '兒', '。', '我', '愛', '你', '。'];
    shortToks.forEach(function (t, i) {
      var x = 236 + i * 38;
      var isP = (t === '。');
      out += '<rect x="' + x + '" y="50" width="32" height="26" rx="5" fill="' + (isP ? '#dcece9' : '#f6f5f1') + '" stroke="' + (isP ? '#3e7b76' : '#cfc9be') + '"/>';
      out += '<text x="' + (x + 16) + '" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="' + (isP ? '#2f605c' : C.ink) + '">' + t + '</text>';
    });
    out += '<text x="515" y="68" font-size="10.8" fill="#2f605c">1 step back sees the whole short phrase → accurate backup!</text>';

    // Long Tang rhythm strip
    out += '<text x="34" y="108" font-size="11" font-weight="700" fill="#b5565c">Tang Meter (5–7 chars):</text>';
    var longToks = ['春', '眠', '不', '覺', '曉', '，', '處', '處', '聞', '啼', '鳥', '。'];
    longToks.forEach(function (t, i) {
      var x = 236 + i * 34;
      var isP = (t === '。' || t === '，');
      out += '<rect x="' + x + '" y="90" width="29" height="26" rx="5" fill="' + (isP ? '#f4e2e3' : '#f6f5f1') + '" stroke="' + (isP ? '#b5565c' : '#cfc9be') + '"/>';
      out += '<text x="' + (x + 14.5) + '" y="108" text-anchor="middle" font-size="12.5" font-weight="700" fill="' + (isP ? '#994349' : C.ink) + '">' + t + '</text>';
    });
    out += '<text x="658" y="108" font-size="10.8" fill="#994349">1 step back can\'t count to 5 or 7 → false alarms!</text>';

    // Bottom clean bar chart: zero-splicing phase-jittered cadence + irregular + <unk> control
    out += '<rect x="16" y="148" width="978" height="176" rx="12" fill="#ffffff" stroke="#e5e2da"/>';
    out += '<text x="34" y="172" font-size="12.5" font-weight="700" fill="' + C.ink + '">Zero Unknown Words (Within-Poem len=28, Phase-Jittered Ref): Punctuation AUROC Lift</text>';
    var bars = [
      { lbl: '2-char regular\n(0% <unk>)', val: 0.060, col: '#3e7b76' },
      { lbl: '3-char regular\n(0% <unk>)', val: 0.078, col: '#56918c' },
      { lbl: '4-char regular\n(0% <unk>)', val: -0.003, col: '#cc7d82' },
      { lbl: '5-char Tang\n(0% <unk>)', val: -0.016, col: '#b5565c' },
      { lbl: '7-char Tang\n(0% <unk>)', val: -0.017, col: '#994349' },
      { lbl: 'Irregular space\n(matched count)', val: -0.004, col: '#959ca8' },
      { lbl: '100% d=1 <unk>\n(OOV control)', val: 0.006, col: '#5e7fa6' }
    ];
    var zeroY = 258, scaleY = 760;
    out += '<line x1="40" y1="' + zeroY + '" x2="970" y2="' + zeroY + '" stroke="#555f6e" stroke-width="1.3"/>';
    out += '<line x1="712" y1="184" x2="712" y2="306" stroke="#cfc9be" stroke-dasharray="4,4"/>';
    bars.forEach(function (b, idx) {
      var x = 66 + idx * 128 + (idx >= 5 ? 18 : 0);
      var bh = Math.max(4, Math.abs(b.val) * scaleY);
      var by = b.val >= 0 ? (zeroY - bh) : zeroY;
      out += '<rect x="' + x + '" y="' + by.toFixed(1) + '" width="68" height="' + bh.toFixed(1) + '" rx="4" fill="' + b.col + '"/>';
      var vy = b.val >= 0 ? (by - 6) : (by + bh + 13);
      out += '<text x="' + (x + 34) + '" y="' + vy.toFixed(1) + '" text-anchor="middle" font-size="10.5" font-weight="700" class="dc-mono" fill="' + b.col + '">' + (b.val >= 0 ? '+' : '') + b.val.toFixed(3) + '</text>';
      var ls = b.lbl.split('\n');
      out += '<text x="' + (x + 34) + '" y="302" text-anchor="middle" font-size="9.6" font-weight="600" fill="' + C.secondary + '">' + esc(ls[0]) + '</text>';
      out += '<text x="' + (x + 34) + '" y="314" text-anchor="middle" font-size="9" fill="' + C.muted + '">' + esc(ls[1]) + '</text>';
    });

    mountSVG(containerEl, 1010, 336, out, null, 'Plain-language proof that 5- and 7-char Tang meter, not unknown tokens, breaks L1H0 self-repair');
  }

  /* -------------------------------------------------------------------------- */
  /* Public API Export                                                          */
  /* -------------------------------------------------------------------------- */

  global.DaughterCharts = {
    renderArchitectureMap: renderArchitectureMap,
    renderProvenanceStorage: renderProvenanceStorage,
    renderDescriptorOverview: renderDescriptorOverview,
    renderInheritedVsAcquired: renderInheritedVsAcquired,
    renderShapleySensitivity: renderShapleySensitivity,
    renderSplitKeyAndL1H1: renderSplitKeyAndL1H1,
    renderSelfRepairMeter: renderSelfRepairMeter,
    renderCulturalControls: renderCulturalControls,
    renderForensics: renderForensics,
    renderCapacityCurves: renderCapacityCurves,
    renderPlainArchitectureCartoon: renderPlainArchitectureCartoon,
    renderPlainSizeShrink: renderPlainSizeShrink,
    renderPlainWhoDoesWhat: renderPlainWhoDoesWhat,
    renderPlainMeterStory: renderPlainMeterStory
  };
})(window);
