/* Publication-grade Interactive SVG Charts for EnsembleLab
   Zero external chart dependencies — crisp vector rendering & SVG/PNG export */

window.EL = window.EL || {};

EL.charts = {
  colors: {
    navy: '#112442',
    teal: '#0D9488',
    blue: '#5B8EC9',
    slate: '#94A3B8',
    lightBlue: '#B8CDE0',
    red: '#DC2626',
    grid: '#E2E8F0',
    axisText: '#64748B',
  },

  bindTooltips(rootEl) {
    const tip = document.getElementById('chart-tooltip');
    if (!rootEl || !tip) return;
    rootEl.querySelectorAll('[data-tip]').forEach(el => {
      el.addEventListener('mouseenter', () => {
        tip.innerHTML = el.getAttribute('data-tip');
        tip.classList.remove('hidden');
      });
      el.addEventListener('mousemove', e => {
        tip.style.left = `${Math.min(e.clientX + 14, window.innerWidth - 250)}px`;
        tip.style.top = `${Math.max(e.clientY - 12, 10)}px`;
      });
      el.addEventListener('mouseleave', () => {
        tip.classList.add('hidden');
      });
    });
  },

  /* 1. Grouped Vertical Bar Chart (Overview: Accuracy, Precision, Recall, F1) */
  groupedBar(models, opts = {}) {
    const w = opts.width || 680;
    const h = opts.height || 260;
    const pad = { top: 20, right: 16, bottom: 42, left: 46 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const topModels = models.slice(0, 6);
    if (!topModels.length) return '<div class="cell-muted">No model scores available.</div>';

    const series = [
      { key: 'accuracy', label: 'Accuracy', color: this.colors.navy },
      { key: 'precision', label: 'Precision', color: this.colors.teal },
      { key: 'recall', label: 'Recall', color: this.colors.blue },
      { key: 'f1', label: 'F1-score', color: this.colors.lightBlue },
    ];

    const allVals = topModels.flatMap(m => series.map(s => m.test_metrics[s.key] || 0));
    const minRaw = Math.min(...allVals);
    const yMin = Math.max(0, Math.floor((minRaw - 0.06) * 10) / 10);
    const yMax = 1.0;
    const ySpan = Math.max(yMax - yMin, 0.1);
    const yScale = v => pad.top + ph - ((Math.max(v, yMin) - yMin) / ySpan) * ph;

    let gridSvg = '';
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const val = yMin + (ySpan * i) / ticks;
      const y = yScale(val);
      gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" stroke="${this.colors.grid}" stroke-width="1"/>`;
      gridSvg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="${this.colors.axisText}">${Math.round(val * 100)}%</text>`;
    }

    const groupW = pw / topModels.length;
    const barGap = 3;
    const barW = Math.min(18, (groupW - 22) / series.length - barGap);
    let barsSvg = '';

    topModels.forEach((m, gi) => {
      const gx = pad.left + gi * groupW + (groupW - (series.length * (barW + barGap) - barGap)) / 2;
      series.forEach((s, si) => {
        const val = m.test_metrics[s.key] || 0;
        const bx = gx + si * (barW + barGap);
        const by = yScale(val);
        const bh = Math.max(2, pad.top + ph - by);
        const tip = `<strong>${EL.fmt.esc(m.model_name)}</strong><br/>${s.label}: <strong>${EL.fmt.pct(val)}</strong>`;
        barsSvg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2.5" fill="${s.color}" data-tip="${EL.fmt.esc(tip)}"/>`;
      });
      const shortName = m.model_name.length > 15 ? m.model_name.slice(0, 14) + '…' : m.model_name;
      barsSvg += `<text x="${(pad.left + (gi + 0.5) * groupW).toFixed(1)}" y="${h - 14}" text-anchor="middle" font-size="11" fill="${this.colors.axisText}">${EL.fmt.esc(shortName)}</text>`;
    });

    const legend = `<div style="display:flex;gap:16px;flex-wrap:wrap;margin-bottom:8px;font-size:12px;color:#475569;">
      ${series.map(s => `<span style="display:inline-flex;align-items:center;gap:5px;"><span style="width:9px;height:9px;border-radius:2px;background:${s.color};display:inline-block;"></span>${s.label}</span>`).join('')}
    </div>`;

    return `${legend}<svg class="el-svg-chart" viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${gridSvg}${barsSvg}</svg>`;
  },

  /* 2. Donut Chart (Algorithm Distribution on Overview) */
  donut(segments, centerTop, centerBottom) {
    const size = 180;
    const cx = 90, cy = 90, r = 64, strokeW = 22;
    const total = segments.reduce((a, s) => a + s.value, 0) || 1;
    const circ = 2 * Math.PI * r;
    let offset = 0;

    const arcs = segments.map(s => {
      const frac = s.value / total;
      const dash = frac * circ;
      const gap = circ - dash;
      const tip = `<strong>${EL.fmt.esc(s.label)}</strong>: ${s.value} (${Math.round(frac * 100)}%)`;
      const arc = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${s.color}" stroke-width="${strokeW}"
        stroke-dasharray="${dash.toFixed(2)} ${gap.toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}"
        transform="rotate(-90 ${cx} ${cy})" data-tip="${EL.fmt.esc(tip)}"/>`;
      offset += dash;
      return arc;
    }).join('');

    return `
      <div style="display:flex;flex-direction:column;align-items:center;">
        <svg viewBox="0 0 ${size} ${size}" width="${size}" height="${size}">
          <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#F1F5F9" stroke-width="${strokeW}"/>
          ${arcs}
          <text x="${cx}" y="${cy - 2}" text-anchor="middle" font-size="24" font-weight="700" fill="#112442">${EL.fmt.esc(centerTop)}</text>
          <text x="${cx}" y="${cy + 16}" text-anchor="middle" font-size="11" fill="#64748B">${EL.fmt.esc(centerBottom)}</text>
        </svg>
        <div style="width:100%;margin-top:12px;display:flex;flex-direction:column;gap:8px;">
          ${segments.map(s => {
            const pct = Math.round((s.value / total) * 100);
            return `<div style="display:flex;justify-content:space-between;align-items:center;font-size:12.5px;">
              <span style="display:inline-flex;align-items:center;gap:7px;color:#334155;">
                <span style="width:9px;height:9px;border-radius:2px;background:${s.color};"></span>${EL.fmt.esc(s.label)}
              </span>
              <span class="tabular" style="font-weight:700;color:#112442;">${s.value} · ${pct}%</span>
            </div>`;
          }).join('')}
        </div>
      </div>`;
  },

  /* 3. Performance Comparison Vertical Bar Chart with Repeated CV Error Bars */
  comparisonBars(models, metricId, opts = {}) {
    const w = opts.width || 880;
    const h = opts.height || 260;
    const pad = { top: 28, right: 20, bottom: 46, left: 48 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const shown = models.slice(0, 8);
    if (!shown.length) return '<div class="cell-muted">No models match this filter.</div>';

    const vals = shown.map(m => m.test_metrics[metricId] ?? 0);
    const minV = Math.min(...vals);
    const yMin = Math.max(0, Math.floor((minV - 0.08) * 10) / 10);
    const yMax = 1.0;
    const ySpan = Math.max(yMax - yMin, 0.1);
    const yScale = v => pad.top + ph - ((Math.min(Math.max(v, yMin), yMax) - yMin) / ySpan) * ph;

    let gridSvg = '';
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (ySpan * i) / 4;
      const y = yScale(val);
      gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" stroke="${this.colors.grid}" stroke-width="1"/>`;
      const lbl = (metricId === 'roc_auc' || metricId === 'auprc') ? val.toFixed(2) : `${Math.round(val * 100)}%`;
      gridSvg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${this.colors.axisText}">${lbl}</text>`;
    }

    const slotW = pw / shown.length;
    const barW = Math.min(62, slotW * 0.56);
    let barsSvg = '';

    shown.forEach((m, i) => {
      const val = m.test_metrics[metricId] ?? 0;
      const cvObj = m.cv_metrics && m.cv_metrics[metricId] ? m.cv_metrics[metricId] : { mean: val, std: 0 };
      const cx = pad.left + (i + 0.5) * slotW;
      const bx = cx - barW / 2;
      const by = yScale(val);
      const bh = Math.max(3, pad.top + ph - by);

      let color = this.colors.navy;
      if (i === 0) color = this.colors.teal;
      else if (m.family === 'Stacking') color = this.colors.blue;
      else if (m.family === 'Baseline') color = '#64748B';

      const valLabel = EL.fmt.metricVal(metricId, val);
      const cvLabel = `${EL.fmt.metricVal(metricId, cvObj.mean)} ± ${metricId === 'roc_auc' || metricId === 'auprc' ? cvObj.std.toFixed(3) : (cvObj.std * 100).toFixed(1) + '%'}`;
      const tip = `<strong>${EL.fmt.esc(m.model_name)}</strong> (${EL.fmt.esc(m.family)})<br/>Held-out ${EL.fmt.metricLabel(metricId)}: <strong>${valLabel}</strong><br/>Repeated CV: ${cvLabel}`;

      barsSvg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="4" fill="${color}" data-tip="${EL.fmt.esc(tip)}"/>`;

      // Error whisker for CV std around top edge
      if (cvObj.std > 0.001) {
        const yHi = yScale(Math.min(1.0, val + cvObj.std));
        const yLo = yScale(Math.max(yMin, val - cvObj.std));
        barsSvg += `<line x1="${cx.toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${yLo.toFixed(1)}" stroke="#0F172A" stroke-width="1.3" opacity="0.55"/>`;
        barsSvg += `<line x1="${(cx - 5).toFixed(1)}" y1="${yHi.toFixed(1)}" x2="${(cx + 5).toFixed(1)}" y2="${yHi.toFixed(1)}" stroke="#0F172A" stroke-width="1.3" opacity="0.55"/>`;
      }

      barsSvg += `<text x="${cx.toFixed(1)}" y="${Math.max(14, by - 7).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${i === 0 ? this.colors.teal : this.colors.navy}">${valLabel}</text>`;
      const shortName = m.model_name.length > 15 ? m.model_name.slice(0, 14) + '…' : m.model_name;
      barsSvg += `<text x="${cx.toFixed(1)}" y="${h - 16}" text-anchor="middle" font-size="11" fill="${this.colors.axisText}">${EL.fmt.esc(shortName)}</text>`;
    });

    return `<svg id="${opts.id || 'chart-comparison-bars'}" class="el-svg-chart" viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${gridSvg}${barsSvg}</svg>`;
  },

  /* 4. Multi-Model Line Curve (ROC or Precision-Recall) */
  multiCurve(curves, opts = {}) {
    const w = opts.width || 360;
    const h = opts.height || 230;
    const pad = { top: 14, right: 16, bottom: 36, left: 42 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const xScale = v => pad.left + Math.min(Math.max(v, 0), 1) * pw;
    const yScale = v => pad.top + ph - Math.min(Math.max(v, 0), 1) * ph;

    let gridSvg = '';
    [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {
      const y = yScale(t);
      const x = xScale(t);
      gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" stroke="${this.colors.grid}" stroke-width="1"/>`;
      gridSvg += `<text x="${pad.left - 7}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="${this.colors.axisText}">${t.toFixed(2)}</text>`;
      gridSvg += `<text x="${x}" y="${h - 18}" text-anchor="middle" font-size="10" fill="${this.colors.axisText}">${t.toFixed(2)}</text>`;
    });

    if (opts.diagonal) {
      gridSvg += `<line x1="${xScale(0)}" y1="${yScale(0)}" x2="${xScale(1)}" y2="${yScale(1)}" stroke="#CBD5E1" stroke-width="1.3" stroke-dasharray="4 4"/>`;
    }

    const palette = [this.colors.teal, this.colors.navy, this.colors.blue, '#64748B'];
    let pathsSvg = '';
    curves.forEach((c, idx) => {
      if (!c.points || !c.points.length) return;
      const col = palette[idx % palette.length];
      const d = c.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${xScale(p.x).toFixed(1)},${yScale(p.y).toFixed(1)}`).join(' ');
      const tip = `<strong>${EL.fmt.esc(c.label)}</strong>: ${EL.fmt.dec(c.score, 3)}`;
      pathsSvg += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" data-tip="${EL.fmt.esc(tip)}"/>`;
    });

    gridSvg += `<text x="${pad.left + pw / 2}" y="${h - 3}" text-anchor="middle" font-size="10.5" fill="${this.colors.axisText}">${EL.fmt.esc(opts.xLabel || '')}</text>`;

    const legend = `<div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:8px;font-size:11.5px;color:#475569;">
      ${curves.map((c, idx) => `<span style="display:inline-flex;align-items:center;gap:5px;"><span style="width:9px;height:9px;border-radius:2px;background:${palette[idx % palette.length]};"></span>${EL.fmt.esc(c.shortLabel || c.label)} <strong>${EL.fmt.dec(c.score, 3)}</strong></span>`).join('')}
    </div>`;

    return `<svg id="${opts.id || ''}" class="el-svg-chart" viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${gridSvg}${pathsSvg}</svg>${legend}`;
  },

  /* 5. Real SHAP Summary Beeswarm SVG */
  shapBeeswarm(shapData, opts = {}) {
    if (!shapData || !shapData.features || !shapData.features.length) {
      return '<div class="cell-muted" style="padding:36px;text-align:center;">SHAP values unavailable for this model.</div>';
    }
    const w = opts.width || 480;
    const rowH = 30;
    const pad = { top: 14, right: 20, bottom: 42, left: 105 };
    const h = pad.top + shapData.features.length * rowH + pad.bottom;
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const maxAbs = Math.max(shapData.max_abs_shap || 0.2, 0.05);

    const xScale = v => pad.left + ((v + maxAbs) / (2 * maxAbs)) * pw;
    const zeroX = xScale(0);

    let svg = `<line x1="${zeroX.toFixed(1)}" y1="${pad.top}" x2="${zeroX.toFixed(1)}" y2="${pad.top + ph}" stroke="#94A3B8" stroke-width="1.2"/>`;

    // X ticks
    [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs].forEach(t => {
      const x = xScale(t);
      svg += `<text x="${x.toFixed(1)}" y="${pad.top + ph + 16}" text-anchor="middle" font-size="10" fill="${this.colors.axisText}">${t.toFixed(2)}</text>`;
    });
    svg += `<text x="${pad.left + pw / 2}" y="${h - 6}" text-anchor="middle" font-size="10.5" fill="${this.colors.axisText}">SHAP value (impact on predicted disease probability)</text>`;

    const lerpColor = t => {
      // Smooth low (teal #0D9488) -> mid (blue #5B8EC9) -> high (coral-red #DC2626 / navy)
      const c1 = [13, 148, 136];
      const c2 = [17, 36, 66];
      const c3 = [220, 38, 38];
      let r, g, b;
      if (t < 0.5) {
        const u = t * 2;
        r = Math.round(c1[0] + (c2[0] - c1[0]) * u);
        g = Math.round(c1[1] + (c2[1] - c1[1]) * u);
        b = Math.round(c1[2] + (c2[2] - c1[2]) * u);
      } else {
        const u = (t - 0.5) * 2;
        r = Math.round(c2[0] + (c3[0] - c2[0]) * u);
        g = Math.round(c2[1] + (c3[1] - c2[1]) * u);
        b = Math.round(c2[2] + (c3[2] - c2[2]) * u);
      }
      return `rgb(${r},${g},${b})`;
    };

    shapData.features.forEach((feat, fi) => {
      const cy = pad.top + fi * rowH + rowH / 2;
      svg += `<line x1="${pad.left}" y1="${cy}" x2="${w - pad.right}" y2="${cy}" stroke="#F1F5F9" stroke-width="1"/>`;
      const fname = feat.feature.length > 14 ? feat.feature.slice(0, 13) + '…' : feat.feature;
      svg += `<text x="${pad.left - 10}" y="${cy + 4}" text-anchor="end" font-size="11.5" font-weight="500" fill="#334155">${EL.fmt.esc(fname)}</text>`;

      feat.points.forEach((pt, pi) => {
        const px = xScale(pt.shap);
        // Deterministic vertical jitter for beeswarm density feel
        const jitter = (((pi * 17) % 11) - 5) * 1.45;
        const py = cy + jitter;
        const fill = lerpColor(pt.feature_norm ?? 0.5);
        const tip = `<strong>${EL.fmt.esc(feat.feature)}</strong> = ${EL.fmt.esc(pt.raw_value ?? 'missing')}<br/>SHAP: <strong>${pt.shap >= 0 ? '+' : ''}${pt.shap.toFixed(4)}</strong>`;
        svg += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.4" fill="${fill}" opacity="0.82" data-tip="${EL.fmt.esc(tip)}"/>`;
      });
    });

    const legend = `<div style="display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:#64748B;margin-top:6px;">
      <span>Method: <strong>${EL.fmt.esc(shapData.method)}</strong> · n = ${shapData.n_samples} test records</span>
      <span style="display:inline-flex;align-items:center;gap:6px;">
        Low feature value
        <span style="display:inline-block;width:54px;height:7px;border-radius:999px;background:linear-gradient(90deg,#0D9488,#112442,#DC2626);"></span>
        High
      </span>
    </div>`;

    return `<svg id="${opts.id || 'chart-shap-beeswarm'}" class="el-svg-chart" viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${svg}</svg>${legend}`;
  },

  /* 6. Paired Feature Importance Comparison (How do algorithms compare?) */
  pairedImportance(modelA, modelB, opts = {}) {
    const w = opts.width || 860;
    const h = opts.height || 235;
    const pad = { top: 20, right: 20, bottom: 44, left: 46 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;

    const mapA = Object.fromEntries((modelA.feature_importance || []).map(x => [x.feature, x.importance]));
    const mapB = Object.fromEntries((modelB.feature_importance || []).map(x => [x.feature, x.importance]));
    const feats = (modelA.feature_importance || []).slice(0, 7).map(x => x.feature);
    if (!feats.length) return '<div class="cell-muted">No feature importance data.</div>';

    const maxV = Math.max(0.1, ...feats.flatMap(f => [mapA[f] || 0, mapB[f] || 0])) * 1.15;
    const yScale = v => pad.top + ph - (v / maxV) * ph;

    let svg = '';
    for (let i = 0; i <= 3; i++) {
      const val = (maxV * i) / 3;
      const y = yScale(val);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" stroke="${this.colors.grid}" stroke-width="1"/>`;
      svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="${this.colors.axisText}">${val.toFixed(2)}</text>`;
    }

    const slotW = pw / feats.length;
    const barW = Math.min(28, slotW * 0.34);

    feats.forEach((f, i) => {
      const cx = pad.left + (i + 0.5) * slotW;
      const va = mapA[f] || 0;
      const vb = mapB[f] || 0;
      const ya = yScale(va), yb = yScale(vb);
      const ha = Math.max(2, pad.top + ph - ya), hb = Math.max(2, pad.top + ph - yb);

      svg += `<rect x="${(cx - barW - 2).toFixed(1)}" y="${ya.toFixed(1)}" width="${barW.toFixed(1)}" height="${ha.toFixed(1)}" rx="3" fill="${this.colors.navy}" data-tip="${EL.fmt.esc(`<strong>${f}</strong><br/>${modelA.model_name}: ${va.toFixed(3)}`)}"/>`;
      svg += `<rect x="${(cx + 2).toFixed(1)}" y="${yb.toFixed(1)}" width="${barW.toFixed(1)}" height="${hb.toFixed(1)}" rx="3" fill="${this.colors.teal}" data-tip="${EL.fmt.esc(`<strong>${f}</strong><br/>${modelB.model_name}: ${vb.toFixed(3)}`)}"/>`;
      const shortF = f.length > 13 ? f.slice(0, 12) + '…' : f;
      svg += `<text x="${cx.toFixed(1)}" y="${h - 14}" text-anchor="middle" font-size="11" fill="${this.colors.axisText}">${EL.fmt.esc(shortF)}</text>`;
    });

    const legend = `<div style="display:flex;gap:18px;margin-bottom:8px;font-size:12px;color:#475569;">
      <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${this.colors.navy};"></span>${EL.fmt.esc(modelA.model_name)}</span>
      <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:2px;background:${this.colors.teal};"></span>${EL.fmt.esc(modelB.model_name)}</span>
    </div>`;

    return `${legend}<svg class="el-svg-chart" viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${svg}</svg>`;
  },

  /* 7. Local SHAP Waterfall Bar Chart (Slide 23: Red pushes risk up, Teal pulls it down) */
  localShapBars(localShap) {
    if (!localShap || !localShap.contributions || !localShap.contributions.length) {
      return '<div class="cell-muted">Run a patient prediction to inspect local SHAP factors.</div>';
    }
    const items = localShap.contributions.slice(0, 8);
    const maxAbs = Math.max(0.05, ...items.map(x => Math.abs(x.shap)));

    return `
      <div style="display:flex;flex-direction:column;gap:10px;">
        ${items.map(item => {
          const isUp = item.shap >= 0;
          const pctW = Math.min(100, (Math.abs(item.shap) / maxAbs) * 100);
          const color = isUp ? '#DC2626' : '#0D9488';
          const sign = isUp ? '+' : '';
          return `
            <div style="display:grid;grid-template-columns:155px 1fr 68px;align-items:center;gap:10px;font-size:12.5px;">
              <div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                <strong style="color:#0F172A;">${EL.fmt.esc(item.feature)}</strong>
                <span style="color:#64748B;font-size:11.5px;"> = ${EL.fmt.esc(item.value)}</span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:2px;align-items:center;background:#F8FAFC;border-radius:6px;padding:3px 4px;height:20px;">
                <div style="display:flex;justify-content:flex-end;">
                  ${!isUp ? `<div style="width:${pctW.toFixed(1)}%;height:11px;border-radius:3px 0 0 3px;background:${color};"></div>` : ''}
                </div>
                <div style="display:flex;justify-content:flex-start;border-left:1px solid #CBD5E1;">
                  ${isUp ? `<div style="width:${pctW.toFixed(1)}%;height:11px;border-radius:0 3px 3px 0;background:${color};"></div>` : ''}
                </div>
              </div>
              <div class="tabular" style="text-align:right;font-weight:700;color:${color};">${sign}${(item.shap * 100).toFixed(1)}%</div>
            </div>`;
        }).join('')}
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11.5px;color:#64748B;margin-top:12px;padding-top:10px;border-top:1px solid #F1F5F9;">
        <span><span style="color:#DC2626;font-weight:700;">■ Red</span> pushes risk up · <span style="color:#0D9488;font-weight:700;">■ Teal</span> pulls risk down</span>
        <span>Base: <strong>${EL.fmt.pct(localShap.base_probability)}</strong> → Pred: <strong>${EL.fmt.pct(localShap.predicted_probability)}</strong></span>
      </div>`;
  },
};
