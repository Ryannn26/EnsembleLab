/* Screen 7: Experiments History
   Screen 8: Research Report (Live A4 Preview + PDF Print + SVG/PNG Exports) */

window.EL = window.EL || {};
EL.views = EL.views || {};

/* =========================================================================
   SCREEN 7: EXPERIMENTS HISTORY
   ========================================================================= */
EL.views.renderHistory = function (root) {
  const { experiments, datasets, activeExperimentDetail, historyStatusFilter, historyDatasetFilter, historySearch, historySelectedIds, historyPage } = EL.state;

  const totalCount = experiments.length;
  const completedCount = experiments.filter(e => e.status === 'Completed').length;
  const runningCount = experiments.filter(e => e.status === 'Running').length;
  const attentionCount = experiments.filter(e => e.status === 'Failed' || e.status === 'Draft').length;

  const filtered = experiments.filter(e => {
    const matchStatus = historyStatusFilter === 'All' || e.status === historyStatusFilter;
    const matchDs = historyDatasetFilter === 'All' || e.dataset_id === historyDatasetFilter;
    const q = (historySearch || '').trim().toLowerCase();
    const matchQ = !q || e.id.toLowerCase().includes(q) || e.name.toLowerCase().includes(q) || e.dataset_name.toLowerCase().includes(q) || (e.best_model_name || '').toLowerCase().includes(q);
    return matchStatus && matchDs && matchQ;
  });

  const pageSize = 8;
  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const page = Math.min(historyPage, totalPages);
  const pageRows = filtered.slice((page - 1) * pageSize, page * pageSize);

  const selectedRun = activeExperimentDetail || null;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">A record of every experiment</h2>
        <p class="page-subtitle">Trace configurations, revisit results, and compare reproducible research runs.</p>
      </div>
      <div class="header-actions">
        <button class="btn btn-primary" data-go="training">+ New experiment</button>
      </div>
    </div>

    <!-- 4 KPI Cards -->
    <div class="grid-4">
      <div class="kpi-card">
        <div class="kpi-value tabular">${totalCount}</div>
        <div class="kpi-label">Total experiments</div>
        <div class="kpi-sub">Since workspace creation</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value tabular">${completedCount}</div>
        <div class="kpi-label">Completed</div>
        <div class="kpi-sub">Results saved &amp; reproducible</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value tabular">${runningCount}</div>
        <div class="kpi-label">Running</div>
        <div class="kpi-sub">Cross-validation in progress</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value tabular">${attentionCount}</div>
        <div class="kpi-label">Need attention</div>
        <div class="kpi-sub">Failed or incomplete runs</div>
      </div>
    </div>

    <!-- Filter Strip -->
    <div class="filter-strip">
      <div class="filter-group">
        <input type="text" id="hi-search" class="input-pill" style="min-width:220px;" placeholder="Search experiments..." value="${EL.fmt.esc(historySearch)}" />
        <select id="hi-status" class="select-pill">
          <option value="All" ${historyStatusFilter === 'All' ? 'selected' : ''}>All statuses</option>
          <option value="Completed" ${historyStatusFilter === 'Completed' ? 'selected' : ''}>Completed</option>
          <option value="Running" ${historyStatusFilter === 'Running' ? 'selected' : ''}>Running</option>
          <option value="Failed" ${historyStatusFilter === 'Failed' ? 'selected' : ''}>Failed</option>
        </select>
        <select id="hi-dataset" class="select-pill">
          <option value="All">All datasets</option>
          ${datasets.map(d => `<option value="${EL.fmt.esc(d.id)}" ${historyDatasetFilter === d.id ? 'selected' : ''}>${EL.fmt.esc(d.name)}</option>`).join('')}
        </select>
      </div>
      <button class="btn btn-primary" id="hi-compare-selected" ${historySelectedIds.length < 2 ? 'disabled' : ''}>
        Compare selected (${historySelectedIds.length}) →
      </button>
    </div>

    <!-- Experiments Table Card -->
    <div class="card" style="margin-bottom:18px;">
      ${pageRows.length === 0 ? `
        <div style="padding:36px 20px;text-align:center;color:#64748B;">
          ${experiments.length === 0
            ? 'No experiments yet. Launch your first benchmark run in <strong>Model Training</strong>.'
            : 'No experiments match the current filter criteria.'}
        </div>
      ` : `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th style="width:34px;"></th>
                <th>Experiment / Name</th>
                <th>Dataset</th>
                <th>Models</th>
                <th>Date</th>
                <th>Best Model</th>
                <th>Best F1</th>
                <th>Status</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              ${pageRows.map(e => {
                const checked = historySelectedIds.includes(e.id);
                const isActive = selectedRun && selectedRun.id === e.id;
                return `
                  <tr class="hi-row ${isActive ? 'row-selected' : ''}" data-exp-id="${EL.fmt.esc(e.id)}" style="cursor:pointer;">
                    <td>
                      <input type="checkbox" class="hi-cb" value="${EL.fmt.esc(e.id)}" ${checked ? 'checked' : ''} style="accent-color:#0D9488;width:15px;height:15px;" />
                    </td>
                    <td>
                      <div style="font-weight:700;color:#0F766E;font-size:12px;">${EL.fmt.esc(e.id)}</div>
                      <div style="font-weight:600;color:#112442;">${EL.fmt.esc(e.name)}</div>
                    </td>
                    <td>${EL.fmt.esc(e.dataset_name)}</td>
                    <td class="tabular">${e.models_count}</td>
                    <td class="cell-muted">${EL.fmt.esc(e.created_short)}</td>
                    <td>${EL.fmt.esc(e.best_model_name || '—')}</td>
                    <td class="tabular"><strong>${EL.fmt.pct(e.best_f1)}</strong></td>
                    <td>${EL.fmt.statusBadge(e.status)}</td>
                    <td>
                      ${e.status === 'Failed'
                        ? `<button class="link-action hi-err-btn" data-id="${EL.fmt.esc(e.id)}" style="color:#DC2626;">View error ↗</button>`
                        : `<button class="link-action hi-open-btn" data-id="${EL.fmt.esc(e.id)}">Open run ↗</button>`}
                    </td>
                  </tr>
                `;
              }).join('')}
            </tbody>
          </table>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:12px;font-size:12.5px;color:#64748B;">
          <span>Showing ${pageRows.length} of ${filtered.length} experiments</span>
          <div class="filter-group">
            <button class="pill-btn" id="hi-prev" ${page <= 1 ? 'disabled' : ''}>← Previous</button>
            <span class="pill-btn active">${page} / ${totalPages}</span>
            <button class="pill-btn" id="hi-next" ${page >= totalPages ? 'disabled' : ''}>Next →</button>
          </div>
        </div>
      `}
    </div>

    <!-- Selected Run Detail Card (Matches Figma Screen 7 Bottom) -->
    ${selectedRun ? EL.views._renderSelectedRunDetail(selectedRun) : ''}
  `;

  root.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => EL.app.navigate(b.getAttribute('data-go'))));

  root.querySelector('#hi-search')?.addEventListener('input', e => {
    EL.state.historySearch = e.target.value;
    EL.state.historyPage = 1;
    EL.views.renderHistory(root);
    const inp = root.querySelector('#hi-search');
    if (inp) { inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length); }
  });
  root.querySelector('#hi-status')?.addEventListener('change', e => {
    EL.state.historyStatusFilter = e.target.value;
    EL.state.historyPage = 1;
    EL.views.renderHistory(root);
  });
  root.querySelector('#hi-dataset')?.addEventListener('change', e => {
    EL.state.historyDatasetFilter = e.target.value;
    EL.state.historyPage = 1;
    EL.views.renderHistory(root);
  });
  root.querySelector('#hi-prev')?.addEventListener('click', () => {
    EL.state.historyPage = Math.max(1, page - 1);
    EL.views.renderHistory(root);
  });
  root.querySelector('#hi-next')?.addEventListener('click', () => {
    EL.state.historyPage = Math.min(totalPages, page + 1);
    EL.views.renderHistory(root);
  });

  root.querySelectorAll('.hi-cb').forEach(cb => {
    cb.addEventListener('click', e => e.stopPropagation());
    cb.addEventListener('change', () => {
      const id = cb.value;
      if (cb.checked) {
        if (!EL.state.historySelectedIds.includes(id)) EL.state.historySelectedIds.push(id);
      } else {
        EL.state.historySelectedIds = EL.state.historySelectedIds.filter(x => x !== id);
      }
      EL.views.renderHistory(root);
    });
  });

  root.querySelectorAll('.hi-row').forEach(tr => {
    tr.addEventListener('click', async e => {
      if (e.target.closest('button') || e.target.closest('input')) return;
      await EL.app.selectExperiment(tr.getAttribute('data-exp-id'));
      EL.views.renderHistory(root);
    });
  });

  root.querySelectorAll('.hi-open-btn').forEach(btn => {
    btn.addEventListener('click', async e => {
      e.stopPropagation();
      await EL.app.selectExperiment(btn.getAttribute('data-id'));
      EL.app.navigate('comparison');
    });
  });

  root.querySelectorAll('.hi-err-btn').forEach(btn => {
    btn.addEventListener('click', async e => {
      e.stopPropagation();
      const exp = await EL.api.getExperiment(btn.getAttribute('data-id'));
      EL.ui.openModal(`
        <div class="modal-header">
          <h3 style="margin:0;color:#DC2626;">Experiment Error · ${EL.fmt.esc(exp.id)}</h3>
          <button class="modal-close" onclick="EL.ui.closeModal()">×</button>
        </div>
        <p style="font-size:13.5px;color:#0F172A;margin-bottom:10px;"><strong>${EL.fmt.esc(exp.error || 'Unknown error')}</strong></p>
        <pre style="background:#F8FAFC;border:1px solid #E2E8F0;padding:12px;border-radius:8px;overflow:auto;font-size:11.5px;max-height:300px;">${EL.fmt.esc(exp.traceback || '')}</pre>
      `);
    });
  });

  root.querySelector('#hi-compare-selected')?.addEventListener('click', () => {
    EL.views.openMultiExperimentCompareModal(EL.state.historySelectedIds);
  });

  root.querySelector('#hi-del-run')?.addEventListener('click', async () => {
    if (!selectedRun) return;
    if (!confirm(`Delete experiment ${selectedRun.id}?`)) return;
    await EL.api.deleteExperiment(selectedRun.id);
    EL.ui.toast(`Deleted ${selectedRun.id}.`, 'success');
    EL.state.historySelectedIds = EL.state.historySelectedIds.filter(x => x !== selectedRun.id);
    await EL.app.refreshBootstrap();
    EL.views.renderHistory(root);
  });

  root.querySelectorAll('[data-jump]').forEach(btn => {
    btn.addEventListener('click', () => EL.app.navigate(btn.getAttribute('data-jump')));
  });
};

EL.views._renderSelectedRunDetail = function (exp) {
  const cfg = exp.config || {};
  const s = exp.results ? exp.results.summary : null;
  const p = exp.results ? exp.results.protocol : null;
  return `
    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">${EL.fmt.esc(exp.id)} · ${EL.fmt.esc(exp.name)}</h3>
          <p class="card-subtitle">Created by ${EL.fmt.esc(exp.created_by)} · ${EL.fmt.esc(exp.created_display)}</p>
        </div>
        <div class="header-actions">
          ${EL.fmt.statusBadge(exp.status)}
          <button class="btn btn-danger-outline btn-sm" id="hi-del-run">Delete</button>
          ${exp.status === 'Completed' ? '<button class="btn btn-primary btn-sm" data-jump="comparison">Open comparison →</button>' : ''}
        </div>
      </div>

      <div class="grid-3" style="margin-bottom:0;">
        <div>
          <div class="kpi-micro">SAVED CONFIGURATION</div>
          <div class="kv-list">
            <div class="kv-row"><span class="kv-key">Train / test split</span><span class="kv-val">${Math.round((1 - (cfg.test_size || 0.2)) * 100)} / ${Math.round((cfg.test_size || 0.2) * 100)} · stratified</span></div>
            <div class="kv-row"><span class="kv-key">Cross-validation</span><span class="kv-val">${cfg.cv_folds || 5} folds × ${cfg.cv_repeats || 2} repeats</span></div>
            <div class="kv-row"><span class="kv-key">Optimization</span><span class="kv-val">${cfg.enable_tuning ? 'GridSearchCV' : 'Defaults'} · ${EL.fmt.esc(EL.fmt.metricLabel(cfg.primary_metric || 'f1'))}</span></div>
            <div class="kv-row"><span class="kv-key">Imbalance handling</span><span class="kv-val">${EL.fmt.esc(cfg.imbalance_strategy || 'balanced')}</span></div>
            <div class="kv-row"><span class="kv-key">Random seed</span><span class="kv-val">${cfg.random_seed || 42}</span></div>
          </div>
        </div>

        <div style="background:#EEF9F6;border:1px solid #C6EDE4;border-radius:10px;padding:16px;">
          <div class="kpi-micro" style="color:#0F766E;">BEST MODEL</div>
          ${s ? `
            <div style="font-size:20px;font-weight:700;color:#112442;margin-bottom:6px;">${EL.fmt.esc(s.best_model_name)}</div>
            <div style="font-size:13px;font-weight:600;color:#0F766E;margin-bottom:4px;">${EL.fmt.pct(s.best_f1)} F1-score · ${EL.fmt.pct(s.best_accuracy)} accuracy</div>
            <div style="font-size:12.5px;color:#475569;">${EL.fmt.dec(s.best_roc_auc, 3)} best ROC-AUC · test n = ${p ? p.n_test : '—'}</div>
          ` : `<div style="font-size:13px;color:#64748B;">${EL.fmt.esc(exp.progress_message || exp.status)}</div>`}
        </div>

        <div>
          <div class="kpi-micro">RUN ARTIFACTS</div>
          <div style="display:flex;flex-direction:column;gap:8px;">
            <button class="btn btn-outline btn-sm btn-full" data-jump="analytics" ${exp.status !== 'Completed' ? 'disabled' : ''}>View performance analytics ↗</button>
            <button class="btn btn-outline btn-sm btn-full" data-jump="explainability" ${exp.status !== 'Completed' ? 'disabled' : ''}>Inspect SHAP &amp; patient predictor ↗</button>
            <button class="btn btn-outline btn-sm btn-full" data-jump="report" ${exp.status !== 'Completed' ? 'disabled' : ''}>Generate research report ↗</button>
          </div>
        </div>
      </div>
    </div>
  `;
};

EL.views.openMultiExperimentCompareModal = function (ids) {
  const chosen = EL.state.experiments.filter(e => ids.includes(e.id));
  EL.ui.openModal(`
    <div class="modal-header">
      <div>
        <div style="font-size:11px;font-weight:700;color:#0F766E;text-transform:uppercase;">Cross-Run Benchmark Comparison</div>
        <h3 style="margin:3px 0 0;color:#112442;">Comparing ${chosen.length} Selected Experiments</h3>
      </div>
      <button class="modal-close" onclick="EL.ui.closeModal()">×</button>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr><th>ID</th><th>Dataset</th><th>Best Model</th><th>Family</th><th>Accuracy</th><th>F1-Score</th><th>ROC-AUC</th><th>CV Protocol</th></tr>
        </thead>
        <tbody>
          ${chosen.map(e => `
            <tr>
              <td><strong>${EL.fmt.esc(e.id)}</strong></td>
              <td>${EL.fmt.esc(e.dataset_name)}</td>
              <td><strong>${EL.fmt.esc(e.best_model_name || '—')}</strong></td>
              <td>${e.best_model_family ? EL.fmt.familyBadge(e.best_model_family) : '—'}</td>
              <td class="tabular">${EL.fmt.pct(e.best_accuracy)}</td>
              <td class="tabular cell-best">${EL.fmt.pct(e.best_f1)}</td>
              <td class="tabular">${EL.fmt.dec(e.best_roc_auc, 3)}</td>
              <td>${e.cv_folds}×${e.cv_repeats} · Seed ${e.random_seed}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    </div>
  `, 'modal-lg');
};


/* =========================================================================
   SCREEN 8: RESEARCH REPORT (A4 Live Preview + PDF Export + SVG/PNG Downloads)
   ========================================================================= */
EL.views.renderReport = function (root) {
  const { experiments, activeExperimentDetail, settings, reportSections, reportFormat } = EL.state;
  const completedExps = experiments.filter(e => e.status === 'Completed');
  const exp = (activeExperimentDetail && activeExperimentDetail.status === 'Completed') ? activeExperimentDetail : null;

  if (!exp) {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <h2 class="page-heading">Turn experiments into evidence</h2>
          <p class="page-subtitle">Assemble a transparent, reproducible academic report of your benchmark results.</p>
        </div>
      </div>
      <div class="empty-card">
        <h3 class="empty-title">No completed experiment to generate a report</h3>
        <p class="empty-desc">Run at least one benchmark experiment first, and EnsembleLab will automatically compose a publication-ready A4 research report with tables, statistical significance verdicts, and vector figures.</p>
        <button class="btn btn-primary" data-go="training">Go to Model Training →</button>
      </div>
    `;
    root.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => EL.app.navigate(b.getAttribute('data-go'))));
    return;
  }

  const defaultTitle = EL.state.reportTitle || `Ensemble approaches for ${exp.dataset_name} prediction`;
  const teamStr = (settings.team_members || []).join(', ');
  const res = exp.results;
  const proto = res.protocol;
  const summary = res.summary;
  const models = res.models || [];
  const top4 = models.slice(0, 4);
  const topModel = models[0];
  const friedman = res.statistics && res.statistics.f1 && res.statistics.f1.friedman;

  // Build hidden high-res SVGs for visualization export buttons
  const rocModels = models.slice(0, 3);
  const rocExportSvg = EL.charts.multiCurve(
    rocModels.map(m => ({ label: m.model_name, shortLabel: m.model_name, score: m.test_metrics.roc_auc, points: m.roc_curve })),
    { id: 'rep-export-roc-svg', diagonal: true, xLabel: 'False positive rate', width: 520, height: 300 }
  );
  const compExportSvg = EL.charts.comparisonBars(models, 'f1', { id: 'rep-export-comp-svg', width: 760, height: 280 });
  const shapData = res.shap_summaries && res.shap_summaries[topModel.model_id];
  const shapExportSvg = shapData ? EL.charts.shapBeeswarm(shapData, { id: 'rep-export-shap-svg', width: 620 }) : '';

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">Turn experiments into evidence</h2>
        <p class="page-subtitle">Assemble a transparent, reproducible summary of your research results.</p>
      </div>
      <div class="header-actions">
        <button class="btn btn-outline" id="rep-preview-btn">↗ Preview report</button>
        <button class="btn btn-primary" id="rep-pdf-btn">↓ Download report as PDF</button>
      </div>
    </div>

    <div class="grid-1-2">
      <!-- Left Panel: Setup + Visualization Exports + Provenance -->
      <div class="report-left-panel" style="display:flex;flex-direction:column;gap:16px;">
        <div class="card">
          <h3 class="card-title" style="margin-bottom:12px;">Report setup</h3>

          <label class="form-label">Source experiment</label>
          <select id="rep-exp-select" class="form-control" style="margin-bottom:12px;">
            ${completedExps.map(e => `<option value="${EL.fmt.esc(e.id)}" ${e.id === exp.id ? 'selected' : ''}>${EL.fmt.esc(e.id)} · ${EL.fmt.esc(e.dataset_name)}</option>`).join('')}
          </select>

          <label class="form-label">Report title</label>
          <textarea id="rep-title-input" class="form-control" rows="2" style="margin-bottom:12px;resize:vertical;">${EL.fmt.esc(defaultTitle)}</textarea>

          <label class="form-label">Prepared by</label>
          <div style="font-size:13px;font-weight:600;color:#112442;">EnsembleLab Research Team</div>
          <div style="font-size:11.5px;color:#64748B;margin-bottom:14px;">${EL.fmt.esc(teamStr)}</div>

          <label class="form-label">Include in report</label>
          ${[
            ['methodology', 'Methodology summary'],
            ['dataset', 'Dataset characteristics'],
            ['comparison', 'Model comparison tables'],
            ['evaluation', 'Evaluation & statistical test'],
            ['visuals', 'Scientific visualizations'],
            ['reproducibility', 'Reference & reproducibility'],
          ].map(([k, lbl]) => `
            <label class="check-item">
              <input type="checkbox" class="rep-sec-cb" value="${k}" ${reportSections[k] ? 'checked' : ''} />
              <span>${lbl}</span>
            </label>
          `).join('')}
        </div>

        <div class="card">
          <h3 class="card-title" style="margin-bottom:4px;">Visualization exports</h3>
          <p class="card-subtitle" style="margin-bottom:12px;">Publication-ready figures for presentations &amp; academic reports.</p>

          <div style="display:flex;flex-direction:column;gap:8px;margin-bottom:12px;">
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:13px;">
              <span>Performance comparison</span>
              <button class="btn btn-outline btn-sm rep-dl-fig" data-fig="comp">${EL.fmt.esc(reportFormat)} ↓</button>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:13px;">
              <span>ROC curves</span>
              <button class="btn btn-outline btn-sm rep-dl-fig" data-fig="roc">${EL.fmt.esc(reportFormat)} ↓</button>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:13px;">
              <span>SHAP summary plot</span>
              <button class="btn btn-outline btn-sm rep-dl-fig" data-fig="shap" ${shapData ? '' : 'disabled'}>${EL.fmt.esc(reportFormat)} ↓</button>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:13px;">
              <span>Full metrics table (CSV)</span>
              <a class="btn btn-outline btn-sm" href="/api/experiments/${EL.fmt.esc(exp.id)}/export?format=csv">CSV ↓</a>
            </div>
          </div>

          <div style="display:flex;gap:6px;">
            ${['SVG', 'PNG', '300 DPI'].map(fmt => `
              <button class="pill-btn ${reportFormat === fmt ? 'active' : ''}" data-rep-fmt="${fmt}" style="flex:1;">${fmt}</button>
            `).join('')}
          </div>
        </div>

        <div class="card" style="background:#F8FAFC;">
          <h4 style="margin:0 0 6px;font-size:13.5px;color:#112442;">Research provenance</h4>
          <p style="margin:0;font-size:12px;color:#64748B;line-height:1.55;">
            Protocol inspired by Mahajan et al. (2024), <em>Health and Technology</em>. All reported metrics are computed live on your uploaded dataset under a unified leakage-free protocol.
          </p>
        </div>
      </div>

      <!-- Right Panel: Live A4 Document Preview -->
      <div class="a4-frame">
        <div class="a4-toolbar">
          <span>Document preview</span>
          <span>100% · A4</span>
        </div>
        <div class="a4-sheet" id="rep-a4-sheet">
          ${EL.views._renderA4Content(exp, defaultTitle, teamStr, reportSections, top4, topModel, friedman)}
        </div>
      </div>
    </div>

    <!-- Offscreen SVG templates for crisp vector/PNG downloads -->
    <div style="position:absolute;left:-9999px;top:-9999px;visibility:hidden;">
      ${compExportSvg}
      ${rocExportSvg}
      ${shapExportSvg}
    </div>
  `;

  root.querySelector('#rep-exp-select')?.addEventListener('change', async e => {
    await EL.app.selectExperiment(e.target.value);
    EL.state.reportTitle = '';
    EL.views.renderReport(root);
  });

  root.querySelector('#rep-title-input')?.addEventListener('input', e => {
    EL.state.reportTitle = e.target.value;
    const h = root.querySelector('#a4-doc-title');
    if (h) h.textContent = e.target.value;
  });

  root.querySelectorAll('.rep-sec-cb').forEach(cb => {
    cb.addEventListener('change', () => {
      EL.state.reportSections[cb.value] = cb.checked;
      EL.views.renderReport(root);
    });
  });

  root.querySelectorAll('[data-rep-fmt]').forEach(btn => {
    btn.addEventListener('click', () => {
      EL.state.reportFormat = btn.getAttribute('data-rep-fmt');
      EL.views.renderReport(root);
    });
  });

  root.querySelectorAll('.rep-dl-fig').forEach(btn => {
    btn.addEventListener('click', () => {
      const fig = btn.getAttribute('data-fig');
      const map = { comp: 'rep-export-comp-svg', roc: 'rep-export-roc-svg', shap: 'rep-export-shap-svg' };
      EL.ui.downloadSvg(document.getElementById(map[fig]), `${exp.id}_${fig}`, EL.state.reportFormat);
    });
  });

  root.querySelector('#rep-pdf-btn')?.addEventListener('click', () => {
    window.print();
  });

  root.querySelector('#rep-preview-btn')?.addEventListener('click', () => {
    const html = document.getElementById('rep-a4-sheet').innerHTML;
    EL.ui.openModal(`
      <div class="modal-header">
        <span class="badge badge-navy">A4 FULL-SCREEN PREVIEW</span>
        <div class="header-actions">
          <button class="btn btn-primary btn-sm" onclick="window.print()">↓ Print / Save PDF</button>
          <button class="modal-close" onclick="EL.ui.closeModal()">×</button>
        </div>
      </div>
      <div class="a4-sheet" style="box-shadow:none;border:none;padding:12px;">${html}</div>
    `, 'modal-lg');
  });
};

EL.views._renderA4Content = function (exp, title, teamStr, sec, top4, topModel, friedman) {
  const proto = exp.results.protocol;
  const summary = exp.results.summary;
  const models = exp.results.models;
  const topImp = (topModel.feature_importance || []).slice(0, 5);
  const maxImp = Math.max(0.05, ...topImp.map(f => f.importance));

  return `
    <div style="display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:#64748B;margin-bottom:14px;">
      <strong style="color:#112442;font-size:13px;">EnsembleLab</strong>
      <span>RESEARCH REPORT / ${EL.fmt.esc(exp.id.replace('EXP-', ''))}</span>
    </div>

    <h1 id="a4-doc-title" style="margin:0 0 6px;font-size:24px;line-height:1.25;color:#112442;">${EL.fmt.esc(title)}</h1>
    <div style="font-size:13.5px;font-weight:600;color:#0D9488;margin-bottom:8px;">A comparative evaluation · ${EL.fmt.esc(exp.dataset_name)}</div>
    <div style="font-size:12px;color:#64748B;margin-bottom:14px;">EnsembleLab Research Team (${EL.fmt.esc(teamStr)}) &nbsp;|&nbsp; ${EL.fmt.esc(exp.created_short)}</div>

    <div class="info-banner" style="font-size:11.5px;margin-bottom:16px;">
      <span><strong>ACADEMIC RESEARCH REPORT</strong> · For research and educational use only. Not a clinical diagnosis system.</span>
    </div>

    ${sec.methodology ? `
      <div class="a4-section-title">01 Experimental methodology</div>
      <p style="font-size:12.5px;color:#334155;line-height:1.65;margin:0;">
        ${models.length} classifiers spanning Bagging, Boosting, Stacking, and Baselines were benchmarked under a unified protocol using a stratified ${Math.round(proto.train_size * 100)}/${Math.round(proto.test_size * 100)} train/test split (seed ${proto.random_seed}). Median/mode imputation, feature scaling, and one-hot encoding were fitted strictly inside each training fold to eliminate data leakage. ${proto.duplicates_removed > 0 ? `${proto.duplicates_removed} duplicate records were removed prior to splitting. ` : ''}Repeated stratified cross-validation (${proto.cv_folds} folds × ${proto.cv_repeats} repeats = ${proto.total_cv_runs} runs) estimated stability, and final evaluation used ${proto.n_test} untouched held-out test records.
      </p>
    ` : ''}

    ${sec.dataset ? `
      <div class="a4-section-title">02 Dataset characteristics</div>
      <table class="data-table" style="font-size:12px;">
        <thead><tr><th>Dataset</th><th>Records Used</th><th>Features</th><th>Target / Task</th></tr></thead>
        <tbody>
          <tr>
            <td><strong>${EL.fmt.esc(exp.dataset_name)}</strong> · ${EL.fmt.esc(exp.dataset_source || 'Uploaded')}</td>
            <td class="tabular">${EL.fmt.num(proto.n_total_used)} (Train ${proto.n_train} / Test ${proto.n_test})</td>
            <td class="tabular">${exp.dataset_features}</td>
            <td><code>${EL.fmt.esc(exp.dataset_target)}</code> · ${EL.fmt.esc(proto.task_type)}</td>
          </tr>
        </tbody>
      </table>
    ` : ''}

    ${sec.comparison ? `
      <div class="a4-section-title">03 Model comparison</div>
      <table class="data-table" style="font-size:12px;">
        <thead>
          <tr><th>Model</th><th>Family</th><th>ACC</th><th>PREC</th><th>RECALL</th><th>F1</th><th>ROC-AUC</th><th>AUPRC</th><th>RPI</th></tr>
        </thead>
        <tbody>
          ${top4.map(m => `
            <tr>
              <td><strong>${EL.fmt.esc(m.model_name)}</strong></td>
              <td>${EL.fmt.esc(m.family)}</td>
              <td class="tabular">${EL.fmt.pct(m.test_metrics.accuracy)}</td>
              <td class="tabular">${EL.fmt.pct(m.test_metrics.precision)}</td>
              <td class="tabular">${EL.fmt.pct(m.test_metrics.recall)}</td>
              <td class="tabular"><strong>${EL.fmt.pct(m.test_metrics.f1)}</strong></td>
              <td class="tabular">${EL.fmt.dec(m.test_metrics.roc_auc, 3)}</td>
              <td class="tabular">${EL.fmt.dec(m.test_metrics.auprc, 3)}</td>
              <td class="tabular">${EL.fmt.dec(m.rpi_score, 3)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
      <div style="font-size:11px;color:#64748B;margin-top:6px;">Top ${top4.length} of ${models.length} benchmarked models shown. Full table exportable via CSV.</div>
    ` : ''}

    ${sec.evaluation ? `
      <div class="a4-section-title">04 Evaluation &amp; interpretation</div>
      <p style="font-size:12.5px;color:#334155;line-height:1.65;margin:0 0 12px;">
        <strong>${EL.fmt.esc(summary.best_model_name)}</strong> (${EL.fmt.esc(summary.best_model_family)}) achieved the highest held-out F1-score (${EL.fmt.pct(summary.best_f1)}) with a repeated CV F1 of ${EL.fmt.pct(topModel.cv_metrics.f1.mean)} ± ${(topModel.cv_metrics.f1.std * 100).toFixed(1)}%. <strong>${EL.fmt.esc(summary.best_roc_model_name)}</strong> ranked highest for ROC-AUC (${EL.fmt.dec(summary.best_roc_auc, 3)}). ${friedman ? EL.fmt.esc(friedman.verdict) : ''}
      </p>
    ` : ''}

    ${sec.visuals ? `
      <div class="grid-2" style="margin-top:10px;margin-bottom:8px;">
        <div>
          <div style="font-size:12px;font-weight:700;color:#112442;margin-bottom:8px;">F1-score by top models</div>
          <div class="hbar-list" style="gap:7px;">
            ${top4.map((m, i) => `
              <div class="hbar-row" style="grid-template-columns:115px 1fr 46px;font-size:11.5px;">
                <span class="hbar-label">${EL.fmt.esc(m.model_name)}</span>
                <div class="hbar-track"><div class="hbar-fill" style="width:${(m.test_metrics.f1 * 100).toFixed(1)}%;background:${i === 0 ? '#0D9488' : '#112442'};"></div></div>
                <span class="hbar-val">${EL.fmt.pct(m.test_metrics.f1)}</span>
              </div>
            `).join('')}
          </div>
        </div>
        <div>
          <div style="font-size:12px;font-weight:700;color:#112442;margin-bottom:8px;">Top feature importance (${EL.fmt.esc(topModel.model_name)})</div>
          <div class="hbar-list" style="gap:7px;">
            ${topImp.map((f, i) => `
              <div class="hbar-row" style="grid-template-columns:105px 1fr 42px;font-size:11.5px;">
                <span class="hbar-label">${EL.fmt.esc(f.feature)}</span>
                <div class="hbar-track"><div class="hbar-fill" style="width:${((f.importance / maxImp) * 100).toFixed(1)}%;background:${i < 2 ? '#0D9488' : '#112442'};"></div></div>
                <span class="hbar-val">${f.importance.toFixed(2)}</span>
              </div>
            `).join('')}
          </div>
        </div>
      </div>
    ` : ''}

    ${sec.reproducibility ? `
      <div class="a4-section-title">05 Research reference</div>
      <p style="font-size:11.5px;color:#475569;line-height:1.55;margin:0;">
        Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., &amp; Gide, E. (2024). "A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets." <em>Health and Technology</em>, doi:10.1007/s12553-024-00835-w. Reproducibility seed: ${proto.random_seed}.
      </p>
    ` : ''}

    <div style="display:flex;justify-content:space-between;margin-top:22px;padding-top:10px;border-top:1px solid #E2E8F0;font-size:11px;color:#94A3B8;">
      <span>EnsembleLab · Academic research workspace</span>
      <span>Page 1 / Live A4 Report</span>
    </div>
  `;
};
