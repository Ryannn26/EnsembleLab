/* Screen 1: Overview (Research Dashboard)
   Screen 2: Datasets (Dataset Management)
   Modals: Upload Dataset Modal, Dataset Profile Modal, Settings Modal */

window.EL = window.EL || {};
EL.views = EL.views || {};

/* =========================================================================
   SCREEN 1: OVERVIEW — Research Dashboard
   ========================================================================= */
EL.views.renderOverview = function (root) {
  const { datasets, experiments, algorithms, metrics, activeExperimentDetail } = EL.state;
  const completedExps = experiments.filter(e => e.status === 'Completed');
  const uniqueCategories = new Set(datasets.map(d => d.category)).size;

  // Group algorithms by family for donut chart
  const bagCount = algorithms.filter(a => a.family === 'Bagging').length;
  const boostCount = algorithms.filter(a => a.family === 'Boosting').length;
  const stackCount = algorithms.filter(a => a.family === 'Stacking').length;
  const baseCount = algorithms.filter(a => a.family === 'Baseline').length;

  // Dataset distribution by category
  const catOrder = ['Heart', 'Liver', 'Diabetes', 'Kidney', 'Skin Cancer', 'Other'];
  const catColors = ['#112442', '#0D9488', '#112442', '#0D9488', '#5B8EC9', '#94A3B8'];
  const catCounts = catOrder.map((c, idx) => ({
    label: c,
    count: datasets.filter(d => d.category === c).length,
    color: catColors[idx],
  }));
  const maxCat = Math.max(1, ...catCounts.map(c => c.count));

  // Pick experiment for Model Performance Overview chart
  const expForChart = (activeExperimentDetail && activeExperimentDetail.status === 'Completed')
    ? activeExperimentDetail
    : null;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">Research at a glance</h2>
        <p class="page-subtitle">Reproduce, evaluate, and compare ensemble learning for disease prediction.</p>
      </div>
      <div class="header-actions">
        <button class="btn btn-outline" id="ov-btn-upload">+ Upload Dataset</button>
        <button class="btn btn-outline" data-go="report">↗ Research report</button>
        <button class="btn btn-primary" data-go="training">+ New experiment</button>
      </div>
    </div>

    <div class="info-banner">
      <span class="banner-tag">ACADEMIC WORKSPACE</span>
      <span>Live leakage-free benchmark · Inspired by Mahajan et al. (2024) · Research &amp; education only — not for clinical diagnosis</span>
    </div>

    ${datasets.length === 0 ? `
      <div class="empty-card">
        <div class="empty-icon">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        </div>
        <h3 class="empty-title">Start by uploading your first medical dataset</h3>
        <p class="empty-desc">
          EnsembleLab does not hardcode datasets. Click <strong>+ Upload Dataset</strong> to add any CSV, UCI <code>.data</code>, Weka <code>.arff</code>, or <code>.zip</code> dataset archive — the platform will audit data quality, detect leakage &amp; missingness, and benchmark Bagging, Boosting, Stacking, and Baselines under one fair protocol.
        </p>
        <button class="btn btn-primary" id="ov-empty-upload">+ Upload Dataset</button>
      </div>
    ` : ''}

    <!-- 4 KPI Cards -->
    <div class="grid-4">
      <div class="kpi-card">
        <div class="kpi-value tabular">${datasets.length}</div>
        <div class="kpi-label">Medical Datasets</div>
        <div class="kpi-sub">${datasets.length ? 'Uploaded in workspace' : 'Click + Upload Dataset to add'}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value tabular">${algorithms.length}</div>
        <div class="kpi-label">Ensemble &amp; Baseline Models</div>
        <div class="kpi-sub">Bagging · Boosting · Stacking · Baselines</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value tabular">${uniqueCategories}</div>
        <div class="kpi-label">Disease Categories</div>
        <div class="kpi-sub">Multi-dataset research coverage</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-value tabular">${metrics.length}</div>
        <div class="kpi-label">Evaluation Metrics</div>
        <div class="kpi-sub">Accuracy, Prec, Recall, F1, AUC, AUPRC</div>
      </div>
    </div>

    <!-- Row 2: Model Performance Overview + Algorithm Distribution -->
    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Model performance overview</h3>
            <p class="card-subtitle">
              ${expForChart
                ? `Held-out test set · ${Math.round(expForChart.results.protocol.train_size * 100)}/${Math.round(expForChart.results.protocol.test_size * 100)} split · ${expForChart.id}`
                : 'Run an experiment on an uploaded dataset to populate live test scores'}
            </p>
          </div>
          ${completedExps.length ? `
            <select class="select-pill" id="ov-exp-select">
              ${completedExps.map(e => `<option value="${EL.fmt.esc(e.id)}" ${expForChart && expForChart.id === e.id ? 'selected' : ''}>${EL.fmt.esc(e.dataset_name)} (${EL.fmt.esc(e.id)})</option>`).join('')}
            </select>
          ` : ''}
        </div>
        <div id="ov-perf-chart">
          ${expForChart
            ? EL.charts.groupedBar(expForChart.results.models)
            : `<div style="padding:52px 20px;text-align:center;color:#64748B;font-size:13.5px;">
                 No completed experiments yet. ${datasets.length ? `<button class="link-action" data-go="training">Configure &amp; run your first benchmark →</button>` : 'Upload a dataset first to start benchmarking.'}
               </div>`}
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Algorithm distribution</h3>
            <p class="card-subtitle">${algorithms.length} algorithms across 4 families</p>
          </div>
        </div>
        ${EL.charts.donut([
          { label: 'Bagging', value: bagCount, color: '#112442' },
          { label: 'Boosting', value: boostCount, color: '#0D9488' },
          { label: 'Stacking', value: stackCount, color: '#5B8EC9' },
          { label: 'Baselines', value: baseCount, color: '#94A3B8' },
        ], String(algorithms.length), 'algorithms')}
      </div>
    </div>

    <!-- Row 3: Dataset Distribution + Reproducible by Design -->
    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Dataset distribution</h3>
          </div>
          <span class="cell-muted" style="font-size:12.5px;">${datasets.length} dataset${datasets.length === 1 ? '' : 's'} total</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:16px;padding-top:4px;">
          ${catCounts.filter(c => c.label !== 'Other' || c.count > 0).map(c => `
            <div>
              <div style="font-size:12.5px;color:#475569;margin-bottom:8px;">${EL.fmt.esc(c.label)}</div>
              <div style="display:flex;align-items:center;gap:8px;">
                <div style="flex:1;height:7px;background:#F1F5F9;border-radius:999px;overflow:hidden;">
                  <div style="width:${c.count ? Math.max(15, (c.count / maxCat) * 100) : 0}%;height:100%;background:${c.color};border-radius:999px;"></div>
                </div>
                <strong class="tabular" style="font-size:13px;color:#112442;">${c.count}</strong>
              </div>
            </div>
          `).join('')}
        </div>
      </div>

      <div class="card">
        <div class="card-header" style="margin-bottom:8px;">
          <h3 class="card-title">Reproducible by design</h3>
        </div>
        <div style="font-size:12.5px;color:#64748B;line-height:1.7;margin-bottom:10px;">
          Stratified split · Repeated ${EL.state.settings.default_cv_folds}-fold CV · Seed ${EL.state.settings.default_seed}<br/>
          Imputation, scaling &amp; GridSearchCV on training folds only
        </div>
        <span class="badge badge-teal">Leakage-aware evaluation</span>
      </div>
    </div>

    <!-- Row 4: Recent Experiments -->
    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">Recent experiments</h3>
        </div>
        <button class="btn btn-outline btn-sm" data-go="history">View all history →</button>
      </div>
      ${experiments.length ? `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Experiment ID</th>
                <th>Dataset</th>
                <th>Best Algorithm</th>
                <th>Accuracy</th>
                <th>F1-Score</th>
                <th>Execution Date</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              ${experiments.slice(0, 5).map(e => `
                <tr class="clickable-exp-row" data-exp-id="${EL.fmt.esc(e.id)}" style="cursor:pointer;">
                  <td><strong style="color:#112442;">${EL.fmt.esc(e.id)}</strong></td>
                  <td>${EL.fmt.esc(e.dataset_name)}</td>
                  <td>${EL.fmt.esc(e.best_model_name || '—')}</td>
                  <td class="tabular">${EL.fmt.pct(e.best_accuracy)}</td>
                  <td class="tabular"><strong>${EL.fmt.pct(e.best_f1)}</strong></td>
                  <td class="cell-muted">${EL.fmt.esc(e.created_short || '—')}</td>
                  <td>${EL.fmt.statusBadge(e.status)}</td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      ` : `
        <div style="padding:26px;text-align:center;color:#64748B;font-size:13px;">
          No experiments recorded yet. Run a benchmark from <strong>Model Training</strong> to see your experiment log here.
        </div>
      `}
    </div>
  `;

  EL.charts.bindTooltips(root);

  const openUp = () => EL.views.openUploadDatasetModal();
  root.querySelector('#ov-btn-upload')?.addEventListener('click', openUp);
  root.querySelector('#ov-empty-upload')?.addEventListener('click', openUp);
  root.querySelectorAll('[data-go]').forEach(btn => {
    btn.addEventListener('click', () => EL.app.navigate(btn.getAttribute('data-go')));
  });
  root.querySelector('#ov-exp-select')?.addEventListener('change', async e => {
    await EL.app.selectExperiment(e.target.value);
    EL.views.renderOverview(root);
  });
  root.querySelectorAll('.clickable-exp-row').forEach(tr => {
    tr.addEventListener('click', async () => {
      await EL.app.selectExperiment(tr.getAttribute('data-exp-id'));
      EL.app.navigate('comparison');
    });
  });
};


/* =========================================================================
   SCREEN 2: DATASETS — Dataset Management
   ========================================================================= */
EL.views.renderDatasets = function (root) {
  const { datasets, datasetCategoryFilter, datasetSearch, activeDatasetDetail } = EL.state;
  const catList = ['All', 'Heart', 'Liver', 'Diabetes', 'Kidney', 'Skin Cancer', 'Other'];

  const filtered = datasets.filter(d => {
    const matchCat = datasetCategoryFilter === 'All' || d.category === datasetCategoryFilter;
    const q = (datasetSearch || '').trim().toLowerCase();
    const matchQ = !q || d.name.toLowerCase().includes(q) || d.source.toLowerCase().includes(q) || d.category.toLowerCase().includes(q) || d.target_column.toLowerCase().includes(q);
    return matchCat && matchQ;
  });

  const detail = activeDatasetDetail;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">Your research, grounded in data</h2>
        <p class="page-subtitle">Upload, inspect, and audit medical datasets across disease categories before training.</p>
      </div>
      <div class="header-actions">
        <button class="btn btn-primary" id="ds-btn-upload">+ Upload Dataset</button>
      </div>
    </div>

    <!-- Search & Category Filter Bar -->
    <div class="filter-strip">
      <div class="filter-group" style="flex:1;">
        <input type="text" id="ds-search-input" class="input-pill" style="min-width:250px;"
               placeholder="Search datasets by name, source, or target..." value="${EL.fmt.esc(datasetSearch)}" />
        ${catList.map(cat => {
          const cnt = cat === 'All' ? datasets.length : datasets.filter(d => d.category === cat).length;
          if (cat === 'Other' && cnt === 0) return '';
          const label = cat === 'All' ? `All datasets ${cnt}` : `${cat} ${cnt}`;
          return `<button class="pill-btn ${datasetCategoryFilter === cat ? 'active' : ''}" data-cat="${EL.fmt.esc(cat)}">${EL.fmt.esc(label)}</button>`;
        }).join('')}
      </div>
    </div>

    <!-- Dataset Catalog Table -->
    <div class="card" style="margin-bottom:18px;">
      <div class="card-header">
        <div>
          <h3 class="card-title">Dataset catalog</h3>
        </div>
        <div class="filter-group">
          <span class="badge badge-teal">${datasets.length} available</span>
          <span class="cell-muted" style="font-size:12px;">Uploaded workspace files</span>
        </div>
      </div>

      ${filtered.length === 0 ? `
        <div style="padding:36px 20px;text-align:center;">
          <p style="margin:0 0 14px;color:#64748B;">
            ${datasets.length === 0
              ? 'No datasets uploaded yet. Click <strong>+ Upload Dataset</strong> to add CSV, UCI <code>.data</code>, Weka <code>.arff</code>, or <code>.zip</code> medical datasets.'
              : 'No uploaded datasets match your current search or category filter.'}
          </p>
          ${datasets.length === 0 ? '<button class="btn btn-primary" id="ds-empty-upload">+ Upload Dataset</button>' : ''}
        </div>
      ` : `
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Dataset Name</th>
                <th>Category</th>
                <th>Records</th>
                <th>Features</th>
                <th>Target Variable</th>
                <th>Missing</th>
                <th>Duplicates</th>
                <th>Source</th>
                <th>Status</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              ${filtered.map(d => `
                <tr class="ds-catalog-row ${detail && detail.id === d.id ? 'row-selected' : ''}" data-ds-id="${EL.fmt.esc(d.id)}" style="cursor:pointer;">
                  <td><strong>${EL.fmt.esc(d.name)}</strong></td>
                  <td>${EL.fmt.esc(d.category)}</td>
                  <td class="tabular">${EL.fmt.num(d.records)}</td>
                  <td class="tabular">${d.features}</td>
                  <td><code>${EL.fmt.esc(d.target_column)}</code></td>
                  <td class="tabular">${d.rows_missing_pct}%</td>
                  <td class="tabular">${d.duplicate_rows > 0 ? `<span style="color:#B45309;font-weight:600;">${d.duplicate_rows}</span>` : '0'}</td>
                  <td>${EL.fmt.esc(d.source)}</td>
                  <td><span style="color:#0F766E;font-weight:600;">Available</span></td>
                  <td>
                    <button class="link-action ds-profile-btn" data-profile-id="${EL.fmt.esc(d.id)}" title="Quick profile">Profile</button>
                  </td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      `}
    </div>

    <!-- Selected Dataset Detail Card (Matches Figma Screen 2 Bottom) -->
    ${detail ? EL.views._renderDatasetDetailCard(detail) : ''}
  `;

  root.querySelector('#ds-btn-upload')?.addEventListener('click', () => EL.views.openUploadDatasetModal());
  root.querySelector('#ds-empty-upload')?.addEventListener('click', () => EL.views.openUploadDatasetModal());

  root.querySelector('#ds-search-input')?.addEventListener('input', e => {
    EL.state.datasetSearch = e.target.value;
    EL.views.renderDatasets(root);
    const inp = root.querySelector('#ds-search-input');
    if (inp) { inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length); }
  });

  root.querySelectorAll('[data-cat]').forEach(btn => {
    btn.addEventListener('click', () => {
      EL.state.datasetCategoryFilter = btn.getAttribute('data-cat');
      EL.views.renderDatasets(root);
    });
  });

  root.querySelectorAll('.ds-catalog-row').forEach(tr => {
    tr.addEventListener('click', async e => {
      if (e.target.closest('.ds-profile-btn')) return;
      await EL.app.selectDataset(tr.getAttribute('data-ds-id'));
      EL.views.renderDatasets(root);
    });
  });

  root.querySelectorAll('.ds-profile-btn').forEach(btn => {
    btn.addEventListener('click', async e => {
      e.stopPropagation();
      const id = btn.getAttribute('data-profile-id');
      const full = await EL.api.getDataset(id);
      EL.views.openDatasetProfileModal(full);
    });
  });

  root.querySelector('#ds-use-in-exp')?.addEventListener('click', () => {
    EL.app.navigate('training');
  });

  root.querySelector('#ds-delete-btn')?.addEventListener('click', async () => {
    if (!detail) return;
    if (!confirm(`Delete dataset "${detail.name}" from this workspace?`)) return;
    try {
      await EL.api.deleteDataset(detail.id);
      EL.ui.toast(`Removed dataset "${detail.name}".`, 'success');
      await EL.app.refreshBootstrap();
      EL.views.renderDatasets(root);
    } catch (err) {
      EL.ui.toast(err.message, 'error');
    }
  });
};

EL.views._renderDatasetDetailCard = function (d) {
  const barColors = ['#112442', '#0D9488', '#5B8EC9', '#94A3B8', '#F59E0B', '#DC2626'];
  return `
    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title" style="font-size:19px;">${EL.fmt.esc(d.name)}</h3>
          <p class="card-subtitle">${EL.fmt.esc(d.source)} · ${EL.fmt.esc(d.task_type)} · Selected dataset</p>
        </div>
        <div class="header-actions">
          <span class="badge badge-teal">Available</span>
          <button class="btn btn-danger-outline btn-sm" id="ds-delete-btn">Delete</button>
          <button class="btn btn-primary" id="ds-use-in-exp">Use in experiment →</button>
        </div>
      </div>

      <p style="font-size:13.5px;color:#475569;margin:0 0 18px;">${EL.fmt.esc(d.description)}</p>

      <!-- 4 Summary Metrics -->
      <div class="grid-4" style="margin-bottom:20px;">
        <div style="padding:12px 14px;background:#F8FAFC;border-radius:10px;border:1px solid #E2E8F0;">
          <div style="font-size:21px;font-weight:700;color:#112442;" class="tabular">${EL.fmt.num(d.records)}</div>
          <div style="font-size:12px;color:#64748B;">Records (${d.duplicate_rows} duplicates)</div>
        </div>
        <div style="padding:12px 14px;background:#F8FAFC;border-radius:10px;border:1px solid #E2E8F0;">
          <div style="font-size:21px;font-weight:700;color:#112442;" class="tabular">${d.features}</div>
          <div style="font-size:12px;color:#64748B;">Input features (${d.numeric_features} num · ${d.categorical_features} cat)</div>
        </div>
        <div style="padding:12px 14px;background:#F8FAFC;border-radius:10px;border:1px solid #E2E8F0;">
          <div style="font-size:21px;font-weight:700;color:#112442;" class="tabular">${d.rows_missing_pct}%</div>
          <div style="font-size:12px;color:#64748B;">Rows with missing data (${EL.fmt.num(d.missing_cells)} cells)</div>
        </div>
        <div style="padding:12px 14px;background:#F8FAFC;border-radius:10px;border:1px solid #E2E8F0;">
          <div style="font-size:21px;font-weight:700;color:${d.is_imbalanced ? '#B45309' : '#0F766E'};" class="tabular">${EL.fmt.esc(d.balance_summary)}</div>
          <div style="font-size:12px;color:#64748B;">${EL.fmt.esc(d.balance_label)} ${d.is_imbalanced ? '· Imbalanced' : '· Balanced'}</div>
        </div>
      </div>

      <!-- Column Info + Class Distribution / Audit -->
      <div class="grid-2-1" style="margin-bottom:20px;">
        <div>
          <h4 style="margin:0 0 10px;font-size:14px;color:#112442;">Column information</h4>
          <div class="table-wrap" style="max-height:330px;overflow-y:auto;border:1px solid #E2E8F0;border-radius:10px;">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Role / Type</th>
                  <th>Unique</th>
                  <th>Missing</th>
                  <th>Outliers (IQR)</th>
                </tr>
              </thead>
              <tbody>
                ${d.columns_info.map(c => `
                  <tr>
                    <td><code><strong>${EL.fmt.esc(c.name)}</strong></code></td>
                    <td>${c.role === 'Target' ? '<span class="badge badge-teal">Target</span>' : `<span class="badge badge-slate">${EL.fmt.esc(c.dtype)}</span>`}</td>
                    <td class="tabular">${EL.fmt.num(c.unique)}</td>
                    <td class="tabular">${c.missing_count > 0 ? `<span style="color:#DC2626;font-weight:600;">${c.missing_count} (${c.missing_pct}%)</span>` : '0'}</td>
                    <td class="tabular">${c.outlier_count > 0 ? EL.fmt.num(c.outlier_count) : '—'}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px;">
          <div style="border:1px solid #E2E8F0;border-radius:10px;padding:15px;">
            <div style="font-weight:700;color:#112442;font-size:14px;">Class distribution</div>
            <div style="font-size:12px;color:#64748B;margin-top:2px;">Full dataset · n = ${EL.fmt.num(d.records)} · Target: <code>${EL.fmt.esc(d.target_column)}</code></div>
            <div class="stacked-bar">
              ${d.class_distribution.map((c, idx) => `<div style="width:${c.pct}%;background:${barColors[idx % barColors.length]};" title="${EL.fmt.esc(c.label)}: ${c.count} (${c.pct}%)"></div>`).join('')}
            </div>
            <div style="display:flex;flex-direction:column;gap:5px;font-size:12.5px;">
              ${d.class_distribution.slice(0, 6).map((c, idx) => `
                <div style="display:flex;justify-content:space-between;">
                  <span style="display:inline-flex;align-items:center;gap:6px;">
                    <span style="width:9px;height:9px;border-radius:2px;background:${barColors[idx % barColors.length]};"></span>
                    ${EL.fmt.esc(c.label)}
                  </span>
                  <strong class="tabular">${EL.fmt.num(c.count)} · ${c.pct}%</strong>
                </div>
              `).join('')}
            </div>
          </div>

          <div style="background:#F0F7FA;border:1px solid #DBEAF0;border-radius:10px;padding:14px;">
            <div style="font-weight:700;color:#112442;font-size:13.5px;margin-bottom:7px;">Before you train (Data Audit)</div>
            <ul style="margin:0;padding-left:17px;font-size:12.5px;color:#334155;display:flex;flex-direction:column;gap:5px;">
              ${d.recommendations.map(r => `<li>${EL.fmt.esc(r)}</li>`).join('')}
            </ul>
          </div>

          ${d.top_correlations && d.top_correlations.length ? `
            <div style="border:1px solid #E2E8F0;border-radius:10px;padding:14px;">
              <div style="font-weight:700;color:#112442;font-size:13.5px;margin-bottom:8px;">Top correlations with target</div>
              <div class="hbar-list" style="gap:7px;">
                ${d.top_correlations.slice(0, 5).map(c => `
                  <div class="hbar-row" style="grid-template-columns:110px 1fr 48px;">
                    <span class="hbar-label">${EL.fmt.esc(c.feature)}</span>
                    <div class="hbar-track"><div class="hbar-fill" style="width:${Math.min(100, c.abs_corr * 100)}%;background:${c.correlation >= 0 ? '#0D9488' : '#5B8EC9'};"></div></div>
                    <span class="hbar-val">${c.correlation >= 0 ? '+' : ''}${c.correlation.toFixed(2)}</span>
                  </div>
                `).join('')}
              </div>
            </div>
          ` : ''}
        </div>
      </div>

      <!-- Data Preview (First 10 rows) -->
      <div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <h4 style="margin:0;font-size:14px;color:#112442;">Data preview</h4>
          <span class="cell-muted" style="font-size:12px;">First ${d.preview_rows.length} rows · ${d.features} input features + target</span>
        </div>
        <div class="table-wrap" style="border:1px solid #E2E8F0;border-radius:10px;">
          <table class="data-table">
            <thead>
              <tr>
                ${d.preview_columns.map(c => `<th>${EL.fmt.esc(c)}${c === d.target_column ? ' ★' : ''}</th>`).join('')}
              </tr>
            </thead>
            <tbody>
              ${d.preview_rows.map(row => `
                <tr>
                  ${d.preview_columns.map(c => `<td class="tabular">${row[c] === null || row[c] === undefined ? '<span class="cell-muted">NaN</span>' : EL.fmt.esc(row[c])}</td>`).join('')}
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
};


/* =========================================================================
   MODAL: UPLOAD DATASET (+ Upload Dataset button)
   ========================================================================= */
EL.views.openUploadDatasetModal = function () {
  let selectedFile = null;
  let previewData = null;

  const renderModal = () => {
    EL.ui.openModal(`
      <div class="modal-header">
        <div>
          <div style="font-size:11px;font-weight:700;letter-spacing:0.06em;color:#0F766E;text-transform:uppercase;">Add Data to Workspace</div>
          <h3 style="margin:3px 0 0;font-size:19px;color:#112442;">Upload Medical Dataset</h3>
        </div>
        <button class="modal-close" id="up-close" aria-label="Close">×</button>
      </div>

      <div class="dropzone" id="up-dropzone">
        <input type="file" id="up-file-input" class="hidden" accept=".csv,.tsv,.data,.arff,.txt,.zip" />
        <div style="color:#0D9488;margin-bottom:8px;">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        </div>
        <div style="font-weight:600;color:#112442;margin-bottom:3px;">
          ${selectedFile ? `Selected: ${EL.fmt.esc(selectedFile.name)}` : 'Click to choose a file or drag & drop here'}
        </div>
        <div style="font-size:12px;color:#64748B;">
          Supports <strong>.csv</strong>, UCI <strong>.data</strong>, Weka <strong>.arff</strong>, and <strong>.zip</strong> archives (auto-detects headers, delimiters &amp; missing tokens)
        </div>
      </div>

      <div id="up-preview-section" style="margin-top:16px;">
        ${previewData ? EL.views._renderUploadPreviewForm(previewData) : ''}
      </div>
    `, previewData ? 'modal-lg' : '');

    document.getElementById('up-close')?.addEventListener('click', () => EL.ui.closeModal());

    const dz = document.getElementById('up-dropzone');
    const fileInp = document.getElementById('up-file-input');

    dz.addEventListener('click', () => fileInp.click());
    dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', e => {
      e.preventDefault();
      dz.classList.remove('dragover');
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFileSelected(e.dataTransfer.files[0]);
      }
    });
    fileInp.addEventListener('change', e => {
      if (e.target.files && e.target.files[0]) {
        handleFileSelected(e.target.files[0]);
      }
    });

    if (previewData) bindPreviewFormEvents();
  };

  const handleFileSelected = async (file, zipMember = '', hasHeader = 'auto') => {
    selectedFile = file;
    const sec = document.getElementById('up-preview-section');
    if (sec) sec.innerHTML = '<div style="padding:20px;text-align:center;color:#64748B;">Analyzing file structure, columns &amp; data quality...</div>';
    try {
      const fd = new FormData();
      fd.append('file', file);
      if (zipMember) fd.append('zip_member', zipMember);
      fd.append('has_header', hasHeader);
      previewData = await EL.api.previewDataset(fd);
      renderModal();
    } catch (err) {
      EL.ui.toast(err.message, 'error');
      if (sec) sec.innerHTML = `<div class="badge badge-red" style="padding:8px 12px;">${EL.fmt.esc(err.message)}</div>`;
    }
  };

  const bindPreviewFormEvents = () => {
    const zipSel = document.getElementById('up-zip-member');
    const hdrSel = document.getElementById('up-has-header');
    if (zipSel) {
      zipSel.addEventListener('change', () => handleFileSelected(selectedFile, zipSel.value, hdrSel ? hdrSel.value : 'auto'));
    }
    if (hdrSel) {
      hdrSel.addEventListener('change', () => handleFileSelected(selectedFile, zipSel ? zipSel.value : '', hdrSel.value));
    }

    document.getElementById('up-confirm-btn')?.addEventListener('click', async () => {
      const btn = document.getElementById('up-confirm-btn');
      btn.disabled = true;
      btn.textContent = 'Saving & profiling dataset...';
      try {
        const dropCols = Array.from(document.querySelectorAll('.up-drop-col:checked')).map(cb => cb.value);
        const fd = new FormData();
        fd.append('file', selectedFile);
        fd.append('name', document.getElementById('up-name').value.trim());
        fd.append('category', document.getElementById('up-category').value);
        fd.append('source', document.getElementById('up-source').value);
        fd.append('target_column', document.getElementById('up-target').value);
        fd.append('binarize_target', document.getElementById('up-binarize')?.checked ? 'true' : 'false');
        fd.append('drop_columns', JSON.stringify(dropCols));
        if (zipSel) fd.append('zip_member', zipSel.value);
        if (hdrSel) fd.append('has_header', hdrSel.value);

        const created = await EL.api.uploadDataset(fd);
        EL.ui.closeModal();
        EL.ui.toast(`Dataset "${created.name}" uploaded (${created.records.toLocaleString()} records).`, 'success');
        await EL.app.refreshBootstrap();
        await EL.app.selectDataset(created.id);
        EL.app.renderCurrentView();
      } catch (err) {
        EL.ui.toast(err.message, 'error');
        btn.disabled = false;
        btn.textContent = 'Add Dataset to Workspace';
      }
    });
  };

  renderModal();
};

EL.views._renderUploadPreviewForm = function (p) {
  const zipEntries = p.parse_info?.zip_entries || [];
  const leakageCols = p.leakage_warnings || [];
  const zeroCols = p.zero_missing_warnings || [];

  return `
    <div class="info-banner" style="margin-bottom:14px;">
      <span class="badge badge-teal">${EL.fmt.esc(p.parse_info.format)}</span>
      <span>
        Detected <strong>${EL.fmt.num(p.records)}</strong> rows × <strong>${p.total_columns}</strong> columns ·
        Missing cells: <strong>${EL.fmt.num(p.missing_cells)}</strong> ·
        Duplicates: <strong>${EL.fmt.num(p.duplicate_rows)}</strong>
      </span>
    </div>

    ${zipEntries.length > 1 ? `
      <div style="margin-bottom:12px;">
        <label class="form-label">File inside ZIP archive</label>
        <select id="up-zip-member" class="form-control">
          ${zipEntries.map(e => `<option value="${EL.fmt.esc(e.path)}" ${e.name === p.parse_info.source_file ? 'selected' : ''}>${EL.fmt.esc(e.path)} (${(e.size_bytes / 1024).toFixed(1)} KB)</option>`).join('')}
        </select>
      </div>
    ` : ''}

    <div class="form-row-3">
      <div>
        <label class="form-label">Dataset Name</label>
        <input id="up-name" class="form-control" value="${EL.fmt.esc(p.suggested_name)}" />
      </div>
      <div>
        <label class="form-label">Disease Category</label>
        <select id="up-category" class="form-control">
          ${EL.state.categories.map(c => `<option value="${EL.fmt.esc(c)}" ${c === p.suggested_category ? 'selected' : ''}>${EL.fmt.esc(c)}</option>`).join('')}
        </select>
      </div>
      <div>
        <label class="form-label">Source Repository</label>
        <select id="up-source" class="form-control">
          <option value="UCI">UCI</option>
          <option value="Kaggle">Kaggle</option>
          <option value="Clinical / Custom">Clinical / Custom</option>
        </select>
      </div>
    </div>

    <div class="form-row-3">
      <div>
        <label class="form-label">Target Variable (Label to predict)</label>
        <select id="up-target" class="form-control">
          ${p.columns.map(c => `<option value="${EL.fmt.esc(c)}" ${c === p.suggested_target ? 'selected' : ''}>${EL.fmt.esc(c)}</option>`).join('')}
        </select>
      </div>
      <div>
        <label class="form-label">Header Row Detection</label>
        <select id="up-has-header" class="form-control">
          <option value="auto" selected>Auto (${p.parse_info.header_detected ? 'Header detected' : 'Headerless file'})</option>
          <option value="yes">First row is header</option>
          <option value="no">No header row</option>
        </select>
      </div>
      <div style="display:flex;align-items:flex-end;padding-bottom:6px;">
        <label class="check-item">
          <input type="checkbox" id="up-binarize" ${p.can_binarize && p.suggested_category === 'Heart' ? 'checked' : ''} />
          <span>Binarize target (&gt; 0 → Positive)</span>
        </label>
      </div>
    </div>

    ${leakageCols.length ? `
      <div style="background:#FEF3C7;border:1px solid #FDE68A;border-radius:8px;padding:11px 13px;margin-bottom:12px;">
        <div style="font-size:12px;font-weight:700;color:#92400E;margin-bottom:5px;">Potential ID / Data-Leakage Columns Detected — Check to exclude:</div>
        <div style="display:flex;flex-wrap:wrap;gap:12px;">
          ${leakageCols.map(w => `
            <label class="check-item" style="font-size:12.5px;">
              <input type="checkbox" class="up-drop-col" value="${EL.fmt.esc(w.column)}" ${w.severity === 'high' && !w.column.toLowerCase().includes('time') ? 'checked' : ''} />
              <span><code>${EL.fmt.esc(w.column)}</code> <span style="color:#78350F;">(${EL.fmt.esc(w.reason)})</span></span>
            </label>
          `).join('')}
        </div>
      </div>
    ` : ''}

    ${zeroCols.length ? `
      <div style="background:#F0F7FA;border:1px solid #DBEAF0;border-radius:8px;padding:9px 12px;margin-bottom:12px;font-size:12px;color:#334155;">
        <strong>Note:</strong> Zero-coded clinical values found in ${zeroCols.map(z => `<code>${EL.fmt.esc(z.column)}</code> (${z.zero_pct}%)`).join(', ')}. You can enable zero-to-NaN imputation during Model Training.
      </div>
    ` : ''}

    <div style="margin-bottom:14px;">
      <div style="font-size:12px;font-weight:600;color:#475569;margin-bottom:6px;">Preview (first ${p.preview_rows.length} rows)</div>
      <div class="table-wrap" style="max-height:190px;border:1px solid #E2E8F0;border-radius:8px;">
        <table class="data-table">
          <thead>
            <tr>${p.columns.slice(0, 12).map(c => `<th>${EL.fmt.esc(c)}</th>`).join('')}${p.columns.length > 12 ? `<th>+${p.columns.length - 12} more</th>` : ''}</tr>
          </thead>
          <tbody>
            ${p.preview_rows.slice(0, 5).map(r => `
              <tr>
                ${p.columns.slice(0, 12).map(c => `<td class="tabular">${r[c] === null || r[c] === undefined ? '<span class="cell-muted">NaN</span>' : EL.fmt.esc(r[c])}</td>`).join('')}
                ${p.columns.length > 12 ? '<td class="cell-muted">…</td>' : ''}
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>

    <div style="display:flex;justify-content:flex-end;gap:10px;">
      <button class="btn btn-outline" onclick="EL.ui.closeModal()">Cancel</button>
      <button class="btn btn-primary" id="up-confirm-btn">Add Dataset to Workspace</button>
    </div>
  `;
};


/* =========================================================================
   MODAL: DATASET PROFILE OVERLAY (Matches Figma Modal A)
   ========================================================================= */
EL.views.openDatasetProfileModal = function (d) {
  EL.ui.openModal(`
    <div class="modal-header">
      <div>
        <div style="font-size:10.5px;font-weight:700;letter-spacing:0.06em;color:#0F766E;text-transform:uppercase;">Dataset Profile · Live Metadata</div>
        <h3 style="margin:4px 0 2px;font-size:18px;color:#112442;">${EL.fmt.esc(d.name)}</h3>
        <div style="font-size:12.5px;color:#64748B;">${EL.fmt.esc(d.category)} · ${EL.fmt.esc(d.source)}</div>
      </div>
      <button class="modal-close" onclick="EL.ui.closeModal()">×</button>
    </div>

    <div class="kv-list" style="margin-bottom:16px;">
      <div class="kv-row"><span class="kv-key">Dimensions</span><span class="kv-val tabular">${EL.fmt.num(d.records)} records · ${d.features} input features</span></div>
      <div class="kv-row"><span class="kv-key">Target variable</span><span class="kv-val"><code>${EL.fmt.esc(d.target_column)}</code> (${EL.fmt.esc(d.task_type)})</span></div>
      <div class="kv-row"><span class="kv-key">Class balance</span><span class="kv-val tabular">${EL.fmt.esc(d.balance_summary)} (${d.is_imbalanced ? 'Imbalanced' : 'Balanced'})</span></div>
      <div class="kv-row"><span class="kv-key">Missing values</span><span class="kv-val tabular">${d.rows_missing_pct}% rows (${EL.fmt.num(d.missing_cells)} cells)</span></div>
      <div class="kv-row"><span class="kv-key">Duplicate rows</span><span class="kv-val tabular">${EL.fmt.num(d.duplicate_rows)}</span></div>
      <div class="kv-row"><span class="kv-key">Availability</span><span class="kv-val" style="color:#0F766E;">Available</span></div>
    </div>

    <div class="info-banner" style="margin-bottom:16px;">
      <span>Review target semantics, missingness, and leakage flags before training. Research use only — no clinical diagnosis is provided.</span>
    </div>

    <div style="display:flex;flex-direction:column;gap:8px;">
      <button class="btn btn-primary btn-full" id="prof-configure-btn">Configure benchmark experiment →</button>
      <button class="btn btn-outline btn-full" onclick="EL.ui.closeModal()">Back to catalog</button>
    </div>
  `, 'modal-sm');

  document.getElementById('prof-configure-btn')?.addEventListener('click', async () => {
    await EL.app.selectDataset(d.id);
    EL.ui.closeModal();
    EL.app.navigate('training');
  });
};


/* =========================================================================
   MODAL: WORKSPACE SETTINGS (Matches Figma Modal B)
   ========================================================================= */
EL.views.openSettingsModal = function () {
  const s = EL.state.settings;
  EL.ui.openModal(`
    <div class="modal-header">
      <div>
        <h3 style="margin:0;font-size:18px;color:#112442;">Workspace settings</h3>
        <div style="font-size:12.5px;color:#64748B;margin-top:2px;">EnsembleLab · Academic research workspace</div>
      </div>
      <button class="modal-close" onclick="EL.ui.closeModal()">×</button>
    </div>

    <div class="kv-list" style="margin-bottom:16px;">
      <div class="kv-row">
        <span class="kv-key">Project team</span>
        <span class="kv-val">${(s.team_members || []).length} researchers</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Team members</span>
        <span class="kv-val" style="font-size:12px;max-width:240px;">${EL.fmt.esc((s.team_members || []).join(', '))}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Default seed</span>
        <input id="set-seed" type="number" class="select-pill" style="width:90px;text-align:right;" value="${s.default_seed}" />
      </div>
      <div class="kv-row">
        <span class="kv-key">Default CV folds</span>
        <select id="set-folds" class="select-pill">
          ${[3, 5, 10].map(k => `<option value="${k}" ${s.default_cv_folds === k ? 'selected' : ''}>${k} stratified folds</option>`).join('')}
        </select>
      </div>
      <div class="kv-row">
        <span class="kv-key">Default CV repeats</span>
        <select id="set-repeats" class="select-pill">
          ${[1, 2, 3, 5].map(r => `<option value="${r}" ${s.default_cv_repeats === r ? 'selected' : ''}>${r}× repeats</option>`).join('')}
        </select>
      </div>
      <div class="kv-row">
        <span class="kv-key">Time zone</span>
        <span class="kv-val">${EL.fmt.esc(s.timezone || 'UTC')}</span>
      </div>
      <div class="kv-row">
        <span class="kv-key">Data mode</span>
        <span class="badge badge-teal">Live uploaded datasets</span>
      </div>
    </div>

    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding-top:10px;border-top:1px solid #F1F5F9;">
      <button class="btn btn-danger-outline btn-sm" id="set-reset-btn">Clear workspace</button>
      <div style="display:flex;gap:8px;">
        <button class="btn btn-outline btn-sm" onclick="EL.ui.closeModal()">Cancel</button>
        <button class="btn btn-primary btn-sm" id="set-save-btn">Done</button>
      </div>
    </div>
  `, 'modal-sm');

  document.getElementById('set-save-btn')?.addEventListener('click', async () => {
    try {
      const updated = await EL.api.saveSettings({
        default_seed: Number(document.getElementById('set-seed').value) || 42,
        default_cv_folds: Number(document.getElementById('set-folds').value) || 5,
        default_cv_repeats: Number(document.getElementById('set-repeats').value) || 2,
      });
      EL.state.settings = updated;
      EL.ui.closeModal();
      EL.ui.toast('Workspace settings saved.', 'success');
      EL.app.renderCurrentView();
    } catch (err) {
      EL.ui.toast(err.message, 'error');
    }
  });

  document.getElementById('set-reset-btn')?.addEventListener('click', async () => {
    if (!confirm('Clear all uploaded datasets and experiments from this workspace?')) return;
    try {
      await EL.api.resetWorkspace();
      EL.ui.closeModal();
      EL.ui.toast('Workspace cleared.', 'success');
      await EL.app.refreshBootstrap();
      EL.app.renderCurrentView();
    } catch (err) {
      EL.ui.toast(err.message, 'error');
    }
  });
};
