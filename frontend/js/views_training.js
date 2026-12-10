/* Screen 3: Model Training
   Screen 4: Model Comparison (with Friedman & Wilcoxon statistical tests) */

window.EL = window.EL || {};
EL.views = EL.views || {};

/* =========================================================================
   SCREEN 3: MODEL TRAINING — Build a Reproducible Experiment
   ========================================================================= */
EL.views.renderTraining = function (root) {
  const { datasets, algorithms, metrics, settings, activeDatasetDetail, experiments } = EL.state;
  const activeDs = activeDatasetDetail || (datasets[0] ? datasets[0] : null);
  const runningExp = experiments.find(e => e.status === 'Running');

  const bagGroup = algorithms.filter(a => a.ui_group === 'Bagging');
  const boostGroup = algorithms.filter(a => a.ui_group === 'Boosting');
  const stackGroup = algorithms.filter(a => a.ui_group === 'Stacking');

  if (!datasets.length) {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <h2 class="page-heading">Build a reproducible experiment</h2>
          <p class="page-subtitle">Configure your dataset, ensemble models, and evaluation protocol.</p>
        </div>
      </div>
      <div class="empty-card">
        <h3 class="empty-title">Upload a dataset to start training</h3>
        <p class="empty-desc">Once you upload at least one medical dataset, you can select ensemble families, configure repeated stratified cross-validation, enable GridSearchCV, and launch a fair benchmark.</p>
        <button class="btn btn-primary" id="tr-empty-upload">+ Upload Dataset</button>
      </div>
    `;
    root.querySelector('#tr-empty-upload')?.addEventListener('click', () => EL.views.openUploadDatasetModal());
    return;
  }

  const dsSummary = activeDs || datasets[0];
  const defaultExpName = `${dsSummary.name} · Ensemble benchmark`;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">Build a reproducible experiment</h2>
        <p class="page-subtitle">Configure your dataset, ensemble models, and evaluation protocol.</p>
      </div>
      <div class="header-actions">
        <button class="btn btn-outline" data-go="history">View experiment history</button>
      </div>
    </div>

    <!-- Stepper -->
    <div class="stepper">
      <div class="step-item active"><span class="step-num">01</span> Dataset</div>
      <div class="step-item active"><span class="step-num">02</span> Algorithms</div>
      <div class="step-item active"><span class="step-num">03</span> Evaluation</div>
      <div class="step-item ${runningExp ? 'active' : ''}"><span class="step-num">04</span> Run experiment</div>
    </div>

    <div class="grid-2-1" style="align-items:start;">
      <!-- Left Column: 4 Numbered Configuration Cards -->
      <div style="display:flex;flex-direction:column;gap:16px;">
        <!-- 01 Dataset & preprocessing -->
        <div class="card">
          <h3 class="card-title" style="margin-bottom:12px;"><span style="color:#0D9488;margin-right:6px;">01</span>Dataset &amp; preprocessing</h3>
          <label class="form-label">Dataset</label>
          <select id="tr-dataset-select" class="form-control" style="margin-bottom:10px;">
            ${datasets.map(d => `<option value="${EL.fmt.esc(d.id)}" ${d.id === dsSummary.id ? 'selected' : ''}>${EL.fmt.esc(d.name)} / ${EL.fmt.esc(d.source)} (${EL.fmt.num(d.records)} rows)</option>`).join('')}
          </select>
          <div style="display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;color:#475569;margin-bottom:12px;">
            <span><strong>${EL.fmt.num(dsSummary.records)}</strong> records</span>
            <span><strong>${dsSummary.features}</strong> features</span>
            <span>${EL.fmt.esc(dsSummary.task_type)}</span>
            <span><strong>${dsSummary.rows_missing_pct ?? dsSummary.missing_pct}%</strong> missing</span>
            <span><strong>${dsSummary.duplicate_rows ?? 0}</strong> duplicates</span>
          </div>
          <div class="form-row-2" style="margin-bottom:10px;">
            <label class="check-item">
              <input type="checkbox" id="tr-remove-dups" checked />
              <span>Remove duplicate rows before split (anti-leakage)</span>
            </label>
            <label class="check-item">
              <input type="checkbox" id="tr-zero-missing" />
              <span>Treat clinical 0 values as missing (e.g., Pima)</span>
            </label>
          </div>
          <div class="info-banner" style="margin-bottom:0;">
            <span>Median/mode imputation, StandardScaler &amp; one-hot encoding are fitted strictly inside training folds — zero test-set leakage.</span>
          </div>
        </div>

        <!-- 02 Select ensemble algorithms -->
        <div class="card">
          <div class="card-header" style="margin-bottom:6px;">
            <div>
              <h3 class="card-title"><span style="color:#0D9488;margin-right:6px;">02</span>Select ensemble algorithms</h3>
              <p class="card-subtitle">Choose one or more models across Baselines, Bagging, Boosting, and Stacking.</p>
            </div>
            <div class="filter-group">
              <button class="pill-btn" id="tr-preset-fast" type="button">Recommended (8)</button>
              <button class="pill-btn" id="tr-preset-all" type="button">Select All (${algorithms.length})</button>
            </div>
          </div>

          <div class="algo-columns">
            <div>
              <div class="algo-group-title">Baselines &amp; Bagging (${bagGroup.length})</div>
              ${bagGroup.map(a => `
                <label class="check-item" title="${EL.fmt.esc(a.description)}">
                  <input type="checkbox" class="tr-algo-cb" value="${EL.fmt.esc(a.id)}" ${a.default_selected ? 'checked' : ''} />
                  <span>${EL.fmt.esc(a.name)}${a.family === 'Baseline' ? ' <span class="cell-muted" style="font-size:11px;">(Baseline)</span>' : ''}</span>
                </label>
              `).join('')}
            </div>
            <div>
              <div class="algo-group-title">Boosting (${boostGroup.length})</div>
              ${boostGroup.map(a => `
                <label class="check-item" title="${EL.fmt.esc(a.description)}">
                  <input type="checkbox" class="tr-algo-cb" value="${EL.fmt.esc(a.id)}" ${a.default_selected ? 'checked' : ''} />
                  <span>${EL.fmt.esc(a.name)}</span>
                </label>
              `).join('')}
            </div>
            <div>
              <div class="algo-group-title">Stacking (${stackGroup.length})</div>
              ${stackGroup.map(a => `
                <label class="check-item" title="${EL.fmt.esc(a.description)}">
                  <input type="checkbox" class="tr-algo-cb" value="${EL.fmt.esc(a.id)}" ${a.default_selected ? 'checked' : ''} />
                  <span>${EL.fmt.esc(a.name)}</span>
                </label>
              `).join('')}
            </div>
          </div>
        </div>

        <!-- 03 Split, validation & metrics -->
        <div class="card">
          <h3 class="card-title" style="margin-bottom:14px;"><span style="color:#0D9488;margin-right:6px;">03</span>Split, validation &amp; metrics</h3>
          <div class="form-row-3">
            <div>
              <label class="form-label">Train / test split</label>
              <select id="tr-test-size" class="form-control">
                <option value="0.2" selected>80% train / 20% test</option>
                <option value="0.25">75% train / 25% test</option>
                <option value="0.3">70% train / 30% test</option>
              </select>
            </div>
            <div>
              <label class="form-label">Repeated Stratified CV</label>
              <select id="tr-cv-config" class="form-control">
                <option value="5x2" selected>5 folds × 2 repeats (10 runs)</option>
                <option value="5x1">5 folds × 1 repeat (Fast)</option>
                <option value="5x3">5 folds × 3 repeats (15 runs)</option>
                <option value="10x1">10 folds × 1 repeat</option>
              </select>
            </div>
            <div>
              <label class="form-label">Random seed</label>
              <input id="tr-seed" type="number" class="form-control" value="${settings.default_seed}" />
            </div>
          </div>

          <div class="form-row-2">
            <div>
              <label class="form-label">Class imbalance handling</label>
              <select id="tr-imbalance" class="form-control">
                <option value="balanced" selected>Balanced class weights (recommended)</option>
                <option value="none">Unweighted (standard)</option>
              </select>
            </div>
            <div>
              <label class="form-label">Primary ranking objective</label>
              <select id="tr-primary-metric" class="form-control">
                ${metrics.map(m => `<option value="${m.id}" ${m.id === 'f1' ? 'selected' : ''}>${EL.fmt.esc(m.label)}</option>`).join('')}
              </select>
            </div>
          </div>

          <label class="form-label" style="margin-top:6px;">Evaluation metrics (all 6 computed automatically)</label>
          <div style="display:flex;gap:18px;flex-wrap:wrap;">
            ${metrics.map(m => `
              <label class="check-item">
                <input type="checkbox" class="tr-metric-cb" value="${m.id}" checked />
                <span>${EL.fmt.esc(m.label)}</span>
              </label>
            `).join('')}
          </div>
        </div>

        <!-- 04 Hyperparameter optimization -->
        <div class="card">
          <h3 class="card-title" style="margin-bottom:10px;"><span style="color:#0D9488;margin-right:6px;">04</span>Hyperparameter optimization</h3>
          <label class="check-item" style="margin-bottom:12px;">
            <input type="checkbox" id="tr-enable-tuning" />
            <span><strong>Enable GridSearchCV / RandomizedSearchCV</strong> (slower, searches optimal hyperparameters inside training set)</span>
          </label>
          <div class="form-row-2" id="tr-tuning-fields" style="opacity:0.55;">
            <div>
              <label class="form-label">Search strategy</label>
              <select id="tr-search-strategy" class="form-control">
                <option value="grid">Exhaustive GridSearchCV</option>
                <option value="random">RandomizedSearchCV (faster)</option>
              </select>
            </div>
            <div>
              <label class="form-label">Example search space (Random Forest)</label>
              <div style="font-size:12px;color:#475569;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px 10px;">
                <code>n_estimators: [100, 200] · max_depth: [None, 8, 14] · min_samples_split: [2, 5]</code>
              </div>
            </div>
          </div>
          <div style="font-size:12px;color:#64748B;">Hyperparameter tuning runs on the training partition only; final scores are evaluated on the untouched held-out test set.</div>
        </div>
      </div>

      <!-- Right Sticky Column: Experiment Summary + Live Training Progress -->
      <div style="display:flex;flex-direction:column;gap:16px;position:sticky;top:82px;">
        <div class="card">
          <h3 class="card-title" style="margin-bottom:12px;">Experiment summary</h3>
          <label class="form-label">Experiment name</label>
          <input id="tr-exp-name" class="form-control" value="${EL.fmt.esc(defaultExpName)}" style="margin-bottom:14px;" />

          <div class="kv-list" style="margin-bottom:14px;">
            <div class="kv-row"><span class="kv-key">Dataset</span><span class="kv-val" id="sum-ds">${EL.fmt.esc(dsSummary.name)}</span></div>
            <div class="kv-row"><span class="kv-key">Selected models</span><span class="kv-val" id="sum-models">8 models</span></div>
            <div class="kv-row"><span class="kv-key">Validation</span><span class="kv-val" id="sum-cv">5 folds × 2 repeats</span></div>
            <div class="kv-row"><span class="kv-key">Optimization</span><span class="kv-val" id="sum-tune">Default fast params</span></div>
            <div class="kv-row"><span class="kv-key">Primary metric</span><span class="kv-val" id="sum-metric">F1-score</span></div>
            <div class="kv-row"><span class="kv-key">Seed</span><span class="kv-val" id="sum-seed">${settings.default_seed}</span></div>
          </div>

          <button class="btn btn-primary btn-full" id="tr-run-btn" ${runningExp ? 'disabled' : ''}>
            ▷ ${runningExp ? 'Experiment Running...' : 'Run Experiment'}
          </button>
        </div>

        <div class="card" id="tr-progress-card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <h3 class="card-title">Training progress</h3>
            <span class="badge ${runningExp ? 'badge-blue' : 'badge-teal'}" id="tr-prog-status">${runningExp ? 'Running' : 'Ready to run'}</span>
          </div>
          <div class="progress-track">
            <div class="progress-fill" id="tr-prog-fill" style="width:${runningExp ? runningExp.progress : 0}%;"></div>
          </div>
          <div style="font-size:12px;color:#64748B;" id="tr-prog-text">
            ${runningExp ? `${runningExp.progress}% · ${EL.fmt.esc(runningExp.progress_message)}` : '0% · Awaiting launch'}
          </div>
          <div class="progress-steps" id="tr-prog-steps">
            ${EL.views._renderProgressSteps(runningExp ? runningExp.progress_step : 0, runningExp ? runningExp.status : 'Ready')}
          </div>
        </div>

        <div class="card" style="background:#F8FAFC;">
          <h4 style="margin:0 0 6px;font-size:14px;color:#112442;">A fair comparison</h4>
          <p style="margin:0;font-size:12.5px;color:#64748B;line-height:1.55;">
            Every selected model uses the exact same stratified split, repeated cross-validation folds, and leakage-free preprocessing pipeline. Keep the random seed fixed when comparing runs.
          </p>
        </div>
      </div>
    </div>
  `;

  // Wire summary updates
  const syncSummary = () => {
    const algos = Array.from(root.querySelectorAll('.tr-algo-cb:checked')).map(c => c.value);
    const cvTxt = root.querySelector('#tr-cv-config')?.selectedOptions[0]?.textContent || '';
    const tuneOn = root.querySelector('#tr-enable-tuning')?.checked;
    const metricTxt = root.querySelector('#tr-primary-metric')?.selectedOptions[0]?.textContent || 'F1-score';
    const seedVal = root.querySelector('#tr-seed')?.value || '42';

    root.querySelector('#sum-models').textContent = `${algos.length} models`;
    root.querySelector('#sum-cv').textContent = cvTxt.split('(')[0].trim();
    root.querySelector('#sum-tune').textContent = tuneOn ? 'GridSearchCV enabled' : 'Standard defaults';
    root.querySelector('#sum-metric').textContent = metricTxt;
    root.querySelector('#sum-seed').textContent = seedVal;
    const tuneBox = root.querySelector('#tr-tuning-fields');
    if (tuneBox) tuneBox.style.opacity = tuneOn ? '1' : '0.55';
  };

  syncSummary();

  root.querySelector('#tr-dataset-select')?.addEventListener('change', async e => {
    await EL.app.selectDataset(e.target.value);
    EL.views.renderTraining(root);
  });

  root.querySelectorAll('.tr-algo-cb, #tr-cv-config, #tr-enable-tuning, #tr-primary-metric, #tr-seed').forEach(el => {
    el.addEventListener('change', syncSummary);
  });

  root.querySelector('#tr-preset-fast')?.addEventListener('click', () => {
    const rec = new Set(algorithms.filter(a => a.default_selected).map(a => a.id));
    root.querySelectorAll('.tr-algo-cb').forEach(cb => { cb.checked = rec.has(cb.value); });
    syncSummary();
  });

  root.querySelector('#tr-preset-all')?.addEventListener('click', () => {
    root.querySelectorAll('.tr-algo-cb').forEach(cb => { cb.checked = true; });
    syncSummary();
  });

  root.querySelectorAll('[data-go]').forEach(btn => {
    btn.addEventListener('click', () => EL.app.navigate(btn.getAttribute('data-go')));
  });

  // Launch Experiment!
  root.querySelector('#tr-run-btn')?.addEventListener('click', async () => {
    const selectedAlgos = Array.from(root.querySelectorAll('.tr-algo-cb:checked')).map(cb => cb.value);
    if (!selectedAlgos.length) {
      EL.ui.toast('Please select at least one algorithm.', 'error');
      return;
    }
    const [foldsStr, repsStr] = root.querySelector('#tr-cv-config').value.split('x');
    const payload = {
      dataset_id: root.querySelector('#tr-dataset-select').value,
      name: root.querySelector('#tr-exp-name').value.trim(),
      algorithms: selectedAlgos,
      test_size: Number(root.querySelector('#tr-test-size').value),
      cv_folds: Number(foldsStr),
      cv_repeats: Number(repsStr),
      random_seed: Number(root.querySelector('#tr-seed').value) || 42,
      imbalance_strategy: root.querySelector('#tr-imbalance').value,
      primary_metric: root.querySelector('#tr-primary-metric').value,
      enable_tuning: root.querySelector('#tr-enable-tuning').checked,
      search_strategy: root.querySelector('#tr-search-strategy').value,
      remove_duplicates: root.querySelector('#tr-remove-dups').checked,
      treat_zeros_as_missing: root.querySelector('#tr-zero-missing').checked,
    };

    const btn = root.querySelector('#tr-run-btn');
    btn.disabled = true;
    btn.textContent = 'Starting experiment...';

    try {
      const exp = await EL.api.runExperiment(payload);
      EL.ui.toast(`Experiment ${exp.id} launched on ${exp.dataset_name}.`, 'success');
      EL.app.startPollingExperiment(exp.id);
    } catch (err) {
      EL.ui.toast(err.message, 'error');
      btn.disabled = false;
      btn.textContent = '▷ Run Experiment';
    }
  });
};

EL.views._renderProgressSteps = function (step, status) {
  const labels = [
    '01 Validate & preprocess',
    '02 Cross-validate models',
    '03 Optimize hyperparameters',
    '04 Evaluate, stats & SHAP',
  ];
  return labels.map((lbl, idx) => {
    const n = idx + 1;
    let cls = '';
    let prefix = '○';
    if (status === 'Completed' || n < step) { cls = 'done'; prefix = '✓'; }
    else if (n === step && status === 'Running') { cls = 'active'; prefix = '●'; }
    return `<div class="progress-step-row ${cls}">${prefix} ${lbl}</div>`;
  }).join('');
};


/* =========================================================================
   SCREEN 4: MODEL COMPARISON — Compare Models & Statistical Proof
   ========================================================================= */
EL.views.renderComparison = function (root) {
  const { experiments, activeExperimentDetail, compareFamily, compareMetric } = EL.state;
  const completedExps = experiments.filter(e => e.status === 'Completed');
  const exp = (activeExperimentDetail && activeExperimentDetail.status === 'Completed') ? activeExperimentDetail : null;

  if (!exp) {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <h2 class="page-heading">Compare models. Find the evidence.</h2>
          <p class="page-subtitle">A controlled comparison of ensemble families on the same held-out test set &amp; repeated CV folds.</p>
        </div>
        <button class="btn btn-primary" data-go="training">+ New experiment</button>
      </div>
      <div class="empty-card">
        <h3 class="empty-title">No completed experiments to compare yet</h3>
        <p class="empty-desc">Upload a dataset and run a benchmark experiment in <strong>Model Training</strong> to inspect ranked metrics, repeated CV mean ± SD, RPI scores, and Friedman statistical significance tests.</p>
        <button class="btn btn-primary" data-go="training">Go to Model Training →</button>
      </div>
    `;
    root.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => EL.app.navigate(b.getAttribute('data-go'))));
    return;
  }

  const res = exp.results;
  const proto = res.protocol;
  const allModels = res.models || [];
  const filteredModels = allModels
    .filter(m => compareFamily === 'All' || m.family === compareFamily)
    .slice()
    .sort((a, b) => (b.test_metrics[compareMetric] ?? 0) - (a.test_metrics[compareMetric] ?? 0));

  const topModel = filteredModels[0] || allModels[0];
  const bestRoc = allModels.reduce((best, m) => (m.test_metrics.roc_auc > best.test_metrics.roc_auc ? m : best), allModels[0]);
  const fastest = allModels.reduce((best, m) => (m.train_time_s < best.train_time_s ? m : best), allModels[0]);
  const stats = res.statistics ? res.statistics[compareMetric] : null;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">Compare models. Find the evidence.</h2>
        <p class="page-subtitle">A controlled comparison of ${allModels.length} models on ${EL.fmt.esc(exp.dataset_name)} (held-out test n = ${proto.n_test}).</p>
      </div>
      <div class="header-actions">
        <a class="btn btn-outline" href="/api/experiments/${EL.fmt.esc(exp.id)}/export?format=csv">↓ Export CSV</a>
        <a class="btn btn-outline" href="/api/experiments/${EL.fmt.esc(exp.id)}/export?format=json">↓ Export JSON</a>
        <button class="btn btn-primary" data-go="training">+ New experiment</button>
      </div>
    </div>

    <!-- Filter Strip Card -->
    <div class="filter-strip-card">
      <div class="filter-group">
        <select id="mc-exp-select" class="select-pill">
          ${completedExps.map(e => `<option value="${EL.fmt.esc(e.id)}" ${e.id === exp.id ? 'selected' : ''}>${EL.fmt.esc(e.id)} · ${EL.fmt.esc(e.dataset_name)}</option>`).join('')}
        </select>
        <span class="cell-muted" style="font-size:12.5px;margin-left:4px;">Family:</span>
        ${['All', 'Bagging', 'Boosting', 'Stacking', 'Baseline'].map(fam => `
          <button class="pill-btn ${compareFamily === fam ? 'active' : ''}" data-fam="${fam}">${fam === 'All' ? 'All models' : fam}</button>
        `).join('')}
      </div>
      <div class="filter-group">
        <span class="cell-muted" style="font-size:12.5px;">Metric:</span>
        <select id="mc-metric-select" class="select-pill">
          ${EL.state.metrics.map(m => `<option value="${m.id}" ${m.id === compareMetric ? 'selected' : ''}>${EL.fmt.esc(m.label)}</option>`).join('')}
        </select>
      </div>
    </div>

    <!-- 4 KPI Cards -->
    <div class="grid-4">
      <div class="kpi-card">
        <div class="kpi-micro">TOP ${EL.fmt.esc(EL.fmt.metricLabel(compareMetric).toUpperCase())}</div>
        <div class="kpi-value teal tabular">${EL.fmt.metricVal(compareMetric, topModel.test_metrics[compareMetric])}</div>
        <div class="kpi-sub">${EL.fmt.esc(topModel.model_name)} · ${EL.fmt.esc(topModel.family)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-micro">BEST ROC-AUC</div>
        <div class="kpi-value tabular">${EL.fmt.dec(bestRoc.test_metrics.roc_auc, 3)}</div>
        <div class="kpi-sub">${EL.fmt.esc(bestRoc.model_name)} · ${EL.fmt.esc(bestRoc.family)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-micro">FASTEST MODEL</div>
        <div class="kpi-value tabular">${EL.fmt.time(fastest.train_time_s)}</div>
        <div class="kpi-sub">${EL.fmt.esc(fastest.model_name)} · ${EL.fmt.esc(fastest.family)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-micro">EVALUATION PROTOCOL</div>
        <div class="kpi-value">${proto.cv_folds}-fold × ${proto.cv_repeats} CV</div>
        <div class="kpi-sub">${Math.round(proto.train_size * 100)}/${Math.round(proto.test_size * 100)} split · Seed ${proto.random_seed}</div>
      </div>
    </div>

    <!-- Performance Comparison Chart -->
    <div class="card" style="margin-bottom:18px;">
      <div class="card-header">
        <div>
          <h3 class="card-title">Performance comparison</h3>
          <p class="card-subtitle">Top ${Math.min(8, filteredModels.length)} models · Held-out ${EL.fmt.esc(EL.fmt.metricLabel(compareMetric))} with repeated CV standard deviation whiskers</p>
        </div>
        <button class="btn btn-outline btn-sm" id="mc-export-svg">SVG ↓</button>
      </div>
      ${EL.charts.comparisonBars(filteredModels, compareMetric, { id: 'mc-bar-svg' })}
    </div>

    <!-- Statistical Significance Card (Friedman & Pairwise Wilcoxon from Slides 18 & 22!) -->
    ${stats && stats.applicable ? `
      <div class="card" style="margin-bottom:18px;">
        <div class="card-header">
          <div>
            <h3 class="card-title">Is the win real? Statistical significance analysis</h3>
            <p class="card-subtitle">Non-parametric Friedman &amp; pairwise Wilcoxon signed-rank tests over ${stats.friedman.n_folds} repeated CV folds (${EL.fmt.esc(EL.fmt.metricLabel(compareMetric))})</p>
          </div>
          <span class="badge ${stats.friedman.significant ? 'badge-teal' : 'badge-amber'}">
            ${stats.friedman.significant ? 'Statistically Significant (p < 0.05)' : 'Not Significant (p ≥ 0.05)'}
          </span>
        </div>

        <div class="info-banner" style="margin-bottom:14px;">
          <span class="banner-tag">FRIEDMAN TEST</span>
          <span>${EL.fmt.esc(stats.friedman.verdict)}</span>
        </div>

        <div class="grid-2" style="margin-bottom:0;">
          <div>
            <div style="font-size:12.5px;font-weight:700;color:#112442;margin-bottom:8px;">Pairwise Wilcoxon vs Top CV Model (${EL.fmt.esc(stats.top_model)})</div>
            <div class="table-wrap" style="max-height:230px;overflow-y:auto;border:1px solid #E2E8F0;border-radius:8px;">
              <table class="data-table">
                <thead>
                  <tr><th>Compared Model</th><th>Mean CV Δ</th><th>p-value</th><th>Verdict</th></tr>
                </thead>
                <tbody>
                  ${stats.pairwise.map(p => `
                    <tr>
                      <td><strong>${EL.fmt.esc(p.compared_model)}</strong> <span class="cell-muted">(${EL.fmt.esc(p.compared_family)})</span></td>
                      <td class="tabular">${p.mean_diff >= 0 ? '+' : ''}${(p.mean_diff * 100).toFixed(2)}%</td>
                      <td class="tabular">${p.p_value.toFixed(4)}</td>
                      <td>${p.significant ? '<span class="badge badge-teal">Significant</span>' : '<span class="badge badge-slate">Noise</span>'}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <div style="font-size:12.5px;font-weight:700;color:#112442;margin-bottom:8px;">Ensemble Family Rollup (Bagging vs Boosting vs Stacking vs Baseline)</div>
            <div class="table-wrap" style="border:1px solid #E2E8F0;border-radius:8px;">
              <table class="data-table">
                <thead>
                  <tr><th>Family</th><th>Best Model</th><th>Best Test</th><th>Mean CV</th><th>Metric Wins</th></tr>
                </thead>
                <tbody>
                  ${stats.family_summary.map(f => `
                    <tr>
                      <td>${EL.fmt.familyBadge(f.family)}</td>
                      <td>${EL.fmt.esc(f.best_model)}</td>
                      <td class="tabular"><strong>${EL.fmt.metricVal(compareMetric, f.best_test_score)}</strong></td>
                      <td class="tabular">${EL.fmt.metricVal(compareMetric, f.mean_cv_score)}</td>
                      <td class="tabular"><strong>${f.total_wins}</strong></td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    ` : ''}

    <!-- Full Model Ranking Table -->
    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">Model ranking</h3>
          <p class="card-subtitle">${filteredModels.length} models · sorted by ${EL.fmt.esc(EL.fmt.metricLabel(compareMetric))} · <span style="color:#0F766E;font-weight:700;">■ Best value in each metric</span></p>
        </div>
      </div>
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Model / Family</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
              <th>ROC-AUC</th>
              <th>AUPRC</th>
              <th>CV Mean ± SD</th>
              <th>RPI</th>
              <th>Time</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            ${filteredModels.map((m, idx) => {
              const tm = m.test_metrics;
              const bm = m.best_in_metric || {};
              const cvM = m.cv_metrics[compareMetric] || { mean: 0, std: 0 };
              const cvText = (compareMetric === 'roc_auc' || compareMetric === 'auprc')
                ? `${cvM.mean.toFixed(3)} ± ${cvM.std.toFixed(3)}`
                : `${(cvM.mean * 100).toFixed(1)}% ± ${(cvM.std * 100).toFixed(1)}%`;
              return `
                <tr class="${idx === 0 ? 'row-top' : ''}">
                  <td>
                    <div style="font-weight:700;color:#112442;">${String(idx + 1).padStart(2, '0')} &nbsp;${EL.fmt.esc(m.model_name)}</div>
                    <div style="font-size:11.5px;color:#64748B;padding-left:24px;">${EL.fmt.esc(m.family)} · ${m.metric_wins || 0} wins</div>
                  </td>
                  <td class="tabular ${bm.accuracy ? 'cell-best' : ''}">${EL.fmt.pct(tm.accuracy)}</td>
                  <td class="tabular ${bm.precision ? 'cell-best' : ''}">${EL.fmt.pct(tm.precision)}</td>
                  <td class="tabular ${bm.recall ? 'cell-best' : ''}">${EL.fmt.pct(tm.recall)}</td>
                  <td class="tabular ${bm.f1 ? 'cell-best' : ''}">${EL.fmt.pct(tm.f1)}</td>
                  <td class="tabular ${bm.roc_auc ? 'cell-best' : ''}">${EL.fmt.dec(tm.roc_auc, 3)}</td>
                  <td class="tabular ${bm.auprc ? 'cell-best' : ''}">${EL.fmt.dec(tm.auprc, 3)}</td>
                  <td class="tabular cell-muted">${cvText}</td>
                  <td class="tabular"><strong>${EL.fmt.dec(m.rpi_score, 3)}</strong></td>
                  <td class="tabular">${EL.fmt.time(m.train_time_s)}</td>
                  <td><button class="link-action mc-detail-btn" data-mid="${EL.fmt.esc(m.model_id)}">Details ↗</button></td>
                </tr>
              `;
            }).join('')}
          </tbody>
        </table>
      </div>
      <div style="display:flex;justify-content:space-between;margin-top:12px;font-size:12px;color:#64748B;">
        <span>Execution time measures final model training on training set (n = ${proto.n_train}). Held-out test n = ${proto.n_test}.</span>
        <span>${EL.fmt.esc(exp.id)} · ${EL.fmt.esc(proto.task_type)}</span>
      </div>
    </div>
  `;

  EL.charts.bindTooltips(root);

  root.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => EL.app.navigate(b.getAttribute('data-go'))));
  root.querySelector('#mc-exp-select')?.addEventListener('change', async e => {
    await EL.app.selectExperiment(e.target.value);
    EL.views.renderComparison(root);
  });
  root.querySelector('#mc-metric-select')?.addEventListener('change', e => {
    EL.state.compareMetric = e.target.value;
    EL.views.renderComparison(root);
  });
  root.querySelectorAll('[data-fam]').forEach(btn => {
    btn.addEventListener('click', () => {
      EL.state.compareFamily = btn.getAttribute('data-fam');
      EL.views.renderComparison(root);
    });
  });
  root.querySelectorAll('.mc-detail-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      EL.state.analyticsModelId = btn.getAttribute('data-mid');
      EL.app.navigate('analytics');
    });
  });
  root.querySelector('#mc-export-svg')?.addEventListener('click', () => {
    EL.ui.downloadSvg(document.getElementById('mc-bar-svg'), `${exp.id}_comparison_${compareMetric}`, 'SVG');
  });
};
