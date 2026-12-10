/* Screen 5: Performance Analytics (Confusion Matrix, ROC, PR, Cross-Dataset, CV Folds, Tuning)
   Screen 6: Explainability (Global Feature Importance + Real SHAP Beeswarm + Patient Prediction & Local SHAP) */

window.EL = window.EL || {};
EL.views = EL.views || {};

/* =========================================================================
   SCREEN 5: PERFORMANCE ANALYTICS
   ========================================================================= */
EL.views.renderAnalytics = function (root) {
  const { experiments, activeExperimentDetail, analyticsModelId, analyticsThreshold, analyticsRollup } = EL.state;
  const completedExps = experiments.filter(e => e.status === 'Completed');
  const exp = (activeExperimentDetail && activeExperimentDetail.status === 'Completed') ? activeExperimentDetail : null;

  if (!exp) {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <h2 class="page-heading">Performance, beyond a single score</h2>
          <p class="page-subtitle">Inspect classification behavior, generalization, and validation stability.</p>
        </div>
      </div>
      <div class="empty-card">
        <h3 class="empty-title">No completed experiment available</h3>
        <p class="empty-desc">Run an experiment in <strong>Model Training</strong> to inspect confusion matrices, ROC/PR curves, fold-by-fold CV stability, and hyperparameter tuning tables.</p>
        <button class="btn btn-primary" data-go="training">Go to Model Training →</button>
      </div>
    `;
    root.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => EL.app.navigate(b.getAttribute('data-go'))));
    return;
  }

  const res = exp.results;
  const proto = res.protocol;
  const models = res.models || [];
  const selectedModel = models.find(m => m.model_id === analyticsModelId) || models[0];
  EL.state.analyticsModelId = selectedModel.model_id;

  const isBinary = proto.n_classes === 2;
  const cmInfo = EL.views._computeThresholdCM(res.y_test, selectedModel, analyticsThreshold, isBinary);

  // Top 3 models for ROC & PR multi-curve overlay (always include selected model)
  const curveModels = [selectedModel, ...models.filter(m => m.model_id !== selectedModel.model_id).slice(0, 2)];
  const rocCurves = curveModels.map(m => ({ label: m.model_name, shortLabel: m.model_name.split(' ')[0], score: m.test_metrics.roc_auc, points: m.roc_curve }));
  const prCurves = curveModels.map(m => ({ label: m.model_name, shortLabel: m.model_name.split(' ')[0], score: m.test_metrics.auprc, points: m.pr_curve }));

  const crossDs = analyticsRollup.by_dataset || [];
  const byCat = analyticsRollup.by_category || [];

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">Performance, beyond a single score</h2>
        <p class="page-subtitle">Inspect classification behavior, generalization, and validation stability.</p>
      </div>
      <div class="header-actions">
        <button class="btn btn-outline" id="an-export-roc">↓ Export ROC SVG</button>
        <button class="btn btn-outline" id="an-export-pr">↓ Export PR SVG</button>
      </div>
    </div>

    <!-- Filter Row -->
    <div class="filter-strip-card">
      <div class="filter-group">
        <select id="an-exp-select" class="select-pill">
          ${completedExps.map(e => `<option value="${EL.fmt.esc(e.id)}" ${e.id === exp.id ? 'selected' : ''}>Experiment: ${EL.fmt.esc(e.id)} (${EL.fmt.esc(e.dataset_name)})</option>`).join('')}
        </select>
        <select id="an-model-select" class="select-pill">
          ${models.map(m => `<option value="${EL.fmt.esc(m.model_id)}" ${m.model_id === selectedModel.model_id ? 'selected' : ''}>Model: ${EL.fmt.esc(m.model_name)}</option>`).join('')}
        </select>
      </div>
      <span class="cell-muted" style="font-size:12.5px;">Held-out test n = ${proto.n_test} · ${EL.fmt.esc(proto.task_type)}</span>
    </div>

    <!-- Row 1: Confusion Matrix + ROC Curves + Precision-Recall Curves -->
    <div class="grid-3">
      <div class="card">
        <div class="card-header" style="margin-bottom:8px;">
          <div>
            <h3 class="card-title">Confusion matrix</h3>
            <p class="card-subtitle">${isBinary ? `Threshold ${analyticsThreshold.toFixed(2)}` : 'Argmax predictions'} · held-out test n = ${proto.n_test}</p>
          </div>
        </div>

        ${isBinary ? `
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:12px;color:#475569;">
            <span>Threshold:</span>
            <input type="range" id="an-thr-slider" min="0.15" max="0.85" step="0.05" value="${analyticsThreshold.toFixed(2)}" style="flex:1;accent-color:#0D9488;" />
            <strong class="tabular">${analyticsThreshold.toFixed(2)}</strong>
          </div>
          <div class="cm-grid">
            <div></div>
            <div class="cm-axis-label">Pred: ${EL.fmt.esc(proto.classes[0])}</div>
            <div class="cm-axis-label">Pred: ${EL.fmt.esc(proto.classes[1])}</div>

            <div class="cm-axis-label">Actual 0</div>
            <div class="cm-cell cm-tn">
              <div class="cm-cell-val tabular">${cmInfo.tn}</div>
              <div class="cm-cell-sub">True negative</div>
            </div>
            <div class="cm-cell cm-err">
              <div class="cm-cell-val tabular">${cmInfo.fp}</div>
              <div class="cm-cell-sub">False positive</div>
            </div>

            <div class="cm-axis-label">Actual 1</div>
            <div class="cm-cell cm-err">
              <div class="cm-cell-val tabular">${cmInfo.fn}</div>
              <div class="cm-cell-sub">False negative</div>
            </div>
            <div class="cm-cell cm-tp">
              <div class="cm-cell-val tabular">${cmInfo.tp}</div>
              <div class="cm-cell-sub">True positive</div>
            </div>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:12px;color:#475569;margin-top:8px;">
            <span>Accuracy <strong>${EL.fmt.pct(cmInfo.acc)}</strong></span>
            <span>Precision <strong>${EL.fmt.pct(cmInfo.prec)}</strong></span>
            <span>Recall <strong style="color:${cmInfo.rec < 0.7 ? '#DC2626' : '#0F766E'};">${EL.fmt.pct(cmInfo.rec)}</strong></span>
          </div>
          ${cmInfo.fn > 0 ? `<div style="margin-top:8px;font-size:11.5px;color:#B45309;background:#FEF3C7;padding:6px 9px;border-radius:6px;">Clinical note: ${cmInfo.fn} positive case${cmInfo.fn === 1 ? '' : 's'} missed (FN) at threshold ${analyticsThreshold.toFixed(2)}. Lowering threshold raises Recall.</div>` : ''}
        ` : `
          <div class="table-wrap" style="margin-top:8px;">
            <table class="data-table">
              <thead>
                <tr><th>Act \\ Pred</th>${proto.classes.map(c => `<th>${EL.fmt.esc(c)}</th>`).join('')}</tr>
              </thead>
              <tbody>
                ${selectedModel.confusion_matrix.map((row, ri) => `
                  <tr>
                    <td><strong>${EL.fmt.esc(proto.classes[ri])}</strong></td>
                    ${row.map((v, ci) => `<td class="tabular" style="${ri === ci ? 'background:#E6F6F2;font-weight:700;color:#0F766E;' : ''}">${v}</td>`).join('')}
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        `}
      </div>

      <div class="card">
        <div class="card-header" style="margin-bottom:8px;">
          <div>
            <h3 class="card-title">ROC curves</h3>
            <p class="card-subtitle">${isBinary ? 'True positive vs False positive rate' : 'One-vs-rest micro discrimination'}</p>
          </div>
        </div>
        ${EL.charts.multiCurve(rocCurves, { id: 'an-roc-svg', diagonal: true, xLabel: 'False positive rate' })}
      </div>

      <div class="card">
        <div class="card-header" style="margin-bottom:8px;">
          <div>
            <h3 class="card-title">Precision–Recall curves</h3>
            <p class="card-subtitle">Positive-class retrieval quality (crucial under imbalance)</p>
          </div>
        </div>
        ${EL.charts.multiCurve(prCurves, { id: 'an-pr-svg', diagonal: false, xLabel: 'Recall' })}
      </div>
    </div>

    <!-- Row 2: Performance Across Datasets + By Disease Category -->
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Performance across datasets</h3>
            <p class="card-subtitle">Best held-out F1-score in each completed dataset experiment</p>
          </div>
        </div>
        <div class="hbar-list">
          ${crossDs.map((d, i) => `
            <div class="hbar-row">
              <span class="hbar-label" title="${EL.fmt.esc(d.dataset_name)}">${EL.fmt.esc(d.dataset_name)}</span>
              <div class="hbar-track"><div class="hbar-fill" style="width:${(d.best_f1 * 100).toFixed(1)}%;background:${i % 2 === 0 ? '#0D9488' : '#112442'};"></div></div>
              <span class="hbar-val">${EL.fmt.pct(d.best_f1)}</span>
            </div>
          `).join('')}
        </div>
        <div style="font-size:11.5px;color:#64748B;margin-top:12px;">Different datasets have distinct class balances and clinical difficulty; compare ensemble families within each dataset.</div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Performance by disease category</h3>
            <p class="card-subtitle">Mean best-model F1-score across uploaded benchmark categories</p>
          </div>
        </div>
        <div class="hbar-list">
          ${byCat.map((c, i) => `
            <div class="hbar-row">
              <span class="hbar-label">${EL.fmt.esc(c.category)} (n=${c.count})</span>
              <div class="hbar-track"><div class="hbar-fill" style="width:${(c.mean_f1 * 100).toFixed(1)}%;background:${i % 2 === 0 ? '#0D9488' : '#112442'};"></div></div>
              <span class="hbar-val">${EL.fmt.pct(c.mean_f1)}</span>
            </div>
          `).join('')}
        </div>
        <div style="font-size:11.5px;color:#64748B;margin-top:12px;">Unweighted category means · exploratory academic summary across completed runs.</div>
      </div>
    </div>

    <!-- Row 3: Cross-Validation Results + Hyperparameter Optimization -->
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Cross-validation results</h3>
            <p class="card-subtitle">${EL.fmt.esc(selectedModel.model_name)} · ${proto.cv_folds} stratified folds × ${proto.cv_repeats} repeats (training partition only)</p>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Fold</th><th>Accuracy</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th></tr>
            </thead>
            <tbody>
              ${(selectedModel.cv_fold_table || []).map(f => `
                <tr>
                  <td><strong>${f.fold}</strong></td>
                  <td class="tabular">${EL.fmt.pct(f.accuracy)}</td>
                  <td class="tabular">${EL.fmt.pct(f.recall)}</td>
                  <td class="tabular">${EL.fmt.pct(f.f1)}</td>
                  <td class="tabular">${EL.fmt.dec(f.roc_auc, 3)}</td>
                </tr>
              `).join('')}
              <tr class="row-top">
                <td><strong>Mean ± SD</strong></td>
                <td class="tabular"><strong>${EL.fmt.pct(selectedModel.cv_metrics.accuracy.mean)} ± ${(selectedModel.cv_metrics.accuracy.std * 100).toFixed(1)}%</strong></td>
                <td class="tabular"><strong>${EL.fmt.pct(selectedModel.cv_metrics.recall.mean)} ± ${(selectedModel.cv_metrics.recall.std * 100).toFixed(1)}%</strong></td>
                <td class="tabular"><strong>${EL.fmt.pct(selectedModel.cv_metrics.f1.mean)} ± ${(selectedModel.cv_metrics.f1.std * 100).toFixed(1)}%</strong></td>
                <td class="tabular"><strong>${EL.fmt.dec(selectedModel.cv_metrics.roc_auc.mean, 3)} ± ${EL.fmt.dec(selectedModel.cv_metrics.roc_auc.std, 3)}</strong></td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Hyperparameter optimization</h3>
            <p class="card-subtitle">${proto.enable_tuning ? `GridSearchCV / RandomSearch · ranked by validation ${EL.fmt.esc(EL.fmt.metricLabel(proto.primary_metric))}` : 'Standard tuned defaults used (enable GridSearchCV in Model Training to view search grid)'}</p>
          </div>
        </div>
        ${selectedModel.tuning_results && selectedModel.tuning_results.length ? `
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr><th>Rank</th><th>Hyperparameters</th><th>Mean CV Score</th></tr>
              </thead>
              <tbody>
                ${selectedModel.tuning_results.map(tr => `
                  <tr class="${tr.rank === 1 ? 'row-top' : ''}">
                    <td><strong>0${tr.rank}${tr.rank === 1 ? ' ✓' : ''}</strong></td>
                    <td><code>${EL.fmt.esc(Object.entries(tr.params).map(([k, v]) => `${k}=${v}`).join(' · '))}</code></td>
                    <td class="tabular"><strong>${EL.fmt.metricVal(proto.primary_metric, tr.mean_score)}</strong></td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
          <div class="info-banner" style="margin-top:12px;margin-bottom:0;background:#E6F6F2;border-color:#99F6E4;color:#0F766E;">
            <span><strong>Best:</strong> ${EL.fmt.esc(Object.entries(selectedModel.best_params || {}).map(([k, v]) => `${k} = ${v}`).join(' · '))}</span>
          </div>
        ` : `
          <div style="padding:28px 16px;text-align:center;color:#64748B;font-size:13px;">
            Hyperparameter search was disabled for this run.<br/>
            Turn on <strong>Enable GridSearchCV</strong> in Step 04 of Model Training to log top candidate grids.
          </div>
        `}
      </div>
    </div>
  `;

  EL.charts.bindTooltips(root);

  root.querySelector('#an-exp-select')?.addEventListener('change', async e => {
    await EL.app.selectExperiment(e.target.value);
    EL.state.analyticsModelId = null;
    EL.views.renderAnalytics(root);
  });
  root.querySelector('#an-model-select')?.addEventListener('change', e => {
    EL.state.analyticsModelId = e.target.value;
    EL.views.renderAnalytics(root);
  });
  root.querySelector('#an-thr-slider')?.addEventListener('input', e => {
    EL.state.analyticsThreshold = Number(e.target.value);
    EL.views.renderAnalytics(root);
  });
  root.querySelector('#an-export-roc')?.addEventListener('click', () => {
    EL.ui.downloadSvg(document.getElementById('an-roc-svg'), `${exp.id}_roc_curves`, 'SVG');
  });
  root.querySelector('#an-export-pr')?.addEventListener('click', () => {
    EL.ui.downloadSvg(document.getElementById('an-pr-svg'), `${exp.id}_pr_curves`, 'SVG');
  });
};

EL.views._computeThresholdCM = function (yTest, model, threshold, isBinary) {
  if (!isBinary || !model.test_pos_proba || !yTest) {
    const cm = model.confusion_matrix || [[0, 0], [0, 0]];
    return {
      tn: cm[0]?.[0] || 0, fp: cm[0]?.[1] || 0, fn: cm[1]?.[0] || 0, tp: cm[1]?.[1] || 0,
      acc: model.test_metrics.accuracy, prec: model.test_metrics.precision, rec: model.test_metrics.recall,
    };
  }
  let tn = 0, fp = 0, fn = 0, tp = 0;
  for (let i = 0; i < yTest.length; i++) {
    const actual = yTest[i];
    const pred = model.test_pos_proba[i] >= threshold ? 1 : 0;
    if (actual === 0 && pred === 0) tn++;
    else if (actual === 0 && pred === 1) fp++;
    else if (actual === 1 && pred === 0) fn++;
    else tp++;
  }
  const tot = Math.max(1, tn + fp + fn + tp);
  const acc = (tn + tp) / tot;
  const prec = (tp + fp) ? tp / (tp + fp) : 0;
  const rec = (tp + fn) ? tp / (tp + fn) : 0;
  return { tn, fp, fn, tp, acc, prec, rec };
};


/* =========================================================================
   SCREEN 6: EXPLAINABILITY (Global SHAP + Patient Prediction & Local SHAP)
   ========================================================================= */
EL.views.renderExplainability = async function (root) {
  const { experiments, activeExperimentDetail, explainTab, explainModelId } = EL.state;
  const completedExps = experiments.filter(e => e.status === 'Completed');
  const exp = (activeExperimentDetail && activeExperimentDetail.status === 'Completed') ? activeExperimentDetail : null;

  if (!exp) {
    root.innerHTML = `
      <div class="page-header">
        <div>
          <h2 class="page-heading">Understand what drives the model</h2>
          <p class="page-subtitle">Explore global feature importance, SHAP distributions, and single-patient multi-family risk predictions.</p>
        </div>
      </div>
      <div class="empty-card">
        <h3 class="empty-title">No trained models available to explain</h3>
        <p class="empty-desc">Run a benchmark experiment first to unlock global SHAP summary plots, algorithm comparisons, and the interactive Patient Risk Predictor (Bagging vs Boosting vs Stacking).</p>
        <button class="btn btn-primary" data-go="training">Go to Model Training →</button>
      </div>
    `;
    root.querySelectorAll('[data-go]').forEach(b => b.addEventListener('click', () => EL.app.navigate(b.getAttribute('data-go'))));
    return;
  }

  const res = exp.results;
  const models = res.models || [];
  const chosenModel = models.find(m => m.model_id === explainModelId) || models[0];
  EL.state.explainModelId = chosenModel.model_id;

  const modelA = models.find(m => m.model_id === EL.state.explainCompareModelA) || models[0];
  const modelB = models.find(m => m.model_id === EL.state.explainCompareModelB) || models[Math.min(1, models.length - 1)];
  EL.state.explainCompareModelA = modelA.model_id;
  EL.state.explainCompareModelB = modelB.model_id;

  root.innerHTML = `
    <div class="page-header">
      <div>
        <h2 class="page-heading">Understand what drives the model</h2>
        <p class="page-subtitle">Explore influential clinical variables, SHAP attributions, and one-patient multi-family risk consensus.</p>
      </div>
      <div class="header-actions">
        ${explainTab === 'global'
          ? '<button class="btn btn-outline" id="ex-export-shap">↓ Export SHAP SVG</button>'
          : ''}
      </div>
    </div>

    <!-- Mode Switcher: Figma Global Explainability + Slide 23 Patient Risk Predictor -->
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:14px;">
      <div class="tab-bar" style="margin-bottom:0;">
        <button class="tab-btn ${explainTab === 'global' ? 'active' : ''}" data-ex-tab="global">Global Explainability &amp; SHAP</button>
        <button class="tab-btn ${explainTab === 'predict' ? 'active' : ''}" data-ex-tab="predict">Patient Predictor &amp; Local SHAP (3-Family Consensus)</button>
      </div>
      <div class="filter-group">
        <select id="ex-exp-select" class="select-pill">
          ${completedExps.map(e => `<option value="${EL.fmt.esc(e.id)}" ${e.id === exp.id ? 'selected' : ''}>${EL.fmt.esc(e.id)} · ${EL.fmt.esc(e.dataset_name)}</option>`).join('')}
        </select>
        <select id="ex-model-select" class="select-pill">
          ${models.map(m => `<option value="${EL.fmt.esc(m.model_id)}" ${m.model_id === chosenModel.model_id ? 'selected' : ''}>Model: ${EL.fmt.esc(m.model_name)}</option>`).join('')}
        </select>
      </div>
    </div>

    <div class="info-banner">
      <span>Feature importance and SHAP values reflect model behavior, not medical causation. Decision support &amp; academic research only — the doctor decides.</span>
    </div>

    <div id="ex-tab-body"></div>
  `;

  root.querySelectorAll('[data-ex-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      EL.state.explainTab = btn.getAttribute('data-ex-tab');
      EL.views.renderExplainability(root);
    });
  });
  root.querySelector('#ex-exp-select')?.addEventListener('change', async e => {
    await EL.app.selectExperiment(e.target.value);
    EL.state.explainModelId = null;
    EL.state.explainCompareModelA = null;
    EL.state.explainCompareModelB = null;
    EL.views.renderExplainability(root);
  });
  root.querySelector('#ex-model-select')?.addEventListener('change', e => {
    EL.state.explainModelId = e.target.value;
    EL.views.renderExplainability(root);
  });

  const tabBody = root.querySelector('#ex-tab-body');
  if (explainTab === 'global') {
    await EL.views._renderGlobalExplainability(tabBody, exp, chosenModel, modelA, modelB, root);
  } else {
    EL.views._renderPatientPredictor(tabBody, exp, chosenModel);
  }
};

EL.views._renderGlobalExplainability = async function (container, exp, chosenModel, modelA, modelB, root) {
  const models = exp.results.models;
  const featImp = chosenModel.feature_importance || [];
  const top7 = featImp.slice(0, 7);
  const otherSum = featImp.slice(7).reduce((acc, x) => acc + x.importance, 0);
  const barItems = otherSum > 0.001 ? [...top7, { feature: `Other (${featImp.length - 7})`, importance: Number(otherSum.toFixed(4)) }] : top7;
  const maxImp = Math.max(0.05, ...barItems.map(x => x.importance));

  const cachedShap = exp.results.shap_summaries && exp.results.shap_summaries[chosenModel.model_id];

  container.innerHTML = `
    <!-- Row 1: Feature Importance + Real SHAP Summary Beeswarm -->
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Feature importance</h3>
            <p class="card-subtitle">${EL.fmt.esc(chosenModel.model_name)} · normalized global importance across clinical features</p>
          </div>
        </div>
        <div class="hbar-list">
          ${barItems.map((f, idx) => `
            <div class="hbar-row">
              <span class="hbar-label" title="${EL.fmt.esc(f.feature)}">${EL.fmt.esc(f.feature)}</span>
              <div class="hbar-track"><div class="hbar-fill" style="width:${((f.importance / maxImp) * 100).toFixed(1)}%;background:${idx < 3 ? '#0D9488' : '#112442'};"></div></div>
              <span class="hbar-val">${f.importance.toFixed(2)}</span>
            </div>
          `).join('')}
        </div>
        <div style="font-size:11.5px;color:#64748B;margin-top:14px;">Importance is normalized to sum to 1.00 across all original input features.</div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">SHAP summary</h3>
            <p class="card-subtitle">${EL.fmt.esc(chosenModel.model_name)} · computed test-set SHAP impact distribution</p>
          </div>
          <span class="badge badge-teal">Computed SHAP</span>
        </div>
        <div id="ex-shap-container">
          ${cachedShap ? EL.charts.shapBeeswarm(cachedShap, { id: 'ex-shap-svg' }) : '<div style="padding:52px 20px;text-align:center;color:#64748B;">Computing SHAP values for this model...</div>'}
        </div>
      </div>
    </div>

    <!-- Row 2: Top 3 Influential Features -->
    <div style="margin-bottom:10px;font-size:15px;font-weight:700;color:#112442;">Top influential features</div>
    <div class="grid-3">
      ${featImp.slice(0, 3).map((f, idx) => `
        <div class="card" style="padding:16px 18px;">
          <div style="font-size:12px;font-weight:700;color:#0D9488;margin-bottom:4px;">0${idx + 1} &nbsp;<span style="color:#112442;font-size:15px;">${EL.fmt.esc(f.feature)}</span></div>
          <div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:4px;">Relative weight: ${(f.importance * 100).toFixed(1)}%</div>
          <div style="font-size:12px;color:#64748B;">Ranked #${idx + 1} predictor in ${EL.fmt.esc(chosenModel.model_name)} on ${EL.fmt.esc(exp.dataset_name)}.</div>
        </div>
      `).join('')}
    </div>

    <!-- Row 3: How do algorithms compare? -->
    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">How do algorithms compare?</h3>
          <p class="card-subtitle">Top 7 features · normalized importance side-by-side comparison</p>
        </div>
        <div class="filter-group">
          <select id="ex-cmp-a" class="select-pill">
            ${models.map(m => `<option value="${EL.fmt.esc(m.model_id)}" ${m.model_id === modelA.model_id ? 'selected' : ''}>${EL.fmt.esc(m.model_name)}</option>`).join('')}
          </select>
          <select id="ex-cmp-b" class="select-pill">
            ${models.map(m => `<option value="${EL.fmt.esc(m.model_id)}" ${m.model_id === modelB.model_id ? 'selected' : ''}>${EL.fmt.esc(m.model_name)}</option>`).join('')}
          </select>
        </div>
      </div>
      ${EL.charts.pairedImportance(modelA, modelB)}
      <div style="font-size:11.5px;color:#64748B;margin-top:8px;">Impurity importance, gain, and permutation importance are model-specific; normalized values support comparative exploration, not causal proof.</div>
    </div>
  `;

  EL.charts.bindTooltips(container);

  container.querySelector('#ex-cmp-a')?.addEventListener('change', e => {
    EL.state.explainCompareModelA = e.target.value;
    EL.views.renderExplainability(root);
  });
  container.querySelector('#ex-cmp-b')?.addEventListener('change', e => {
    EL.state.explainCompareModelB = e.target.value;
    EL.views.renderExplainability(root);
  });
  root.querySelector('#ex-export-shap')?.addEventListener('click', () => {
    EL.ui.downloadSvg(document.getElementById('ex-shap-svg'), `${exp.id}_shap_${chosenModel.model_id}`, 'SVG');
  });

  // Fetch SHAP on demand if not already cached
  if (!cachedShap) {
    try {
      const freshShap = await EL.api.getShap(exp.id, chosenModel.model_id);
      exp.results.shap_summaries = exp.results.shap_summaries || {};
      exp.results.shap_summaries[chosenModel.model_id] = freshShap;
      const box = container.querySelector('#ex-shap-container');
      if (box) {
        box.innerHTML = EL.charts.shapBeeswarm(freshShap, { id: 'ex-shap-svg' });
        EL.charts.bindTooltips(box);
      }
    } catch (err) {
      const box = container.querySelector('#ex-shap-container');
      if (box) box.innerHTML = `<div class="cell-muted" style="padding:32px;text-align:center;">${EL.fmt.esc(err.message)}</div>`;
    }
  }
};

/* Slide 23: One Patient, Three Opinions (Bagging / Boosting / Stacking) + Local SHAP Waterfall */
EL.views._renderPatientPredictor = function (container, exp, chosenModel) {
  const schema = exp.results.feature_schema || [];
  const samples = exp.results.sample_patients || [];

  container.innerHTML = `
    <div class="grid-2" style="align-items:start;">
      <!-- Left: Patient Clinical Input Form -->
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Patient clinical profile</h3>
            <p class="card-subtitle">${EL.fmt.esc(exp.dataset_name)} · enter patient measurements or load a held-out test patient</p>
          </div>
          ${samples.length ? `
            <select id="pred-sample-select" class="select-pill" style="max-width:210px;">
              <option value="">Load test patient…</option>
              ${samples.map((sp, i) => `<option value="${i}">${EL.fmt.esc(sp.label)}</option>`).join('')}
            </select>
          ` : ''}
        </div>

        <form id="pred-patient-form">
          <div class="form-row-2" style="max-height:430px;overflow-y:auto;padding-right:4px;">
            ${schema.map(f => `
              <div>
                <label class="form-label">${EL.fmt.esc(f.name)}</label>
                ${f.type === 'numeric'
                  ? `<input type="number" step="any" name="${EL.fmt.esc(f.name)}" class="form-control pred-field" value="${EL.fmt.esc(f.default)}" />`
                  : `<select name="${EL.fmt.esc(f.name)}" class="form-control pred-field">
                       ${(f.options || []).map(o => `<option value="${EL.fmt.esc(o)}" ${o === f.default ? 'selected' : ''}>${EL.fmt.esc(o)}</option>`).join('')}
                     </select>`}
              </div>
            `).join('')}
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-top:14px;padding-top:12px;border-top:1px solid #F1F5F9;">
            <div style="display:flex;align-items:center;gap:8px;font-size:12.5px;color:#475569;">
              <span>Risk threshold:</span>
              <input id="pred-threshold" type="number" min="0.1" max="0.9" step="0.05" value="0.50" class="select-pill" style="width:74px;" />
            </div>
            <button type="submit" class="btn btn-primary" id="pred-submit-btn">Predict Risk &amp; Explain →</button>
          </div>
        </form>
      </div>

      <!-- Right: Risk by Family + Local SHAP Waterfall -->
      <div id="pred-output-panel">
        <div class="card" style="text-align:center;padding:48px 24px;color:#64748B;">
          <div style="font-weight:700;color:#112442;font-size:16px;margin-bottom:6px;">One patient, three ensemble opinions</div>
          <p style="margin:0 0 14px;font-size:13px;">Click <strong>Predict Risk &amp; Explain</strong> (or pick a test patient above) to compare risk estimates across Bagging, Boosting, and Stacking and inspect local SHAP feature contributions.</p>
        </div>
      </div>
    </div>
  `;

  const form = container.querySelector('#pred-patient-form');

  const runPrediction = async () => {
    const btn = container.querySelector('#pred-submit-btn');
    const out = container.querySelector('#pred-output-panel');
    btn.disabled = true;
    btn.textContent = 'Computing risk & SHAP...';
    const patient = {};
    form.querySelectorAll('.pred-field').forEach(el => { patient[el.name] = el.value; });
    const threshold = Number(container.querySelector('#pred-threshold')?.value) || 0.50;

    try {
      const pred = await EL.api.predictPatient(exp.id, {
        patient,
        threshold,
        model_id: chosenModel.model_id,
      });

      out.innerHTML = `
        <div class="card" style="margin-bottom:16px;">
          <div class="card-header" style="margin-bottom:10px;">
            <div>
              <h3 class="card-title">Risk, by ensemble family</h3>
              <p class="card-subtitle">Comparing Bagging, Boosting, Stacking &amp; Baseline opinions on this patient</p>
            </div>
          </div>

          <div class="consensus-banner ${EL.fmt.esc(pred.consensus_status)}">
            <span>${EL.fmt.esc(pred.consensus)}</span>
            <span style="font-size:12px;font-weight:600;">Threshold ${(pred.threshold * 100).toFixed(0)}%</span>
          </div>

          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin-bottom:14px;">
            ${pred.family_opinions.map(f => `
              <div class="opinion-card ${f.is_high_risk ? 'high' : 'low'}">
                <div style="font-size:11.5px;font-weight:700;color:#64748B;text-transform:uppercase;">${EL.fmt.esc(f.family)}</div>
                <div class="tabular" style="font-size:24px;font-weight:700;color:${f.is_high_risk ? '#DC2626' : '#0F766E'};margin:3px 0;">${EL.fmt.pct(f.probability)}</div>
                <div style="font-size:12px;color:#475569;">${EL.fmt.esc(f.verdict)} · ${f.models_count} model${f.models_count === 1 ? '' : 's'}</div>
              </div>
            `).join('')}
          </div>

          <details style="font-size:12.5px;color:#475569;">
            <summary style="cursor:pointer;font-weight:600;color:#112442;">View all ${pred.model_predictions.length} individual model probabilities</summary>
            <div class="table-wrap" style="margin-top:8px;">
              <table class="data-table">
                <thead><tr><th>Model</th><th>Family</th><th>Probability</th><th>Prediction</th></tr></thead>
                <tbody>
                  ${pred.model_predictions.map(m => `
                    <tr>
                      <td><strong>${EL.fmt.esc(m.model_name)}</strong></td>
                      <td>${EL.fmt.esc(m.family)}</td>
                      <td class="tabular"><strong>${EL.fmt.pct(m.probability)}</strong></td>
                      <td>${EL.fmt.esc(m.predicted_class)}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </details>
        </div>

        <div class="card">
          <div class="card-header" style="margin-bottom:12px;">
            <div>
              <h3 class="card-title">Why? (Local SHAP explanation)</h3>
              <p class="card-subtitle">${EL.fmt.esc(pred.local_shap.model_name)} · ${EL.fmt.esc(pred.local_shap.method)}</p>
            </div>
          </div>
          ${EL.charts.localShapBars(pred.local_shap)}
          <div style="margin-top:12px;padding:9px 12px;border-radius:8px;background:#F8FAFC;border:1px solid #E2E8F0;font-size:12px;color:#475569;font-weight:600;">
            ${EL.fmt.esc(pred.disclaimer)}
          </div>
        </div>
      `;
    } catch (err) {
      EL.ui.toast(err.message, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Predict Risk & Explain →';
    }
  };

  form.addEventListener('submit', e => {
    e.preventDefault();
    runPrediction();
  });

  container.querySelector('#pred-sample-select')?.addEventListener('change', e => {
    const idx = e.target.value;
    if (idx === '') return;
    const sp = samples[Number(idx)];
    if (!sp) return;
    form.querySelectorAll('.pred-field').forEach(el => {
      if (sp.values[el.name] !== undefined) el.value = sp.values[el.name];
    });
    runPrediction();
  });
};
