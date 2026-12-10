/* EnsembleLab Application Controller — Routing, Global Search, Polling & Sync */

window.EL = window.EL || {};

const ROUTE_TITLES = {
  overview: 'Research Dashboard',
  datasets: 'Dataset Management',
  training: 'Model Training',
  comparison: 'Model Comparison',
  analytics: 'Performance Analytics',
  explainability: 'Explainability',
  history: 'Experiments History',
  report: 'Research Report',
};

EL.app = {
  async init() {
    this.bindGlobalChrome();
    try {
      await this.refreshBootstrap();
      this.renderCurrentView();
      // Resume polling if any experiment is currently running
      const running = EL.state.experiments.find(e => e.status === 'Running');
      if (running) this.startPollingExperiment(running.id);
    } catch (err) {
      document.getElementById('workspace-root').innerHTML = `
        <div class="empty-card">
          <h3 class="empty-title">Could not connect to EnsembleLab backend</h3>
          <p class="empty-desc">${EL.fmt.esc(err.message)}</p>
        </div>
      `;
    }
  },

  bindGlobalChrome() {
    // Sidebar navigation
    document.querySelectorAll('[data-nav]').forEach(el => {
      el.addEventListener('click', () => this.navigate(el.getAttribute('data-nav')));
    });

    // Settings modal trigger
    document.getElementById('btn-open-settings')?.addEventListener('click', () => {
      EL.views.openSettingsModal();
    });
    document.getElementById('topbar-profile')?.addEventListener('click', () => {
      EL.views.openSettingsModal();
    });

    // Close modal on backdrop click or Escape
    document.getElementById('modal-backdrop')?.addEventListener('click', e => {
      if (e.target.id === 'modal-backdrop') EL.ui.closeModal();
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') EL.ui.closeModal();
    });

    // Global dataset selector in topbar
    document.getElementById('global-dataset-select')?.addEventListener('change', async e => {
      const val = e.target.value;
      if (val === '__upload__') {
        EL.views.openUploadDatasetModal();
        this.syncTopbarChrome();
        return;
      }
      if (val) {
        await this.selectDataset(val);
        this.renderCurrentView();
      }
    });

    // Global workspace search
    const searchInput = document.getElementById('global-search-input');
    const searchDrop = document.getElementById('global-search-results');
    searchInput?.addEventListener('input', () => {
      const q = searchInput.value.trim().toLowerCase();
      if (!q) {
        searchDrop.classList.add('hidden');
        return;
      }
      const hits = [];
      EL.state.datasets.forEach(d => {
        if (d.name.toLowerCase().includes(q) || d.category.toLowerCase().includes(q)) {
          hits.push({ type: 'Dataset', title: d.name, sub: d.category, action: async () => { await this.selectDataset(d.id); this.navigate('datasets'); } });
        }
      });
      EL.state.experiments.forEach(e => {
        if (e.id.toLowerCase().includes(q) || e.name.toLowerCase().includes(q) || e.dataset_name.toLowerCase().includes(q)) {
          hits.push({ type: 'Experiment', title: `${e.id} · ${e.dataset_name}`, sub: e.status, action: async () => { await this.selectExperiment(e.id); this.navigate('comparison'); } });
        }
      });
      EL.state.algorithms.forEach(a => {
        if (a.name.toLowerCase().includes(q) || a.family.toLowerCase().includes(q)) {
          hits.push({ type: 'Algorithm', title: a.name, sub: a.family, action: () => this.navigate('training') });
        }
      });

      if (!hits.length) {
        searchDrop.innerHTML = '<div style="padding:10px;font-size:12.5px;color:#64748B;">No matching items in workspace.</div>';
      } else {
        searchDrop.innerHTML = hits.slice(0, 8).map((h, i) => `
          <div class="search-hit" data-hit="${i}">
            <div>
              <div style="font-weight:600;color:#112442;">${EL.fmt.esc(h.title)}</div>
              <div style="font-size:11.5px;color:#64748B;">${EL.fmt.esc(h.sub)}</div>
            </div>
            <span class="search-hit-type">${h.type}</span>
          </div>
        `).join('');
        searchDrop.querySelectorAll('.search-hit').forEach(el => {
          el.addEventListener('click', async () => {
            searchDrop.classList.add('hidden');
            searchInput.value = '';
            await hits[Number(el.getAttribute('data-hit'))].action();
          });
        });
      }
      searchDrop.classList.remove('hidden');
    });

    document.addEventListener('click', e => {
      if (!e.target.closest('.topbar-search-wrap')) {
        searchDrop?.classList.add('hidden');
      }
    });

    // Notification bell
    document.getElementById('btn-notifications')?.addEventListener('click', () => {
      const running = EL.state.experiments.filter(e => e.status === 'Running');
      const recent = EL.state.experiments.slice(0, 4);
      EL.ui.openModal(`
        <div class="modal-header">
          <h3 style="margin:0;color:#112442;">Workspace Activity</h3>
          <button class="modal-close" onclick="EL.ui.closeModal()">×</button>
        </div>
        ${running.length ? `<div class="info-banner"><span class="badge badge-blue">RUNNING</span><span>${EL.fmt.esc(running[0].id)}: ${EL.fmt.esc(running[0].progress_message)} (${running[0].progress}%)</span></div>` : ''}
        ${recent.length ? `
          <div class="kv-list">
            ${recent.map(e => `
              <div class="kv-row">
                <div><strong>${EL.fmt.esc(e.id)}</strong> · ${EL.fmt.esc(e.dataset_name)}</div>
                <div>${EL.fmt.statusBadge(e.status)}</div>
              </div>
            `).join('')}
          </div>
        ` : '<div class="cell-muted">No recent experiment runs yet. Upload a dataset and run your first experiment.</div>'}
      `, 'modal-sm');
    });
  },

  async refreshBootstrap() {
    const data = await EL.api.bootstrap();
    EL.state.settings = data.settings;
    EL.state.algorithms = data.algorithms;
    EL.state.metrics = data.metrics;
    EL.state.categories = data.categories;
    EL.state.datasets = data.datasets;
    EL.state.experiments = data.experiments;
    EL.state.analyticsRollup = data.analytics_rollup || { by_dataset: [], by_category: [], family_wins: {} };

    // Ensure activeDatasetId stays valid
    if (EL.state.datasets.length) {
      const stillExists = EL.state.datasets.some(d => d.id === EL.state.activeDatasetId);
      if (!stillExists) {
        await this.selectDataset(EL.state.datasets[0].id);
      } else if (!EL.state.activeDatasetDetail) {
        await this.selectDataset(EL.state.activeDatasetId);
      }
    } else {
      EL.state.activeDatasetId = null;
      EL.state.activeDatasetDetail = null;
    }

    // Ensure activeExperimentId stays valid (prefer latest Completed experiment)
    const completed = EL.state.experiments.filter(e => e.status === 'Completed');
    if (EL.state.experiments.length) {
      const validExp = EL.state.experiments.some(e => e.id === EL.state.activeExperimentId);
      if (!validExp) {
        const pick = completed[0] || EL.state.experiments[0];
        await this.selectExperiment(pick.id);
      } else if (!EL.state.activeExperimentDetail) {
        await this.selectExperiment(EL.state.activeExperimentId);
      }
    } else {
      EL.state.activeExperimentId = null;
      EL.state.activeExperimentDetail = null;
    }

    this.syncTopbarChrome();
  },

  async selectDataset(id) {
    EL.state.activeDatasetId = id;
    try {
      EL.state.activeDatasetDetail = await EL.api.getDataset(id);
    } catch {
      EL.state.activeDatasetDetail = null;
    }
    this.syncTopbarChrome();
  },

  async selectExperiment(id) {
    EL.state.activeExperimentId = id;
    try {
      EL.state.activeExperimentDetail = await EL.api.getExperiment(id);
    } catch {
      EL.state.activeExperimentDetail = null;
    }
  },

  syncTopbarChrome() {
    const sel = document.getElementById('global-dataset-select');
    if (sel) {
      if (!EL.state.datasets.length) {
        sel.innerHTML = '<option value="">No datasets uploaded</option><option value="__upload__">+ Upload Dataset...</option>';
      } else {
        sel.innerHTML = EL.state.datasets.map(d =>
          `<option value="${EL.fmt.esc(d.id)}" ${d.id === EL.state.activeDatasetId ? 'selected' : ''}>${EL.fmt.esc(d.name)}</option>`
        ).join('') + '<option value="__upload__">+ Upload Dataset...</option>';
      }
    }
    const s = EL.state.settings;
    if (s) {
      document.getElementById('topbar-user-name').textContent = s.researcher_name || 'EnsembleLab Team';
      document.getElementById('topbar-user-role').textContent = s.researcher_role || 'ML Research Group';
    }
    const dot = document.getElementById('notif-dot');
    const hasRunning = EL.state.experiments.some(e => e.status === 'Running');
    if (dot) dot.classList.toggle('hidden', !hasRunning);
  },

  navigate(route) {
    EL.state.route = route;
    document.querySelectorAll('.nav-item[data-nav]').forEach(btn => {
      btn.classList.toggle('active', btn.getAttribute('data-nav') === route);
    });
    document.getElementById('topbar-title').textContent = ROUTE_TITLES[route] || 'EnsembleLab';
    this.renderCurrentView();
    window.scrollTo(0, 0);
  },

  renderCurrentView() {
    const root = document.getElementById('workspace-root');
    const r = EL.state.route;
    if (r === 'overview') EL.views.renderOverview(root);
    else if (r === 'datasets') EL.views.renderDatasets(root);
    else if (r === 'training') EL.views.renderTraining(root);
    else if (r === 'comparison') EL.views.renderComparison(root);
    else if (r === 'analytics') EL.views.renderAnalytics(root);
    else if (r === 'explainability') EL.views.renderExplainability(root);
    else if (r === 'history') EL.views.renderHistory(root);
    else if (r === 'report') EL.views.renderReport(root);
  },

  startPollingExperiment(expId) {
    if (EL.state.runningPollTimer) clearInterval(EL.state.runningPollTimer);
    EL.state.runningPollTimer = setInterval(async () => {
      try {
        const exp = await EL.api.getExperiment(expId);
        // Update live progress UI if on training screen
        const fill = document.getElementById('tr-prog-fill');
        const txt = document.getElementById('tr-prog-text');
        const st = document.getElementById('tr-prog-status');
        const steps = document.getElementById('tr-prog-steps');
        if (fill) fill.style.width = `${exp.progress || 0}%`;
        if (txt) txt.textContent = `${exp.progress || 0}% · ${exp.progress_message || ''}`;
        if (st) {
          st.textContent = exp.status;
          st.className = `badge ${exp.status === 'Completed' ? 'badge-teal' : exp.status === 'Failed' ? 'badge-red' : 'badge-blue'}`;
        }
        if (steps) steps.innerHTML = EL.views._renderProgressSteps(exp.progress_step || 1, exp.status);

        if (exp.status === 'Completed' || exp.status === 'Failed') {
          clearInterval(EL.state.runningPollTimer);
          EL.state.runningPollTimer = null;
          await this.refreshBootstrap();
          await this.selectExperiment(exp.id);
          if (exp.status === 'Completed') {
            EL.ui.toast(`Experiment ${exp.id} completed! Best model: ${exp.results.summary.best_model_name}`, 'success');
            if (EL.state.route === 'training') {
              this.navigate('comparison');
            } else {
              this.renderCurrentView();
            }
          } else {
            EL.ui.toast(`Experiment ${exp.id} failed: ${exp.error}`, 'error');
            this.renderCurrentView();
          }
        }
      } catch {
        clearInterval(EL.state.runningPollTimer);
        EL.state.runningPollTimer = null;
      }
    }, 900);
  },
};

document.addEventListener('DOMContentLoaded', () => EL.app.init());
