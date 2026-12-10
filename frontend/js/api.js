/* EnsembleLab API Client & Global Workspace State */

window.EL = window.EL || {};

EL.state = {
  route: 'overview',
  settings: null,
  algorithms: [],
  metrics: [],
  categories: [],
  datasets: [],
  experiments: [],
  analyticsRollup: { by_dataset: [], by_category: [], family_wins: {} },

  activeDatasetId: null,
  activeDatasetDetail: null,
  activeExperimentId: null,
  activeExperimentDetail: null,

  // Screen-specific filter states
  datasetCategoryFilter: 'All',
  datasetSearch: '',
  compareFamily: 'All',
  compareMetric: 'f1',
  compareSortBy: 'f1',
  analyticsModelId: null,
  analyticsThreshold: 0.5,
  explainTab: 'global', // 'global' | 'predict'
  explainModelId: null,
  explainCompareModelA: null,
  explainCompareModelB: null,
  historyStatusFilter: 'All',
  historyDatasetFilter: 'All',
  historySearch: '',
  historySelectedIds: [],
  historyPage: 1,
  reportTitle: '',
  reportFormat: 'SVG',
  reportSections: {
    methodology: true,
    dataset: true,
    comparison: true,
    evaluation: true,
    visuals: true,
    reproducibility: true,
  },

  runningPollTimer: null,
};

EL.api = {
  async request(url, opts = {}) {
    const res = await fetch(url, opts);
    const contentType = res.headers.get('content-type') || '';
    const data = contentType.includes('application/json') ? await res.json() : await res.text();
    if (!res.ok) {
      const msg = (data && data.error) ? data.error : `HTTP ${res.status}`;
      throw new Error(msg);
    }
    return data;
  },

  bootstrap() {
    return this.request('/api/bootstrap');
  },

  saveSettings(payload) {
    return this.request('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  resetWorkspace() {
    return this.request('/api/workspace/reset', { method: 'POST' });
  },

  previewDataset(formData) {
    return this.request('/api/datasets/preview', { method: 'POST', body: formData });
  },

  uploadDataset(formData) {
    return this.request('/api/datasets/upload', { method: 'POST', body: formData });
  },

  getDataset(id) {
    return this.request(`/api/datasets/${encodeURIComponent(id)}`);
  },

  updateDataset(id, payload) {
    return this.request(`/api/datasets/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  deleteDataset(id) {
    return this.request(`/api/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },

  runExperiment(payload) {
    return this.request('/api/experiments/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  getExperiment(id) {
    return this.request(`/api/experiments/${encodeURIComponent(id)}`);
  },

  deleteExperiment(id) {
    return this.request(`/api/experiments/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },

  getShap(expId, modelId) {
    return this.request(`/api/experiments/${encodeURIComponent(expId)}/shap/${encodeURIComponent(modelId)}`);
  },

  predictPatient(expId, payload) {
    return this.request(`/api/experiments/${encodeURIComponent(expId)}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },
};

/* Utility Helpers */
EL.fmt = {
  esc(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  },
  pct(v, decimals = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
    return `${(Number(v) * 100).toFixed(decimals)}%`;
  },
  dec(v, decimals = 3) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
    return Number(v).toFixed(decimals);
  },
  metricVal(metricId, v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
    if (metricId === 'roc_auc' || metricId === 'auprc') return Number(v).toFixed(3);
    return `${(Number(v) * 100).toFixed(1)}%`;
  },
  metricLabel(metricId) {
    const found = EL.state.metrics.find(m => m.id === metricId);
    return found ? found.label : metricId;
  },
  num(v) {
    if (v === null || v === undefined) return '—';
    return Number(v).toLocaleString();
  },
  time(s) {
    if (s === null || s === undefined) return '—';
    return `${Number(s).toFixed(2)} s`;
  },
  statusBadge(status) {
    const map = {
      Completed: 'badge-teal',
      Available: 'badge-teal',
      Running: 'badge-blue',
      Failed: 'badge-red',
      Draft: 'badge-slate',
    };
    return `<span class="badge ${map[status] || 'badge-slate'}">${this.esc(status)}</span>`;
  },
  familyBadge(family) {
    const map = {
      Bagging: 'badge-navy',
      Boosting: 'badge-teal',
      Stacking: 'badge-blue',
      Baseline: 'badge-slate',
    };
    return `<span class="badge ${map[family] || 'badge-slate'}">${this.esc(family)}</span>`;
  },
};

EL.ui = {
  toast(message, type = 'info') {
    const stack = document.getElementById('toast-stack');
    const el = document.createElement('div');
    el.className = `toast ${type === 'error' ? 'toast-error' : type === 'success' ? 'toast-success' : ''}`;
    el.textContent = message;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transition = 'opacity 0.25s ease';
      setTimeout(() => el.remove(), 280);
    }, 3600);
  },

  openModal(html, sizeClass = '') {
    const backdrop = document.getElementById('modal-backdrop');
    const container = document.getElementById('modal-container');
    container.className = `modal-container ${sizeClass}`.trim();
    container.innerHTML = html;
    backdrop.classList.remove('hidden');
  },

  closeModal() {
    document.getElementById('modal-backdrop').classList.add('hidden');
    document.getElementById('modal-container').innerHTML = '';
  },

  downloadSvg(svgElement, filename, format = 'SVG') {
    if (!svgElement) {
      this.toast('Chart not available to export yet.', 'error');
      return;
    }
    const clone = svgElement.cloneNode(true);
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    const svgText = new XMLSerializer().serializeToString(clone);

    if (format === 'SVG') {
      const blob = new Blob([svgText], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${filename}.svg`;
      a.click();
      URL.revokeObjectURL(url);
      this.toast(`Exported ${filename}.svg`, 'success');
      return;
    }

    // PNG / 300 DPI rasterization
    const scale = format === '300 DPI' ? 3 : 2;
    const vb = svgElement.viewBox && svgElement.viewBox.baseVal;
    const w = (vb && vb.width) ? vb.width : (svgElement.clientWidth || 720);
    const h = (vb && vb.height) ? vb.height : (svgElement.clientHeight || 340);
    const img = new Image();
    const svgBlob = new Blob([svgText], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(svgBlob);
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = w * scale;
      canvas.height = h * scale;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0, w, h);
      URL.revokeObjectURL(url);
      const pngUrl = canvas.toDataURL('image/png');
      const a = document.createElement('a');
      a.href = pngUrl;
      a.download = `${filename}.png`;
      a.click();
      this.toast(`Exported ${filename}.png (${format})`, 'success');
    };
    img.src = url;
  },
};
