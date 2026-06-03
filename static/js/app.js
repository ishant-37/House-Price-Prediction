/* House Price Predictor - Frontend Logic */

const state = {
  lastPrediction: null,
  lastInput: null
};

document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('predictForm');
  const resultSection = document.getElementById('resultSection');
  const priceDisplay = document.getElementById('priceDisplay');
  const resultError = document.getElementById('resultError');
  const btnMetrics = document.getElementById('btnMetrics');
  const btnReport = document.getElementById('btnReport');
  const btnDownloadPdf = document.getElementById('btnDownloadPdf');
  const modalMetrics = document.getElementById('modalMetrics');
  const modalClose = document.querySelectorAll('.modal-close');

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const data = getFormData();
    resultSection.classList.add('show');
    priceDisplay.textContent = 'Predicting...';
    priceDisplay.className = 'result-price loading';
    resultError.textContent = '';
    resultError.style.display = 'none';
    btnMetrics.disabled = true;
    btnReport.disabled = true;

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.error || res.statusText);
      state.lastPrediction = json.predicted_price;
      state.lastInput = data;
      priceDisplay.textContent = '$' + json.predicted_price.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      priceDisplay.className = 'result-price';
      btnMetrics.disabled = false;
      btnReport.disabled = false;
      updatePdfLink();
    } catch (err) {
      priceDisplay.textContent = '';
      priceDisplay.className = '';
      resultError.textContent = err.message;
      resultError.style.display = 'block';
    }
  });

  btnMetrics.addEventListener('click', async () => {
    modalMetrics.classList.add('show');
    const metricsBody = document.getElementById('metricsBody');
    const graphsBody = document.getElementById('graphsBody');
    metricsBody.innerHTML = '<p class="loading">Loading metrics...</p>';
    graphsBody.innerHTML = '';
    try {
      const [metricsRes, graphsRes] = await Promise.all([
        fetch('/api/metrics'),
        fetch('/api/plots')
      ]);
      const metrics = await metricsRes.json();
      const graphs = await graphsRes.json();
      if (!metricsRes.ok) throw new Error(metrics.error || 'Failed to load metrics');
      renderMetrics(metricsBody, metrics);
      renderGraphs(graphsBody, graphs);
    } catch (err) {
      metricsBody.innerHTML = `<p class="error">${err.message}</p>`;
    }
  });

  function updatePdfLink() {
    if (state.lastInput) {
      const params = new URLSearchParams(state.lastInput);
      btnDownloadPdf.href = `/api/report/pdf?${params.toString()}`;
      btnDownloadPdf.style.display = 'inline-flex';
    } else {
      btnDownloadPdf.style.display = 'none';
    }
  }

  btnReport.addEventListener('click', () => {
    if (!state.lastPrediction || !state.lastInput) {
      showToast('Get a prediction first.');
      return;
    }
    const params = new URLSearchParams();
    Object.entries(state.lastInput).forEach(([k, v]) => params.append(k, v || ''));
    // Open HTML report (user can Print > Save as PDF) or download PDF directly
    window.open(`/api/report?${params.toString()}`, '_blank', 'width=900,height=700');
    showToast('Report opened. Use Ctrl+P → Save as PDF to download.');
  });

  modalClose.forEach(btn => btn.addEventListener('click', () => {
    document.querySelectorAll('.modal.show').forEach(m => m.classList.remove('show'));
  }));
  document.querySelectorAll('.modal').forEach(modal => {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) modal.classList.remove('show');
    });
  });
});

function getFormData() {
  const form = document.getElementById('predictForm');
  const data = {};
  for (const el of form.elements) {
    if (el.name && el.type !== 'submit') data[el.name] = el.value;
  }
  return data;
}

function renderMetrics(container, data) {
  const m = data.test || {};
  const fmt = (n) => (n || 0).toLocaleString('en-US', { maximumFractionDigits: 0 });
  container.innerHTML = `
    <div class="metrics-grid">
      <div class="metric-card"><div class="label">MSE</div><div class="value">$${fmt(m.MSE)}</div></div>
      <div class="metric-card"><div class="label">RMSE</div><div class="value">$${fmt(m.RMSE)}</div></div>
      <div class="metric-card"><div class="label">MAE</div><div class="value">$${fmt(m.MAE)}</div></div>
      <div class="metric-card"><div class="label">R²</div><div class="value">${(m.R2 || 0).toFixed(4)}</div></div>
      <div class="metric-card"><div class="label">MAPE</div><div class="value">${(m.MAPE || 0).toFixed(2)}%</div></div>
      <div class="metric-card"><div class="label">Accuracy</div><div class="value">${(m.Accuracy || 0).toFixed(2)}%</div></div>
    </div>
    ${data.model_info ? `<p style="margin-top:1rem;color:var(--text-muted);font-size:0.875rem;">Algorithm: ${data.model_info.algorithm} | Features: ${data.model_info.features}</p>` : ''}
  `;
}

function renderGraphs(container, data) {
  if (!data.plots || data.plots.length === 0) {
    container.innerHTML = '<p class="text-muted">No plots available. Run house_price_regression.py first.</p>';
    return;
  }
  container.innerHTML = data.plots.map(p => `
    <div><img src="${p.url}" alt="${p.name}" /></div>
  `).join('');
}

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 3000);
}
