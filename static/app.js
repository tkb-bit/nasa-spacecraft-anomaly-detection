(() => {
  const htmlEl = document.documentElement;
  const themeToggle = document.getElementById('themeToggle');
  const channelSelect = document.getElementById('channelSelect');
  const inspectBtn = document.getElementById('inspectBtn');
  const csvForm = document.getElementById('csvForm');
  const csvInput = document.getElementById('csvInput');
  const errorBanner = document.getElementById('errorBanner');

  let currentStream = null;

  themeToggle.addEventListener('click', () => {
    const next = htmlEl.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    htmlEl.setAttribute('data-theme', next);
    themeToggle.textContent = next === 'dark' ? 'Light mode' : 'Dark mode';
    if (currentStream) renderStream(currentStream);
  });

  function colors() {
    const cs = getComputedStyle(htmlEl);
    return {
      text: cs.getPropertyValue('--text').trim(),
      border: cs.getPropertyValue('--border').trim(),
      accent: cs.getPropertyValue('--accent').trim(),
      anom: cs.getPropertyValue('--anom-col').trim(),
      truth: cs.getPropertyValue('--truth-col').trim(),
    };
  }

  function renderStream(data) {
    currentStream = data;
    const c = colors();
    document.getElementById('kpiChannel').textContent = `${data.chan_id} (${data.spacecraft})`;
    document.getElementById('kpiPredCount').textContent = String(data.predicted_intervals.length);
    const f1 = data.lstm_metrics ? `${(data.lstm_metrics.f1 * 100).toFixed(1)}%` : 'Upload';
    document.getElementById('kpiChanF1').textContent = f1;
    document.getElementById('threshMeta').textContent = `EWMA threshold = ${data.threshold}`;

    if (typeof Plotly === 'undefined') return;

    const shapes = [];
    for (const [s, e] of data.true_intervals || []) {
      shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: s, x1: e, y0: 0, y1: 1, fillcolor: c.truth, opacity: 0.16, line: { width: 0 } });
    }
    for (const [s, e] of data.predicted_intervals || []) {
      shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: s, x1: e, y0: 0, y1: 1, fillcolor: c.anom, opacity: 0.22, line: { color: c.anom, width: 1 } });
    }

    Plotly.react(
      'telemetryChart',
      [{ type: 'scatter', mode: 'lines', name: 'Telemetry value', x: data.timesteps, y: data.values, line: { color: c.accent, width: 1.5 } }],
      {
        margin: { t: 16, r: 16, b: 36, l: 44 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { family: 'Inter, sans-serif', color: c.text, size: 12 },
        xaxis: { title: 'Timestep', gridcolor: c.border },
        yaxis: { title: 'Normalized telemetry', gridcolor: c.border },
        shapes,
      },
      { displayModeBar: false, responsive: true }
    );

    Plotly.react(
      'errorChart',
      [
        { type: 'scatter', mode: 'lines', name: 'EWMA error', x: data.error_timesteps, y: data.smoothed_errors, line: { color: c.anom, width: 1.6 } },
        { type: 'scatter', mode: 'lines', name: 'Threshold', x: [data.error_timesteps[0], data.error_timesteps[data.error_timesteps.length - 1]], y: [data.threshold, data.threshold], line: { color: c.truth, width: 1.5, dash: 'dash' } },
      ],
      {
        margin: { t: 16, r: 16, b: 36, l: 48 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { family: 'Inter, sans-serif', color: c.text, size: 12 },
        xaxis: { title: 'Timestep', gridcolor: c.border },
        yaxis: { title: 'Smoothed residual', gridcolor: c.border },
        legend: { orientation: 'h', y: 1.15 },
      },
      { displayModeBar: false, responsive: true }
    );
  }

  async function inspectChannel() {
    errorBanner.hidden = true;
    inspectBtn.disabled = true;
    try {
      const res = await fetch('/api/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ chan_id: channelSelect.value }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Inspection failed');
      renderStream(data);
    } catch (err) {
      errorBanner.textContent = err.message;
      errorBanner.hidden = false;
    } finally {
      inspectBtn.disabled = false;
    }
  }

  inspectBtn.addEventListener('click', inspectChannel);

  csvForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const file = csvInput.files?.[0];
    if (!file) {
      errorBanner.textContent = 'Select a telemetry CSV file first.';
      errorBanner.hidden = false;
      return;
    }
    errorBanner.hidden = true;
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch('/api/upload-csv', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload failed');
      renderStream(data);
    } catch (err) {
      errorBanner.textContent = err.message;
      errorBanner.hidden = false;
    }
  });

  async function loadBenchmark() {
    const res = await fetch('/api/benchmark');
    const data = await res.json();
    if (!data.available) return;
    document.getElementById('kpiMicroF1').textContent = `${(data.models.lstm_ewma.micro_f1 * 100).toFixed(1)}%`;

    const rows = data.channels
      .map(
        (ch) => `<tr>
          <td><strong>${ch.chan_id}</strong> (${ch.spacecraft})</td>
          <td class="mono">${(ch.lstm_f1 * 100).toFixed(1)}%</td>
          <td class="mono">${(ch.if_f1 * 100).toFixed(1)}%</td>
          <td class="mono">${ch.pred_events} / ${ch.true_events}</td>
        </tr>`
      )
      .join('');
    document.getElementById('benchTableWrap').innerHTML = `
      <table class="bench-table">
        <thead><tr><th>Channel</th><th>LSTM F1</th><th>IsoForest F1</th><th>Pred / True</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  async function init() {
    const res = await fetch('/api/channels');
    const data = await res.json();
    document.getElementById('missionBadge').textContent = `${data.channels.length} NASA channels ready`;
    channelSelect.innerHTML = data.channels
      .map((c) => `<option value="${c.chan_id}">${c.spacecraft} / ${c.chan_id} (${c.num_true_anomalies} anomalies)</option>`)
      .join('');
    if (data.channels.some((c) => c.chan_id === 'P-1')) channelSelect.value = 'P-1';
    await loadBenchmark();
    if (data.channels.length > 0) await inspectChannel();
  }

  init();
})();
