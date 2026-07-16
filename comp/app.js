const COLORS = {
  baseline: "#6bcb77",
  dpo: "#7c6cf0",
  rl: "#f59e42",
  accent: "#4f8cff",
  accent2: "#3dd6b5",
  muted: "#8b9cb3",
};

const CATEGORY_COLOR = {
  baseline: COLORS.baseline,
  dpo: COLORS.dpo,
  rl: COLORS.rl,
};

let charts = [];

function destroyCharts() {
  charts.forEach((c) => c.destroy());
  charts = [];
}

function colorFor(model) {
  return CATEGORY_COLOR[model.category] || COLORS.accent;
}

/** Bust browser/CDN cache after regenerating JSON / Markdown / figures. */
const DATA_REV = "20260714-bon-v2-note";

function withRev(path) {
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}v=${DATA_REV}`;
}

async function fetchJSON(path) {
  const res = await fetch(withRev(path), { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to load ${path}`);
  return res.json();
}

async function fetchMarkdown(path) {
  const res = await fetch(withRev(path), { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to load ${path}`);
  return res.text();
}

/** Prefer steady peak when checkpoint-save spikes were stripped (e.g. ORPO). */
function gpuPeakMib(gpu) {
  if (!gpu) return null;
  if (gpu.checkpoint_spikes_removed && gpu.steady_peak_mib != null) {
    return gpu.steady_peak_mib;
  }
  if (gpu.steady_peak_memory_mib != null && gpu.checkpoint_spikes_removed) {
    return gpu.steady_peak_memory_mib;
  }
  return gpu.peak_mib ?? gpu.peak_memory_mib ?? gpu.steady_peak_mib ?? gpu.steady_peak_memory_mib;
}

function fmtMib(mib) {
  if (mib == null) return "—";
  const gib = mib / 1024;
  return `${Math.round(mib)} MiB <small style="color:var(--muted)">(${gib.toFixed(1)} GB)</small>`;
}

function tagHtml(category) {
  const labels = { baseline: "Base", dpo: "DPO", rl: "RL" };
  return `<span class="tag tag-${category}">${labels[category] || category}</span>`;
}

function fmtPct(v) {
  return `${Number(v).toFixed(2)}%`;
}

function chartDefaults() {
  Chart.defaults.color = "#8b9cb3";
  Chart.defaults.borderColor = "#2d3a4f";
  Chart.defaults.font.family = "'Segoe UI', system-ui, sans-serif";
}

function makeBarChart(canvasId, labels, datasets, opts = {}) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return null;
  const chart = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: datasets.length > 1, position: "bottom" },
        ...opts.plugins,
      },
      scales: {
        y: {
          beginAtZero: true,
          grid: { color: "rgba(45,58,79,0.5)" },
          ...(opts.scales?.y || {}),
        },
        x: { grid: { display: false } },
        ...(opts.scales || {}),
      },
    },
  });
  charts.push(chart);
  return chart;
}

function renderOverviewCards(data) {
  const trained = data.models.filter((m) => m.mbpp && m.key !== "base");
  const best = trained.reduce((a, b) =>
    a.mbpp.pass_at_1_pct > b.mbpp.pass_at_1_pct ? a : b
  );
  const fastest = trained
    .filter((m) => m.train)
    .reduce((a, b) =>
      a.train.runtime_sec < b.train.runtime_sec ? a : b
    );
  const lowestMem = trained
    .filter((m) => m.gpu)
    .reduce((a, b) => (gpuPeakMib(a.gpu) < gpuPeakMib(b.gpu) ? a : b));

  document.getElementById("overview-cards").innerHTML = `
    <div class="card"><div class="card-label">最高 pass@1</div><div class="card-value best">${best.label}<br><small>${fmtPct(best.mbpp.pass_at_1_pct)}</small></div></div>
    <div class="card"><div class="card-label">最短至 ckpt 训练</div><div class="card-value">${fastest.label}<br><small>${fastest.train.runtime_hms}</small></div></div>
    <div class="card"><div class="card-label">最低峰值显存</div><div class="card-value">${lowestMem.label}<br><small>${fmtMib(gpuPeakMib(lowestMem.gpu))}</small></div></div>
    <div class="card"><div class="card-label">SFT 参考 pass@1</div><div class="card-value">${fmtPct(data.sft_reference_mbpp.pass_at_1_pct)}<br><small>${data.sft_reference_mbpp.passed_tasks}/257</small></div></div>
  `;
}

function renderOverviewTable(data) {
  const rows = data.models
    .map((m) => {
      const t = m.train;
      const g = m.gpu;
      const b = m.mbpp;
      const timeCell = t
        ? `${t.runtime_hms}${t.runtime_hms_total && t.runtime_hms_total !== t.runtime_hms ? `<br><small style="color:var(--muted)">完整 ${t.runtime_hms_total}</small>` : ""}`
        : "—";
      const stepCell = t
        ? `${t.sec_per_step_to_eval ?? t.sec_per_step ?? "—"} s`
        : "—";
      const passClass =
        b.pass_at_1_pct >= 12 ? "best" : b.pass_at_1_pct === 0 ? "worst" : "";
      return `<tr>
        <td>${m.label} ${tagHtml(m.category)}</td>
        <td class="${passClass}">${fmtPct(b.pass_at_1_pct)}</td>
        <td>${b.passed_tasks}/${b.num_tasks}</td>
        <td>${timeCell}</td>
        <td>${stepCell}</td>
        <td>${g ? fmtMib(gpuPeakMib(g)) : "—"}</td>
        <td>${b.checkpoint || (t?.eval_step ? `step ${t.eval_step}` : "—")}</td>
      </tr>`;
    })
    .join("");
  document.getElementById("overview-table-body").innerHTML = rows;
}

function renderOverviewCharts(data) {
  const models = data.models;
  const labels = models.map((m) => m.label);
  const colors = models.map((m) => colorFor(m));

  makeBarChart(
    "chart-pass1",
    labels,
    [{
      label: "pass@1 (%)",
      data: models.map((m) => m.mbpp.pass_at_1_pct),
      backgroundColor: colors.map((c) => c + "cc"),
      borderColor: colors,
      borderWidth: 1,
    }]
  );

  makeBarChart(
    "chart-time",
    labels.filter((_, i) => models[i].train),
    [{
      label: "至 ckpt (小时)",
      data: models.filter((m) => m.train).map((m) => +(m.train.runtime_sec / 3600).toFixed(2)),
      backgroundColor: COLORS.accent + "aa",
      borderColor: COLORS.accent,
      borderWidth: 1,
    }]
  );

  makeBarChart(
    "chart-gpu",
    labels.filter((_, i) => models[i].gpu),
    [{
      label: "峰值显存 (MiB)",
      data: models.filter((m) => m.gpu).map((m) => gpuPeakMib(m.gpu)),
      backgroundColor: "#f59e42aa",
      borderColor: COLORS.rl,
      borderWidth: 1,
    }]
  );

  makeBarChart(
    "chart-sec-step",
    labels.filter((_, i) => models[i].train),
    [{
      label: "s / step",
      data: models
        .filter((m) => m.train)
        .map((m) => m.train.sec_per_step_to_eval ?? m.train.sec_per_step),
      backgroundColor: COLORS.accent2 + "aa",
      borderColor: COLORS.accent2,
      borderWidth: 1,
    }]
  );
}

function renderFullVsLora(data) {
  const { full, lora } = data;
  const fullBetterPass = full.mbpp.pass_at_1 >= lora.mbpp.pass_at_1;
  document.getElementById("full-lora-cards").innerHTML = `
    <div class="card"><div class="card-label">Full DPO pass@1</div><div class="card-value ${fullBetterPass ? "best" : ""}">${fmtPct(full.mbpp.pass_at_1 * 100)}</div></div>
    <div class="card"><div class="card-label">LoRA DPO pass@1</div><div class="card-value ${fullBetterPass ? "" : "best"}">${fmtPct(lora.mbpp.pass_at_1 * 100)}</div></div>
    <div class="card"><div class="card-label">显存差 (Full−LoRA)</div><div class="card-value">${full.gpu.max - lora.gpu.max} MiB<br><small>峰值采样</small></div></div>
    <div class="card"><div class="card-label">至 ckpt-400</div><div class="card-value">Full ${(((lora.train.train_runtime_s - full.train.train_runtime_s) / lora.train.train_runtime_s) * 100).toFixed(0)}% 更快</div></div>
  `;

  makeBarChart(
    "chart-full-lora",
    ["Full DPO", "LoRA DPO"],
    [
      {
        label: "pass@1 (%)",
        data: [full.mbpp.pass_at_1 * 100, lora.mbpp.pass_at_1 * 100],
        backgroundColor: [COLORS.dpo + "cc", COLORS.dpo + "66"],
        borderColor: COLORS.dpo,
        borderWidth: 1,
        yAxisID: "y",
      },
      {
        label: "峰值显存 (GiB)",
        data: [full.gpu.max / 1024, lora.gpu.max / 1024],
        backgroundColor: ["#f59e42aa", "#f59e4266"],
        borderColor: COLORS.rl,
        borderWidth: 1,
        yAxisID: "y1",
      },
    ],
    {
      scales: {
        y: { title: { display: true, text: "pass@1 (%)" } },
        y1: {
          beginAtZero: true,
          position: "right",
          grid: { drawOnChartArea: false },
          title: { display: true, text: "GiB" },
        },
      },
    }
  );

  const fullBetter = full.mbpp.pass_at_1 >= lora.mbpp.pass_at_1;
  document.getElementById("full-lora-table-body").innerHTML = `
    <tr><td>至最优 ckpt 时长</td><td>${full.train.train_runtime_hms}</td><td>${lora.train.train_runtime_hms}</td></tr>
    <tr><td>单步耗时</td><td>${full.step_time.mean_s_per_it} s/it</td><td>${lora.step_time.mean_s_per_it} s/it</td></tr>
    <tr><td>峰值显存</td><td>${full.gpu.max} MiB</td><td>${lora.gpu.max} MiB</td></tr>
    <tr><td>ckpt-400 loss</td><td>${full.train.train_loss}</td><td>${lora.train.train_loss}</td></tr>
    <tr><td>ckpt-400 reward acc</td><td>${(full.acc_end * 100).toFixed(0)}%</td><td>${(lora.acc_end * 100).toFixed(0)}%</td></tr>
    <tr><td>评测 ckpt</td><td>${full.mbpp.checkpoint || "—"}</td><td>${lora.mbpp.checkpoint || "—"}</td></tr>
    <tr><td>pass@1</td><td class="${fullBetter ? "best" : ""}">${fmtPct(full.mbpp.pass_at_1 * 100)}</td><td class="${fullBetter ? "" : "best"}">${fmtPct(lora.mbpp.pass_at_1 * 100)}</td></tr>
    <tr><td>通过题数</td><td>${full.mbpp.passed_tasks}/257</td><td>${lora.mbpp.passed_tasks}/257</td></tr>
  `;
}

function renderSimpoOrpo(data) {
  const runs = ["sigmoid_dpo", "orpo", "simpo"].map((k) => data.runs[k]);
  const memOf = (r) =>
    r.gpu.steady_peak_memory_mib ?? r.gpu.peak_memory_mib ?? gpuPeakMib(r.gpu);

  document.getElementById("simpo-cards").innerHTML = runs
    .map(
      (r) => {
        const best = Math.max(...runs.map((x) => x.mbpp_metrics.pass_at_1));
        const isBest = r.mbpp_metrics.pass_at_1 === best;
        const spikeNote = r.gpu.checkpoint_spikes_removed
          ? " · 已剔除存盘尖峰"
          : "";
        return `
    <div class="card">
      <div class="card-label">${r.label}</div>
      <div class="card-value ${isBest ? "best" : ""}">${fmtPct(r.mbpp_metrics.pass_at_1 * 100)}</div>
      <small style="color:var(--muted)">${r.needs_ref_model ? "需 ref model" : "无 ref model"} · ckpt-400 · ${fmtMib(memOf(r))}${spikeNote}</small>
    </div>`;
      }
    )
    .join("");

  makeBarChart(
    "chart-simpo-gpu",
    runs.map((r) => r.label),
    [{
      label: "稳态峰值显存 (MiB)",
      data: runs.map((r) => memOf(r)),
      backgroundColor: runs.map((r) => (r.needs_ref_model ? COLORS.dpo + "cc" : COLORS.accent2 + "cc")),
      borderWidth: 1,
    }]
  );

  makeBarChart(
    "chart-simpo-pass",
    runs.map((r) => r.label),
    [{
      label: "pass@1 (%) @ ckpt-400",
      data: runs.map((r) => r.mbpp_metrics.pass_at_1 * 100),
      backgroundColor: runs.map((r) => {
        const best = Math.max(...runs.map((x) => x.mbpp_metrics.pass_at_1));
        return r.mbpp_metrics.pass_at_1 === best ? COLORS.accent2 + "cc" : COLORS.dpo + "cc";
      }),
      borderWidth: 1,
    }]
  );

  const bestPass = Math.max(...runs.map((r) => r.mbpp_metrics.pass_at_1));
  document.getElementById("simpo-table-body").innerHTML = runs
    .map(
      (r) => `<tr>
      <td>${r.label}</td>
      <td>${r.needs_ref_model ? "是" : "否"}</td>
      <td>${r.train_summary.train_runtime_hms}</td>
      <td>${fmtMib(memOf(r))}${r.gpu.checkpoint_spikes_removed ? "<br><small style=\"color:var(--muted)\">稳态（已剔除存盘尖峰）</small>" : ""}</td>
      <td>${r.train_summary.train_samples_per_second} samples/s</td>
      <td>${(r.loss.final_reward_accuracy * 100).toFixed(0)}%</td>
      <td class="${r.mbpp_metrics.pass_at_1 === bestPass ? "best" : ""}">${fmtPct(r.mbpp_metrics.pass_at_1 * 100)} <small style="color:var(--muted)">@400</small></td>
    </tr>`
    )
    .join("");

  const fig = document.getElementById("simpo-gpu-curve");
  if (fig) {
    fig.src = withRev("simpo_orpo_vs_dpo/gpu_memory.png");
    fig.alt = "GPU memory during training (ORPO checkpoint spikes removed)";
  }
}

async function renderMarkdown(elId, path) {
  const el = document.getElementById(elId);
  try {
    const md = await fetchMarkdown(path);
    el.innerHTML = marked.parse(md);
    // Resolve relative media/links against the markdown file URL
    // (otherwise the browser resolves them against /index.html → 404).
    const origin = "http://local/";
    const baseUrl = new URL(path, origin);
    const resolve = (rel) => {
      if (!rel || /^(https?:|data:|mailto:|#|\/)/i.test(rel)) return null;
      return new URL(rel, baseUrl).pathname.replace(/^\//, "");
    };
    el.querySelectorAll("img[src]").forEach((img) => {
      const next = resolve(img.getAttribute("src") || "");
      if (next) img.setAttribute("src", withRev(next));
    });
    el.querySelectorAll("a[href]").forEach((a) => {
      const href = a.getAttribute("href") || "";
      const next = resolve(href);
      if (next) a.setAttribute("href", next);
    });
    el.classList.remove("loading");
  } catch (e) {
    el.innerHTML = `<p class="worst">无法加载报告：${e.message}</p>`;
  }
}

async function initOverview() {
  const data = await fetchJSON("all/all/comparison_data.json");
  renderOverviewCards(data);
  renderOverviewTable(data);
  renderOverviewCharts(data);
  return data;
}

async function initFullVsLora() {
  const data = await fetchJSON("full_vs_lora/metrics_summary.json");
  renderFullVsLora(data);
}

async function initSimpoOrpo() {
  const data = await fetchJSON("simpo_orpo_vs_dpo/comparison_summary.json");
  renderSimpoOrpo(data);
}

function setupNav() {
  document.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      showSection(link.dataset.section);
    });
  });

  window.addEventListener("hashchange", () => {
    const hash = location.hash.slice(1);
    if (hash.startsWith("a5-")) {
      showSection("a5-tts-cmp");
    }
  });
}

function showSection(id) {
  document.querySelectorAll(".nav-link").forEach((l) => {
    l.classList.toggle("active", l.dataset.section === id);
  });
  document.querySelectorAll(".section").forEach((s) => s.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  destroyCharts();
  if (id === "overview") initOverview();
  else if (id === "full-lora") initFullVsLora();
  else if (id === "simpo-orpo") initSimpoOrpo();
}

function resolveInitialSection() {
  const hash = location.hash.slice(1);
  if (hash.startsWith("a5-")) return "a5-tts-cmp";
  if (hash === "full-lora") return "full-lora";
  if (hash === "simpo-orpo") return "simpo-orpo";
  return "overview";
}

async function boot() {
  chartDefaults();
  setupNav();
  const initial = resolveInitialSection();
  if (initial !== "overview") {
    showSection(initial);
  }
  try {
    await initOverview();
    await renderMarkdown("md-overview", "all/all/MODEL_COMPARISON_ANALYSIS.md");
    await renderMarkdown("md-full-lora", "full_vs_lora/analysis.md");
    await renderMarkdown("md-simpo", "simpo_orpo_vs_dpo/SIMPO_ORPO_VS_DPO_ANALYSIS.md");
  } catch (e) {
    document.querySelector("main").insertAdjacentHTML(
      "afterbegin",
      `<div class="card" style="border-color:var(--danger);margin-bottom:1rem"><strong>数据加载失败</strong><br>${e.message}<br><small>请运行 <code>bash comp/serve.sh</code>，Cursor PORTS 转发 <code>8082</code> 后打开 <code>http://localhost:8082/comp/</code></small></div>`
    );
  }
}

boot();
