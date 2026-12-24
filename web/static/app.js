const state = {
  selectedBlob: null,
  selectedName: null,
};

const el = (id) => document.getElementById(id);

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      el(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

async function fetchStatus() {
  const resp = await fetch("/api/status");
  const data = await resp.json();

  const devicePill = el("devicePill");
  devicePill.textContent = `Device: ${data.device.toUpperCase()}`;
  devicePill.className = `pill ${data.cuda_available ? "pill-ok" : "pill-warn"}`;

  const weightsPill = el("weightsPill");
  weightsPill.textContent = data.checkpoint_loaded ? "Checkpoint Loaded" : "Demo Weights";
  weightsPill.className = `pill ${data.checkpoint_loaded ? "pill-ok" : "pill-warn"}`;

  const bnPill = el("bnPill");
  const bnOk = data.batchnorm_eval_verified && data.dropout_train_verified;
  bnPill.textContent = bnOk ? "MC Dropout · BN Eval ✓" : "Mode Check Failed";
  bnPill.className = `pill ${bnOk ? "pill-ok" : "pill-warn"}`;

  el("weightsNotice").textContent = `Active weights: ${data.weights_source}`;
  if (typeof data.calibrated_temperature === "number" && data.calibrated_temperature > 0) {
    const clampedTemp = Math.min(3.0, Math.max(0.5, data.calibrated_temperature));
    el("tempSlider").value = clampedTemp.toFixed(2);
    el("tempVal").textContent = clampedTemp.toFixed(2);
  }
  el("archLiveStats").innerHTML = `
    <span class="pill pill-ok">Total Params: ${data.total_params.toLocaleString()}</span>
    <span class="pill">Entropy Triage Threshold: ${data.thresholds.entropy_triage} nats</span>
    <span class="pill">BALD OOD Threshold: ${data.thresholds.bald_ood} nats</span>
  `;
}

async function dataUrlToBlob(dataUrl) {
  const res = await fetch(dataUrl);
  return await res.blob();
}

async function loadSamples() {
  const resp = await fetch("/api/samples");
  const data = await resp.json();
  const grid = el("samplesGrid");
  grid.innerHTML = "";

  data.samples.forEach((sample, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-btn";
    btn.innerHTML = `
      <img src="${sample.image_b64}" alt="${sample.name}" />
      <div>
        <div class="sample-title">${sample.name}</div>
        <div class="sample-tag">${sample.tag}</div>
      </div>
    `;
    btn.addEventListener("click", async () => {
      document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.selectedBlob = await dataUrlToBlob(sample.image_b64);
      state.selectedName = `${sample.id}.png`;
      el("selectedFileName").textContent = sample.name;
      el("imgOriginal").src = sample.image_b64;
      await runInference();
    });
    grid.appendChild(btn);

    if (idx === 0 && !state.selectedBlob) {
      dataUrlToBlob(sample.image_b64).then((blob) => {
        state.selectedBlob = blob;
        state.selectedName = `${sample.id}.png`;
        el("selectedFileName").textContent = sample.name;
        el("imgOriginal").src = sample.image_b64;
      });
    }
  });
}

function initDropzone() {
  const dropzone = el("dropzone");
  const fileInput = el("fileInput");

  const setFile = (file) => {
    if (!file) return;
    state.selectedBlob = file;
    state.selectedName = file.name;
    el("selectedFileName").textContent = file.name;
    document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
    const reader = new FileReader();
    reader.onload = (e) => {
      el("imgOriginal").src = e.target.result;
    };
    reader.readAsDataURL(file);
  };

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    setFile(e.dataTransfer.files[0]);
  });
}

function initSliders() {
  el("mcPassesSlider").addEventListener("input", (e) => {
    el("mcPassesVal").textContent = e.target.value;
  });
  el("tempSlider").addEventListener("input", (e) => {
    el("tempVal").textContent = Number(e.target.value).toFixed(2);
  });
  el("alphaSlider").addEventListener("input", (e) => {
    el("alphaVal").textContent = Number(e.target.value).toFixed(2);
  });
}

function renderPrediction(data) {
  el("predGradeText").textContent = data.predicted_label;
  el("triageReasonText").textContent = data.triage_reason;

  const badge = el("triageBadge");
  if (data.triage_status === "CONFIDENT") {
    badge.textContent = "CONFIDENT TRIAGE";
    badge.className = "triage-badge badge-confident";
  } else if (data.triage_status === "OOD_REJECTED") {
    badge.textContent = "OOD REJECTED";
    badge.className = "triage-badge badge-ood";
  } else {
    badge.textContent = "HUMAN REVIEW REQUIRED";
    badge.className = "triage-badge badge-review";
  }

  el("confStat").textContent = `${(data.uncertainty.confidence * 100).toFixed(1)}%`;
  el("latencyStat").textContent = `${data.latency_ms.toFixed(1)} ms`;
  el("explainedClassBadge").textContent = `Grad-CAM Target: Class ${data.explained_class}`;

  el("imgOriginal").src = data.images.original_b64;
  el("imgPreprocessed").src = data.images.preprocessed_b64;
  el("imgGradcam").src = data.images.gradcam_overlay_b64;

  const barsContainer = el("probBars");
  barsContainer.innerHTML = "";
  data.probabilities.forEach((row) => {
    const pct = (row.mean_prob * 100).toFixed(1);
    const stdPct = (row.std_prob * 100).toFixed(1);
    const isTop = row.class_id === data.predicted_class;
    const div = document.createElement("div");
    div.className = "prob-row";
    div.innerHTML = `
      <div class="prob-row-top">
        <span>${row.label}</span>
        <span class="mono">${pct}% ± ${stdPct}%</span>
      </div>
      <div class="prob-track">
        <div class="prob-fill ${isTop ? "top-class" : ""}" style="width: ${pct}%"></div>
      </div>
    `;
    barsContainer.appendChild(div);
  });

  el("metricEntropy").textContent = data.uncertainty.predictive_entropy.toFixed(4);
  el("metricBald").textContent = data.uncertainty.bald.toFixed(4);
  el("metricAleatoric").textContent = data.uncertainty.expected_entropy.toFixed(4);
  el("metricConfig").textContent = `T=${data.mc_passes} · τ=${data.temperature.toFixed(2)}`;
  el("metricBackendSub").textContent = `Backend: ${data.backend_used}`;
}

async function runInference() {
  if (!state.selectedBlob) {
    alert("Please upload a retinal image or choose one of the Quick Test Scans.");
    return;
  }

  const btn = el("runPredictBtn");
  btn.disabled = true;
  btn.textContent = "Running MC Dropout + Grad-CAM...";

  try {
    const form = new FormData();
    form.append("file", state.selectedBlob, state.selectedName || "scan.png");
    form.append("mc_passes", el("mcPassesSlider").value);
    form.append("temperature", el("tempSlider").value);
    form.append("use_ben_graham", el("benGrahamToggle").checked);
    form.append("gradcam_alpha", el("alphaSlider").value);
    form.append("backend", el("backendSelect").value);

    const targetCls = el("targetClassSelect").value;
    if (targetCls !== "") {
      form.append("target_class", targetCls);
    }

    const resp = await fetch("/api/predict", { method: "POST", body: form });
    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || "Inference failed");
    }
    const data = await resp.json();
    renderPrediction(data);
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Bayesian Inference";
  }
}

async function runOnnxBenchmark() {
  const btn = el("runBenchmarkBtn");
  btn.disabled = true;
  btn.textContent = "Exporting & Benchmarking...";
  el("parityResult").textContent = "Running ONNX export + parity + INT8 quantization...";

  try {
    const form = new FormData();
    form.append("temperature", el("tempSlider").value);
    form.append("runs", el("benchRunsInput").value);

    const resp = await fetch("/api/onnx/benchmark", { method: "POST", body: form });
    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || "Benchmark failed");
    }
    const data = await resp.json();
    el("parityResult").textContent =
      `Opset ${data.opset} | Parity max_abs_diff = ${data.max_abs_diff.toExponential(2)} (${data.parity_passed ? "PASS < 1e-4" : "WARN"})`;

    const tbody = el("benchmarkTableBody");
    tbody.innerHTML = "";
    const labels = {
      pytorch_cpu: "PyTorch FP32 (CPU)",
      onnx_fp32: "ONNX Runtime FP32",
      onnx_int8: "ONNX Runtime INT8 (Dynamic)",
    };

    Object.entries(data.benchmarks).forEach(([key, stats]) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${labels[key] || key}</strong></td>
        <td class="mono">${stats.avg_ms.toFixed(2)} ms</td>
        <td class="mono">${stats.fps.toFixed(1)} FPS</td>
        <td class="mono">${stats.size_mb.toFixed(2)} MB</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    el("parityResult").textContent = `Benchmark error: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Export & Benchmark ONNX";
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  initDropzone();
  initSliders();
  el("runPredictBtn").addEventListener("click", runInference);
  el("runBenchmarkBtn").addEventListener("click", runOnnxBenchmark);
  await fetchStatus();
  await loadSamples();
});
