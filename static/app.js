const CLASS_COLORS = ["#10b981", "#f59e0b", "#f43f5e"]; // Normal, Benign, Malignant

const state = {
  modelLoaded: false,
  selectedFile: null,
  selectedSampleId: null,
  busy: false,
};

const el = (id) => document.getElementById(id);

function showError(msg) {
  const banner = el("inputErrorBanner");
  if (!msg) {
    banner.classList.add("hidden");
    banner.textContent = "";
    return;
  }
  banner.textContent = msg;
  banner.classList.remove("hidden");
}

function updateAnalyzeButton() {
  const hasInput = Boolean(state.selectedFile || state.selectedSampleId);
  el("analyzeBtn").disabled = !state.modelLoaded || !hasInput || state.busy;
}

async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    state.modelLoaded = Boolean(data.model_loaded);

    const pill = el("modelStatusPill");
    const text = el("modelStatusText");

    if (data.model_loaded) {
      pill.classList.remove("status-waiting");
      pill.classList.add("status-ready");
      text.textContent = "Ready";
      el("awaitingCheckpointCard").classList.add("hidden");
    } else {
      pill.classList.remove("status-ready");
      pill.classList.add("status-waiting");
      text.textContent = "Models Missing";
      el("awaitingCheckpointCard").classList.remove("hidden");
    }

    updateAnalyzeButton();
  } catch (err) {
    el("modelStatusText").textContent = "Offline";
  }
}

async function reloadModel() {
  el("reloadModelBtn").disabled = true;
  try {
    await fetch("/api/reload-model", { method: "POST" });
    await Promise.all([fetchStatus(), fetchSamples()]);
  } finally {
    el("reloadModelBtn").disabled = false;
  }
}

async function fetchSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const samples = data.samples || [];
    el("sampleCountTag").textContent = `${samples.length}`;
    const grid = el("samplesGrid");
    grid.innerHTML = "";

    if (samples.length === 0) {
      el("samplesEmptyHint").classList.remove("hidden");
      return;
    }

    el("samplesEmptyHint").classList.add("hidden");
    samples.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.dataset.sampleId = sample.id;
      const shortTag =
        sample.class_idx === 2 ? "Malignant" : sample.class_idx === 1 ? "Benign" : "Normal";
      btn.innerHTML = `
        <img src="${sample.url}" alt="${sample.label}" />
        <span style="color:${CLASS_COLORS[sample.class_idx] || '#e2e8f0'}">${shortTag}</span>
      `;
      btn.title = `${sample.label} (${sample.age}${sample.gender}, ${sample.bone}, ${sample.view})`;
      btn.addEventListener("click", () => selectSample(sample, btn));
      grid.appendChild(btn);
    });
  } catch (err) {
    el("sampleCountTag").textContent = "0";
  }
}

function clearSampleSelection() {
  document.querySelectorAll(".sample-btn.active").forEach((b) => b.classList.remove("active"));
  state.selectedSampleId = null;
}

function selectSample(sample, btn) {
  showError("");
  state.selectedFile = null;
  el("fileInput").value = "";
  clearSampleSelection();
  btn.classList.add("active");
  state.selectedSampleId = sample.id;

  if (sample.age) el("ageInput").value = sample.age;
  if (sample.gender) el("genderSelect").value = sample.gender;
  if (sample.bone) {
    const boneSel = el("boneSelect");
    if ([...boneSel.options].some((o) => o.value === sample.bone)) {
      boneSel.value = sample.bone;
    }
  }
  if (sample.view) el("viewSelect").value = sample.view;

  el("dropzoneEmpty").classList.add("hidden");
  el("dropzonePreview").classList.remove("hidden");
  el("localPreviewImg").src = sample.url;
  el("selectedFileName").textContent = sample.original_image_id || sample.id;
  updateAnalyzeButton();

  if (state.modelLoaded) {
    runAnalysis();
  }
}

function handleChosenFile(file) {
  showError("");
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) {
    showError("Max file size is 10 MB.");
    return;
  }
  clearSampleSelection();
  state.selectedFile = file;

  const reader = new FileReader();
  reader.onload = (e) => {
    el("localPreviewImg").src = e.target.result;
    el("selectedFileName").textContent = file.name;
    el("dropzoneEmpty").classList.add("hidden");
    el("dropzonePreview").classList.remove("hidden");
    updateAnalyzeButton();
  };
  reader.readAsDataURL(file);
}

function formatAgreement(agr) {
  if (agr.status === "agreed_normal") return { cls: "alert-success", text: "Models Agree · Clear" };
  if (agr.status === "agreed_tumor") return { cls: "alert-success", text: "Models Agree · Tumor Overlap" };
  if (agr.status === "location_mismatch") return { cls: "alert-warning", text: "Tumor Detected · Check Mask" };
  return { cls: "alert-danger", text: "Model Split · Review Needed" };
}

function renderResults(data) {
  const plaus = el("plausibilityBanner");
  if (data.plausibility?.radiograph_warning) {
    plaus.textContent = "Low confidence: non-radiograph colors detected.";
    plaus.classList.remove("hidden");
  } else {
    plaus.classList.add("hidden");
  }

  el("viewportMetaTags").innerHTML = `
    <span class="mono-tag">${data.preprocessing.age}${data.preprocessing.gender} · ${data.preprocessing.bone}</span>
    <span class="mono-tag">${data.elapsed_ms} ms</span>
  `;

  // Panel 1: YOLOv8 Mask
  el("annotatedImg").src = data.images.annotated_url;
  el("annotatedImg").classList.remove("hidden");
  el("annotatedPlaceholder").classList.add("hidden");
  const seg = data.segmentation;
  el("yoloBadge").textContent =
    seg.yolo_label === "Tumor" ? `${seg.yolo_detail} (${(seg.best_conf * 100).toFixed(0)}%)` : "Clear";
  el("bboxReadout").textContent = seg.detections.length
    ? `bbox [${seg.primary_bbox.join(", ")}] · ${seg.detections.length} ROI`
    : "No focal lesion";

  // Panel 2: Preprocessed
  el("preprocessedImg").src = data.images.preprocessed_url;
  el("preprocessedImg").classList.remove("hidden");
  el("preprocessedPlaceholder").classList.add("hidden");
  el("prepDescFoot").textContent = seg.detections.length ? "640×640 + ROI Crop" : "640×640 Full";

  // Panel 3: Grad-CAM++
  el("gradcamBaseImg").src = data.images.preprocessed_url;
  el("gradcamHeatImg").src = data.images.gradcam_heatmap_url;
  el("gradcamBaseImg").classList.remove("hidden");
  el("gradcamHeatImg").classList.remove("hidden");
  el("gradcamPlaceholder").classList.add("hidden");
  applyHeatmapOpacity();

  // Result Card
  el("diagnosisEmpty").classList.add("hidden");
  el("diagnosisContent").classList.remove("hidden");
  el("diagnosisModelTag").textContent = "paula_samy · BTXRD AI";

  const cIdx = data.predicted_class;
  const color = CLASS_COLORS[cIdx] || CLASS_COLORS[0];

  const badge = el("classBadge");
  badge.textContent = data.class_name.toUpperCase();
  badge.style.background = color;
  el("classTitle").textContent =
    cIdx === 2 ? "Malignant Cancer" : cIdx === 1 ? "Benign Tumor" : "Normal Bone";
  el("confidencePct").textContent = `${data.confidence_pct.toFixed(1)}%`;
  el("yoloDetailLine").textContent = `YOLOv8: ${seg.yolo_detail}${seg.best_conf > 0 ? ` (${(seg.best_conf * 100).toFixed(0)}%)` : ""}`;

  el("malignancyRiskVal").textContent = `${data.malignancy_risk_pct.toFixed(1)}%`;
  el("malignancyMarker").style.width = `${Math.min(100, Math.max(0, data.malignancy_risk_pct))}%`;

  const agrInfo = formatAgreement(data.agreement);
  const agrBanner = el("agreementBanner");
  agrBanner.className = `alert ${agrInfo.cls}`;
  agrBanner.textContent = agrInfo.text;

  const chart = el("probsChart");
  chart.innerHTML = "";
  data.probabilities.forEach((row) => {
    const rowEl = document.createElement("div");
    rowEl.className = "prob-row";
    rowEl.innerHTML = `
      <span>${row.name}</span>
      <div class="prob-track">
        <div class="prob-fill" style="width:${row.percent}%;background:${CLASS_COLORS[row.class_idx]}"></div>
      </div>
      <span class="mono-text" style="text-align:right">${row.percent.toFixed(1)}%</span>
    `;
    chart.appendChild(rowEl);
  });

  // Compact Next Step Summary (2 bullets max)
  const rec = data.recommendations;
  el("recEmpty").classList.add("hidden");
  el("recContent").classList.remove("hidden");
  el("urgencyBadge").textContent = rec.urgency_badge;
  el("urgencyBadge").style.borderColor = color;
  el("urgencyBadge").style.color = color;
  el("recTitle").textContent = rec.clinical_title;

  const bullets = [
    ...(rec.diagnostic_workup || []).slice(0, 1),
    ...(rec.oncology_orthopedic_guidance || []).slice(0, 1),
  ];
  const ul = el("recSummaryList");
  ul.innerHTML = "";
  bullets.forEach((txt) => {
    const li = document.createElement("li");
    li.textContent = txt;
    ul.appendChild(li);
  });
}

function applyHeatmapOpacity() {
  const pct = Number(el("opacitySlider").value);
  el("opacityValue").textContent = `${pct}%`;
  el("gradcamHeatImg").style.opacity = (pct / 100).toFixed(2);
}

async function runAnalysis() {
  if (!state.modelLoaded || state.busy) return;
  if (!state.selectedFile && !state.selectedSampleId) return;

  showError("");
  state.busy = true;
  el("analyzeBtnText").textContent = "Analyzing…";
  el("analyzeSpinner").classList.remove("hidden");
  updateAnalyzeButton();

  try {
    const fd = new FormData();
    if (state.selectedFile) {
      fd.append("file", state.selectedFile);
    } else if (state.selectedSampleId) {
      fd.append("sample_id", state.selectedSampleId);
    }
    fd.append("age", el("ageInput").value || "35");
    fd.append("gender", el("genderSelect").value);
    fd.append("bone", el("boneSelect").value);
    fd.append("view", el("viewSelect").value);
    fd.append("colormap", el("colormapSelect").value);

    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    const payload = await res.json();
    if (!res.ok) {
      showError(payload.detail || `Error (${res.status})`);
      return;
    }
    renderResults(payload);
  } catch (err) {
    showError("Backend connection error.");
  } finally {
    state.busy = false;
    el("analyzeBtnText").textContent = "Analyze X-Ray";
    el("analyzeSpinner").classList.add("hidden");
    updateAnalyzeButton();
  }
}

function initEventListeners() {
  const dropzone = el("dropzone");
  const fileInput = el("fileInput");

  dropzone.addEventListener("click", (e) => {
    if (e.target.id === "clearFileBtn") return;
    fileInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files?.length) {
      handleChosenFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.length) handleChosenFile(e.target.files[0]);
  });

  el("clearFileBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    state.selectedFile = null;
    clearSampleSelection();
    fileInput.value = "";
    el("dropzonePreview").classList.add("hidden");
    el("dropzoneEmpty").classList.remove("hidden");
    updateAnalyzeButton();
  });

  const reRunIfReady = () => {
    if (state.modelLoaded && (state.selectedFile || state.selectedSampleId) && !el("diagnosisContent").classList.contains("hidden")) {
      runAnalysis();
    }
  };

  el("colormapSelect").addEventListener("change", reRunIfReady);
  el("opacitySlider").addEventListener("input", applyHeatmapOpacity);
  el("analyzeBtn").addEventListener("click", runAnalysis);
  el("reloadModelBtn").addEventListener("click", reloadModel);
}

initEventListeners();
fetchStatus();
fetchSamples();
