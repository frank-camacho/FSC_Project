const stateUrl = "/api/state";

const el = {
  expressionInput: document.getElementById("expression-input"),
  runBtn: document.getElementById("run-btn"),
  resetBtn: document.getElementById("reset-btn"),
  micStartBtn: document.getElementById("mic-start-btn"),
  micStopBtn: document.getElementById("mic-stop-btn"),
  audioDiagBtn: document.getElementById("audio-diag-btn"),
  toneTestBtn: document.getElementById("tone-test-btn"),
  translatorDiagBtn: document.getElementById("translator-diag-btn"),
  serverStatus: document.getElementById("server-status"),
  calcStatus: document.getElementById("calc-status"),
  micStatus: document.getElementById("mic-status"),
  micRms: document.getElementById("mic-rms"),
  micPeak: document.getElementById("mic-peak"),
  micFrequency: document.getElementById("mic-frequency"),
  micError: document.getElementById("mic-error"),
  classicalExpression: document.getElementById("classical-expression"),
  classicalExpected: document.getElementById("classical-expected"),
  executionMode: document.getElementById("execution-mode"),
  parsedExpression: document.getElementById("parsed-expression"),
  fscResult: document.getElementById("fsc-result"),
  fscMatch: document.getElementById("fsc-match"),
  fscConfidence: document.getElementById("fsc-confidence"),
  fscStepCount: document.getElementById("fsc-step-count"),
  calcError: document.getElementById("calc-error"),
  frameProgress: document.getElementById("frame-progress"),
  currentStepLabel: document.getElementById("current-step-label"),
  currentStepExpression: document.getElementById("current-step-expression"),
  currentStepRunes: document.getElementById("current-step-runes"),
  fieldPeak: document.getElementById("field-peak"),
  eventLog: document.getElementById("event-log"),
  stepsContainer: document.getElementById("steps-container"),
  audioDiagStatus: document.getElementById("audio-diag-status"),
  audioOutputDevice: document.getElementById("audio-output-device"),
  audioInputDevice: document.getElementById("audio-input-device"),
  audioLoopbackStatus: document.getElementById("audio-loopback-status"),
  audioRequestedSr: document.getElementById("audio-requested-sr"),
  audioEffectiveSr: document.getElementById("audio-effective-sr"),
  audioWarnings: document.getElementById("audio-warnings"),
  translatorDiagStatus: document.getElementById("translator-diag-status"),
  translatorClearConfidence: document.getElementById("translator-clear-confidence"),
  translatorAmbiguousConfidence: document.getElementById("translator-ambiguous-confidence"),
  translatorDetails: document.getElementById("translator-details"),
  translatorError: document.getElementById("translator-error"),
  phantasmStatus: document.getElementById("phantasm-status"),
  phantasmProgram: document.getElementById("phantasm-program"),
  phantasmSteps: document.getElementById("phantasm-steps"),
  phantasmRunPhiBtn: document.getElementById("phantasm-run-phi-btn"),
  phantasmRunPasmBtn: document.getElementById("phantasm-run-pasm-btn"),
  phantasmError: document.getElementById("phantasm-error"),
  phantasmStdout: document.getElementById("phantasm-stdout"),
  phantasmRegisters: document.getElementById("phantasm-registers"),
  phiSteps: document.getElementById("phi-steps"),
  phiLat: document.getElementById("phi-lat"),
  phiTs: document.getElementById("phi-ts"),
  assistantInput: document.getElementById("assistant-input"),
  assistantSendBtn: document.getElementById("assistant-send-btn"),
  assistantIntent: document.getElementById("assistant-intent"),
  assistantError: document.getElementById("assistant-error"),
  assistantMeta: document.getElementById("assistant-meta"),
  chatLog: document.getElementById("chat-log"),
  waveformCanvas: document.getElementById("waveform-canvas"),
  heatmapCanvas: document.getElementById("heatmap-canvas"),
};

async function postJson(url, payload = {}) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return response.json();
}

async function refreshState() {
  try {
    const response = await fetch(stateUrl);
    const state = await response.json();
    renderState(state);
  } catch (error) {
    el.serverStatus.textContent = "offline";
    el.calcError.textContent = String(error);
  }
}

function renderState(state) {
  el.serverStatus.textContent = "online";
  const calculation = state.calculation || {};
  const microphone = state.microphone || {};
  const audioDiagnostics = state.audio_diagnostics || {};
  const translatorDiagnostics = state.translator_diagnostics || {};
  const phantasm = state.phantasm || {};
  const assistant = state.assistant || {};
  const finalResult = calculation.final_summary?.final_result || {};

  el.calcStatus.textContent = calculation.status || "idle";
  el.micStatus.textContent = microphone.status || "idle";
  el.phantasmStatus.textContent = phantasm.status || "idle";
  el.classicalExpression.textContent = calculation.expression || "-";
  el.classicalExpected.textContent = calculation.classical_expected ?? "-";
  el.executionMode.textContent = calculation.plan?.mode || "-";
  el.parsedExpression.textContent = JSON.stringify(calculation.parsed_expression || {}, null, 2);
  el.fscResult.textContent = finalResult.predicted_value ?? "-";
  el.fscMatch.textContent = finalResult.matches === undefined ? "-" : (finalResult.matches ? "match" : "mismatch");
  el.fscConfidence.textContent = finalResult.confidence === undefined ? "-" : Number(finalResult.confidence).toFixed(3);
  el.fscStepCount.textContent = finalResult.step_count ?? 0;
  el.calcError.textContent = calculation.last_error || state.system?.last_error || "";

  const currentStep = calculation.current_step || {};
  const liveFrame = calculation.live_frame || {};
  el.currentStepLabel.textContent = currentStep.label || "-";
  el.currentStepExpression.textContent = currentStep.primitive_expression || "-";
  el.currentStepRunes.textContent = JSON.stringify(currentStep.runes || [], null, 2);
  el.frameProgress.textContent = liveFrame.frames_total ? `frame ${liveFrame.frame_index + 1} / ${liveFrame.frames_total}` : "frame - / -";
  el.fieldPeak.textContent = liveFrame.field_peak === undefined ? "0.0" : Number(liveFrame.field_peak).toFixed(3);

  renderEventLog(calculation.events || []);
  renderSteps(calculation.steps || []);
  drawWaveform(microphone.waveform || []);
  drawHeatmap(liveFrame.state || []);
  renderAudioDiagnostics(audioDiagnostics);
  renderTranslatorDiagnostics(translatorDiagnostics);
  renderPhantasm(phantasm);
  renderAssistant(assistant);

  el.micRms.textContent = Number(microphone.rms || 0).toFixed(3);
  el.micPeak.textContent = Number(microphone.peak || 0).toFixed(3);
  el.micFrequency.textContent = Number(microphone.dominant_frequency_hz || 0).toFixed(1);
  el.micError.textContent = microphone.last_error || "";
}

function renderPhantasm(phantasm) {
  const observables = phantasm.observables || {};
  el.phiSteps.textContent = phantasm.steps_executed ?? 0;
  el.phiLat.textContent = Number(observables.LAT || 0).toFixed(2);
  el.phiTs.textContent = Number(observables.TS || 0).toFixed(3);
  el.phantasmStdout.textContent = phantasm.stdout || "";
  el.phantasmRegisters.textContent = JSON.stringify({
    registers: compactRegisters(phantasm.registers || {}),
    kv: phantasm.kv || {},
    observables,
    compiled_phi: phantasm.compiled_phi || undefined,
  }, null, 2);
  el.phantasmError.textContent = phantasm.last_error || "";
}

function compactRegisters(registers) {
  const out = {};
  for (const [key, value] of Object.entries(registers)) {
    if (Number(value) !== 0) out[key] = value;
  }
  return out;
}

function renderAssistant(assistant) {
  el.assistantIntent.textContent = assistant.last_intent || "ready";
  el.assistantError.textContent = assistant.last_error || "";
  const messages = assistant.messages || [];
  el.chatLog.innerHTML = "";
  for (const message of messages.slice(-24)) {
    const row = document.createElement("div");
    row.className = `chat-message ${message.role === "user" ? "user" : "assistant"}`;
    row.textContent = message.text || "";
    el.chatLog.appendChild(row);
  }
  const lastAssistant = [...messages].reverse().find((message) => message.role === "assistant");
  el.assistantMeta.textContent = JSON.stringify(lastAssistant?.meta || {}, null, 2);
}

function renderEventLog(events) {
  el.eventLog.innerHTML = "";
  const recent = events.slice(-12).reverse();
  for (const event of recent) {
    const item = document.createElement("li");
    item.textContent = `${event.type}${event.label ? ` • ${event.label}` : ""}`;
    el.eventLog.appendChild(item);
  }
}

function renderSteps(steps) {
  el.stepsContainer.innerHTML = "";
  for (const step of steps) {
    const card = document.createElement("article");
    card.className = "step-card";
    const matches = step.matches_expected ? "ok" : "fail";
    const decoded = step.decoded_result === undefined ? "" : `<p><strong>Decoded:</strong> ${step.decoded_result}</p>`;
    const decodeRule = step.decode_rule ? `<p><strong>Decode:</strong> ${step.decode_rule}</p>` : "";
    card.innerHTML = `
      <h3>Step ${step.step_index}: ${step.label}</h3>
      <p><strong>Primitive:</strong> ${step.primitive_expression}</p>
      <p><strong>Runes:</strong> ${(step.runes || []).join(" -> ")}</p>
      <p><strong>Fid:</strong> ${step.fid_id}</p>
      <p><strong>Predicted:</strong> ${step.translation?.predicted_value ?? "-"}</p>
      ${decoded}
      ${decodeRule}
      <p><strong>Expected:</strong> ${step.expected_result}</p>
      <p class="${matches}"><strong>Match:</strong> ${step.matches_expected}</p>
    `;
    el.stepsContainer.appendChild(card);
  }
}

function renderAudioDiagnostics(audioDiagnostics) {
  const result = audioDiagnostics.result || {};
  const selected = result.selected_devices || {};
  const sampleRatePlan = result.sample_rate_plan || {};
  const playback = sampleRatePlan.playback || {};
  const loopback = result.loopback_candidate || {};
  const warnings = result.os_processing_diagnostics?.warnings || [];

  el.audioDiagStatus.textContent = audioDiagnostics.status || "idle";
  el.audioOutputDevice.textContent = selected.output?.name || "-";
  el.audioInputDevice.textContent = selected.input?.name || "-";
  el.audioLoopbackStatus.textContent = loopback?.name || (result.os_processing_diagnostics?.loopback_candidate_available ? "available" : "not exposed");
  el.audioRequestedSr.textContent = playback.requested_sample_rate ?? "-";
  el.audioEffectiveSr.textContent = playback.effective_sample_rate ?? "-";
  el.audioWarnings.textContent = JSON.stringify(warnings, null, 2);
}

function renderTranslatorDiagnostics(translatorDiagnostics) {
  const result = translatorDiagnostics.result || {};
  const cases = result.cases || {};
  const clearCase = cases.clear_translation || {};
  const ambiguousCase = cases.ambiguous_compression_like || {};

  el.translatorDiagStatus.textContent = translatorDiagnostics.status || "idle";
  el.translatorClearConfidence.textContent = clearCase.translation_confidence === undefined ? "-" : Number(clearCase.translation_confidence).toFixed(3);
  el.translatorAmbiguousConfidence.textContent = ambiguousCase.translation_confidence === undefined ? "-" : Number(ambiguousCase.translation_confidence).toFixed(3);
  el.translatorDetails.textContent = JSON.stringify({
    formula: result.confidence_formula || {},
    clear_translation: clearCase.confidence_details || {},
    ambiguous_compression_like: ambiguousCase.confidence_details || {},
    checks: result.checks || {},
  }, null, 2);
  el.translatorError.textContent = translatorDiagnostics.last_error || "";
}

function drawWaveform(samples) {
  const ctx = el.waveformCanvas.getContext("2d");
  ctx.clearRect(0, 0, el.waveformCanvas.width, el.waveformCanvas.height);
  ctx.fillStyle = "#132126";
  ctx.fillRect(0, 0, el.waveformCanvas.width, el.waveformCanvas.height);
  ctx.strokeStyle = "#d16d3b";
  ctx.lineWidth = 2;
  ctx.beginPath();
  if (!samples.length) {
    ctx.moveTo(0, el.waveformCanvas.height / 2);
    ctx.lineTo(el.waveformCanvas.width, el.waveformCanvas.height / 2);
  } else {
    samples.forEach((value, index) => {
      const x = (index / Math.max(samples.length - 1, 1)) * el.waveformCanvas.width;
      const y = (1 - (value + 1) / 2) * el.waveformCanvas.height;
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
  }
  ctx.stroke();
}

function drawHeatmap(matrix) {
  const ctx = el.heatmapCanvas.getContext("2d");
  ctx.clearRect(0, 0, el.heatmapCanvas.width, el.heatmapCanvas.height);
  ctx.fillStyle = "#132126";
  ctx.fillRect(0, 0, el.heatmapCanvas.width, el.heatmapCanvas.height);
  if (!matrix.length) {
    return;
  }
  const rows = matrix.length;
  const cols = matrix[0].length;
  const flat = matrix.flat();
  const min = Math.min(...flat);
  const max = Math.max(...flat);
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const value = matrix[row][col];
      const t = (value - min) / Math.max(max - min, 1e-6);
      ctx.fillStyle = heatmapColor(t);
      ctx.fillRect(
        (col / cols) * el.heatmapCanvas.width,
        (row / rows) * el.heatmapCanvas.height,
        Math.ceil(el.heatmapCanvas.width / cols),
        Math.ceil(el.heatmapCanvas.height / rows),
      );
    }
  }
}

function heatmapColor(t) {
  const r = Math.round(20 + t * 190);
  const g = Math.round(28 + t * 120);
  const b = Math.round(38 + (1 - t) * 120);
  return `rgb(${r}, ${g}, ${b})`;
}

el.runBtn.addEventListener("click", async () => {
  await postJson("/api/calculate", { expression: el.expressionInput.value });
  await refreshState();
});

el.resetBtn.addEventListener("click", async () => {
  await postJson("/api/reset");
  await refreshState();
});

el.micStartBtn.addEventListener("click", async () => {
  await postJson("/api/mic/start");
  await refreshState();
});

el.micStopBtn.addEventListener("click", async () => {
  await postJson("/api/mic/stop");
  await refreshState();
});

el.audioDiagBtn.addEventListener("click", async () => {
  await postJson("/api/audio/diagnostics");
  await refreshState();
});

el.toneTestBtn.addEventListener("click", async () => {
  await postJson("/api/audio/tone-test", { frequency: 440 });
  await refreshState();
});

el.translatorDiagBtn.addEventListener("click", async () => {
  await postJson("/api/translator/diagnostics");
  await refreshState();
});

el.phantasmRunPhiBtn.addEventListener("click", async () => {
  await postJson("/api/phantasm/run-phi", {
    program: el.phantasmProgram.value,
    steps: Number(el.phantasmSteps.value || 80),
  });
  await refreshState();
});

el.phantasmRunPasmBtn.addEventListener("click", async () => {
  await postJson("/api/phantasm/run-pasm", {
    program: el.phantasmProgram.value,
    steps: Number(el.phantasmSteps.value || 80),
  });
  await refreshState();
});

el.assistantSendBtn.addEventListener("click", sendAssistantMessage);
el.assistantInput.addEventListener("keydown", async (event) => {
  if (event.key === "Enter") {
    await sendAssistantMessage();
  }
});

for (const button of document.querySelectorAll(".quick-command")) {
  button.addEventListener("click", async () => {
    el.assistantInput.value = button.dataset.command || "";
    await sendAssistantMessage();
  });
}

async function sendAssistantMessage() {
  const text = el.assistantInput.value.trim();
  if (!text) return;
  await postJson("/api/assistant/query", { text });
  el.assistantInput.value = "";
  await refreshState();
}

for (const button of document.querySelectorAll(".tab-button")) {
  button.addEventListener("click", () => {
    const tab = button.dataset.tab;
    for (const item of document.querySelectorAll(".tab-button")) {
      item.classList.toggle("active", item === button);
    }
    for (const panel of document.querySelectorAll(".tab-panel")) {
      panel.classList.toggle("active", panel.id === `tab-${tab}`);
    }
  });
}

refreshState();
setInterval(refreshState, 250);
