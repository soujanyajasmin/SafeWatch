let enrollmentPersonId = null;
let enrollmentSessionId = null;
let enrollmentCaptureTimer = null;
let captureInFlight = false;
let acceptedSamples = [];
let acceptedCount = 0;
let targetSamples = 40;
let enrollmentAdminPin = "";
let guidanceIndex = 0;
let enrollClientStream = null;
let enrollClientPushTimer = null;
let enrollFramePushBusy = false;

document.addEventListener("DOMContentLoaded", () => {
  const category = document.getElementById("enroll-category");
  if (category) category.addEventListener("change", () => {
    document.getElementById("visitor-expiry-group").hidden = category.value !== "Visitor";
  });
  const details = document.getElementById("enroll-details-form");
  if (details) details.addEventListener("submit", startEnrollment);
  const preselected = Number(window.safeWatchPreselectedPersonId || 0);
  if (preselected) openEnrollmentModal(preselected);
});

function openEnrollmentModal(personId = null) {
  const modal = document.getElementById("enrollment-modal");
  if (!modal) return;
  resetEnrollmentState();
  window.safeWatchPreselectedPersonId = personId;
  modal.hidden = false;
  document.getElementById("enroll-name").focus();
  if (personId) loadPersonIntoEnrollment(personId);
}

async function loadPersonIntoEnrollment(personId) {
  try {
    const response = await fetch(`/api/persons/${personId}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Person could not be loaded");
    const p = data.person;
    document.getElementById("enroll-name").value = p.name || "";
    document.getElementById("enroll-category").value = p.category || "Visitor";
    document.getElementById("enroll-block").value = p.block || "";
    document.getElementById("enroll-flat").value = p.flat_number || "";
    document.getElementById("enroll-phone").value = p.phone || "";
    document.getElementById("enroll-email").value = p.email || "";
    document.getElementById("enroll-category").dispatchEvent(new Event("change"));
    if (p.expiry_date) document.getElementById("enroll-expiry").value = p.expiry_date.slice(0, 16);
    document.getElementById("enroll-consent").checked = Boolean(p.consent);
    showEnrollmentStep(2);
  } catch (error) {
    document.getElementById("enroll-error-msg").textContent = error.message;
  }
}

function closeEnrollmentModal() {
  cancelCaptureTimer();
  const modal = document.getElementById("enrollment-modal");
  if (modal) modal.hidden = true;
}

function resetEnrollmentState() {
  cancelCaptureTimer();
  enrollmentPersonId = null;
  enrollmentSessionId = null;
  acceptedSamples = [];
  acceptedCount = 0;
  enrollmentAdminPin = "";
  const form = document.getElementById("enroll-details-form");
  if (form) form.reset();
  document.getElementById("enroll-error-msg").textContent = "";
  document.getElementById("duplicate-warning").hidden = true;
  document.getElementById("btn-finish-capture").disabled = true;
  updateProgressRing(0);
  showEnrollmentStep(1);
}

function showEnrollmentStep(step) {
  for (let i = 1; i <= 5; i++) {
    const pane = document.getElementById(`enroll-step-${i}`);
    if (pane) pane.hidden = i !== step;
    const indicator = document.getElementById(`step-indicator-${i}`);
    if (indicator) indicator.classList.toggle("active", i === step);
  }
  const labels = ["Details", "Consent + PIN", "Capture / Upload", "Review samples", "Training"];
  const label = document.getElementById("enroll-step-label");
  if (label) label.textContent = `Step ${step} of 5 · ${labels[step - 1]}`;
}

async function startEnrollment(event) {
  event.preventDefault();
  const error = document.getElementById("enroll-error-msg");
  const consent = document.getElementById("enroll-consent");
  if (!consent.checked) {
    error.textContent = "Consent is required before biometric enrollment.";
    return;
  }
  enrollmentAdminPin = document.getElementById("enroll-pin").value;
  const expiryInput = document.getElementById("enroll-expiry").value;
  const body = {
    name: document.getElementById("enroll-name").value.trim(),
    category: document.getElementById("enroll-category").value,
    block: document.getElementById("enroll-block").value.trim() || null,
    flat_number: document.getElementById("enroll-flat").value.trim() || null,
    phone: document.getElementById("enroll-phone").value.trim() || null,
    email: document.getElementById("enroll-email").value.trim() || null,
    expiry_date: expiryInput ? new Date(expiryInput).toISOString() : null,
    person_id: window.safeWatchPreselectedPersonId ? Number(window.safeWatchPreselectedPersonId) : null,
    consent: true,
    pin: enrollmentAdminPin
  };
  if (body.category === "Visitor" && !body.expiry_date) {
    error.textContent = "Choose an expiry time for a visitor.";
    return;
  }
  try {
    const response = await fetch("/api/enrollment/start", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    const data = await response.json();
    if (!response.ok) {
      error.textContent = data.detail || "Could not start enrollment.";
      return;
    }
    enrollmentPersonId = data.person_id;
    enrollmentSessionId = data.session_id;
    targetSamples = data.target_samples || 40;
    document.getElementById("enroll-count-display").textContent = `0 / ${targetSamples}`;
    showEnrollmentStep(3);
    updateCaptureGuidance(0);
    enrollmentCaptureTimer = window.setInterval(captureEnrollmentFrame, 300);
  } catch (_) {
    error.textContent = "Could not reach the enrollment service.";
  }
}

async function captureEnrollmentFrame() {
  if (captureInFlight || !enrollmentSessionId || acceptedCount >= targetSamples) return;
  captureInFlight = true;
  try {
    const response = await fetch("/api/enrollment/frame", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ person_id: enrollmentPersonId, session_id: enrollmentSessionId })
    });
    const result = await response.json();
    showQuality(result);
    if (result.requires_confirmation) {
      showDuplicateWarning(result.duplicate_person?.name || "another person");
      cancelCaptureTimer();
    } else if (result.accepted) {
      acceptedCount = result.sample_count;
      acceptedSamples.push({ id: result.sample_id, score: result.quality_score });
      updateProgressRing(result.progress_percent);
      document.getElementById("enroll-count-display").textContent = `${acceptedCount} / ${targetSamples}`;
      updateCaptureGuidance(acceptedCount);
      renderSampleReview();
      if (acceptedCount >= targetSamples) showEnrollmentReview();
      else if (acceptedCount >= 30) document.getElementById("btn-finish-capture").disabled = false;
    }
  } catch (_) {
    setQuality("Camera service unavailable", "bad");
  } finally {
    captureInFlight = false;
  }
}

function showQuality(result) {
  if (result.quality === "good") setQuality(result.reason || "Good quality — accepted", "good");
  else if (["too_dark", "too_bright", "blurry", "too_far", "non_frontal", "multiple_faces", "duplicate", "liveness_failed", "no_face"].includes(result.quality)) setQuality(result.reason, "bad");
  else setQuality(result.reason || "Checking image quality…", "waiting");
}

function setQuality(message, quality) {
  const label = document.getElementById("sample-quality-label");
  const guide = document.getElementById("face-guide");
  const status = document.getElementById("enroll-capture-status");
  if (label) { label.textContent = message; label.className = `quality-label quality-${quality}`; }
  if (status) status.textContent = message;
  if (guide) guide.className = `face-guide ${quality === "good" ? "good" : quality === "bad" ? "bad" : ""}`;
}

function updateProgressRing(percent) {
  const circle = document.getElementById("enrollment-progress-circle");
  const text = document.getElementById("enrollment-progress-pct");
  const ring = document.getElementById("enrollment-progress-ring");
  const circumference = 2 * Math.PI * 50;
  if (!circle || !text) return;
  circle.style.strokeDasharray = `${circumference} ${circumference}`;
  circle.style.strokeDashoffset = String(circumference - circumference * Math.max(0, Math.min(100, percent)) / 100);
  text.textContent = `${percent}%`;
  if (ring) ring.setAttribute("aria-valuenow", String(acceptedCount));
}

function updateCaptureGuidance(count) {
  const phrases = ["Look straight", "Turn slightly left", "Turn slightly right", "Look up", "Look down", "Move closer"];
  const index = Math.floor(count / 6) % phrases.length;
  const row = document.getElementById("enrollment-guidance");
  if (row) [...row.children].forEach((chip, i) => chip.classList.toggle("active", i === index));
  const status = document.getElementById("enroll-capture-status");
  if (status && count > 0 && count % 6 === 0) status.textContent = `Guidance: ${phrases[index]}`;
}

function showDuplicateWarning(name) {
  const box = document.getElementById("duplicate-warning");
  box.hidden = false;
  box.textContent = `This face may already be enrolled as ${name}. Confirm only if this is a separate person or a deliberate re-enrollment. `;
  const button = document.createElement("button");
  button.className = "btn btn-secondary";
  button.type = "button";
  button.textContent = "Confirm possible duplicate";
  button.addEventListener("click", confirmDuplicate);
  box.appendChild(button);
}

async function confirmDuplicate() {
  const response = await fetch("/api/enrollment/confirm-duplicate", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: enrollmentSessionId, pin: enrollmentAdminPin, confirm: true })
  });
  const result = await response.json();
  if (!response.ok) { setQuality(result.detail || "PIN verification failed", "bad"); return; }
  document.getElementById("duplicate-warning").hidden = true;
  enrollmentCaptureTimer = window.setInterval(captureEnrollmentFrame, 300);
}

function showEnrollmentReview() {
  cancelCaptureTimer();
  if (acceptedCount < 30) {
    setQuality(`Capture at least 30 accepted samples (${acceptedCount}/30)`, "bad");
    showEnrollmentStep(3);
    return;
  }
  renderSampleReview();
  showEnrollmentStep(4);
}

function renderSampleReview() {
  const list = document.getElementById("sample-review-list");
  if (!list) return;
  list.replaceChildren();
  acceptedSamples.forEach((sample, index) => {
    const item = document.createElement("div");
    item.className = "sample-review-item";
    const text = document.createElement("div");
    text.textContent = `Sample ${index + 1} · quality ${sample.score ?? "verified"}`;
    const retake = document.createElement("button");
    retake.className = "btn btn-danger";
    retake.type = "button";
    retake.textContent = "Remove / retake";
    retake.addEventListener("click", () => removeEnrollmentSample(sample.id));
    item.append(text, retake);
    list.appendChild(item);
  });
  if (acceptedSamples.length === 0) list.textContent = "No samples have been accepted yet.";
}

async function removeEnrollmentSample(sampleId) {
  const response = await fetch(`/api/enrollment/sample/${sampleId}?pin=${encodeURIComponent(enrollmentAdminPin)}`, { method: "DELETE" });
  const result = await response.json();
  if (!response.ok) { alert(result.detail || "Could not remove sample"); return; }
  acceptedSamples = acceptedSamples.filter(sample => sample.id !== sampleId);
  acceptedCount = acceptedSamples.length;
  updateProgressRing(Math.round(acceptedCount / targetSamples * 100));
  document.getElementById("enroll-count-display").textContent = `${acceptedCount} / ${targetSamples}`;
  renderSampleReview();
  if (acceptedCount < 30) showEnrollmentStep(3);
}

async function finishEnrollment() {
  if (acceptedCount < 30) return;
  showEnrollmentStep(5);
  document.getElementById("enroll-finish-title").textContent = "Training model";
  document.getElementById("enroll-finish-msg").textContent = "The current recognizer remains live while a new version is trained and validated.";
  try {
    const response = await fetch("/api/enrollment/finish", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ person_id: enrollmentPersonId, session_id: enrollmentSessionId })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Training could not start");
    watchTraining(result.previous_version || 0);
  } catch (error) {
    document.getElementById("enroll-finish-title").textContent = "Training could not start";
    document.getElementById("enroll-finish-msg").textContent = error.message;
  }
}

function watchTraining(previousVersion) {
  const deadline = Date.now() + 180000;
  const poll = async () => {
    try {
      const response = await fetch("/api/training/status", { cache: "no-store" });
      const status = await response.json();
      const job = status.job || {};
      const percent = Number(job.progress || 0);
      document.getElementById("enrollment-training-bar").style.transform = `scaleX(${percent / 100})`;
      document.getElementById("training-progress-label").textContent = job.message || `${percent}% · ${job.status || "queued"}`;
      if (job.status === "failed") {
        document.getElementById("enroll-finish-title").textContent = "Training failed";
        document.getElementById("enroll-finish-msg").textContent = job.error || "The previous live model remains active.";
        return;
      }
      if (status.model_version > previousVersion && job.status === "completed") {
        document.getElementById("enroll-finish-title").textContent = `Model v${status.model_version} is active`;
        document.getElementById("enroll-finish-msg").textContent = `Validation accuracy: ${status.validation_accuracy}%`;
        document.getElementById("enroll-success-check").classList.add("done");
        return;
      }
    } catch (_) { /* retry on next poll */ }
    if (Date.now() < deadline) window.setTimeout(poll, 750);
    else document.getElementById("enroll-finish-msg").textContent = "Training is still running. Review the Model Versions page for status.";
  };
  poll();
}

async function cancelEnrollment() {
  cancelCaptureTimer();
  if (enrollmentSessionId) {
    try { await fetch("/api/enrollment/cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: enrollmentSessionId }) }); } catch (_) { }
  }
  closeEnrollmentModal();
}

function cancelCaptureTimer() {
  if (enrollmentCaptureTimer) window.clearInterval(enrollmentCaptureTimer);
  enrollmentCaptureTimer = null;
  stopEnrollmentDeviceCamera();
}

async function requestEnrollmentDeviceCamera() {
  const titleEl = document.getElementById("enroll-cam-perm-title");
  const descEl = document.getElementById("enroll-cam-perm-desc");
  const allowBtn = document.getElementById("btn-enroll-allow-camera");
  const video = document.getElementById("enroll-client-video");

  try {
    await fetch("/api/cameras/client-disconnect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ camera_id: 1 })
    });
  } catch (_) {}

  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    try {
      if (titleEl) titleEl.textContent = "Requesting Camera Permission on This Device...";
      if (enrollClientStream) {
        enrollClientStream.getTracks().forEach(t => t.stop());
      }
      enrollClientStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      const track = enrollClientStream.getVideoTracks()[0];
      const label = (track && track.label) ? track.label : "This Device Camera";
      if (video) {
        video.srcObject = enrollClientStream;
        await video.play();
      }
      if (titleEl) titleEl.textContent = `Device Camera Active: ${label}`;
      if (descEl) descEl.textContent = "Camera is ON and streaming live biometric frames. Click 'Disconnect Device Camera' anytime to turn it off.";
      if (allowBtn) allowBtn.textContent = "Reconnect Camera";
      if (enrollClientPushTimer) window.clearInterval(enrollClientPushTimer);
      enrollClientPushTimer = window.setInterval(pushEnrollmentDeviceFrame, 35);
      return;
    } catch (err) {}
  }

  try {
    await fetch("/api/cameras/power", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ camera_id: 1, enabled: true })
    });
    if (titleEl) titleEl.textContent = "Camera Active (Host Hardware Camera)";
    if (descEl) descEl.textContent = "Hardware camera is ON. Click 'Disconnect Device Camera' to turn it off.";
  } catch (_) {}
}

async function pushEnrollmentDeviceFrame() {
  if (enrollFramePushBusy || !enrollClientStream) return;
  const video = document.getElementById("enroll-client-video");
  const canvas = document.getElementById("enroll-client-canvas");
  if (!video || !canvas || video.readyState < 2) return;
  enrollFramePushBusy = true;
  try {
    const targetW = 640;
    const targetH = 480;
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d", { alpha: false, desynchronized: true });
    ctx.drawImage(video, 0, 0, targetW, targetH);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.65);
    if (!enrollClientStream) return;
    await fetch("/api/cameras/client-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ camera_id: 1, image_base64: dataUrl, device_label: "Enrollment Device Camera" })
    });
  } catch (_) {
  } finally {
    enrollFramePushBusy = false;
  }
}

async function stopEnrollmentDeviceCamera() {
  if (enrollClientPushTimer) {
    window.clearInterval(enrollClientPushTimer);
    enrollClientPushTimer = null;
  }
  enrollFramePushBusy = false;
  if (enrollClientStream) {
    enrollClientStream.getTracks().forEach(t => {
      try { t.stop(); } catch (_) {}
    });
    enrollClientStream = null;
  }
  const video = document.getElementById("enroll-client-video");
  if (video) {
    if (video.srcObject && video.srcObject.getTracks) {
      video.srcObject.getTracks().forEach(t => {
        try { t.stop(); } catch (_) {}
      });
    }
    try { video.pause(); } catch (_) {}
    video.srcObject = null;
  }
  const titleEl = document.getElementById("enroll-cam-perm-title");
  const descEl = document.getElementById("enroll-cam-perm-desc");
  const allowBtn = document.getElementById("btn-enroll-allow-camera");
  if (titleEl) titleEl.textContent = "Camera Disconnected (Turned Off)";
  if (descEl) descEl.textContent = "Camera is turned OFF. Click 'Turn On / Allow Device Camera' to start capturing again.";
  if (allowBtn) allowBtn.textContent = "Turn On / Allow Device Camera";
  try {
    await fetch("/api/cameras/client-disconnect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ camera_id: 1 })
    });
  } catch (_) {}
}
