// SafeWatch Core Frontend Scripts
document.addEventListener("DOMContentLoaded", () => {
  initAppearance();
  initWebSocket();
  initCountUpAnimations();

  document.querySelectorAll("#sidebar-logout-btn, #topbar-logout-btn, a[href*='/logout']").forEach(btn => {
    btn.addEventListener("click", () => {
      if (window.stopSafeWatchDeviceCamera) {
        try { window.stopSafeWatchDeviceCamera(); } catch (_) {}
      }
      document.querySelectorAll("video").forEach(v => {
        if (v.srcObject && v.srcObject.getTracks) {
          v.srcObject.getTracks().forEach(t => {
            try { t.stop(); } catch (_) {}
          });
        }
        v.srcObject = null;
      });
      try {
        const blob = new Blob([JSON.stringify({ camera_id: 1 })], { type: "application/json" });
        if (navigator.sendBeacon) navigator.sendBeacon("/api/cameras/client-disconnect", blob);
      } catch (_) {}
    });
  });
});

// ----------------- Appearance & Theme -----------------
function initAppearance() {
  const userId = document.body.dataset.userId || "anonymous";
  const savedTheme = localStorage.getItem(`safewatch_${userId}_theme`) || "dark";
  const savedAccent = localStorage.getItem(`safewatch_${userId}_accent`) || "#3b82f6";
  const savedFontSize = localStorage.getItem(`safewatch_${userId}_font_size`) || "medium";

  document.body.classList.remove("theme-dark", "theme-light");
  document.body.classList.add(`theme-${savedTheme}`);

  document.body.classList.remove("font-small", "font-medium", "font-large");
  document.body.classList.add(`font-${savedFontSize}`);

  document.documentElement.style.setProperty("--accent", savedAccent);
}

// ----------------- Audio Chime Synthesizer -----------------
function playAlertChime(severity = "critical") {
  if (window.safewatchMuted) return;
  try {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    const ctx = new AudioContext();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = severity === "critical" ? "sawtooth" : "sine";
    osc.frequency.setValueAtTime(severity === "critical" ? 880 : 587.33, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.35);

    gain.gain.setValueAtTime(0.25, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.35);

    osc.connect(gain);
    gain.connect(ctx.destination);

    osc.start();
    osc.stop(ctx.currentTime + 0.35);
  } catch (e) {
    // Audio autoplay restrictions
  }
}

// ----------------- Server-Sent Live Event Client -----------------
let liveEventSource = null;
function initWebSocket() {
  try {
    liveEventSource = new EventSource("/api/live/events");
    liveEventSource.onmessage = (event) => {
      try {
        handleLiveEvent(JSON.parse(event.data));
      } catch (err) {
        console.error("Live event parse error", err);
      }
    };
    liveEventSource.onerror = () => {
      if (liveEventSource.readyState === EventSource.CLOSED) {
        liveEventSource.close();
        setTimeout(initWebSocket, 3000);
      }
    };
  } catch (e) {
    console.warn("Live events could not initialize", e);
  }
}

function handleLiveEvent(data) {
  // 1. Metric / Heartbeat updates
  if (data.fps !== undefined) {
    const fpsEl = document.getElementById("hud-fps-val");
    if (fpsEl) fpsEl.textContent = data.fps;
  }
  if (data.latency_ms !== undefined) {
    const latEl = document.getElementById("hud-lat-val");
    if (latEl) latEl.textContent = `${data.latency_ms}ms`;
  }
  if (data.premises_status) {
    updatePremisesStatus(data.premises_status);
  }
  if (data.active_alerts !== undefined) {
    const badge = document.getElementById("sidebar-alerts-badge");
    if (badge) badge.textContent = data.active_alerts;
  }

  // 2. Incoming Alert Event
  if (data.alert_id || data.type === "unknown_person" || data.for_human_review) {
    playAlertChime(data.severity || "important");
    showToastNotification(data);
    updatePremisesStatus("ALERT");
    incrementStatCard("active-alerts-stat");

    // Dispatch event to page-specific handlers (alerts page / live monitor)
    window.dispatchEvent(new CustomEvent("safewatch:alert", { detail: data }));
  }
}

function updatePremisesStatus(status) {
  const statusBadges = document.querySelectorAll(".premises-status-pill, .status-indicator-badge");
  statusBadges.forEach(el => {
    el.textContent = status;
    el.classList.remove("status-secure", "status-alert");
    el.classList.add(status === "SECURE" ? "status-secure" : "status-alert");
  });

  const shield = document.querySelector(".shield-animation-box");
  if (shield) {
    shield.classList.remove("secure", "alert");
    shield.classList.add(status.toLowerCase());
  }
}

// ----------------- In-App Toast Notification -----------------
function showToastNotification(alert) {
  let container = document.getElementById("toast-container");
  if (!container) {
    container = document.createElement("div");
    container.id = "toast-container";
    container.className = "toast-container";
    document.body.appendChild(container);
  }

  const toast = document.createElement("div");
  toast.className = "toast";

  const thumbSrc = alert.snapshot_path || "/static/img/default_avatar.png";

  toast.innerHTML = `
    <img src="${thumbSrc}" class="toast-thumbnail" alt="Alert snapshot" onerror="this.src='/static/img/default_avatar.png'">
    <div style="flex:1;">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <span style="font-weight:700; font-size:0.88rem; color:#ef4444;">${alert.title || 'Security Alert'}</span>
        <span style="font-size:0.72rem; color:var(--text-dim);">${new Date().toLocaleTimeString()}</span>
      </div>
      <p style="font-size:0.8rem; color:var(--text-muted); margin-top:2px;">${alert.details || 'Unauthorized entity detected'}</p>
    </div>
  `;

  toast.onclick = () => {
    window.location.href = `/alerts`;
  };

  container.appendChild(toast);

  // Auto remove after 6s
  setTimeout(() => {
    toast.style.transition = "opacity 0.4s ease, transform 0.4s ease";
    toast.style.opacity = "0";
    toast.style.transform = "translateX(100%)";
    setTimeout(() => toast.remove(), 400);
  }, 6000);
}

// ----------------- Count-Up Numbers -----------------
function initCountUpAnimations() {
  const elements = document.querySelectorAll("[data-count-target]");
  elements.forEach(el => {
    const target = parseInt(el.getAttribute("data-count-target"), 10) || 0;
    countUp(el, target);
  });
}

function countUp(element, target, duration = 1200) {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    element.textContent = target;
    return;
  }
  const start = 0;
  const startTime = performance.now();

  function update(currentTime) {
    const elapsed = currentTime - startTime;
    const progress = Math.min(elapsed / duration, 1);
    // Ease out cubic
    const current = Math.floor(start + (target - start) * (1 - Math.pow(1 - progress, 3)));
    element.textContent = current;
    if (progress < 1) {
      requestAnimationFrame(update);
    } else {
      element.textContent = target;
    }
  }
  requestAnimationFrame(update);
}

function incrementStatCard(id) {
  const el = document.getElementById(id);
  if (el) {
    const cur = parseInt(el.textContent, 10) || 0;
    el.textContent = cur + 1;
  }
}
