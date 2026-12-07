// Live Monitor Page Controls
document.addEventListener("DOMContentLoaded", () => {
  const streamViewport = document.getElementById("stream-viewport");
  const fullscreenBtn = document.getElementById("btn-fullscreen");
  const captureBtn = document.getElementById("btn-capture-snapshot");
  const streamImage = document.getElementById("mjpeg-stream-img");
  const liveBadge = document.getElementById("monitor-live-badge");
  const liveText = document.getElementById("monitor-live-text");

  const standbySvgDataUrl =
    "data:image/svg+xml;charset=UTF-8," +
    encodeURIComponent(`
      <svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450">
        <rect width="800" height="450" fill="#101520"/>
        <rect x="190" y="38" width="420" height="374" rx="14" fill="#161d2b" stroke="#263146" stroke-width="2"/>
        <circle cx="400" cy="155" r="46" fill="none" stroke="#475569" stroke-width="6"/>
        <line x1="368" y1="123" x2="432" y2="187" stroke="#ef4444" stroke-width="6" stroke-linecap="round"/>
        <text x="400" y="255" text-anchor="middle" fill="#f1f5f9" font-family="Segoe UI, Arial, sans-serif" font-size="24" font-weight="700" letter-spacing="1.5">CAMERA IS TURNED OFF (STANDBY)</text>
        <text x="400" y="292" text-anchor="middle" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="14">Click 'Turn On / Allow Device Camera' to activate live feed</text>
      </svg>
    `);

  let isCameraActive = false;

  const setStreamState = (state) => {
    if (!liveBadge || !liveText) return;
    liveText.textContent = state;
    liveBadge.dataset.streamState = state.toLowerCase();
    liveBadge.setAttribute("aria-label", `Camera stream ${state.toLowerCase()}`);
  };

  const toggleStandbyDisplay = (showStandby) => {
    const standbyEls = document.querySelectorAll(
      "#standby-overlay, #camera-standby-view, #camera-standby-banner, .camera-standby-overlay, .standby-placeholder"
    );
    standbyEls.forEach((el) => {
      el.hidden = !showStandby;
    });

    if (streamImage) {
      streamImage.hidden = Boolean(isCameraActive && !showStandby);
      if (showStandby && (!streamImage.src || streamImage.src.startsWith("data:"))) {
        streamImage.src = standbySvgDataUrl;
      }
    }
  };

  if (streamImage) {
    streamImage.addEventListener("load", () => {
      if (isCameraActive) {
        setStreamState("LIVE");
      } else if (!window.__safewatchCameraStopped) {
        setStreamState("STANDBY");
      }
    });
    streamImage.addEventListener("error", () => {
      if (!isCameraActive) {
        streamImage.src = standbySvgDataUrl;
        setStreamState("STANDBY");
      }
    });
  }

  const updateMonitorMetrics = async () => {
    if (isCameraActive) {
      setStreamState("LIVE");
      const camStatusEl = document.getElementById("hud-camera-status");
      if (camStatusEl) camStatusEl.textContent = "CONNECTED";
      return;
    }

    try {
      const selectedCamera = document.getElementById("select-active-camera");
      const cameraQuery = selectedCamera ? `?camera_id=${encodeURIComponent(selectedCamera.value)}` : "";
      const response = await fetch(`/api/pipeline/metrics${cameraQuery}`, { cache: "no-store" });
      if (!response.ok) return;
      const metrics = await response.json();
      const status = metrics.camera_status;

      if (status === "standby" || !status) {
        setStreamState("STANDBY");
        toggleStandbyDisplay(true);
      } else if (["connected", "test_stream"].includes(status) && streamImage && streamImage.complete && streamImage.naturalWidth > 0) {
        setStreamState("LIVE");
        toggleStandbyDisplay(false);
      }

      const fps = document.getElementById("hud-fps-val");
      const latency = document.getElementById("hud-lat-val");
      const camStatusEl = document.getElementById("hud-camera-status");
      if (fps) fps.textContent = Number(metrics.fps || 0).toFixed(1);
      if (latency) latency.textContent = `${Number(metrics.latency_ms || 0).toFixed(1)}ms`;
      if (camStatusEl) camStatusEl.textContent = (status || "standby").toUpperCase();
    } catch (_) {
      // Keep current badge state on transient network hiccups
    }
  };

  toggleStandbyDisplay(true);
  setStreamState("STANDBY");
  updateMonitorMetrics();
  window.setInterval(updateMonitorMetrics, 1000);

  // Video recording control (canvas captureStream + MediaRecorder)
  const recordBtn = document.getElementById("btn-record-clip");
  let mediaRecorder = null;
  let recordTimer = null;
  let recordedChunks = [];
  if (recordBtn) {
    recordBtn.onclick = () => {
      const btnText = document.getElementById("record-btn-text");
      if (mediaRecorder && mediaRecorder.state === "recording") {
        mediaRecorder.stop();
        if (recordTimer) clearInterval(recordTimer);
        if (btnText) btnText.textContent = "Record";
        return;
      }
      const clientVideoEl = document.getElementById("client-device-video");
      const img = document.getElementById("mjpeg-stream-img");
      const sourceEl = (clientVideoEl && clientVideoEl.srcObject) ? clientVideoEl : img;
      if (!sourceEl) return;
      const canvas = document.createElement("canvas");
      canvas.width = sourceEl.videoWidth || sourceEl.naturalWidth || 640;
      canvas.height = sourceEl.videoHeight || sourceEl.naturalHeight || 480;
      const ctx = canvas.getContext("2d");
      recordTimer = setInterval(() => {
        try { ctx.drawImage(sourceEl, 0, 0, canvas.width, canvas.height); } catch (_) {}
      }, 66);
      try {
        const stream = canvas.captureStream(15);
        recordedChunks = [];
        mediaRecorder = new MediaRecorder(stream);
        mediaRecorder.ondataavailable = (ev) => { if (ev.data && ev.data.size > 0) recordedChunks.push(ev.data); };
        mediaRecorder.onstop = () => {
          const blob = new Blob(recordedChunks, { type: "video/webm" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `safewatch_recording_${Date.now()}.webm`;
          a.click();
          setTimeout(() => URL.revokeObjectURL(url), 2000);
        };
        mediaRecorder.start();
        if (btnText) btnText.textContent = "Stop Rec";
      } catch (_) {
        if (recordTimer) clearInterval(recordTimer);
      }
    };
  }

  if (fullscreenBtn && streamViewport) {
    fullscreenBtn.onclick = () => {
      if (!document.fullscreenElement) {
        streamViewport.requestFullscreen().catch(err => console.error(err));
      } else {
        document.exitFullscreen();
      }
    };
  }

  if (captureBtn) {
    captureBtn.onclick = () => {
      const clientVideoEl = document.getElementById("client-device-video");
      const img = document.getElementById("mjpeg-stream-img");
      const sourceEl = (clientVideoEl && clientVideoEl.srcObject) ? clientVideoEl : img;
      if (sourceEl) {
        const canvas = document.createElement("canvas");
        canvas.width = sourceEl.videoWidth || sourceEl.naturalWidth || 640;
        canvas.height = sourceEl.videoHeight || sourceEl.naturalHeight || 480;
        const ctx = canvas.getContext("2d");
        try {
          ctx.drawImage(sourceEl, 0, 0, canvas.width, canvas.height);
          const link = document.createElement("a");
          link.download = `safewatch_capture_${Date.now()}.jpg`;
          link.href = canvas.toDataURL("image/jpeg");
          link.click();
        } catch (e) {
          if (img && img.src) window.open(img.src, "_blank");
        }
      }
    };
  }

  // Listen for real-time alert to prepend to recent detections strip
  window.addEventListener("safewatch:alert", (e) => {
    const alert = e.detail;
    const strip = document.getElementById("recent-detections-strip");
    if (strip) {
      const card = document.createElement("div");
      card.className = "recent-detection-item";
      card.style.cssText = "display:flex; align-items:center; gap:12px; padding:10px; background:var(--bg-card); border-radius:var(--radius-sm); border:1px solid var(--border-glass); margin-bottom:8px; animation:slide-in-toast 0.3s ease;";
      card.innerHTML = `
        <img src="${alert.snapshot_path}" style="width:42px; height:42px; border-radius:6px; object-fit:cover;" onerror="this.src='/static/img/default_avatar.png'">
        <div style="flex:1;">
          <div style="font-weight:600; font-size:0.85rem; color:${alert.type === 'unknown_person' ? '#ef4444' : 'var(--accent)'};">${alert.title}</div>
          <div style="font-size:0.75rem; color:var(--text-dim);">${new Date().toLocaleTimeString()}</div>
        </div>
      `;
      strip.prepend(card);
    }
  });

  // =========================================================================
  // Per-Device Browser Camera Permission & Power On / Disconnect Controller
  // =========================================================================
  const requestCamBtn = document.getElementById("btn-request-device-camera");
  const allowCamBtn = document.getElementById("btn-allow-device-camera");
  const stopCamBtn = document.getElementById("btn-stop-device-camera");
  const bannerTitle = document.getElementById("device-camera-banner-title");
  const bannerDesc = document.getElementById("device-camera-banner-desc");
  const camBtnLabel = document.getElementById("device-camera-btn-label");
  const deviceSelect = document.getElementById("select-browser-video-device");
  const clientVideo = document.getElementById("client-device-video");
  const clientCanvas = document.getElementById("client-device-canvas");

  let clientMediaStream = null;
  let clientPushTimer = null;
  let clientFrameInFlight = false;
  let frameAbortController = null;
  let activeDeviceLabel = "Browser Device Camera";

  function getSelectedCameraId() {
    const selectedCamera = document.getElementById("select-active-camera");
    return selectedCamera ? Number(selectedCamera.value || 1) : 1;
  }

  function showLocalVideoPreview(active) {
    if (clientVideo) {
      clientVideo.hidden = !active;
      clientVideo.style.position = active ? "relative" : "";
      clientVideo.style.zIndex = active ? "5" : "";
      clientVideo.style.width = active ? "100%" : "";
      clientVideo.style.height = active ? "100%" : "";
      clientVideo.style.objectFit = active ? "cover" : "";
    }
    toggleStandbyDisplay(!active);
  }

  function stopBrowserTracksOnly() {
    if (clientPushTimer) {
      clearInterval(clientPushTimer);
      clientPushTimer = null;
    }
    if (frameAbortController) {
      try { frameAbortController.abort(); } catch (_) {}
      frameAbortController = null;
    }
    clientFrameInFlight = false;
    if (clientMediaStream) {
      clientMediaStream.getTracks().forEach(t => {
        try { t.stop(); } catch (_) {}
      });
      clientMediaStream = null;
    }
    if (clientVideo) {
      if (clientVideo.srcObject && clientVideo.srcObject.getTracks) {
        clientVideo.srcObject.getTracks().forEach(t => {
          try { t.stop(); } catch (_) {}
        });
      }
      try { clientVideo.pause(); } catch (_) {}
      clientVideo.srcObject = null;
      clientVideo.hidden = true;
      clientVideo.style.position = "";
      clientVideo.style.zIndex = "";
      clientVideo.style.width = "";
      clientVideo.style.height = "";
      clientVideo.style.objectFit = "";
    }
  }

  async function populateVideoInputDevices(selectedDeviceId = "") {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices || !deviceSelect) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter(d => d.kind === "videoinput");
      deviceSelect.replaceChildren();
      videoInputs.forEach((dev, idx) => {
        const opt = document.createElement("option");
        opt.value = dev.deviceId;
        opt.textContent = dev.label || `Device Camera ${idx + 1}`;
        if (selectedDeviceId && dev.deviceId === selectedDeviceId) opt.selected = true;
        deviceSelect.appendChild(opt);
      });
      deviceSelect.hidden = videoInputs.length < 1;
    } catch (_) {
      deviceSelect.hidden = true;
    }
  }

  async function requestAndStartDeviceCamera(preferredDeviceId = "") {
    const camId = getSelectedCameraId();
    window.__safewatchCameraStopped = false;
    stopBrowserTracksOnly();

    try {
      await fetch("/api/cameras/client-disconnect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ camera_id: camId })
      });
    } catch (_) {}

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        if (bannerTitle) bannerTitle.textContent = "Requesting Camera Permission...";
        if (bannerDesc) bannerDesc.textContent = "Please click 'Allow' if your browser prompts for camera permission.";

        const videoConstraints = preferredDeviceId
          ? { deviceId: { exact: preferredDeviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
          : { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } };

        clientMediaStream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
          audio: false
        });

        const videoTrack = clientMediaStream.getVideoTracks()[0];
        activeDeviceLabel = (videoTrack && videoTrack.label) ? videoTrack.label : "This Device Camera";
        const currentDeviceId = (videoTrack && videoTrack.getSettings && videoTrack.getSettings().deviceId) || preferredDeviceId;
        await populateVideoInputDevices(currentDeviceId);

        isCameraActive = true;
        if (clientVideo) {
          clientVideo.srcObject = clientMediaStream;
          showLocalVideoPreview(true);
          await clientVideo.play();
        } else {
          toggleStandbyDisplay(false);
        }

        if (bannerTitle) bannerTitle.textContent = `Camera Active: ${activeDeviceLabel}`;
        if (bannerDesc) bannerDesc.textContent = "Live camera is ON and streaming to SafeWatch AI. Click 'Disconnect Device Camera' anytime to turn it off.";
        if (allowCamBtn) allowCamBtn.textContent = "Reconnect Camera";
        if (camBtnLabel) camBtnLabel.textContent = "Disconnect Camera";
        if (requestCamBtn) requestCamBtn.className = "btn btn-danger";
        setStreamState("LIVE");

        clientPushTimer = setInterval(pushClientFrameToPipeline, 66);
        return;
      } catch (err) {
        isCameraActive = false;
        if (bannerTitle) bannerTitle.textContent = "Camera Permission Blocked or Unavailable";
        if (bannerDesc) bannerDesc.textContent = "Allow browser camera access or check that no other app is locking your webcam.";
        setStreamState("STANDBY");
        toggleStandbyDisplay(true);
        return;
      }
    }

    isCameraActive = false;
    if (bannerTitle) bannerTitle.textContent = "Browser Camera API Unavailable";
    if (bannerDesc) bannerDesc.textContent = "Open this page over HTTPS on a device with a camera to stream live video.";
    setStreamState("STANDBY");
    toggleStandbyDisplay(true);
  }

  async function pushClientFrameToPipeline() {
    if (!isCameraActive || clientFrameInFlight || !clientMediaStream || !clientVideo || !clientCanvas) return;
    if (clientVideo.readyState < 2) return;
    clientFrameInFlight = true;
    frameAbortController = new AbortController();
    try {
      const targetW = 640;
      const targetH = 480;
      if (clientCanvas.width !== targetW || clientCanvas.height !== targetH) {
        clientCanvas.width = targetW;
        clientCanvas.height = targetH;
      }
      const ctx = clientCanvas.getContext("2d", { alpha: false, desynchronized: true });
      ctx.drawImage(clientVideo, 0, 0, targetW, targetH);
      const dataUrl = clientCanvas.toDataURL("image/jpeg", 0.65);
      const camId = getSelectedCameraId();

      if (!isCameraActive) return;
      await fetch("/api/cameras/client-frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: frameAbortController.signal,
        body: JSON.stringify({
          camera_id: camId,
          image_base64: dataUrl,
          device_label: activeDeviceLabel
        })
      });
      if (isCameraActive) setStreamState("LIVE");
    } catch (_) {
      // ignore aborted or transient frame error
    } finally {
      clientFrameInFlight = false;
    }
  }

  async function stopDeviceCameraStream() {
    isCameraActive = false;
    window.__safewatchCameraStopped = true;
    stopBrowserTracksOnly();
    toggleStandbyDisplay(true);

    if (deviceSelect) deviceSelect.hidden = true;
    if (allowCamBtn) allowCamBtn.textContent = "Turn On / Allow Device Camera";
    if (camBtnLabel) camBtnLabel.textContent = "Turn On Device Camera";
    if (requestCamBtn) requestCamBtn.className = "btn btn-primary";
    if (bannerTitle) bannerTitle.textContent = "Camera Disconnected (Turned Off)";
    if (bannerDesc) bannerDesc.textContent = "Your device camera is now turned OFF. Click 'Turn On / Allow Device Camera' whenever you want to start the camera again.";

    const camId = getSelectedCameraId();
    try {
      await fetch("/api/cameras/client-disconnect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ camera_id: camId })
      });
    } catch (_) {}

    setStreamState("STANDBY");
    const camStatusEl = document.getElementById("hud-camera-status");
    if (camStatusEl) camStatusEl.textContent = "STANDBY (OFF)";
    const fpsEl = document.getElementById("hud-fps-val");
    if (fpsEl) fpsEl.textContent = "0.0";
  }

  window.startSafeWatchDeviceCamera = () => requestAndStartDeviceCamera();
  window.stopSafeWatchDeviceCamera = () => stopDeviceCameraStream();
  window.toggleSafeWatchCamera = () => {
    if (isCameraActive) {
      stopDeviceCameraStream();
    } else {
      requestAndStartDeviceCamera();
    }
  };

  if (allowCamBtn) {
    allowCamBtn.addEventListener("click", (e) => {
      e.preventDefault();
      requestAndStartDeviceCamera(deviceSelect?.value || "");
    });
  }

  if (requestCamBtn) {
    requestCamBtn.addEventListener("click", (e) => {
      e.preventDefault();
      window.toggleSafeWatchCamera();
    });
  }

  if (stopCamBtn) {
    stopCamBtn.addEventListener("click", (e) => {
      e.preventDefault();
      stopDeviceCameraStream();
    });
  }

  if (deviceSelect) {
    deviceSelect.addEventListener("change", () => {
      if (deviceSelect.value) requestAndStartDeviceCamera(deviceSelect.value);
    });
  }

  // Ensure clicking Logout (or leaving the page) immediately turns off the camera
  document.querySelectorAll("#sidebar-logout-btn, #topbar-logout-btn, a[href*='/logout']").forEach(btn => {
    btn.addEventListener("click", () => {
      isCameraActive = false;
      window.__safewatchCameraStopped = true;
      stopBrowserTracksOnly();
      toggleStandbyDisplay(true);
      try {
        const blob = new Blob([JSON.stringify({ camera_id: getSelectedCameraId() })], { type: "application/json" });
        if (navigator.sendBeacon) navigator.sendBeacon("/api/cameras/client-disconnect", blob);
      } catch (_) {}
    });
  });

  window.addEventListener("pagehide", () => {
    isCameraActive = false;
    window.__safewatchCameraStopped = true;
    stopBrowserTracksOnly();
  });

  window.addEventListener("beforeunload", () => {
    isCameraActive = false;
    window.__safewatchCameraStopped = true;
    stopBrowserTracksOnly();
  });
});