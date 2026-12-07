// Detection Zones Interactive Polygon Canvas
let zonePoints = [];
let zoneCanvas, zoneCtx;

document.addEventListener("DOMContentLoaded", () => {
  zoneCanvas = document.getElementById("zone-canvas");
  if (zoneCanvas) {
    zoneCtx = zoneCanvas.getContext("2d");
    zoneCanvas.addEventListener("click", handleCanvasClick);
    loadZonesList();
  }
  handleZoneTypeChange();
});

function handleZoneTypeChange() {
  const zType = document.getElementById("zone-type-select")?.value || "restricted";
  const dirContainer = document.getElementById("tripwire-direction-container");
  if (dirContainer) {
    dirContainer.style.display = (zType === "tripwire") ? "inline-flex" : "none";
  }
  if (zType === "tripwire" && zonePoints.length > 2) {
    zonePoints = zonePoints.slice(0, 2);
  }
  redrawCanvas();
}

function handleCanvasClick(e) {
  if (!zoneCanvas) return;
  const zType = document.getElementById("zone-type-select")?.value || "restricted";
  if (zType === "tripwire" && zonePoints.length >= 2) {
    // Exactly two endpoints define a tripwire line
    return;
  }

  const rect = zoneCanvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width;
  const y = (e.clientY - rect.top) / rect.height;

  zonePoints.push([parseFloat(x.toFixed(4)), parseFloat(y.toFixed(4))]);
  redrawCanvas();
}

function clearZoneDrawing() {
  zonePoints = [];
  redrawCanvas();
}

function drawArrowHead(ctx, fromX, fromY, toX, toY, headLen, color) {
  const angle = Math.atan2(toY - fromY, toX - fromX);
  ctx.beginPath();
  ctx.moveTo(toX, toY);
  ctx.lineTo(toX - headLen * Math.cos(angle - Math.PI / 6), toY - headLen * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(toX - headLen * Math.cos(angle + Math.PI / 6), toY - headLen * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function redrawCanvas() {
  if (!zoneCtx || !zoneCanvas) return;
  const w = zoneCanvas.width;
  const h = zoneCanvas.height;

  zoneCtx.clearRect(0, 0, w, h);

  if (zonePoints.length === 0) return;

  const zType = document.getElementById("zone-type-select")?.value || "restricted";
  const isTripwire = (zType === "tripwire");

  const strokeColor = zType === "restricted"
    ? "#ef4444"
    : zType === "entry_exit"
    ? "#06b6d4"
    : zType === "tripwire"
    ? "#a855f7"
    : "#10b981";

  const fillColor = zType === "restricted"
    ? "rgba(239, 68, 68, 0.25)"
    : zType === "entry_exit"
    ? "rgba(6, 182, 212, 0.25)"
    : zType === "tripwire"
    ? "rgba(168, 85, 247, 0.25)"
    : "rgba(16, 185, 129, 0.25)";

  zoneCtx.beginPath();
  zoneCtx.moveTo(zonePoints[0][0] * w, zonePoints[0][1] * h);

  for (let i = 1; i < zonePoints.length; i++) {
    zoneCtx.lineTo(zonePoints[i][0] * w, zonePoints[i][1] * h);
  }

  if (!isTripwire && zonePoints.length >= 3) {
    zoneCtx.closePath();
    zoneCtx.fillStyle = fillColor;
    zoneCtx.fill();
  }

  zoneCtx.strokeStyle = strokeColor;
  zoneCtx.lineWidth = isTripwire ? 3 : 2.5;
  zoneCtx.stroke();

  // Draw directional normal arrow for 2-point tripwires
  if (isTripwire && zonePoints.length === 2) {
    const ax = zonePoints[0][0] * w;
    const ay = zonePoints[0][1] * h;
    const bx = zonePoints[1][0] * w;
    const by = zonePoints[1][1] * h;

    const mx = (ax + bx) / 2.0;
    const my = (ay + by) / 2.0;

    const dx = bx - ax;
    const dy = by - ay;
    const len = Math.hypot(dx, dy);

    if (len > 2.0) {
      // Screen normal coordinates:
      // dx, dy along line from A to B
      // Right normal: (dy / len, -dx / len)
      // Left normal: (-dy / len, dx / len)
      const dirMode = document.getElementById("tripwire-direction-select")?.value || "left_to_right";
      const arrowLen = 28;

      const drawArrowVector = (nx, ny, label) => {
        const tx = mx + nx * arrowLen;
        const ty = my + ny * arrowLen;

        zoneCtx.beginPath();
        zoneCtx.moveTo(mx, my);
        zoneCtx.lineTo(tx, ty);
        zoneCtx.strokeStyle = "#a855f7";
        zoneCtx.lineWidth = 2.5;
        zoneCtx.stroke();

        drawArrowHead(zoneCtx, mx, my, tx, ty, 9, "#a855f7");

        zoneCtx.font = "bold 11px sans-serif";
        zoneCtx.fillStyle = "#ffffff";
        zoneCtx.fillText(label, tx + (nx > 0 ? 5 : -15), ty + (ny > 0 ? 12 : -5));
      };

      if (dirMode === "left_to_right") {
        drawArrowVector(dy / len, -dx / len, "IN");
      } else if (dirMode === "right_to_left") {
        drawArrowVector(-dy / len, dx / len, "IN");
      } else {
        // bidirectional
        drawArrowVector(dy / len, -dx / len, "IN");
        drawArrowVector(-dy / len, dx / len, "IN");
      }
    }
  }

  // Draw vertex circles & endpoint labels
  for (let idx = 0; idx < zonePoints.length; idx++) {
    const pt = zonePoints[idx];
    const px = pt[0] * w;
    const py = pt[1] * h;

    zoneCtx.beginPath();
    zoneCtx.arc(px, py, isTripwire ? 6 : 5, 0, Math.PI * 2);
    zoneCtx.fillStyle = "#ffffff";
    zoneCtx.fill();
    zoneCtx.strokeStyle = strokeColor;
    zoneCtx.lineWidth = 2;
    zoneCtx.stroke();

    if (isTripwire) {
      zoneCtx.font = "bold 11px sans-serif";
      zoneCtx.fillStyle = "#a855f7";
      const lbl = idx === 0 ? "A" : "B";
      zoneCtx.fillText(lbl, px + 8, py - 6);
    }
  }
}

async function saveCurrentZone() {
  const name = document.getElementById("zone-name-input")?.value.trim() || "Zone 1";
  const zType = document.getElementById("zone-type-select")?.value || "restricted";
  const camId = document.getElementById("zone-camera-id")?.value || 1;
  const isTripwire = (zType === "tripwire");

  if (isTripwire) {
    if (zonePoints.length !== 2) {
      alert("Please click exactly 2 endpoints on the camera frame to define a tripwire line.");
      return;
    }
  } else {
    if (zonePoints.length < 3) {
      alert("Please click at least 3 points on the camera frame to form a polygon.");
      return;
    }
  }

  const payload = {
    camera_id: parseInt(camId, 10),
    name: name,
    zone_type: zType,
    polygon: zonePoints
  };

  if (isTripwire) {
    const dir = document.getElementById("tripwire-direction-select")?.value || "left_to_right";
    payload.direction = dir;
  }

  try {
    const res = await fetch("/api/zones", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (res.ok) {
      clearZoneDrawing();
      loadZonesList();
      alert(`Detection zone '${name}' saved successfully.`);
    } else {
      alert(data.detail || data.message || "Error saving zone.");
    }
  } catch (err) {
    alert("Network error saving detection zone.");
  }
}

async function loadZonesList() {
  const container = document.getElementById("zones-list-container");
  if (!container) return;

  try {
    const res = await fetch("/api/zones?camera_id=1");
    const data = await res.json();
    container.innerHTML = "";

    if (!data.zones || data.zones.length === 0) {
      container.innerHTML = "<div style='color:var(--text-dim); font-size:0.85rem;'>No zones drawn for this camera yet.</div>";
      return;
    }

    data.zones.forEach(z => {
      const row = document.createElement("div");
      row.style.cssText = "display:flex; justify-content:space-between; align-items:center; padding:10px 14px; background:var(--bg-card); border-radius:var(--radius-sm); border:1px solid var(--border-glass); margin-bottom:8px;";

      const isTw = (z.zone_type === "tripwire");
      const badgeColor = z.zone_type === 'restricted'
        ? '#ef4444'
        : z.zone_type === 'entry_exit'
        ? '#06b6d4'
        : isTw
        ? '#a855f7'
        : '#10b981';

      const typeLabel = isTw
        ? `TRIPWIRE (${(z.direction || 'left_to_right').toUpperCase().replace(/_/g, ' ')}) (2 points)`
        : `${z.zone_type.replace('_', ' / ')} Zone (${z.polygon ? z.polygon.length : 0} points)`;

      row.innerHTML = `
        <div>
          <div style="font-weight:600; font-size:0.9rem;">${z.name}</div>
          <div style="font-size:0.75rem; color:${badgeColor}; text-transform:uppercase;">${typeLabel}</div>
        </div>
        <button class="btn btn-danger" style="padding:4px 10px; font-size:0.8rem;" onclick="deleteZone(${z.id})">Delete</button>
      `;
      container.appendChild(row);
    });
  } catch (e) {
    console.error(e);
  }
}

async function deleteZone(zoneId) {
  if (!confirm("Remove this detection zone?")) return;
  try {
    const res = await fetch(`/api/zones/${zoneId}`, { method: "DELETE" });
    if (res.ok) {
      loadZonesList();
    }
  } catch (err) {
    console.error(err);
  }
}
