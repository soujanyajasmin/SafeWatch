import base64
import cv2
import numpy as np
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from app.db.database import fetch_all, fetch_one, execute_query
from app.db.models import log_audit
from app.api.auth import require_admin_request, authenticated_request_user

router = APIRouter(prefix="/api/cameras", tags=["cameras"])

def _get_pipeline_stream(camera_id: int = 1):
    from app.main import pipeline_instance
    if not pipeline_instance:
        raise HTTPException(status_code=503, detail="Vision pipeline is not initialized")
    return pipeline_instance.get_camera_stream(camera_id)

class ClientCameraFrameRequest(BaseModel):
    camera_id: int = 1
    image_base64: str
    device_label: str = "Browser Device Camera"

class ClientCameraDisconnectRequest(BaseModel):
    camera_id: int = 1

class CameraPowerRequest(BaseModel):
    camera_id: int = 1
    enabled: bool = True

class CameraCreate(BaseModel):
    name: str
    source: str
    sensitivity: float = 0.70
    snapshot_interval: int = 5
    continuous: bool = True

class CameraUpdate(BaseModel):
    name: str
    source: str
    sensitivity: float = 0.70
    snapshot_interval: int = 5
    continuous: bool = True
    is_active: bool = True

@router.get("")
def list_cameras():
    cameras = fetch_all("SELECT * FROM cameras ORDER BY id ASC")
    return {"cameras": cameras}

@router.post("")
def add_camera(cam: CameraCreate, request: Request):
    require_admin_request(request)
    now = datetime.now(timezone.utc).isoformat()
    res = execute_query("""
        INSERT INTO cameras (name, source, sensitivity, snapshot_interval, continuous, is_active, status, created_at)
        VALUES (?, ?, ?, ?, ?, 1, 'connected', ?)
    """, (cam.name, cam.source, cam.sensitivity, cam.snapshot_interval, 1 if cam.continuous else 0, now))

    new_id = res["lastrowid"]
    log_audit("admin", "camera_added", f"Added camera '{cam.name}' ({cam.source})")
    return {"success": True, "camera_id": new_id, "message": f"Camera '{cam.name}' added successfully"}

@router.put("/{camera_id}")
def update_camera(camera_id: int, cam: CameraUpdate, request: Request):
    require_admin_request(request)
    exists = fetch_one("SELECT * FROM cameras WHERE id = ?", (camera_id,))
    if not exists:
        raise HTTPException(status_code=404, detail="Camera not found")

    execute_query("""
        UPDATE cameras
        SET name = ?, source = ?, sensitivity = ?, snapshot_interval = ?, continuous = ?, is_active = ?
        WHERE id = ?
    """, (cam.name, cam.source, cam.sensitivity, cam.snapshot_interval,
          1 if cam.continuous else 0, 1 if cam.is_active else 0, camera_id))

    log_audit("admin", "camera_updated", f"Updated camera #{camera_id} '{cam.name}'")
    return {"success": True, "message": "Camera updated successfully"}

@router.delete("/{camera_id}")
def delete_camera(camera_id: int, request: Request):
    require_admin_request(request)
    exists = fetch_one("SELECT * FROM cameras WHERE id = ?", (camera_id,))
    if not exists:
        raise HTTPException(status_code=404, detail="Camera not found")

    execute_query("DELETE FROM cameras WHERE id = ?", (camera_id,))
    log_audit("admin", "camera_deleted", f"Deleted camera #{camera_id} '{exists['name']}'")
    return {"success": True, "message": "Camera removed successfully"}

@router.post("/{camera_id}/test")
def test_camera_connection(camera_id: int, request: Request):
    require_admin_request(request)
    cam = fetch_one("SELECT * FROM cameras WHERE id = ?", (camera_id,))
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")

    src = cam["source"]
    cap = None
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        cap = cv2.VideoCapture(src)

    if cap and cap.isOpened():
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            execute_query("UPDATE cameras SET status = 'connected' WHERE id = ?", (camera_id,))
            return {"status": "connected", "message": "Connection verified successfully."}

    execute_query("UPDATE cameras SET status = 'error' WHERE id = ?", (camera_id,))
    return {"status": "error", "message": "Could not connect to camera source."}

@router.post("/client-frame")
def push_client_camera_frame(payload: ClientCameraFrameRequest, request: Request):
    """
    Receives a base64 JPEG frame captured from a user's local device browser
    (after granting navigator.mediaDevices.getUserMedia camera permission)
    and feeds it into the live SafeWatch vision pipeline.
    """
    user = authenticated_request_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")

    raw_b64 = payload.image_base64 or ""
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(raw_b64)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}")

    if frame is None or frame.size == 0:
        raise HTTPException(status_code=400, detail="Decoded frame is empty")

    stream = _get_pipeline_stream(payload.camera_id)
    stream.push_client_frame(frame, device_label=payload.device_label)
    return {
        "success": True,
        "camera_id": stream.camera_id,
        "client_streaming": True,
        "device_label": stream.client_device_label,
        "fps": stream.fps
    }

@router.post("/client-disconnect")
def disconnect_client_camera(payload: ClientCameraDisconnectRequest, request: Request):
    """Stops the client browser camera stream AND turns off server hardware capture."""
    user = authenticated_request_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")

    stream = _get_pipeline_stream(payload.camera_id)
    stream.release_client_stream()
    return {
        "success": True,
        "camera_id": stream.camera_id,
        "client_streaming": False,
        "hardware_enabled": False,
        "status": stream.status
    }

@router.post("/power")
def set_camera_hardware_power(payload: CameraPowerRequest, request: Request):
    """Explicitly turns the camera ON or OFF when the user clicks the button."""
    user = authenticated_request_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")

    stream = _get_pipeline_stream(payload.camera_id)
    stream.set_hardware_power(payload.enabled)
    return {
        "success": True,
        "camera_id": stream.camera_id,
        "hardware_enabled": stream.hardware_enabled,
        "status": stream.status
    }

@router.get("/client-status")
def get_client_camera_status(camera_id: int = 1):
    stream = _get_pipeline_stream(camera_id)
    return {
        "camera_id": stream.camera_id,
        "client_streaming": stream.is_client_streaming(),
        "hardware_enabled": stream.hardware_enabled,
        "device_label": stream.client_device_label,
        "status": stream.status,
        "fps": stream.fps
    }
