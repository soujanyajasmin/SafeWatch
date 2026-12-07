import os
import time
import threading
import cv2
import numpy as np
from app.config import TEST_MODE

class CameraStream:
    """
    Threaded Camera Video Source.
    Supports laptop webcam (source=0), IP/RTSP streams, and TEST_MODE video clips.
    Maintains the freshest frame in a lock-protected buffer to avoid lag.
    """
    def __init__(self, camera_id=1, source="0", name="Primary Camera"):
        self.camera_id = camera_id
        self.source = str(source)
        self.name = name
        self.cap = None
        self.is_running = False
        self.thread = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_annotated_frame = None
        self.status = "disconnected"
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()
        self.test_mode = TEST_MODE
        self.hardware_enabled = False
        self.usage_callback = None
        self._last_usage_report = 0.0
        self.client_stream_until = 0.0
        self.client_device_label = ""
        self._client_fps_counter = 0
        self._client_fps_ts = time.time()
        self.overlay_renderer = None
        self.frame_version = 0
        self.latest_jpeg_bytes = None
        if not self.hardware_enabled:
            self.status = "standby"
            self.latest_annotated_frame = self._generate_standby_frame()
            try:
                ret, buf = cv2.imencode('.jpg', self.latest_annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ret:
                    self.latest_jpeg_bytes = buf.tobytes()
                    self.frame_version += 1
            except Exception:
                pass

    def _open_capture(self):
        # 1. Check if source is integer (webcam index)
        if self.source.isdigit():
            idx = int(self.source)
            if os.name == 'nt':
                # On Windows, cv2.CAP_DSHOW provides fast startup
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(idx)
            else:
                cap = cv2.VideoCapture(idx)
            if cap and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                except Exception:
                    pass
        else:
            # File or RTSP/HTTP URL
            cap = cv2.VideoCapture(self.source)

        return cap

    def start(self):
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.status = "disconnected"
        self._report_camera_usage(False, force=True)

    def _report_camera_usage(self, enabled, force=False):
        if not self.usage_callback:
            return
        now = time.monotonic()
        if enabled and not force and now - self._last_usage_report < 10.0:
            return
        self._last_usage_report = now if enabled else 0.0
        self.usage_callback(self.camera_id, enabled)

    def _capture_loop(self):
        last_fps_calc = time.time()
        frames_in_interval = 0
        retry_at = time.monotonic()

        while self.is_running:
            # 1. If a browser client device has granted camera permission and is streaming
            # frames via getUserMedia(), yield to the client stream and ensure server cv2.VideoCapture
            # is released so it never competes with the browser for the physical webcam.
            if time.monotonic() < self.client_stream_until:
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                self.status = "connected"
                time.sleep(0.05)
                continue

            # 2. If neither client browser camera nor server hardware camera is enabled,
            # keep physical camera OFF (standby) until the user clicks the button to turn it on.
            if not self.hardware_enabled and not self.test_mode:
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                with self.lock:
                    self.status = "standby"
                    self.fps = 0.0
                    self.latest_frame = None
                    self.latest_annotated_frame = self._generate_standby_frame()
                    try:
                        ret, buf = cv2.imencode('.jpg', self.latest_annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                        if ret:
                            self.latest_jpeg_bytes = buf.tobytes()
                            self.frame_version += 1
                    except Exception:
                        pass
                time.sleep(0.15)
                continue

            # 3. Server hardware camera (or TEST_MODE clip) is enabled: open capture if needed
            if not self.test_mode and (self.cap is None or not self.cap.isOpened()):
                self.status = "offline"
                if time.monotonic() >= retry_at:
                    self.cap = self._open_capture()
                    retry_at = time.monotonic() + 2.0
                    if self.cap and self.cap.isOpened():
                        self.status = "connected"
                if not self.cap or not self.cap.isOpened():
                    with self.lock:
                        self.status = "offline"
                        self.fps = 0.0
                        self.latest_frame = None
                        self.latest_annotated_frame = self._generate_offline_frame()
                        try:
                            ret, buf = cv2.imencode('.jpg', self.latest_annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                            if ret:
                                self.latest_jpeg_bytes = buf.tobytes()
                                self.frame_version += 1
                        except Exception:
                            pass
                    time.sleep(0.2)
                    continue
            elif self.test_mode and (self.cap is None or not self.cap.isOpened()):
                self.cap = self._open_capture()
                self.status = "connected" if (self.cap and self.cap.isOpened()) else "test_stream"

            frame = None
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if not ret:
                    # If reading from a test video file, rewind to start
                    if not self.source.isdigit():
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = self.cap.read()
                    if not ret:
                        if self.source.isdigit():
                            self.status = "offline"
                            self.cap.release()
                            self.cap = None
                            retry_at = time.monotonic() + 2.0
                        else:
                            self.status = "error"
                            time.sleep(0.1)
                        continue

            if frame is None:
                # Synthetic frames are reserved for TEST_MODE; never represent
                # generated imagery as a live production camera feed.
                if not self.test_mode:
                    self.status = "offline"
                    time.sleep(0.1)
                    continue
                frame = self._generate_synthetic_frame()

            # Store fresh frame
            with self.lock:
                self.latest_frame = frame
            self._report_camera_usage(True)

            # FPS calculation
            frames_in_interval += 1
            now = time.time()
            if (now - last_fps_calc) >= 1.0:
                self.fps = round(frames_in_interval / (now - last_fps_calc), 1)
                frames_in_interval = 0
                last_fps_calc = now

            # Minimal sleep for high-FPS low-latency capture
            time.sleep(0.002)

    def _generate_synthetic_frame(self):
        """Generates dynamic synthetic video frame with motion and timestamp."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Background gradient
        for y in range(480):
            img[y, :] = (int(20 + 15 * (y / 480)), int(25 + 10 * (y / 480)), int(35 + 20 * (y / 480)))

        # Animated elements for test tracking
        t = time.time()
        cx = int(320 + 180 * np.sin(t * 0.8))
        cy = int(240 + 40 * np.cos(t * 0.8))

        # Synthetic person silhouette
        cv2.circle(img, (cx, cy - 60), 30, (180, 180, 190), -1)  # Head
        cv2.rectangle(img, (cx - 45, cy - 30), (cx + 45, cy + 90), (120, 120, 140), -1)  # Body

        # Overlay text
        cv2.putText(img, f"SafeWatch Camera Feed [{self.name}]", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, time.strftime("%Y-%m-%d %H:%M:%S"), (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
        return img

    def get_frame(self):
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
        return None

    def get_annotated_frame(self):
        with self.lock:
            if self.latest_annotated_frame is not None:
                return self.latest_annotated_frame.copy()
            if self.latest_frame is not None:
                return self.latest_frame.copy()
        return None

    def set_annotated_frame(self, frame):
        with self.lock:
            self.latest_annotated_frame = frame
            try:
                ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ret:
                    self.latest_jpeg_bytes = buf.tobytes()
                    self.frame_version += 1
            except Exception:
                pass

    def get_jpeg_bytes(self):
        with self.lock:
            return self.latest_jpeg_bytes, self.frame_version

    def push_client_frame(self, frame_bgr, device_label="Browser Device Camera"):
        """Ingests a frame streamed from a client device browser via getUserMedia()."""
        if frame_bgr is None:
            return False
        now_mono = time.monotonic()
        now_wall = time.time()
        with self.lock:
            self.latest_frame = frame_bgr.copy()
            self.client_stream_until = now_mono + 3.5
            self.client_device_label = device_label or "Browser Device Camera"
            self.status = "connected"
            self._client_fps_counter += 1
            elapsed = now_wall - self._client_fps_ts
            if elapsed >= 1.0:
                self.fps = round(self._client_fps_counter / elapsed, 1)
                self._client_fps_counter = 0
                self._client_fps_ts = now_wall
        self._report_camera_usage(True)
        return True

    def _generate_standby_frame(self):
        """Generates a clean standby screen when the camera is turned off."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (22, 17, 13)  # Deep slate background
        cv2.rectangle(img, (20, 20), (620, 460), (65, 50, 40), 1)
        cv2.circle(img, (320, 195), 42, (90, 75, 60), 2)
        cv2.line(img, (292, 167), (348, 223), (80, 80, 230), 3)
        cv2.putText(img, "CAMERA IS TURNED OFF (STANDBY)", (135, 275),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 244, 248), 2, cv2.LINE_AA)
        cv2.putText(img, "Click 'Turn On / Allow Device Camera' to activate live feed", (95, 315),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 174, 192), 1, cv2.LINE_AA)
        return img

    def _generate_offline_frame(self):
        """Generates a clean connecting/offline screen when camera is searching or offline."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (26, 20, 18)
        cv2.rectangle(img, (20, 20), (620, 460), (70, 55, 45), 1)
        cv2.circle(img, (320, 195), 42, (60, 130, 246), 2)
        cv2.putText(img, "CONNECTING TO CAMERA...", (160, 275),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 244, 248), 2, cv2.LINE_AA)
        cv2.putText(img, "Click 'Turn On Camera' or ensure Device 0 is available", (110, 315),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 174, 192), 1, cv2.LINE_AA)
        return img

    def set_hardware_power(self, enabled: bool):
        """Explicitly turns the server OpenCV hardware camera ON or OFF."""
        with self.lock:
            self.hardware_enabled = bool(enabled)
            if not self.hardware_enabled:
                self.client_stream_until = 0.0
                self.client_device_label = ""
                if self.cap is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                self.status = "standby"
                self.fps = 0.0
                self.latest_frame = None
                self.latest_annotated_frame = self._generate_standby_frame()
                try:
                    ret, buf = cv2.imencode('.jpg', self.latest_annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ret:
                        self.latest_jpeg_bytes = buf.tobytes()
                        self.frame_version += 1
                except Exception:
                    pass
        if not enabled:
            self._report_camera_usage(False, force=True)
        return self.hardware_enabled

    def release_client_stream(self):
        """Releases client browser camera AND turns off server hardware capture so the camera turns completely OFF."""
        return not self.set_hardware_power(False)

    def is_client_streaming(self):
        return time.monotonic() < self.client_stream_until

    def capture_snapshot(self, filepath, annotated=False):
        frame = self.get_annotated_frame() if annotated else self.get_frame()
        if frame is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            cv2.imwrite(filepath, frame)
            return True
        return False
