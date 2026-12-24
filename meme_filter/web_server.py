"""Spatial Web Studio HTTP Server: serves clean HD /cam.mjpg, SSE /events, static UI, and /memes assets."""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np


class WebStreamServer:
    """Serves Antigravity Web Studio UI + clean HD MJPEG camera + 20Hz SSE state stream."""

    def __init__(
        self,
        host: str,
        port: int,
        control_handler: Callable[[str, str], dict],
        base_dir: Path | str | None = None,
        catalog: list[dict] | None = None,
        cameras_provider: Callable[[], dict[str, Any]] | None = None,
    ):
        self.host = host
        self.port = port
        self._control_handler = control_handler
        self._cameras_provider = cameras_provider
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.web_dir = self.base_dir / "web"
        self.memes_dir = (self.base_dir / "memes").resolve()
        self.catalog = catalog or []

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._frame_seq: int = 0
        self._latest_cam_jpg: bytes | None = None
        self._snapshot_jpg: bytes | None = None
        self._snapshot_at = 0.0
        self._latest_state_json: str = "{}"
        self._running = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def update_cam_frame(self, bgr_frame: np.ndarray, quality: int = 90, *, capture_available: bool = True, clean_frame: np.ndarray | None = None):
        ok, buf = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            raw = buf.tobytes()
            snapshot = raw if capture_available else None
            if capture_available and clean_frame is not None:
                clean_ok, clean_buf = cv2.imencode(".jpg", clean_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                snapshot = clean_buf.tobytes() if clean_ok else None
            with self._frame_cond:
                self._latest_cam_jpg = raw
                self._snapshot_jpg = snapshot
                self._snapshot_at = time.monotonic() if snapshot else 0.0
                self._frame_seq += 1
                self._frame_cond.notify_all()

    def update_state(self, state_dict: dict[str, Any]):
        payload = json.dumps(state_dict, ensure_ascii=False)
        with self._lock:
            self._latest_state_json = payload

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send_bytes(self, data: bytes, content_type: str, cache: str = "no-cache"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", cache)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?", 1)[0]

                if path in ("/", "/index.html"):
                    self._send_bytes((parent.web_dir / "index.html").read_bytes(), "text/html; charset=utf-8")
                    return
                if path == "/styles.css":
                    self._send_bytes((parent.web_dir / "styles.css").read_bytes(), "text/css; charset=utf-8")
                    return
                if path == "/catalog.js":
                    self._send_bytes((parent.web_dir / "catalog.js").read_bytes(), "application/javascript; charset=utf-8")
                    return
                if path == "/app.js":
                    self._send_bytes((parent.web_dir / "app.js").read_bytes(), "application/javascript; charset=utf-8")
                    return
                if path == "/api/snapshot.jpg":
                    with parent._lock:
                        data = parent._snapshot_jpg if time.monotonic() - parent._snapshot_at < 3.0 else None
                    if data is None:
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No recent camera frame")
                    else:
                        self._send_bytes(data, "image/jpeg", cache="no-store, private")
                    return
                if path == "/api/catalog":
                    data = json.dumps(parent.catalog, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return
                if path == "/api/state":
                    with parent._lock:
                        data = parent._latest_state_json.encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return
                if path == "/api/cameras":
                    cam_info = parent._cameras_provider() if parent._cameras_provider else {"local": []}
                    data = json.dumps(cam_info, ensure_ascii=False).encode("utf-8")
                    self._send_bytes(data, "application/json; charset=utf-8")
                    return

                # Static meme images (/memes/<filename>) with strict path traversal check
                if path.startswith("/memes/"):
                    fname = path[len("/memes/") :]
                    target = (parent.memes_dir / fname).resolve()
                    if target.parent == parent.memes_dir and target.is_file():
                        mime, _ = mimetypes.guess_type(str(target))
                        self._send_bytes(target.read_bytes(), mime or "image/jpeg", cache="public, max-age=3600")
                        return
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                # Real-time Server-Sent Events (20Hz telemetry & active meme updates)
                if path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while parent._running:
                            with parent._lock:
                                payload = parent._latest_state_json
                            msg = f"data: {payload}\n\n".encode("utf-8")
                            self.wfile.write(msg)
                            self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                # Crisp HD raw webcam MJPEG stream (event-driven wake-up: zero sleep cap, full 30-60 FPS!)
                if path in ("/cam.mjpg", "/stream.mjpg"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                    self.end_headers()
                    last_seq = -1
                    sent_count = 0
                    try:
                        # Leading boundary; trailing `\r\n--FRAME\r\n` closes each MIME part cleanly.
                        self.wfile.write(b"--FRAME\r\n")
                        while parent._running:
                            with parent._frame_cond:
                                if parent._frame_seq == last_seq:
                                    parent._frame_cond.wait(timeout=0.15 if sent_count == 1 else 0.5)
                                if not parent._running:
                                    break
                                if parent._latest_cam_jpg is None:
                                    parent._frame_cond.wait(timeout=0.5)
                                    continue
                                if parent._frame_seq == last_seq and sent_count != 1:
                                    continue
                                jpg = parent._latest_cam_jpg
                                last_seq = parent._frame_seq
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n--FRAME\r\n")
                            self.wfile.flush()
                            sent_count += 1
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self):
                if self.path != "/control":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                origin = self.headers.get("Origin")
                if (origin and origin != "http://" + self.headers.get("Host", "")) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                if self.headers.get_content_type() != "application/json":
                    self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                if not 0 < length <= 8192:
                    self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict) or not isinstance(payload.get("key"), str) or not isinstance(payload.get("value"), str):
                        raise ValueError("Expected key and value strings")
                    resp = parent._control_handler(payload["key"], payload["value"])
                except Exception as e:
                    resp = {"error": str(e)}
                out = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self._send_bytes(out, "application/json; charset=utf-8")

        self._running = True
        srv = ThreadingHTTPServer((self.host, self.port), Handler)
        srv.daemon_threads = True
        self._server = srv
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
