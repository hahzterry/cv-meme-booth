"""Unified Camera Source Manager for Meme Booth:
- Local Webcams (cross-platform; uses zero-disruption Linux V4L2 VIDIOC_QUERYCAP to filter metadata nodes)
- Mode A: Network IP / MJPEG / RTSP Phone Camera URLs (IP Webcam, DroidCam, OBS, etc.)
- Mode B: Direct Phone Browser Camera (`/phone` + QR Code + local self-signed HTTPS via openssl)
- Mode C: Android 12+ -> Linux USB Virtual Webcam via `scrcpy --video-source=camera --v4l2-sink`
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from meme_filter.qr_svg import qr_svg

# Linux V4L2 ioctl constants
_VIDIOC_QUERYCAP = 0x80685600
_VIDIOC_S_CTRL = 0xC008561C
_V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_DEVICE_CAPS = 0x80000000


def get_lan_ip() -> str:
    """Detect the host's primary LAN IPv4 address for phone QR connection."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def _linux_query_v4l2_caps(dev_path: str) -> tuple[bool, str, str]:
    """Query V4L2 capture capability without interrupting an active stream.
    Returns (is_video_capture, driver_name, card_name).
    """
    try:
        import fcntl

        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            buf = bytearray(104)  # struct v4l2_capability is 104 bytes
            fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
            driver = buf[0:16].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            card = buf[16:48].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            caps, dev_caps = struct.unpack_from("<II", buf, 84)
            eff_caps = dev_caps if (caps & _V4L2_CAP_DEVICE_CAPS) else caps
            return bool(eff_caps & _V4L2_CAP_VIDEO_CAPTURE), driver, card
        finally:
            os.close(fd)
    except Exception:
        return False, "", ""


def list_local_cameras(active_index: int | None = None, max_probe: int = 6) -> list[dict[str, Any]]:
    """List usable local video capture devices without disturbing the active webcam."""
    system = platform.system()
    devices: list[dict[str, Any]] = []

    if system == "Linux":
        sys_v4l = Path("/sys/class/video4linux")
        if sys_v4l.exists():
            entries = sorted(
                (p for p in sys_v4l.iterdir() if p.name.startswith("video") and p.name[5:].isdigit()),
                key=lambda p: int(p.name[5:]),
            )
            for p in entries:
                idx = int(p.name[5:])
                dev_path = f"/dev/{p.name}"
                is_cap, driver, card = _linux_query_v4l2_caps(dev_path)
                if not is_cap:
                    continue
                sys_name = ""
                try:
                    sys_name = (p / "name").read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    pass
                label = card or sys_name or f"Camera {idx}"
                is_virtual = driver.lower() in ("v4l2 loopback", "v4l2loopback") or "loopback" in driver.lower()
                devices.append(
                    {
                        "id": f"local:{idx}",
                        "index": idx,
                        "path": dev_path,
                        "name": label,
                        "driver": driver,
                        "virtual": is_virtual,
                    }
                )
        if not devices and active_index is not None:
            devices.append(
                {
                    "id": f"local:{active_index}",
                    "index": active_index,
                    "path": f"/dev/video{active_index}",
                    "name": f"Camera {active_index}",
                    "driver": "",
                    "virtual": False,
                }
            )
        return devices

    # Windows / macOS: keep active_index without reopening it, probe remaining indices lightly
    backend = cv2.CAP_DSHOW if system == "Windows" else (cv2.CAP_AVFOUNDATION if system == "Darwin" else cv2.CAP_ANY)
    for idx in range(max_probe):
        if active_index is not None and idx == active_index:
            devices.append(
                {
                    "id": f"local:{idx}",
                    "index": idx,
                    "path": str(idx),
                    "name": f"Camera {idx}",
                    "driver": system,
                    "virtual": False,
                }
            )
            continue
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            devices.append(
                {
                    "id": f"local:{idx}",
                    "index": idx,
                    "path": str(idx),
                    "name": f"Camera {idx}",
                    "driver": system,
                    "virtual": False,
                }
            )
            cap.release()
    return devices


def _linux_unlock_30fps(cam_index: int) -> None:
    """Disable V4L2 `exposure_dynamic_framerate` (Auto-Exposure Priority) so laptop UVC webcams
    don't throttle from 30 FPS down to 15 FPS in indoor room lighting.
    """
    dev_path = f"/dev/video{cam_index}"
    try:
        import fcntl

        fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
        try:
            ctrl = bytearray(struct.pack("<Ii", _V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0))
            fcntl.ioctl(fd, _VIDIOC_S_CTRL, ctrl, True)
            return
        finally:
            os.close(fd)
    except Exception:
        pass
    v4l2_ctl = shutil.which("v4l2-ctl")
    if v4l2_ctl:
        try:
            subprocess.run(
                [v4l2_ctl, "-d", dev_path, "-c", "exposure_dynamic_framerate=0"],
                capture_output=True,
                timeout=2,
            )
        except Exception:
            pass


def open_local_camera(cam_index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a local webcam index with MJPG + target WxH @ 30 FPS (unlocking 30 FPS on Linux UVC)."""
    system = platform.system()
    preferred_backend = None
    if system == "Linux":
        preferred_backend = cv2.CAP_V4L2
    elif system == "Windows":
        preferred_backend = cv2.CAP_DSHOW
    elif system == "Darwin":
        preferred_backend = cv2.CAP_AVFOUNDATION

    cap = cv2.VideoCapture(cam_index, preferred_backend) if preferred_backend is not None else cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Không mở được camera #{cam_index}. Kiểm tra quyền truy cập hoặc chọn nguồn camera khác."
        )
    if system in ("Linux", "Windows"):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    # V4L2 requires >=2 mmap buffers (double-buffering) so USB DMA fills buffer B while OpenCV
    # decodes buffer A; BUFFERSIZE=1 starves uvcvideo and halves 30 FPS straight down to 15 FPS!
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2 if system == "Linux" else 1)
    if system == "Linux":
        _linux_unlock_30fps(cam_index)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Webcam #{cam_index} sẵn sàng: {actual_w}x{actual_h} @ {actual_fps:.0f} FPS (yêu cầu {width}x{height})")
    return cap


def open_url_camera(url: str) -> cv2.VideoCapture:
    """Mode A: Open an HTTP MJPEG / RTSP network stream (IP Webcam, DroidCam, OBS, etc.)."""
    clean_url = url.strip()
    if not clean_url.startswith(("http://", "https://", "rtsp://")):
        raise RuntimeError("URL camera phải bắt đầu bằng http://, https:// hoặc rtsp://")
    # Limit FFmpeg open timeout to 6s so unreachable URLs fail fast
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
    cap = cv2.VideoCapture(clean_url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Không kết nối được luồng camera: {clean_url}")
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"Mở được kết nối nhưng chưa đọc được khung hình từ: {clean_url}")
    print(f"IP Camera sẵn sàng ({frame.shape[1]}x{frame.shape[0]}): {clean_url}")
    return cap


def ensure_self_signed_cert(cert_dir: Path, lan_ip: str) -> tuple[Path, Path] | None:
    """Auto-generate a local self-signed TLS cert with SAN=IP:<lan_ip> and serverAuth EKU via `openssl`."""
    openssl = shutil.which("openssl")
    if not openssl:
        return None
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "meme_booth_cert.pem"
    key_path = cert_dir / "meme_booth_key.pem"
    meta_path = cert_dir / "cert_ip.txt"

    san_parts = [f"IP:{lan_ip}"]
    if lan_ip != "127.0.0.1":
        san_parts.append("IP:127.0.0.1")
    san_parts.append("DNS:localhost")
    san = ",".join(san_parts)
    stamp = f"v2:{san}"

    if cert_path.exists() and key_path.exists() and meta_path.exists():
        if meta_path.read_text(encoding="utf-8", errors="ignore").strip() == stamp:
            return cert_path, key_path

    cmd = [
        openssl,
        "req",
        "-x509",
        "-newkey",
        "rsa:2048",
        "-sha256",
        "-days",
        "365",
        "-nodes",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
        "-subj",
        f"/CN={lan_ip}",
        "-addext",
        "basicConstraints=critical,CA:FALSE",
        "-addext",
        "keyUsage=critical,digitalSignature,keyEncipherment",
        "-addext",
        "extendedKeyUsage=serverAuth",
        "-addext",
        f"subjectAltName={san}",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=15)
        meta_path.write_text(stamp, encoding="utf-8")
        return cert_path, key_path
    except Exception:
        return None


class _TLSThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that runs TLS handshakes inside worker threads (never on accept()).

    Prevents mobile browsers' speculative TCP preconnects or self-signed cert warning aborts
    from blocking `accept()`, and cleanly redirects plain HTTP requests to HTTPS.
    """

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32

    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        ssl_context: ssl.SSLContext | None = None,
        redirect_url: str = "",
        on_peer_seen: Callable[[str], None] | None = None,
    ):
        self.ssl_context = ssl_context
        self.redirect_url = redirect_url
        self.on_peer_seen = on_peer_seen
        super().__init__(server_address, RequestHandlerClass)

    def process_request_thread(self, request: socket.socket, client_address):
        peer_ip = client_address[0] if client_address else ""
        if self.on_peer_seen and peer_ip:
            try:
                self.on_peer_seen(peer_ip)
            except Exception:
                pass

        if self.ssl_context is not None:
            try:
                request.settimeout(8.0)
                first = request.recv(1, socket.MSG_PEEK)
                if not first:
                    self.shutdown_request(request)
                    return
                # Plain HTTP hit on HTTPS port (TLS ClientHello always starts with 0x16)
                if first != b"\x16":
                    loc = self.redirect_url or "/phone"
                    body = (
                        f"<html><body>Đang chuyển sang <a href='{loc}'>{loc}</a>...</body></html>"
                    ).encode("utf-8")
                    resp = (
                        b"HTTP/1.1 302 Found\r\n"
                        + f"Location: {loc}\r\n".encode("ascii", errors="ignore")
                        + b"Content-Type: text/html; charset=utf-8\r\n"
                        + f"Content-Length: {len(body)}\r\n".encode("ascii")
                        + b"Connection: close\r\n\r\n"
                        + body
                    )
                    try:
                        request.sendall(resp)
                    except OSError:
                        pass
                    self.shutdown_request(request)
                    return

                tls_sock = self.ssl_context.wrap_socket(request, server_side=True)
                tls_sock.settimeout(20.0)
                request = tls_sock
            except (ssl.SSLError, TimeoutError, OSError):
                # Normal when mobile browser pauses/aborts on first self-signed cert warning
                self.shutdown_request(request)
                return
        else:
            try:
                request.settimeout(20.0)
            except OSError:
                pass

        try:
            self.finish_request(request, client_address)
        except (ssl.SSLError, TimeoutError, BrokenPipeError, ConnectionResetError, OSError):
            pass
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)


class PhoneCameraServer:
    """Mode B: Dedicated LAN HTTPS server (`0.0.0.0:8766`) so any iPhone/Android browser
    can stream its camera to Meme Booth via `/phone` + QR code without installing an app.
    """

    def __init__(
        self,
        port: int = 8766,
        base_dir: Path | str | None = None,
        status_provider: Callable[[], dict[str, Any]] | None = None,
        bind_host: str = "0.0.0.0",
    ):
        self.bind_host = bind_host
        self.port = port
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
        self.phone_html_path = self.base_dir / "web" / "phone.html"
        self.cert_dir = self.base_dir / "certs"
        self._status_provider = status_provider

        self._lock = threading.Lock()
        self._latest_bgr: np.ndarray | None = None
        self._last_frame_ts: float = 0.0
        self._frame_times: deque[float] = deque(maxlen=20)

        self._server: _TLSThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.lan_ip: str = get_lan_ip()
        self.use_https: bool = False
        self.url: str = ""
        self.qr_markup: str = ""
        self._seen_peers: set[str] = set()

    @property
    def running(self) -> bool:
        return self._server is not None

    def start(self) -> dict[str, Any]:
        if self._server is not None:
            return self.info()

        self.lan_ip = get_lan_ip()
        certs = ensure_self_signed_cert(self.cert_dir, self.lan_ip)
        parent = self

        class PhoneHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def _send(self, code: int, data: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/phone"):
                    if parent.phone_html_path.exists():
                        self._send(HTTPStatus.OK, parent.phone_html_path.read_bytes(), "text/html; charset=utf-8")
                    else:
                        self._send(HTTPStatus.NOT_FOUND, b"phone.html missing", "text/plain")
                    return
                if path == "/favicon.ico":
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/phone/ping":
                    self._send(HTTPStatus.OK, b'{"ok":true}', "application/json; charset=utf-8")
                    return
                if path == "/phone/status":
                    st = parent._status_provider() if parent._status_provider else {}
                    self._send(
                        HTTPStatus.OK,
                        json.dumps(st, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return
                self._send(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain")

            def do_POST(self):
                path = self.path.split("?", 1)[0]
                if path != "/phone/frame":
                    self._send(HTTPStatus.NOT_FOUND, b"Not Found", "text/plain")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 6_000_000:
                    self._send(HTTPStatus.BAD_REQUEST, b'{"error":"invalid frame size"}', "application/json")
                    return
                raw = self.rfile.read(length)
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send(HTTPStatus.BAD_REQUEST, b'{"error":"invalid jpeg"}', "application/json")
                    return
                now = time.monotonic()
                with parent._lock:
                    parent._latest_bgr = bgr
                    parent._last_frame_ts = now
                    parent._frame_times.append(now)

                st = parent._status_provider() if parent._status_provider else {}
                resp = {
                    "ok": True,
                    "w": bgr.shape[1],
                    "h": bgr.shape[0],
                    "active_meme_id": st.get("active_meme_id"),
                    "active_meme_name": st.get("active_meme_name", ""),
                    "reason": st.get("reason", ""),
                }
                self._send(
                    HTTPStatus.OK,
                    json.dumps(resp, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8",
                )

        ssl_ctx: ssl.SSLContext | None = None
        if certs is not None:
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=str(certs[0]), keyfile=str(certs[1]))
            self.use_https = True
        else:
            self.use_https = False

        def on_peer(ip: str):
            if ip not in parent._seen_peers and ip != "127.0.0.1":
                parent._seen_peers.add(ip)
                print(f"[PhoneCam] Điện thoại đã kết nối tới cổng từ IP {ip}")

        srv = _TLSThreadingHTTPServer(
            (self.bind_host, self.port),
            PhoneHandler,
            ssl_context=ssl_ctx,
            on_peer_seen=on_peer,
        )
        self.port = srv.server_address[1]
        scheme = "https" if self.use_https else "http"
        self.url = f"{scheme}://{self.lan_ip}:{self.port}/phone"
        srv.redirect_url = self.url
        try:
            self.qr_markup = qr_svg(self.url)
        except Exception:
            self.qr_markup = ""

        self._server = srv
        self._thread = threading.Thread(target=srv.serve_forever, daemon=True)
        self._thread.start()
        print(f"Phone Camera Server ({scheme.upper()}) đang lắng nghe tại: {self.url}")
        return self.info()

    def stop(self):
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None

    def get_latest_frame(self, max_age_sec: float = 2.5) -> np.ndarray | None:
        now = time.monotonic()
        with self._lock:
            if self._latest_bgr is None or (now - self._last_frame_ts) > max_age_sec:
                return None
            return self._latest_bgr.copy()

    def is_connected(self, max_age_sec: float = 2.5) -> bool:
        with self._lock:
            return self._latest_bgr is not None and (time.monotonic() - self._last_frame_ts) <= max_age_sec

    def phone_fps(self) -> float:
        with self._lock:
            if len(self._frame_times) < 2:
                return 0.0
            dt = self._frame_times[-1] - self._frame_times[0]
            return (len(self._frame_times) - 1) / dt if dt > 1e-3 else 0.0

    def info(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "https": self.use_https,
            "url": self.url,
            "lan_ip": self.lan_ip,
            "port": self.port,
            "connected": self.is_connected(),
            "phone_fps": round(self.phone_fps(), 1),
            "qr_svg": self.qr_markup,
        }


class AndroidUsbCamManager:
    """Mode C (Android 12+ -> Linux): Manage `scrcpy --video-source=camera --v4l2-sink=/dev/videoX`."""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._active_sink: str | None = None
        self._active_index: int | None = None

    def _find_loopback_sinks(self) -> list[dict[str, Any]]:
        if platform.system() != "Linux":
            return []
        sinks: list[dict[str, Any]] = []
        sys_v4l = Path("/sys/class/video4linux")
        if not sys_v4l.exists():
            return sinks
        for p in sorted(sys_v4l.iterdir(), key=lambda x: x.name):
            if not (p.name.startswith("video") and p.name[5:].isdigit()):
                continue
            dev_path = f"/dev/{p.name}"
            _, driver, card = _linux_query_v4l2_caps(dev_path)
            if "loopback" in driver.lower():
                sinks.append({"index": int(p.name[5:]), "path": dev_path, "name": card or p.name})
        return sinks

    def _adb_devices(self) -> list[str]:
        adb = shutil.which("adb")
        if not adb:
            return []
        try:
            res = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=4)
            devs = []
            for line in res.stdout.splitlines()[1:]:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1] == "device":
                    devs.append(parts[0])
            return devs
        except Exception:
            return []

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def status(self) -> dict[str, Any]:
        is_linux = platform.system() == "Linux"
        has_adb = bool(shutil.which("adb")) if is_linux else False
        has_scrcpy = bool(shutil.which("scrcpy")) if is_linux else False
        sinks = self._find_loopback_sinks() if is_linux else []
        adb_devs = self._adb_devices() if has_adb else []
        ready = is_linux and has_adb and has_scrcpy and bool(sinks) and bool(adb_devs)

        missing_hints: list[str] = []
        if not is_linux:
            missing_hints.append("Chế độ USB scrcpy hiện chỉ hỗ trợ Linux.")
        else:
            if not has_scrcpy or not has_adb:
                missing_hints.append("Cài gói: sudo pacman -S scrcpy android-tools v4l2loopback-dkms")
            if not sinks:
                missing_hints.append(
                    'Nạp cam ảo: sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Android USB Cam" exclusive_caps=1'
                )
            if has_adb and not adb_devs:
                missing_hints.append("Bật USB Debugging trên điện thoại Android 12+ và cắm cáp USB.")

        return {
            "supported_os": is_linux,
            "has_adb": has_adb,
            "has_scrcpy": has_scrcpy,
            "sinks": sinks,
            "adb_devices": adb_devs,
            "ready": ready,
            "running": self.is_running(),
            "active_sink": self._active_sink if self.is_running() else None,
            "active_index": self._active_index if self.is_running() else None,
            "hints": missing_hints,
        }

    def start(self, facing: str = "front", size: str = "1280x720") -> tuple[bool, str, int | None]:
        st = self.status()
        if not st["supported_os"]:
            return False, "Cách C (scrcpy USB) hiện chỉ hỗ trợ trên Linux.", None
        if not st["has_scrcpy"] or not st["has_adb"]:
            return False, "Chưa cài scrcpy/adb. Chạy: sudo pacman -S scrcpy android-tools v4l2loopback-dkms", None
        if not st["sinks"]:
            return (
                False,
                'Chưa nạp v4l2loopback. Chạy: sudo modprobe v4l2loopback devices=1 video_nr=10 card_label="Android USB Cam" exclusive_caps=1',
                None,
            )
        if not st["adb_devices"]:
            return False, "Chưa thấy điện thoại Android (bật USB Debugging và chấp nhận trên điện thoại).", None

        self.stop()
        sink = st["sinks"][0]
        sink_path = sink["path"]
        sink_idx = int(sink["index"])
        face_arg = "back" if facing == "back" else "front"

        cmd = [
            shutil.which("scrcpy") or "scrcpy",
            "--video-source=camera",
            f"--camera-facing={face_arg}",
            f"--camera-size={size}",
            "--no-audio",
            "--no-playback",
            f"--v4l2-sink={sink_path}",
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            time.sleep(1.2)
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() if self._proc.stderr else "").strip().splitlines()
                msg = err[-1] if err else "scrcpy thoát đột ngột"
                self._proc = None
                return False, f"Không khởi chạy được scrcpy camera: {msg}", None
            self._active_sink = sink_path
            self._active_index = sink_idx
            return True, f"Đã nối Android USB Cam ({face_arg}) qua {sink_path}", sink_idx
        except Exception as e:
            self._proc = None
            return False, f"Lỗi khởi chạy scrcpy: {e}", None

    def stop(self):
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            self._active_sink = None
            self._active_index = None
