#!/usr/bin/env python3
"""Cross-platform launcher & auto-installer for Meme Booth (CV Automatic Meme Filter).

Works on Windows, Linux, and macOS using any installed Python 3.8+ (stdlib only):
    python run.py              # Default: Auto-setup + open Web Booth in browser
    python run.py --app        # Auto-setup + open Web Booth in frameless Chrome/Edge app window
    python run.py --desktop    # Auto-setup + open Desktop OpenCV GUI window
    python run.py --no-open    # Start Web Booth server without auto-opening browser
    python run.py --debug      # Start with landmarks & YOLO cup overlay
    python run.py --setup-only # Install dependencies, models & memes without launching camera
"""

from __future__ import annotations

import ast
import platform
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
MODELS_DIR = BASE_DIR / "models"
MEMES_DIR = BASE_DIR / "memes"
CATALOG_FILE = BASE_DIR / "memes_catalog.json"

REQUIRED_MODELS = [
    "face_landmarker.task",
    "gesture_recognizer.task",
    "pose_landmarker_full.task",
    "yolo11n.onnx",
    "enet_b0_8_va_mtl.onnx",
    "libreface_au_encoder.onnx",
    "libreface_au_intensity.onnx",
    "libreface_au_presence.onnx",
]
REQUIRED_IMPORTS = ["cv2", "mediapipe", "onnxruntime", "numpy", "PIL", "requests"]
SUPPORTED_MIN = (3, 11)
SUPPORTED_MAX = (3, 12)  # MediaPipe prebuilt wheels support up to Python 3.12


def is_windows() -> bool:
    return platform.system() == "Windows"


def venv_python_path() -> Path:
    if is_windows():
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  > {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(cwd or BASE_DIR), check=check)


def get_python_version(cmd: list[str]) -> tuple[int, int] | None:
    try:
        res = subprocess.run(
            cmd + ["-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        major, minor = res.stdout.strip().split(".")
        return int(major), int(minor)
    except Exception:
        return None


def version_supported(ver: tuple[int, int] | None) -> bool:
    return ver is not None and SUPPORTED_MIN <= ver <= SUPPORTED_MAX


def find_uv() -> str | None:
    uv = shutil.which("uv")
    if uv:
        return uv
    home = Path.home()
    candidates = [
        home / ".local" / "bin" / ("uv.exe" if is_windows() else "uv"),
        home / ".cargo" / "bin" / ("uv.exe" if is_windows() else "uv"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def install_uv() -> str | None:
    print("[setup] Installing uv to manage Python 3.12 and dependencies...")
    try:
        if is_windows():
            run_cmd(
                [
                    "powershell",
                    "-ExecutionPolicy",
                    "ByPass",
                    "-c",
                    "irm https://astral.sh/uv/install.ps1 | iex",
                ]
            )
        else:
            run_cmd(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    except subprocess.CalledProcessError as e:
        print(f"[warn] Could not install uv automatically: {e}")
        return None
    return find_uv()


def find_compatible_system_python() -> list[str] | None:
    """Look for a system Python 3.11–3.12 (compatible with MediaPipe)."""
    candidates: list[list[str]] = []
    candidates.append([sys.executable])
    if is_windows():
        if shutil.which("py"):
            candidates.extend([["py", "-3.12"], ["py", "-3.11"]])
        for name in ("python3.12", "python3.11", "python"):
            p = shutil.which(name)
            if p:
                candidates.append([p])
    else:
        for name in ("python3.12", "python3.11", "python3"):
            p = shutil.which(name)
            if p:
                candidates.append([p])

    seen = set()
    for cmd in candidates:
        key = tuple(cmd)
        if key in seen:
            continue
        seen.add(key)
        ver = get_python_version(cmd)
        if version_supported(ver):
            return cmd
    return None


def venv_has_dependencies(py: Path) -> bool:
    if not py.exists():
        return False
    ver = get_python_version([str(py)])
    if not version_supported(ver):
        return False
    code = "; ".join(f"import {mod}" for mod in REQUIRED_IMPORTS)
    res = subprocess.run([str(py), "-c", code], capture_output=True, text=True)
    return res.returncode == 0


def ensure_environment() -> Path:
    py = venv_python_path()
    if venv_has_dependencies(py):
        print(f"[ok] Virtual environment is ready ({py})")
        return py

    cur_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f"[setup] Preparing Meme Booth (OS: {platform.system()}, current Python: {cur_ver})...")

    # Strategy 1: Use uv (fastest, handles Python 3.12 automatically even if host has Python 3.13/3.14)
    uv = find_uv()
    if uv:
        print(f"[setup] Using uv ({uv}) to install Python 3.12 and dependencies...")
        run_cmd([uv, "sync", "--python", "3.12"])
        if venv_has_dependencies(py):
            return py

    # Strategy 2: Use compatible system Python 3.11-3.12 + stdlib venv + pip
    sys_py = find_compatible_system_python()
    if sys_py:
        ver = get_python_version(sys_py)
        print(f"[setup] Using system Python {ver[0]}.{ver[1]} ({' '.join(sys_py)}) to create .venv...")
        if not py.exists() or not version_supported(get_python_version([str(py)])):
            run_cmd(sys_py + ["-m", "venv", "--clear", str(VENV_DIR)])
        run_cmd([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        run_cmd([str(py), "-m", "pip", "install", "-r", str(BASE_DIR / "requirements.txt")])
        if venv_has_dependencies(py):
            return py

    # Strategy 3: Host only has unsupported Python (e.g., 3.13/3.14) and no uv -> auto-install uv
    print(
        f"[info] This project requires Python 3.11–3.12 (current Python: {cur_ver}).\n"
        "       uv will install Python 3.12 locally for this project without changing system Python."
    )
    if not sys.stdin.isatty() or input("Install uv from its official installer now? [y/N] ").strip().lower() not in ("y", "yes"):
        raise RuntimeError("Install uv from https://docs.astral.sh/uv/ or install Python 3.12, then run again.")
    uv = install_uv()
    if uv:
        run_cmd([uv, "sync", "--python", "3.12"])
        if venv_has_dependencies(py):
            return py

    raise RuntimeError(
        "Could not automatically set up Python 3.12.\n"
        "Install Python 3.12 manually (https://www.python.org/downloads/) or uv (https://docs.astral.sh/uv/), "
        "then run this launcher again."
    )


def _expected_meme_ids() -> list[str]:
    """Read active meme IDs from fetch_memes.py using stdlib ast (no third-party imports needed)."""
    fetch_path = BASE_DIR / "fetch_memes.py"
    if not fetch_path.exists():
        return []
    try:
        tree = ast.parse(fetch_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "MEME_SOURCES":
                        sources = ast.literal_eval(node.value)
                        return [item["id"] for item in sources if isinstance(item, dict) and "id" in item]
    except Exception:
        pass
    return []


def ensure_assets(py: Path):
    missing_models = [m for m in REQUIRED_MODELS if not (MODELS_DIR / m).exists()]
    if missing_models:
        print(f"[setup] Missing {len(missing_models)} AI models — downloading...")
        run_cmd([str(py), str(BASE_DIR / "download_models.py")])
    else:
        print(f"[ok] All {len(REQUIRED_MODELS)} AI models available (MediaPipe + YOLO11n + EmotiEffLib + LibreFace AU) in models/")

    expected_ids = _expected_meme_ids()
    existing_stems = {p.stem for p in MEMES_DIR.glob("*")} if MEMES_DIR.exists() else set()
    missing_memes = [mid for mid in expected_ids if mid not in existing_stems]
    if missing_memes:
        raise RuntimeError("Missing bundled reference images: " + ", ".join(missing_memes) + ". Restore them from your original ZIP or supply authorized assets.")
    else:
        print(f"[ok] All {len(expected_ids)} reference images are available in memes/")


def main() -> int:
    raw_args = sys.argv[1:]
    if "--help" in raw_args or "-h" in raw_args:
        print("Meme Booth Studio launcher\nUsage: python3 run.py [--setup-only] [--web|--app|--desktop] [--no-open] [--port PORT] [--debug]\nSetup installs dependencies and AI weights only when needed. See README.md for camera and phone instructions.")
        return 0
    setup_only = False
    app_args: list[str] = []
    for a in raw_args:
        if a == "--setup-only":
            setup_only = True
        else:
            app_args.append(a)

    # Prioritize Web Booth by default unless user explicitly asks for --desktop, --app, or --web
    if not any(flag in app_args for flag in ("--desktop", "--app", "--web")):
        app_args = ["--web"] + app_args

    try:
        py = ensure_environment()
        ensure_assets(py)
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        return 1

    if setup_only:
        print("\n[done] Setup complete! Run again without --setup-only to open the web studio.")
        return 0

    mode_desc = "Desktop OpenCV" if "--desktop" in app_args else ("App Native" if "--app" in app_args else "Web Booth")
    print(f"\n[start] Launching Meme Booth ({mode_desc})...")
    cmd = [str(py), str(BASE_DIR / "app.py")] + app_args
    try:
        return subprocess.call(cmd, cwd=str(BASE_DIR))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
