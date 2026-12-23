#!/usr/bin/env python3
"""Download upgraded V2 ML models: FaceLandmarker, GestureRecognizer, Pose Full, and YOLO11n ONNX."""

from pathlib import Path
import requests

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Each model has a primary URL and optional fallback URLs
MODELS: dict[str, list[str]] = {
    "face_landmarker.task": [
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    ],
    "gesture_recognizer.task": [
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
    ],
    "pose_landmarker_full.task": [
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    ],
    "yolo11n.onnx": [
        "https://huggingface.co/booknerd/yolov11/resolve/main/yolo11n.onnx",
        "https://raw.githubusercontent.com/espressif/esp-dl/master/models/coco_detect/models/yolo11n.onnx",
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
    ],
}


def download_one(filename: str, urls: list[str]):
    dst = MODELS_DIR / filename
    if dst.exists() and dst.stat().st_size > 500_000:
        print(f"Cached   {filename} ({dst.stat().st_size / 1e6:.2f} MB)")
        return

    last_err = None
    for url in urls:
        print(f"Fetching {filename} from {url} ...")
        try:
            r = requests.get(url, timeout=90, stream=True, allow_redirects=True)
            r.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            if tmp.stat().st_size < 500_000:
                tmp.unlink(missing_ok=True)
                raise ValueError("Downloaded file too small, trying fallback...")
            tmp.replace(dst)
            print(f"  OK -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
            return
        except Exception as e:
            last_err = e
            print(f"  [warn] failed: {e}")

    raise RuntimeError(f"Failed to download {filename}: {last_err}")


def main():
    for filename, urls in MODELS.items():
        download_one(filename, urls)


if __name__ == "__main__":
    main()
