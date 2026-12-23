"""Automated V2 tests for the 15-meme pose/gesture/cup pack, Desktop GUI, and Web Studio."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from meme_filter.detector import (  # noqa: E402
    CupBox,
    FaceFeatures,
    FrameSignals,
    HandFeatures,
    MemeDetector,
    MemeSmoother,
    PoseFeatures,
    SixSevenMotionTracker,
    classify_meme,
)
from meme_filter.personal_model import (  # noqa: E402
    PersonalBaseline,
    PersonalMemeClassifier,
)
from meme_filter.renderer import MemeRenderer  # noqa: E402
from meme_filter.web_server import WebStreamServer  # noqa: E402


def make_face(center=(0.5, 0.45), width=0.22, height=0.28, yaw_deg=0.0, blendshapes=None) -> FaceFeatures:
    cx, cy = center
    return FaceFeatures(
        landmarks=[(cx, cy, 0.0)] * 478,
        blendshapes=blendshapes or {},
        center=center,
        width=width,
        height=height,
        nose=(cx, cy),
        mouth_center=(cx, cy + height * 0.25),
        mouth_left=(cx - width * 0.18, cy + height * 0.25),
        mouth_right=(cx + width * 0.18, cy + height * 0.25),
        chin=(cx, cy + height * 0.48),
        left_temple=(cx - width * 0.45, cy - height * 0.20),
        right_temple=(cx + width * 0.45, cy - height * 0.20),
        left_eye_outer=(cx - width * 0.35, cy - height * 0.12),
        right_eye_outer=(cx + width * 0.35, cy - height * 0.12),
        forehead=(cx, cy - height * 0.45),
        yaw_deg=yaw_deg,
        pitch_deg=0.0,
        roll_deg=0.0,
    )


def make_hand(
    palm=(0.5, 0.6),
    palm_size=0.10,
    index_tip=None,
    middle_tip=None,
    thumb_tip=None,
    index_angle_deg=0.0,
    index_pointing_up=False,
    is_open_palm=False,
    is_closed_fist=False,
    is_peace_sign=False,
    is_thumbs_up=False,
    is_ok_pinch=False,
    is_index_only=False,
    index_extended=False,
    pinch_ratio=0.8,
    ml_gesture="None",
    ml_gesture_score=0.0,
) -> HandFeatures:
    px, py = palm
    it = index_tip or (px, py - palm_size * 1.4)
    mt = middle_tip or (px + 0.02, py - palm_size * 1.4)
    tt = thumb_tip or (px - 0.05, py)
    scores = {ml_gesture: ml_gesture_score} if ml_gesture != "None" else {}
    return HandFeatures(
        landmarks=[(px, py, 0.0)] * 21,
        handedness="Right",
        wrist=(px, py + palm_size * 0.6),
        palm_center=palm,
        palm_size=palm_size,
        thumb_tip=tt,
        index_tip=it,
        index_mcp=(px, py - palm_size * 0.4),
        middle_tip=mt,
        thumb_up=is_thumbs_up,
        thumb_extended=is_thumbs_up or is_open_palm,
        index_extended=index_extended or is_index_only or is_open_palm or is_peace_sign,
        middle_extended=is_open_palm or is_peace_sign,
        ring_extended=is_open_palm,
        pinky_extended=is_open_palm,
        pinch_ratio=pinch_ratio,
        index_angle_deg=index_angle_deg,
        index_pointing_up=index_pointing_up,
        is_open_palm=is_open_palm,
        is_closed_fist=is_closed_fist,
        is_peace_sign=is_peace_sign,
        is_thumbs_up=is_thumbs_up,
        is_ok_pinch=is_ok_pinch,
        is_index_only=is_index_only,
        ml_gesture=ml_gesture,
        ml_gesture_score=ml_gesture_score,
        ml_gesture_scores=scores,
    )


def make_pose(overrides: dict[int, tuple[float, float, float]]) -> PoseFeatures:
    lms = [(0.5, 0.5, 0.0)] * 33
    for k, v in overrides.items():
        lms[k] = v
    return PoseFeatures(landmarks=lms)


def run_unit_tests():
    catalog = json.loads((BASE_DIR / "memes_catalog.json").read_text(encoding="utf-8"))
    expected_ids = {m["id"] for m in catalog}
    assert len(expected_ids) == 15, f"Expected 15 pose/gesture/cup memes, got {len(expected_ids)}"

    face = make_face()
    base = PersonalBaseline(calibrated=True, face_height=0.28)

    cases = [
        ("absolute_cinema", FrameSignals(face=face, hands=[make_hand(palm=(0.16, 0.36), is_open_palm=True, ml_gesture="Open_Palm", ml_gesture_score=0.9), make_hand(palm=(0.84, 0.36), is_open_palm=True, ml_gesture="Open_Palm", ml_gesture_score=0.9)])),
        ("shocked_black_guy", FrameSignals(face=face, hands=[make_hand(palm=(0.35, 0.42), is_open_palm=True), make_hand(palm=(0.65, 0.42), is_open_palm=True)])),
        ("thinking_monkey", FrameSignals(face=face, hands=[make_hand(palm=(0.56, 0.60), index_tip=(0.54, 0.53), index_angle_deg=55.0, is_index_only=True)])),
        ("shushing", FrameSignals(face=face, hands=[make_hand(palm=(0.50, 0.66), index_tip=(0.50, 0.52), index_angle_deg=6.0, index_pointing_up=True, is_index_only=True)])),
        ("roll_safe", FrameSignals(face=face, hands=[make_hand(palm=(0.33, 0.48), index_tip=(0.40, 0.39), is_index_only=True)])),
        ("thumbs_up_cat", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.62), is_thumbs_up=True, ml_gesture="Thumb_Up", ml_gesture_score=0.92)])),
        ("peace_out", FrameSignals(face=face, hands=[make_hand(palm=(0.25, 0.58), is_peace_sign=True, ml_gesture="Victory", ml_gesture_score=0.91)])),
        ("success_kid", FrameSignals(face=face, hands=[make_hand(palm=(0.32, 0.65), is_closed_fist=True, ml_gesture="Closed_Fist", ml_gesture_score=0.88)])),
        ("leo_pointing", FrameSignals(face=face, hands=[make_hand(palm=(0.20, 0.55), index_tip=(0.15, 0.45), is_index_only=True)])),
        ("one_does_not_simply", FrameSignals(face=face, hands=[make_hand(palm=(0.30, 0.62), is_ok_pinch=True, pinch_ratio=0.20)])),
        ("trade_offer", FrameSignals(face=face, hands=[make_hand(palm=(0.47, 0.68), middle_tip=(0.49, 0.57), is_open_palm=True), make_hand(palm=(0.53, 0.68), middle_tip=(0.51, 0.57), is_open_palm=True)])),
        ("khaby_lame", FrameSignals(face=face, hands=[make_hand(palm=(0.30, 0.74), is_open_palm=True, ml_gesture="Open_Palm", ml_gesture_score=0.85), make_hand(palm=(0.70, 0.74), is_open_palm=True, ml_gesture="Open_Palm", ml_gesture_score=0.85)])),
        ("six_seven_kid", FrameSignals(face=face, hands=[make_hand(palm=(0.32, 0.68), is_open_palm=True), make_hand(palm=(0.68, 0.60), is_open_palm=True)], six_seven_score=0.85)),
        ("disappointed_fan", FrameSignals(face=face, pose=make_pose({11: (0.40, 0.45, 0.9), 12: (0.60, 0.45, 0.9), 13: (0.26, 0.62, 0.9), 14: (0.74, 0.62, 0.9), 15: (0.42, 0.72, 0.9), 16: (0.58, 0.72, 0.9), 23: (0.43, 0.76, 0.9), 24: (0.57, 0.76, 0.9)}))),
        ("hide_the_pain_harold", FrameSignals(face=face, hands=[make_hand(palm=(0.48, 0.72), is_closed_fist=True)], cups=[CupBox(0.42, 0.62, 0.58, 0.84, score=0.78, label="cup")], cup_is_held=True)),
    ]

    covered = set()
    for expected_id, sig in cases:
        got_id, conf, reason, _ = classify_meme(sig, baseline=base)
        assert got_id == expected_id, f"Expected {expected_id!r}, got {got_id!r} ({reason})"
        covered.add(got_id)
    assert covered == expected_ids
    print("[PASS] All 15/15 pose/gesture/cup meme rules verified!")

    # Guard: ZERO pure face expressions should trigger ANY meme!
    for desc, bs, yaw in [
        ("wide open mouth / yawning", {"jawOpen": 0.90, "mouthFunnel": 0.70}, 0.0),
        ("eyes closed + pursed lips", {"eyeBlinkLeft": 0.95, "eyeBlinkRight": 0.95, "mouthPucker": 0.80}, 0.0),
        ("big smile", {"mouthSmileLeft": 0.90, "mouthSmileRight": 0.90}, 0.0),
        ("raised single eyebrow", {"browOuterUpLeft": 0.95, "browOuterUpRight": 0.0}, 0.0),
        ("sideways gaze & head turn", {"eyeLookOutLeft": 0.95, "eyeLookInRight": 0.95}, 42.0),
    ]:
        sig = FrameSignals(face=make_face(yaw_deg=yaw, blendshapes=bs), eyes_closed_duration=1.0)
        got, _, _, _ = classify_meme(sig, baseline=base)
        assert got is None, f"Pure face ({desc}) must NOT trigger meme, got {got}"

    # Guard: Cup on desk NOT held must NOT trigger Harold
    desk_cup = FrameSignals(face=face, hands=[], cups=[CupBox(0.82, 0.78, 0.95, 0.96, score=0.88)], cup_is_held=False)
    assert classify_meme(desk_cup, baseline=base)[0] is None
    print("[PASS] 0% pure-face & desk-cup false positives verified!")


def run_web_studio_and_gui_tests():
    # 1. Test Web Studio HTTP server routes
    renderer = MemeRenderer(base_dir=BASE_DIR)
    ctrl_log = []
    srv = WebStreamServer("127.0.0.1", 0, lambda k, v: (ctrl_log.append((k, v)) or {"ok": True, "toast": "ok"}), base_dir=BASE_DIR, catalog=renderer.catalog)
    srv.start()
    port = srv._server.server_address[1]
    srv.update_state({"active_meme_id": "absolute_cinema", "fps": 25.0})
    try:
        for route, must_contain in [
            ("/", b"Meme Booth"),
            ("/styles.css", b"--paper: #F4EFE2"),
            ("/app.js", b"resSelect"),
            ("/api/catalog", b"absolute_cinema"),
            ("/api/state", b"absolute_cinema"),
            ("/memes/absolute_cinema.jpg", b"\xff\xd8"),
        ]:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{route}", timeout=5) as r:
                body = r.read()
                assert r.status == 200 and must_contain in body, f"Route {route} failed"
        # POST /control (mode + custom camera resolution)
        for k, v in [("mode", "overlay"), ("resolution", "1920x1080")]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/control",
                data=json.dumps({"key": k, "value": v}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                assert r.status == 200
        assert ctrl_log == [("mode", "overlay"), ("resolution", "1920x1080")]
        from app import parse_resolution_str
        assert parse_resolution_str("1920x1080") == (1920, 1080)
        assert parse_resolution_str("1280×720") == (1280, 720)
        assert parse_resolution_str("99999x10") is None
        print(f"[PASS] Web Studio HTTP server + resolution parser verified (all routes + POST /control OK on port {port})!")
    finally:
        srv.stop()

    # 2. Render Desktop Zine Photo Booth GUI verification frames + real-photo inference
    with tempfile.TemporaryDirectory() as tmp:
        scratch_ui = Path(tmp) / "ui_zine"
        scratch_ui.mkdir(parents=True, exist_ok=True)
        det = MemeDetector(models_dir=BASE_DIR / "models", profile_path=Path(tmp) / "p.json", cup_detect_every=1, video_mode=False)
        for fname, expected in [
            ("absolute_cinema.jpg", "absolute_cinema"),
            ("shocked_black_guy.jpg", "shocked_black_guy"),
            ("roll_safe.jpg", "roll_safe"),
            ("hide_the_pain_harold.jpg", "hide_the_pain_harold"),
        ]:
            img = cv2.imread(str(BASE_DIR / "memes" / fname))
            det.reset_temporal_state()
            sig = det.extract_signals(img, now=1.0, force_cup_check=True)
            got, _, reason, _ = classify_meme(sig, baseline=det.personal.baseline)
            assert got == expected, f"Real photo {fname}: expected {expected}, got {got} ({reason})"
            print(f"  [REAL MATCH] {fname:26s} -> {got} ({reason})")

        # Render 3 Desktop Glassmorphism UI previews to inspect visually!
        im_hd = cv2.resize(cv2.imread(str(BASE_DIR / "memes" / "absolute_cinema.jpg")), (1280, 720))
        det.reset_temporal_state()
        for step in range(6):
            res = det.process_frame(im_hd, now=1.0 + step * 0.08)
        cv2.imwrite(str(scratch_ui / "desktop_split_active.jpg"), renderer.render(im_hd, res, mode="split", debug=False, calibrated=True), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(scratch_ui / "desktop_guide_15.jpg"), renderer.render(im_hd, res, mode="split", show_guide=True, calibrated=True), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(scratch_ui / "desktop_pip_debug.jpg"), renderer.render(im_hd, res, mode="overlay", debug=True, calibrated=True), [cv2.IMWRITE_JPEG_QUALITY, 92])

        # Idle state screenshot
        idle_res = res
        idle_res.active_meme_id = None
        idle_res.raw_meme_id = None
        idle_res.hold_progress = 0.0
        idle_res.reason = "Đang chờ tạo dáng tay / cơ thể / cầm ly..."
        cv2.imwrite(str(scratch_ui / "desktop_split_idle.jpg"), renderer.render(im_hd, idle_res, mode="split", debug=False, calibrated=True), [cv2.IMWRITE_JPEG_QUALITY, 92])
        det.close()
        print(f"[PASS] Rendered 4 Desktop Zine GUI screenshots -> {scratch_ui}")


if __name__ == "__main__":
    run_unit_tests()
    run_web_studio_and_gui_tests()
