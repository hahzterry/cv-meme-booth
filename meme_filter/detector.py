"""V3 Hybrid Computer Vision Engine:
MediaPipe FaceLandmarker (478 pts + 52 Blendshapes + Iris Gaze) + GestureRecognizer (ML Hand Gestures)
+ PoseLandmarker Full + YOLO11n ONNX Cup Detector
+ Option 1: EmotiEffLib ONNX (8 AffectNet Emotions + Valence/Arousal)
+ Option 2: LibreFace 2.0 ONNX (12 FACS AU Presence + 12 AU Intensities + 512-dim AU Embedding)
+ Speech/Blink Rejection Gate + Personal Few-Shot ML Classifier.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from meme_filter.face_expression import DualFaceExpressionAnalyzer, FaceExpressionSignals
from meme_filter.personal_model import (
    FACE_MEME_IDS,
    NEUTRAL_CLASS,
    PersonalBaseline,
    PersonalMemeClassifier,
)
from meme_filter.yolo_cup import YoloCupBox, YoloCupDetector

# Backward-compatible alias
CupBox = YoloCupBox

# MediaPipe FaceLandmarker key indices (478-point mesh)
LM_NOSE_TIP = 1
LM_CHIN = 152
LM_FOREHEAD = 10
LM_LEFT_CHEEK = 234
LM_RIGHT_CHEEK = 454
LM_MOUTH_TOP = 13
LM_MOUTH_BOTTOM = 14
LM_MOUTH_LEFT = 61
LM_MOUTH_RIGHT = 291
LM_LEFT_EYE_OUTER = 33
LM_LEFT_EYE_INNER = 133
LM_RIGHT_EYE_INNER = 362
LM_RIGHT_EYE_OUTER = 263
LM_LEFT_TEMPLE = 127
LM_RIGHT_TEMPLE = 356
LM_LEFT_IRIS = 468
LM_RIGHT_IRIS = 473

# MediaPipe PoseLandmarker indices
POSE_NOSE = 0
POSE_LEFT_EAR = 7
POSE_RIGHT_EAR = 8
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12
POSE_LEFT_ELBOW = 13
POSE_RIGHT_ELBOW = 14
POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_LEFT_HIP = 23
POSE_RIGHT_HIP = 24


@dataclass
class HandFeatures:
    """Geometric + Google ML GestureRecognizer features for one detected hand."""

    landmarks: list[tuple[float, float, float]]
    handedness: str
    wrist: tuple[float, float]
    palm_center: tuple[float, float]
    palm_size: float
    thumb_tip: tuple[float, float]
    index_tip: tuple[float, float]
    index_mcp: tuple[float, float]
    middle_tip: tuple[float, float]
    thumb_up: bool
    thumb_extended: bool
    index_extended: bool
    middle_extended: bool
    ring_extended: bool
    pinky_extended: bool
    pinch_ratio: float
    index_angle_deg: float
    index_pointing_up: bool
    is_open_palm: bool
    is_closed_fist: bool
    is_peace_sign: bool
    is_thumbs_up: bool
    is_ok_pinch: bool
    is_index_only: bool
    ml_gesture: str = "None"
    ml_gesture_score: float = 0.0
    ml_gesture_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class FaceFeatures:
    """Extracted facial anchor geometry, 3D head orientation, and 52 ARKit blendshapes."""

    landmarks: list[tuple[float, float, float]]
    blendshapes: dict[str, float]
    center: tuple[float, float]
    width: float
    height: float
    nose: tuple[float, float]
    mouth_center: tuple[float, float]
    mouth_left: tuple[float, float]
    mouth_right: tuple[float, float]
    chin: tuple[float, float]
    left_temple: tuple[float, float]
    right_temple: tuple[float, float]
    left_eye_outer: tuple[float, float]
    right_eye_outer: tuple[float, float]
    forehead: tuple[float, float]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    iris_gaze_x: float = 0.0


@dataclass
class PoseFeatures:
    """Extracted body landmarks (normalized x, y, visibility) + optional 3D world landmarks (meters)."""

    landmarks: list[tuple[float, float, float]]
    world_landmarks: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class FrameSignals:
    """All CV signals extracted for one frame."""

    face: FaceFeatures | None = None
    hands: list[HandFeatures] = field(default_factory=list)
    pose: PoseFeatures | None = None
    cups: list[CupBox] = field(default_factory=list)
    cup_is_held: bool = False
    six_seven_score: float = 0.0
    eyes_closed_duration: float = 0.0
    face_expr: FaceExpressionSignals | None = None
    is_talking: bool = False
    jaw_motion_std: float = 0.0
    aspect_ratio: float = 1.0


@dataclass
class DetectionResult:
    """Final per-frame detection result passed to the UI renderer."""

    active_meme_id: str | None
    raw_meme_id: str | None
    confidence: float
    reason: str
    signals: FrameSignals
    candidates: list[tuple[str, float, str]] = field(default_factory=list)
    fps: float = 0.0
    hold_progress: float = 0.0
    source: str = "auto"  # "auto" or "personal"


# Unified debug gesture names covering all 21 memes (Vietnamese for Web/Desktop HUD, ASCII for OpenCV frame)
MEME_GESTURE_LABELS: dict[str, str] = {
    "absolute_cinema": "Giơ 2 tay cao (Cinema)",
    "shocked_black_guy": "Ôm 2 bên đầu",
    "thinking_monkey": "Ngón trỏ chạm cằm/miệng",
    "shushing": "Suỵt (ngón trỏ giữa môi)",
    "roll_safe": "Chạm thái dương",
    "thumbs_up_cat": "Giơ ngón cái (Thumb Up)",
    "peace_out": "Chữ V (Peace)",
    "success_kid": "Nắm đấm (Fist)",
    "leo_pointing": "Chỉ ngón trỏ (Pointing)",
    "one_does_not_simply": "Chụm vòng OK (Pinch)",
    "trade_offer": "Chắp 2 bàn tay",
    "khaby_lame": "Xòe 2 tay thấp",
    "six_seven_kid": "Nhấp 2 tay 6-7",
    "disappointed_fan": "Chống 2 tay hông",
    "hide_the_pain_harold": "Đang cầm ly",
    "the_rock_eyebrow": "Nhướn 1 bên mày",
    "monkey_puppet": "Liếc mắt sang bên",
    "surprised_pikachu": "Há miệng chữ O",
    "speed_trying_not_to_laugh": "Nheo mắt bậm môi",
    "megamind_no_bitches": "Ghé sát cam nhướn mày",
    "chill_guy": "Cười mỉm khép môi",
}

MEME_GESTURE_ASCII: dict[str, str] = {
    "absolute_cinema": "Absolute Cinema (2 Hands Up)",
    "shocked_black_guy": "Hands On Head (Shocked)",
    "thinking_monkey": "Index Near Mouth/Chin",
    "shushing": "Shush Finger On Lips",
    "roll_safe": "Index At Temple (Roll Safe)",
    "thumbs_up_cat": "Thumbs Up",
    "peace_out": "Peace Sign (V)",
    "success_kid": "Closed Fist",
    "leo_pointing": "Pointing Forward",
    "one_does_not_simply": "OK Pinch",
    "trade_offer": "Hands Clasped (Trade Offer)",
    "khaby_lame": "Both Palms Low (Khaby)",
    "six_seven_kid": "6-7 Alternating Hands",
    "disappointed_fan": "Hands On Hips",
    "hide_the_pain_harold": "Holding Cup",
    "the_rock_eyebrow": "Asymmetric Eyebrow (Rock)",
    "monkey_puppet": "Side-Eye Gaze",
    "surprised_pikachu": "Surprised O-Mouth",
    "speed_trying_not_to_laugh": "Squint + Suppressed Laugh",
    "megamind_no_bitches": "Close Peek + Brow Raise",
    "chill_guy": "Closed-Lip Smirk (Chill)",
}


def describe_hand_gesture(hand: HandFeatures) -> str:
    """Return a crisp fused geometric + ML label for one detected hand (never blank 'None' for meme poses)."""
    if hand.is_ok_pinch:
        return "OK_Pinch"
    if hand.is_peace_sign:
        sc = hand.ml_gesture_scores.get("Victory", 0.0)
        return f"Peace_V {sc:.0%}" if sc >= 0.45 else "Peace_V"
    if hand.is_thumbs_up:
        sc = hand.ml_gesture_scores.get("Thumb_Up", 0.0)
        return f"Thumb_Up {sc:.0%}" if sc >= 0.45 else "Thumb_Up"
    if hand.is_closed_fist:
        sc = hand.ml_gesture_scores.get("Closed_Fist", 0.0)
        return f"Closed_Fist {sc:.0%}" if sc >= 0.45 else "Closed_Fist"
    if hand.is_index_only:
        sc = hand.ml_gesture_scores.get("Pointing_Up", 0.0)
        if hand.index_pointing_up:
            return f"Pointing_Up {sc:.0%}" if sc >= 0.45 else "Pointing_Up"
        return "Pointing"
    if hand.is_open_palm:
        sc = hand.ml_gesture_scores.get("Open_Palm", 0.0)
        return f"Open_Palm {sc:.0%}" if sc >= 0.45 else "Open_Palm"
    if hand.ml_gesture and hand.ml_gesture != "None":
        return f"{hand.ml_gesture} {hand.ml_gesture_score:.0%}"
    return "Cupped_Hand"


def summarize_debug_gestures(result: DetectionResult) -> tuple[str, bool]:
    """Summarize ALL recognized meme gestures (21 memes: hand, 2-hand, 6-7 motion, pose, cup, 6 faces)
    plus fused hand shapes for Debug telemetry. Returns (display_text, has_meme_gesture).
    """
    sig = result.signals
    matched_parts: list[str] = []
    seen_ids: set[str] = set()

    # 1. All matched meme candidates on the current frame (works across all 21 memes & Personal ML)
    for mid, conf, _ in result.candidates[:2]:
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        lbl = MEME_GESTURE_LABELS.get(mid, mid)
        matched_parts.append(f"{lbl} {conf:.0%}")

    # 2. Fallback to raw/active meme if candidates list was empty (e.g. during exit grace)
    for mid in (result.raw_meme_id, result.active_meme_id):
        if mid and mid not in seen_ids:
            seen_ids.add(mid)
            lbl = MEME_GESTURE_LABELS.get(mid, mid)
            conf = result.confidence
            matched_parts.append(f"{lbl} {conf:.0%}" if conf > 0 else lbl)
            break

    # 3. Live 6-7 seesaw ramp-up feedback before full trigger
    if "six_seven_kid" not in seen_ids and sig.six_seven_score >= 0.35:
        matched_parts.append(f"Nhấp 2 tay 6-7 {sig.six_seven_score:.0%}")

    if matched_parts:
        return " · ".join(matched_parts), True

    # 4. When no full meme gesture matched yet, show fused geometric+ML hand shapes & context cues
    fallback_parts: list[str] = [describe_hand_gesture(h) for h in sig.hands]
    if not fallback_parts:
        if sig.cup_is_held:
            fallback_parts.append(MEME_GESTURE_LABELS["hide_the_pain_harold"])
        elif sig.is_talking:
            fallback_parts.append("Đang nói chuyện")
        elif sig.cups:
            fallback_parts.append("Ly trên bàn")

    return (", ".join(fallback_parts) if fallback_parts else "—"), False


def summarize_debug_gesture_ascii(result: DetectionResult) -> str:
    """Compact ASCII gesture banner for OpenCV `cv2.putText` overlay on the webcam frame."""
    sig = result.signals
    top_id = result.raw_meme_id or result.active_meme_id
    if top_id:
        lbl = MEME_GESTURE_ASCII.get(top_id, top_id)
        conf = result.confidence
        if result.candidates and result.candidates[0][0] == top_id:
            conf = result.candidates[0][1]
        return f"{lbl} ({conf:.0%})" if conf > 0 else lbl
    if sig.six_seven_score >= 0.35:
        return f"6-7 Motion ({sig.six_seven_score:.0%})"
    return ""


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_at_joint(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def _dist3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _angle_at_joint_3d(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    v1x, v1y, v1z = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    v2x, v2y, v2z = c[0] - b[0], c[1] - b[1], c[2] - b[2]
    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def extract_hand_features(
    raw_landmarks: list[tuple[float, float, float]],
    handedness: str = "Unknown",
    ml_gesture: str = "None",
    ml_gesture_score: float = 0.0,
    ml_gesture_scores: dict[str, float] | None = None,
) -> HandFeatures:
    """Combine 3D geometric landmark analysis with MediaPipe ML GestureRecognizer output."""
    pts = [(p[0], p[1]) for p in raw_landmarks]
    wrist = pts[0]
    wrist3 = raw_landmarks[0]
    palm_center = (
        (pts[0][0] + pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 5.0,
        (pts[0][1] + pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 5.0,
    )
    palm_center3 = (
        palm_center[0],
        palm_center[1],
        (raw_landmarks[0][2] + raw_landmarks[5][2] + raw_landmarks[9][2] + raw_landmarks[13][2] + raw_landmarks[17][2]) / 5.0,
    )
    palm_size = max(_dist2d(wrist, pts[9]), _dist2d(pts[5], pts[17]), 0.025)
    palm_size3 = max(_dist3d(wrist3, raw_landmarks[9]), _dist3d(raw_landmarks[5], raw_landmarks[17]), palm_size)
    g_scores = dict(ml_gesture_scores or {})
    if ml_gesture and ml_gesture != "None":
        g_scores.setdefault(ml_gesture, ml_gesture_score)

    def finger_extended(mcp: int, pip: int, dip: int, tip: int) -> bool:
        # Check BOTH 2D and 3D extension so fingers pointing straight toward the camera (foreshortened) stay detected!
        d_tip2 = _dist2d(wrist, pts[tip])
        d_pip2 = _dist2d(wrist, pts[pip])
        ang_pip2 = _angle_at_joint(raw_landmarks[mcp], raw_landmarks[pip], raw_landmarks[dip])
        ang_dip2 = _angle_at_joint(raw_landmarks[pip], raw_landmarks[dip], raw_landmarks[tip])
        ext_2d = (d_tip2 > d_pip2 * 1.14) and (ang_pip2 > 140.0) and (ang_dip2 > 135.0)

        d_tip3 = _dist3d(wrist3, raw_landmarks[tip])
        d_pip3 = _dist3d(wrist3, raw_landmarks[pip])
        ang_pip3 = _angle_at_joint_3d(raw_landmarks[mcp], raw_landmarks[pip], raw_landmarks[dip])
        ang_dip3 = _angle_at_joint_3d(raw_landmarks[pip], raw_landmarks[dip], raw_landmarks[tip])
        ext_3d = (d_tip3 > d_pip3 * 1.12) and (ang_pip3 > 138.0) and (ang_dip3 > 132.0)
        return ext_2d or ext_3d

    index_ext = finger_extended(5, 6, 7, 8)
    middle_ext = finger_extended(9, 10, 11, 12)
    ring_ext = finger_extended(13, 14, 15, 16)
    pinky_ext = finger_extended(17, 18, 19, 20)

    # Extra foreshortening detector for index finger pointing dead-straight at the webcam lens (-z protrusion)
    idx_z_protrude = (
        (raw_landmarks[8][2] < raw_landmarks[5][2] - 0.032)
        and (raw_landmarks[8][2] < raw_landmarks[6][2] - 0.012)
        and (_angle_at_joint_3d(raw_landmarks[5], raw_landmarks[6], raw_landmarks[7]) > 125.0)
    )
    ml_pointing = g_scores.get("Pointing_Up", 0.0) >= 0.55
    if (idx_z_protrude or ml_pointing) and (not middle_ext) and (not ring_ext) and (not pinky_ext):
        index_ext = True

    d_thumb_tip_pinky = _dist2d(pts[4], pts[17])
    d_thumb_ip_pinky = _dist2d(pts[3], pts[17])
    thumb_angle = _angle_at_joint(raw_landmarks[2], raw_landmarks[3], raw_landmarks[4])
    thumb_ext = (d_thumb_tip_pinky > d_thumb_ip_pinky * 1.10) and (thumb_angle > 135.0)

    thumb_dy = pts[2][1] - pts[4][1]
    thumb_dx = abs(pts[4][0] - pts[2][0])
    thumb_up = thumb_ext and (thumb_dy > palm_size * 0.48) and (thumb_dy > thumb_dx * 1.05)

    pinch_ratio = _dist2d(pts[4], pts[8]) / palm_size

    idx_dx = pts[8][0] - pts[5][0]
    idx_dy = pts[5][1] - pts[8][1]
    index_angle_deg = math.degrees(math.atan2(abs(idx_dx), max(idx_dy, 1e-6))) if idx_dy > -0.02 else 135.0
    index_pointing_up = index_ext and (idx_dy > palm_size * 0.50)

    non_thumb_ext = sum([index_ext, middle_ext, ring_ext, pinky_ext])

    # Fuse Google ML GestureRecognizer with strict 3D geometric verification
    ml_open = g_scores.get("Open_Palm", 0.0) >= 0.55
    ml_fist = g_scores.get("Closed_Fist", 0.0) >= 0.62
    ml_victory = g_scores.get("Victory", 0.0) >= 0.60
    ml_thumbs = g_scores.get("Thumb_Up", 0.0) >= 0.60

    geom_open = non_thumb_ext >= 3 and index_ext and middle_ext and ring_ext
    is_open_palm = ml_open or geom_open

    # Strict closed-fist check: all 4 fingers genuinely curled in 3D (prevents foreshortened pointing -> fist!)
    idx_pip_ang3 = _angle_at_joint_3d(raw_landmarks[5], raw_landmarks[6], raw_landmarks[7])
    idx_curled_3d = (idx_pip_ang3 < 130.0) and (not idx_z_protrude) and (not ml_pointing)
    tips_near_palm3 = all(_dist3d(raw_landmarks[t], palm_center3) < palm_size3 * 0.96 for t in (8, 12, 16, 20))
    geom_fist = (non_thumb_ext == 0) and tips_near_palm3 and idx_curled_3d and (not thumb_up)
    is_closed_fist = (ml_fist and non_thumb_ext == 0 and idx_curled_3d and not thumb_up) or geom_fist

    v_spread = _dist2d(pts[8], pts[12]) / palm_size
    geom_peace = index_ext and middle_ext and (not ring_ext) and (not pinky_ext) and (v_spread > 0.25)
    is_peace_sign = (ml_victory and not ring_ext and not pinky_ext) or geom_peace

    geom_thumbs = thumb_up and (not index_ext) and (not middle_ext) and (not ring_ext) and (not pinky_ext)
    is_thumbs_up = (ml_thumbs and not index_ext and not middle_ext) or geom_thumbs

    # OK / Pinch: thumb tip & index tip touching tightly, at least 2 other fingers extended
    is_ok_pinch = (pinch_ratio < 0.34) and (sum([middle_ext, ring_ext, pinky_ext]) >= 2) and (not ml_fist)

    is_index_only = index_ext and (not middle_ext) and (not ring_ext) and (not pinky_ext)

    return HandFeatures(
        landmarks=raw_landmarks,
        handedness=handedness,
        wrist=wrist,
        palm_center=palm_center,
        palm_size=palm_size,
        thumb_tip=pts[4],
        index_tip=pts[8],
        index_mcp=pts[5],
        middle_tip=pts[12],
        thumb_up=thumb_up,
        thumb_extended=thumb_ext,
        index_extended=index_ext,
        middle_extended=middle_ext,
        ring_extended=ring_ext,
        pinky_extended=pinky_ext,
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
        ml_gesture_scores=g_scores,
    )


def _rotation_matrix_to_euler_deg(mat4: np.ndarray) -> tuple[float, float, float]:
    r = mat4[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-r[1, 2], r[1, 1]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = 0.0
    return yaw, pitch, roll


def extract_face_features(
    raw_landmarks: list[tuple[float, float, float]],
    blendshapes: dict[str, float],
    transform_matrix: np.ndarray | None = None,
) -> FaceFeatures:
    xs = [p[0] for p in raw_landmarks]
    ys = [p[1] for p in raw_landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    width = max(max_x - min_x, 0.04)
    height = max(max_y - min_y, 0.04)

    def pt(idx: int) -> tuple[float, float]:
        p = raw_landmarks[idx]
        return (p[0], p[1])

    mouth_center = (
        (raw_landmarks[LM_MOUTH_TOP][0] + raw_landmarks[LM_MOUTH_BOTTOM][0]) * 0.5,
        (raw_landmarks[LM_MOUTH_TOP][1] + raw_landmarks[LM_MOUTH_BOTTOM][1]) * 0.5,
    )

    if transform_matrix is not None:
        yaw, pitch, roll = _rotation_matrix_to_euler_deg(transform_matrix)
    else:
        nose_x = raw_landmarks[LM_NOSE_TIP][0]
        left_x = raw_landmarks[LM_LEFT_CHEEK][0]
        right_x = raw_landmarks[LM_RIGHT_CHEEK][0]
        mid_x = (left_x + right_x) * 0.5
        yaw = ((nose_x - mid_x) / max(width * 0.5, 1e-4)) * 45.0
        pitch, roll = 0.0, 0.0

    # Compute horizontal iris offset ratio in [-1, +1] for geometric side-eye detection
    iris_gaze_x = 0.0
    if len(raw_landmarks) > LM_RIGHT_IRIS:
        def _eye_ratio(outer_i: int, inner_i: int, iris_i: int) -> float | None:
            x_a = raw_landmarks[outer_i][0]
            x_b = raw_landmarks[inner_i][0]
            span = abs(x_b - x_a)
            if span < 0.008:
                return None
            mid = (x_a + x_b) * 0.5
            return float(np.clip((raw_landmarks[iris_i][0] - mid) / (span * 0.5), -1.0, 1.0))

        r_l = _eye_ratio(LM_LEFT_EYE_OUTER, LM_LEFT_EYE_INNER, LM_LEFT_IRIS)
        r_r = _eye_ratio(LM_RIGHT_EYE_OUTER, LM_RIGHT_EYE_INNER, LM_RIGHT_IRIS)
        valid_r = [v for v in (r_l, r_r) if v is not None]
        if valid_r:
            iris_gaze_x = float(np.mean(valid_r))

    return FaceFeatures(
        landmarks=raw_landmarks,
        blendshapes=blendshapes,
        center=((min_x + max_x) * 0.5, (min_y + max_y) * 0.5),
        width=width,
        height=height,
        nose=pt(LM_NOSE_TIP),
        mouth_center=mouth_center,
        mouth_left=pt(LM_MOUTH_LEFT),
        mouth_right=pt(LM_MOUTH_RIGHT),
        chin=pt(LM_CHIN),
        left_temple=pt(LM_LEFT_TEMPLE),
        right_temple=pt(LM_RIGHT_TEMPLE),
        left_eye_outer=pt(LM_LEFT_EYE_OUTER),
        right_eye_outer=pt(LM_RIGHT_EYE_OUTER),
        forehead=pt(LM_FOREHEAD),
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=roll,
        iris_gaze_x=iris_gaze_x,
    )


def _hand_near_cup(hand: HandFeatures, cup: CupBox, margin: float = 0.11) -> bool:
    """Strict proximity check: hand must actually be holding / gripping the cup."""
    x1, y1 = cup.x1 - margin, cup.y1 - margin
    x2, y2 = cup.x2 + margin, cup.y2 + margin
    for pt in (hand.palm_center, hand.wrist, hand.index_tip, hand.thumb_tip, hand.middle_tip):
        if x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2:
            return True
    return False


def _pose_wrist_near_cup(pose: PoseFeatures | None, cup: CupBox, margin: float = 0.12) -> bool:
    if pose is None or len(pose.landmarks) <= POSE_RIGHT_WRIST:
        return False
    x1, y1 = cup.x1 - margin, cup.y1 - margin
    x2, y2 = cup.x2 + margin, cup.y2 + margin
    for idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST):
        lx, ly, vis = pose.landmarks[idx]
        if vis > 0.45 and x1 <= lx <= x2 and y1 <= ly <= y2:
            return True
    return False


def is_cup_held(cups: list[CupBox], hands: list[HandFeatures], pose: PoseFeatures | None) -> bool:
    """Return True ONLY when a detected cup is actively held by a hand or wrist, tagging each cup's `is_held`."""
    any_held = False
    for cup in cups:
        held = any(_hand_near_cup(h, cup) for h in hands) or _pose_wrist_near_cup(pose, cup)
        cup.is_held = held
        if held:
            any_held = True
    return any_held


def classify_meme(
    signals: FrameSignals,
    baseline: PersonalBaseline | None = None,
    face_expressions_enabled: bool = True,
) -> tuple[str | None, float, str, list[tuple[str, float, str]]]:
    """V3 Strict Priority-Ordered Meme Classifier (Pose/Hands/Cup + Option 1 EmotiEffLib + Option 2 LibreFace AU)."""
    base = baseline or PersonalBaseline()
    face = signals.face
    hands = signals.hands
    pose = signals.pose
    cups = signals.cups
    bs = face.blendshapes if face else {}

    jaw_open = bs.get("jawOpen", 0.0)
    jaw_delta = max(0.0, jaw_open - base.jaw_open)
    mouth_funnel = bs.get("mouthFunnel", 0.0)
    mouth_pucker = bs.get("mouthPucker", 0.0)
    pucker_delta = max(0.0, mouth_pucker - base.mouth_pucker)
    mouth_press = max(bs.get("mouthPressLeft", 0.0), bs.get("mouthPressRight", 0.0))
    press_delta = max(0.0, mouth_press - base.mouth_press)
    smile = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) * 0.5
    smile_delta = max(0.0, smile - base.smile)
    blink_l = bs.get("eyeBlinkLeft", 0.0)
    blink_r = bs.get("eyeBlinkRight", 0.0)

    brow_l_raw = bs.get("browOuterUpLeft", 0.0)
    brow_r_raw = bs.get("browOuterUpRight", 0.0)
    brow_in_raw = bs.get("browInnerUp", 0.0)
    brow_l_d = max(0.0, brow_l_raw - base.brow_l)
    brow_r_d = max(0.0, brow_r_raw - base.brow_r)
    brow_in_d = max(0.0, brow_in_raw - base.brow_in)

    eye_look_left = (bs.get("eyeLookOutLeft", 0.0) + bs.get("eyeLookInRight", 0.0)) * 0.5
    eye_look_right = (bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0)) * 0.5
    gaze_l_d = max(0.0, eye_look_left - base.eye_look_left)
    gaze_r_d = max(0.0, eye_look_right - base.eye_look_right)

    candidates: list[tuple[str, float, str]] = []

    def add(mid: str, score: float, reason: str):
        candidates.append((mid, min(1.0, max(0.0, score)), reason))

    # =========================================================================
    # TIER 1: STRICT HELD-CUP OBJECT TRIGGER — Hide the Pain Harold
    # =========================================================================
    cup_held = signals.cup_is_held or is_cup_held(cups, hands, pose)
    if cups and cup_held:
        best_cup = max(cups, key=lambda c: c.score)
        conf = min(0.99, 0.76 + best_cup.score * 0.22)
        why = f"YOLO bắt ly đang cầm ({best_cup.label} {best_cup.score:.0%})"
        add("hide_the_pain_harold", conf, why)
        return "hide_the_pain_harold", conf, why, candidates

    # =========================================================================
    # TIER 2: DYNAMIC 2-HAND MOTION — 6-7 Kid (hands + Pose wrist motion-blur fallback)
    # =========================================================================
    if signals.six_seven_score >= 0.66:
        conf = min(0.98, 0.76 + signals.six_seven_score * 0.22)
        why = f"2 tay nhấp lên xuống 6-7 ({signals.six_seven_score:.0%})"
        add("six_seven_kid", conf, why)
        return "six_seven_kid", conf, why, candidates

    aspect = max(0.5, float(getattr(signals, "aspect_ratio", 1.0) or 1.0))
    fw_iso = max(face.width * aspect, 0.04) if face is not None else 0.22

    def d_fw(a: tuple[float, float], b: tuple[float, float]) -> float:
        """Aspect-corrected 2D distance expressed in multiples of actual face width."""
        return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1]) / fw_iso

    def palm_ratio_to_face(h: HandFeatures) -> float:
        """Anatomical scale cue: palm_size / face_width.
        Touching face ~0.35-0.70; thrust forward toward camera jumps >0.78 due to perspective!
        """
        if face is None:
            return 0.5
        if len(h.landmarks) >= 18:
            d1 = math.hypot((h.wrist[0] - h.landmarks[9][0]) * aspect, h.wrist[1] - h.landmarks[9][1])
            d2 = math.hypot((h.landmarks[5][0] - h.landmarks[17][0]) * aspect, h.landmarks[5][1] - h.landmarks[17][1])
            iso_palm = max(d1, d2)
            if iso_palm > 0.01:
                return iso_palm / fw_iso
        return h.palm_size / max(face.width, 0.04)

    def hand_forward_dz_m(h: HandFeatures) -> float:
        """3D metric depth cue (meters): positive when wrist is closer to camera than nose."""
        if pose is None or len(pose.world_landmarks) <= POSE_RIGHT_WRIST or len(pose.landmarks) <= POSE_RIGHT_WRIST:
            return 0.0
        nose_w = pose.world_landmarks[POSE_NOSE]
        best_idx = None
        best_d = 0.26
        for idx in (POSE_LEFT_WRIST, POSE_RIGHT_WRIST):
            pl = pose.landmarks[idx]
            if pl[2] < 0.45:
                continue
            d2 = math.hypot((h.wrist[0] - pl[0]) * aspect, h.wrist[1] - pl[1])
            if d2 < best_d:
                best_d = d2
                best_idx = idx
        if best_idx is None:
            return 0.0
        ww = pose.world_landmarks[best_idx]
        if ww[3] < 0.45 or nose_w[3] < 0.45:
            return 0.0
        return float(nose_w[2] - ww[2])

    def hand_at_face_plane(h: HandFeatures, max_palm_ratio: float = 0.74, max_forward_m: float = 0.24) -> bool:
        """True only if hand is at face depth (not extended forward toward the webcam)."""
        return palm_ratio_to_face(h) <= max_palm_ratio and hand_forward_dz_m(h) <= max_forward_m

    # =========================================================================
    # TIER 3: TWO-HAND & FULL-BODY POSES
    # =========================================================================
    # Shocked Black Guy: both hands tightly hugging sides of head at face depth
    hands_near_head = False
    if face is not None:
        if len(hands) >= 2:
            near_cnt = sum(
                1
                for h in hands
                if d_fw(h.palm_center, face.center) <= 0.92
                and 0.30 <= abs(h.palm_center[0] - face.center[0]) / max(face.width, 0.04) <= 0.90
                and (face.forehead[1] - face.height * 0.14) <= h.palm_center[1] <= (face.chin[1] + face.height * 0.06)
                and hand_at_face_plane(h, max_palm_ratio=0.80, max_forward_m=0.25)
            )
            if near_cnt >= 2:
                hands_near_head = True
        if not hands_near_head and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
            lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
            le, re = pose.landmarks[POSE_LEFT_EAR], pose.landmarks[POSE_RIGHT_EAR]
            if lw[2] > 0.55 and rw[2] > 0.55 and le[2] > 0.45 and re[2] > 0.45:
                d_l = d_fw((lw[0], lw[1]), (le[0], le[1]))
                d_r = d_fw((rw[0], rw[1]), (re[0], re[1]))
                d_lc = d_fw((lw[0], lw[1]), face.center)
                d_rc = d_fw((rw[0], rw[1]), face.center)
                z_ok = True
                if len(pose.world_landmarks) > POSE_RIGHT_WRIST:
                    nz = pose.world_landmarks[POSE_NOSE][2]
                    lw_fwd = nz - pose.world_landmarks[POSE_LEFT_WRIST][2]
                    rw_fwd = nz - pose.world_landmarks[POSE_RIGHT_WRIST][2]
                    z_ok = (lw_fwd <= 0.25) and (rw_fwd <= 0.25)
                if (
                    d_l <= 0.65
                    and d_r <= 0.65
                    and d_lc <= 0.96
                    and d_rc <= 0.96
                    and lw[1] < face.chin[1]
                    and rw[1] < face.chin[1]
                    and z_ok
                ):
                    hands_near_head = True

    if hands_near_head:
        conf = min(0.98, 0.86 + max(jaw_open, mouth_funnel) * 0.12)
        extra = f" + há miệng ({jaw_open:.2f})" if jaw_open >= 0.25 else ""
        add("shocked_black_guy", conf, f"2 tay ôm sát 2 bên đầu{extra}")

    # Absolute Cinema: both hands raised high (at/above chin level) & spread wide apart
    cinema_hit = False
    if len(hands) >= 2:
        h0, h1 = hands[0], hands[1]
        sep_x = abs(h0.palm_center[0] - h1.palm_center[0])
        ref_y = face.chin[1] + (face.height * 0.10) if face else 0.52
        min_sep = (face.width * 1.60) if face else 0.32
        both_high = h0.palm_center[1] <= ref_y and h1.palm_center[1] <= ref_y
        both_open = h0.is_open_palm and h1.is_open_palm
        not_hugging_head = (
            face is None
            or (
                _dist2d(h0.palm_center, face.center) > face.width * 0.78
                and _dist2d(h1.palm_center, face.center) > face.width * 0.78
            )
        )
        if both_high and both_open and sep_x > min_sep and not_hugging_head:
            cinema_hit = True
            conf = min(0.98, 0.86 + min(sep_x, 0.6) * 0.18)
            add("absolute_cinema", conf, f"2 tay giơ cao dang rộng (sep={sep_x:.2f})")

    if not cinema_hit and pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        if all(p[2] > 0.60 for p in (ls, rs, lw, rw)):
            shoulder_w = max(abs(ls[0] - rs[0]), 0.12)
            wrist_sep = abs(lw[0] - rw[0])
            wrists_high = lw[1] < ls[1] + 0.02 and rw[1] < rs[1] + 0.02
            if wrists_high and wrist_sep > shoulder_w * 1.50 and not hands_near_head:
                add("absolute_cinema", 0.84, "2 tay giơ cao ngang vai (Pose Full)")

    # Trade Offer: both hands clasped close together in front of chest/chin
    if len(hands) >= 2:
        h0, h1 = hands[0], hands[1]
        palm_d = _dist2d(h0.palm_center, h1.palm_center)
        tip_d = _dist2d(h0.middle_tip, h1.middle_tip)
        avg_palm = (h0.palm_size + h1.palm_size) * 0.5
        below_nose = face is None or (h0.palm_center[1] > face.nose[1] and h1.palm_center[1] > face.nose[1])
        if below_nose and (palm_d < avg_palm * 1.35 or tip_d < avg_palm * 0.88):
            add("trade_offer", 0.90, "Chắp 2 bàn tay trước ngực")

    # Khaby Lame: both open palms held lower below chin, spaced apart (paused while actively pumping 6-7)
    if len(hands) >= 2 and signals.six_seven_score < 0.35:
        h0, h1 = hands[0], hands[1]
        sep_x = abs(h0.palm_center[0] - h1.palm_center[0])
        avg_palm = (h0.palm_size + h1.palm_size) * 0.5
        low_y = face.chin[1] + (face.height * 0.12) if face else 0.54
        both_lower = h0.palm_center[1] > low_y and h1.palm_center[1] > low_y
        both_open = h0.is_open_palm and h1.is_open_palm
        if both_lower and both_open and sep_x > avg_palm * 1.50:
            add("khaby_lame", 0.86, "Xòe 2 lòng bàn tay thấp trước ngực")

    # Disappointed Cricket Fan: elbows flared wide, wrists tucked inward at waist/hips
    if pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
        ls, rs = pose.landmarks[POSE_LEFT_SHOULDER], pose.landmarks[POSE_RIGHT_SHOULDER]
        le, re = pose.landmarks[POSE_LEFT_ELBOW], pose.landmarks[POSE_RIGHT_ELBOW]
        lw, rw = pose.landmarks[POSE_LEFT_WRIST], pose.landmarks[POSE_RIGHT_WRIST]
        if all(p[2] > 0.55 for p in (ls, rs, le, re, lw, rw)):
            shoulder_w = max(abs(ls[0] - rs[0]), 0.10)
            elbow_w = abs(le[0] - re[0])
            wrist_w = abs(lw[0] - rw[0])
            wrists_below_shoulders = lw[1] > ls[1] + 0.12 and rw[1] > rs[1] + 0.12
            wrists_below_elbows = lw[1] >= le[1] - 0.01 and rw[1] >= re[1] - 0.01
            elbows_flared = elbow_w > shoulder_w * 1.40 and elbow_w > wrist_w * 1.08
            hips_ok = True
            if len(pose.landmarks) > POSE_RIGHT_HIP:
                lh, rh = pose.landmarks[POSE_LEFT_HIP], pose.landmarks[POSE_RIGHT_HIP]
                if lh[2] > 0.55 and rh[2] > 0.55 and lh[1] < 1.05 and rh[1] < 1.05:
                    hips_ok = (lw[1] <= lh[1] + 0.12) and (rw[1] <= rh[1] + 0.12)
            if wrists_below_shoulders and wrists_below_elbows and elbows_flared and hips_ok and smile_delta < 0.35:
                add("disappointed_fan", 0.88, "2 tay chống hông (Pose Full)")

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 4: ONE-HAND + FACE RELATIVE POSES
    # Strict aspect-corrected 2D proximity + 3D depth / palm-scale plane guard!
    # =========================================================================
    if face is not None and hands:
        fw = max(face.width, 0.04)
        fh = max(face.height, 0.04)
        for h in hands:
            # Reject hands thrust forward closer to the camera or whose palm is far from the head
            if not hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24):
                continue
            if d_fw(h.palm_center, face.center) > 1.15:
                continue

            tip = h.index_tip

            # Roll Safe: index finger touching temple / outer brow (strictly at temple height, not Peace/OK)
            d_temple = min(
                d_fw(tip, face.left_temple),
                d_fw(tip, face.right_temple),
                d_fw(tip, face.left_eye_outer),
                d_fw(tip, face.right_eye_outer),
            )
            in_temple_band = (face.forehead[1] - fh * 0.12) <= tip[1] <= (face.nose[1] - fh * 0.02)
            if (
                h.index_extended
                and (not h.ring_extended)
                and (not h.pinky_extended)
                and (not h.is_peace_sign)
                and (not h.is_ok_pinch)
                and d_temple <= 0.36
                and in_temple_band
            ):
                conf = min(0.97, 0.85 + max(0.0, (0.36 - d_temple) / 0.36) * 0.12)
                add("roll_safe", conf, f"Ngón trỏ chạm thái dương (d={d_temple:.2f}fw)")

            # Shushing Face vs Thinking Monkey (strict aspect-corrected proximity to lips/chin)
            d_mouth_center = d_fw(tip, face.mouth_center)
            d_mouth_corner = min(d_fw(tip, face.mouth_left), d_fw(tip, face.mouth_right))
            d_chin = d_fw(tip, face.chin)

            centered_on_lips = abs(tip[0] - face.mouth_center[0]) / fw <= 0.16
            in_lips_band = (face.nose[1] - fh * 0.06) <= tip[1] <= (face.chin[1] + fh * 0.02)
            in_chin_band = (face.nose[1] - fh * 0.02) <= tip[1] <= (face.chin[1] + fh * 0.14)

            if (
                h.is_index_only
                and h.index_pointing_up
                and h.index_angle_deg < 22.0
                and d_mouth_center <= 0.26
                and centered_on_lips
                and in_lips_band
            ):
                add("shushing", 0.92, f"Ngón trỏ dựng đứng chạm môi ({h.index_angle_deg:.0f}°)")
            elif (
                (h.is_index_only or (h.index_extended and not h.pinky_extended and not h.ring_extended))
                and (not h.is_peace_sign)
                and (not h.is_ok_pinch)
                and (not h.is_open_palm)
                and min(d_mouth_center, d_mouth_corner, d_chin) <= 0.30
                and in_chin_band
                and (h.index_angle_deg >= 24.0 or not centered_on_lips or d_chin < d_mouth_center)
            ):
                add("thinking_monkey", 0.88, f"Ngón trỏ chạm khóe miệng/cằm ({h.index_angle_deg:.0f}°)")

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 5: ONE-HAND DISTINCT GESTURES (backed by Google ML GestureRecognizer!)
    # =========================================================================
    for h in hands:
        # Ignore hands resting very low at bottom edge of frame (typing on keyboard)
        if h.palm_center[1] > 0.92:
            continue

        if h.is_ok_pinch:
            add("one_does_not_simply", 0.91, f"Chụm ngón cái + trỏ OK (ratio={h.pinch_ratio:.2f})")
        if h.is_peace_sign:
            ml_s = h.ml_gesture_scores.get("Victory", 0.0)
            tag = f"ML Victory {ml_s:.0%}" if ml_s >= 0.55 else "Peace Sign"
            add("peace_out", max(0.90, ml_s), f"Giơ 2 ngón chữ V ({tag})")
        if h.is_thumbs_up:
            ml_s = h.ml_gesture_scores.get("Thumb_Up", 0.0)
            tag = f"ML Thumb_Up {ml_s:.0%}" if ml_s >= 0.55 else "Thumbs Up"
            add("thumbs_up_cat", max(0.92, ml_s), f"Giơ ngón cái ({tag})")
        if h.is_closed_fist and h.palm_center[1] < 0.82:
            ml_s = h.ml_gesture_scores.get("Closed_Fist", 0.0)
            tag = f"ML Fist {ml_s:.0%}" if ml_s >= 0.55 else "Fist Pump"
            add("success_kid", max(0.87, ml_s), f"Nắm chặt nắm đấm ({tag})")
        if h.is_index_only:
            away_from_face = (
                face is None
                or d_fw(h.index_tip, face.center) > 0.78
                or not hand_at_face_plane(h, max_palm_ratio=0.74, max_forward_m=0.24)
            )
            if away_from_face:
                add("leo_pointing", 0.87, "Chỉ ngón trỏ về phía trước")

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[0]
        return top[0], top[1], top[2], candidates

    # =========================================================================
    # TIER 6: DUAL-MODEL FACIAL EXPRESSIONS (Option 1 EmotiEffLib + Option 2 LibreFace FACS AU)
    # Guarded by: 0 active hands, Speech/Jaw-Motion Rejection Gate, and UI toggle!
    # =========================================================================
    if face_expressions_enabled and face is not None and len(hands) == 0:
        if signals.is_talking:
            return None, 0.0, "Đang nói chuyện (tạm khóa meme biểu cảm mặt)...", []

        fx = signals.face_expr
        has_emo = fx is not None and fx.has_emotion
        has_au = fx is not None and fx.has_au

        emo_surp = fx.emotions.get("Surprise", 0.0) if has_emo else 0.0
        emo_fear = fx.emotions.get("Fear", 0.0) if has_emo else 0.0
        emo_hap = fx.emotions.get("Happiness", 0.0) if has_emo else 0.0
        emo_cont = fx.emotions.get("Contempt", 0.0) if has_emo else 0.0
        emo_neu = fx.emotions.get("Neutral", 0.0) if has_emo else 0.0
        valence = fx.valence if has_emo else 0.0
        arousal = fx.arousal if has_emo else 0.0

        au_pre = fx.au_presence if has_au else {}
        au_int = fx.au_intensity if has_au else {}
        au1_p = au_pre.get(1, 0.0)
        au2_p = au_pre.get(2, 0.0)
        au4_p = au_pre.get(4, 0.0)
        au6_p = au_pre.get(6, 0.0)
        au7_p = au_pre.get(7, 0.0)
        au12_p = au_pre.get(12, 0.0)
        au14_p = au_pre.get(14, 0.0)
        au23_p = au_pre.get(23, 0.0)
        au24_p = au_pre.get(24, 0.0)

        au4_i = au_int.get(4, 0.0)
        au5_i = au_int.get(5, 0.0)
        au12_i = au_int.get(12, 0.0)
        au25_i = au_int.get(25, 0.0)
        au26_i = au_int.get(26, 0.0)

        squint_l = bs.get("eyeSquintLeft", 0.0)
        squint_r = bs.get("eyeSquintRight", 0.0)
        brow_asym = abs(brow_l_d - brow_r_d)
        brow_max = max(brow_l_d, brow_r_d)
        brow_min = min(brow_l_d, brow_r_d)
        zoom_ratio = face.height / max(base.face_height, 0.12)
        pitch_delta = face.pitch_deg - base.pitch_deg
        yaw_abs = abs(face.yaw_deg - base.yaw_deg)
        iris_delta = abs(face.iris_gaze_x - base.iris_gaze_x)

        # 6.1 Megamind Peeking: lean very close to camera + brow raise + closed mouth
        close_zoom = (zoom_ratio >= 1.32) if base.calibrated else (face.height >= 0.46)
        megamind_brow = (
            max(brow_l_d, brow_r_d, brow_in_d) >= 0.22
            or (has_au and (au1_p >= 0.45 or au2_p >= 0.45))
        )
        if close_zoom and megamind_brow and jaw_open < 0.14 and pitch_delta <= 8.0:
            conf = min(0.95, 0.80 + max(0.0, zoom_ratio - 1.25) * 0.25)
            add("megamind_no_bitches", conf, f"Ghé sát cam ({zoom_ratio:.2f}x) + nhướn mày")

        # 6.2 The Rock Eyebrow Raise: strong unilateral brow asymmetry + LibreFace AU1/AU4 tension + non-happy
        rock_au_ok = (not has_au) or (
            au1_p >= 0.35 or au2_p >= 0.35 or (au4_p >= 0.50 and au1_p >= 0.20)
        )
        rock_emo_ok = (not has_emo) or (emo_hap < 0.45 and emo_neu < 0.72)
        if (
            brow_asym >= 0.23
            and brow_max >= 0.24
            and brow_min < 0.18
            and jaw_open < 0.12
            and rock_au_ok
            and rock_emo_ok
        ):
            conf = min(0.96, 0.78 + brow_asym * 0.35 + (0.05 if au1_p >= 0.50 else 0.0))
            au_tag = f"AU1={au1_p:.2f} AU4={au4_p:.2f}" if has_au else f"asym={brow_asym:.2f}"
            add("the_rock_eyebrow", conf, f"Nhướn 1 bên lông mày ({au_tag})")

        # 6.3 IShowSpeed (Trying Not to Laugh): eyes squeezed shut + cheek/lid tightener (AU6/AU7) + suppressed lips
        eyes_shut_sustain = (blink_l >= 0.56 and blink_r >= 0.56 and signals.eyes_closed_duration >= 0.24)
        eyes_squint_hard = (squint_l >= 0.48 and squint_r >= 0.48 and blink_l >= 0.45 and blink_r >= 0.45)
        lips_suppressed = (
            pucker_delta >= 0.25
            or press_delta >= 0.22
            or (has_au and (au23_p >= 0.45 or au24_p >= 0.45 or (au12_p >= 0.45 and jaw_open < 0.06)))
        )
        speed_au_ok = (not has_au) or (au7_p >= 0.48 or au6_p >= 0.42)
        speed_emo_ok = (not has_emo) or (emo_neu < 0.58)
        if (eyes_shut_sustain or eyes_squint_hard) and lips_suppressed and jaw_open < 0.10 and speed_au_ok and speed_emo_ok:
            conf = min(0.95, 0.80 + (au7_p * 0.10 if has_au else 0.06))
            au_tag = f"AU7={au7_p:.2f} AU6={au6_p:.2f}" if has_au else "squint+pucker"
            add("speed_trying_not_to_laugh", conf, f"Nhắm/nheo mắt + bậm môi nhịn cười ({au_tag})")

        # 6.4 Surprised Pikachu: steady O-mouth + raised brows + Option 1 Surprise/Fear + Option 2 AU1/AU2/AU5
        pika_brow = (
            max(brow_in_d, brow_l_d, brow_r_d) >= 0.24
            or (has_au and (au1_p >= 0.50 or au2_p >= 0.50 or au5_i >= 0.75))
        )
        pika_emo_ok = (not has_emo) or ((emo_surp + emo_fear) >= 0.40 and emo_hap < 0.40 and arousal >= 0.18)
        pika_au_ok = (not has_au) or (au1_p >= 0.45 or au2_p >= 0.45 or au5_i >= 0.70 or au25_i >= 0.65 or au26_i >= 0.55)
        if jaw_delta >= 0.24 and jaw_open >= 0.26 and pika_brow and pika_emo_ok and pika_au_ok:
            conf = min(0.96, 0.76 + (emo_surp + emo_fear) * 0.16 + min(jaw_open, 0.6) * 0.12)
            tag = f"{fx.top_emotion} {fx.top_emotion_score:.0%}, AU5={au5_i:.1f}" if (has_emo and has_au) else f"jaw={jaw_open:.2f}"
            add("surprised_pikachu", conf, f"Há miệng chữ O ngạc nhiên ({tag})")

        # 6.5 Monkey Puppet (Side Eye): straight head + extreme lateral eye gaze (iris + blendshape)
        gaze_bs_strong = max(gaze_l_d, gaze_r_d) >= 0.34 and max(eye_look_left, eye_look_right) >= 0.46
        gaze_iris_strong = iris_delta >= 0.23 and max(eye_look_left, eye_look_right) >= 0.30
        if (
            yaw_abs <= 18.0
            and (gaze_bs_strong or gaze_iris_strong)
            and blink_l < 0.45
            and blink_r < 0.45
            and jaw_open < 0.12
            and ((not has_emo) or emo_hap < 0.55)
        ):
            side = "trái" if (eye_look_left > eye_look_right) else "phải"
            conf = min(0.94, 0.78 + max(max(gaze_l_d, gaze_r_d), iris_delta) * 0.25)
            add("monkey_puppet", conf, f"Liếc mắt mạnh sang {side} (iris={iris_delta:.2f})")

        # 6.6 Just a Chill Guy: calm closed-lip smirk (strictest EmotiEffLib + LibreFace AU12/AU14 consensus)
        chill_lips_closed = jaw_open < 0.08 and ((not has_au) or (au25_i < 0.60 and au26_i < 0.50))
        chill_emo_ok = (
            (not has_emo)
            or (
                (emo_hap + emo_cont) >= 0.42
                and valence >= 0.10
                and arousal <= 0.48
                and emo_neu < 0.55
            )
        )
        chill_au_ok = (
            (not has_au)
            or (
                (au12_p >= max(0.45, base.au12_pre + 0.25) or au14_p >= 0.45 or au12_i >= 0.60)
                and au4_i < 0.90
            )
        )
        if (
            chill_lips_closed
            and 0.15 <= smile_delta <= 0.68
            and blink_l < 0.40
            and blink_r < 0.40
            and brow_asym < 0.22
            and chill_emo_ok
            and chill_au_ok
        ):
            conf = min(0.92, 0.75 + min(smile_delta, 0.4) * 0.22 + (0.06 if au12_p >= 0.55 else 0.0))
            tag = f"V={valence:+.2f} AU12={au12_p:.2f}" if (has_emo and has_au) else f"smirk={smile_delta:.2f}"
            add("chill_guy", conf, f"Cười mỉm khép môi bình thản ({tag})")

        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            top = candidates[0]
            return top[0], top[1], top[2], candidates

    return None, 0.0, "Đang chờ tạo dáng tay / cơ thể / cầm ly / biểu cảm mặt...", []


class SpeechMotionTracker:
    """Detects active talking via rolling jaw/mouth motion variance to block face-expression false triggers."""

    def __init__(self, window_sec: float = 0.42):
        self.window_sec = window_sec
        self.samples: deque[tuple[float, float]] = deque(maxlen=30)

    def update(self, now: float, face: FaceFeatures | None) -> tuple[bool, float]:
        while self.samples and (now - self.samples[0][0]) > self.window_sec:
            self.samples.popleft()
        if face is None:
            return False, 0.0

        jaw = face.blendshapes.get("jawOpen", 0.0)
        self.samples.append((now, jaw))
        if len(self.samples) < 5:
            return False, 0.0

        vals = [s[1] for s in self.samples]
        std = float(np.std(vals))
        span = max(vals) - min(vals)

        # Count jaw direction reversals (characteristic of syllables while speaking vs steady O-mouth)
        reversals = 0
        last_dir = 0
        for i in range(1, len(vals)):
            d = vals[i] - vals[i - 1]
            if abs(d) < 0.015:
                continue
            cur_dir = 1 if d > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir

        is_talking = (std >= 0.045 and span >= 0.11) or (reversals >= 2 and span >= 0.09)
        return is_talking, std


class SixSevenMotionTracker:
    """Detects alternating up-and-down hand motion ('6-7' weighing-scales gesture).

    Key improvements for real-world webcam/phone motion:
    - Accepts relaxed/cupped palms-up hands (not just flat-to-camera `is_open_palm`),
      while strictly rejecting fists, peace signs, thumbs-up, and pointing.
    - Seamlessly falls back to `PoseLandmarker` wrists during 1-2 frame hand motion blur.
    - Enforces true anti-phase seesaw physics (`amp_diff` vs `amp_sum` & both hands moving)
      so in-phase clapping/bouncing or 1-hand waving never false-triggers.
    - Triggers rapidly on the first clear seesaw reversal with a short momentum latch.
    """

    def __init__(self, window_sec: float = 1.15, latch_sec: float = 0.58):
        self.window_sec = window_sec
        self.latch_sec = latch_sec
        self.samples: deque[tuple[float, float, float]] = deque(maxlen=48)
        self._last_hit_ts: float = -999.0
        self._last_score: float = 0.0
        self._last_valid_ts: float = -999.0

    @staticmethod
    def _hand_incompatible(h: HandFeatures) -> bool:
        return h.is_closed_fist or h.is_peace_sign or h.is_thumbs_up or h.is_index_only

    def _reset_latch(self):
        self._last_hit_ts = -999.0
        self._last_score = 0.0

    def update(
        self,
        now: float,
        hands: list[HandFeatures],
        pose: PoseFeatures | None = None,
        face: FaceFeatures | None = None,
    ) -> float:
        while self.samples and (now - self.samples[0][0]) > self.window_sec:
            self.samples.popleft()

        # Any visible incompatible gesture immediately cancels 6-7 latch
        if any(self._hand_incompatible(h) for h in hands):
            self.samples.clear()
            self._reset_latch()
            return 0.0

        min_y_allowed = (face.forehead[1] - face.height * 0.12) if face is not None else 0.12

        coords: tuple[float, float, float, float] | None = None  # (x_l, y_l, x_r, y_r)
        if len(hands) >= 2:
            h_sorted = sorted(hands[:2], key=lambda h: h.wrist[0])
            h_l, h_r = h_sorted[0], h_sorted[1]
            # Track anatomical wrist (landmark 0) so Hand <-> Pose wrist fallback has zero Y offset jump
            coords = (h_l.wrist[0], h_l.wrist[1], h_r.wrist[0], h_r.wrist[1])
        elif pose is not None and len(pose.landmarks) > POSE_RIGHT_WRIST:
            lw = pose.landmarks[POSE_LEFT_WRIST]
            rw = pose.landmarks[POSE_RIGHT_WRIST]
            if (
                lw[2] >= 0.45
                and rw[2] >= 0.45
                and 0.02 <= lw[0] <= 0.98
                and 0.02 <= rw[0] <= 0.98
                and lw[1] <= 0.95
                and rw[1] <= 0.95
            ):
                if lw[0] <= rw[0]:
                    coords = (lw[0], lw[1], rw[0], rw[1])
                else:
                    coords = (rw[0], rw[1], lw[0], lw[1])

        if coords is None:
            # Brief bridge across 1-2 dropped frames while actively latched
            if (now - self._last_hit_ts) <= 0.25 and (now - self._last_valid_ts) <= 0.18:
                return max(0.66, self._last_score * 0.92)
            self._reset_latch()
            return 0.0

        x_l, y_l, x_r, y_r = coords
        sep_x = x_r - x_l
        # Reject hands clasped together (Trade Offer) or raised above forehead (Absolute Cinema) or off bottom edge
        if sep_x < 0.13 or min(y_l, y_r) < min_y_allowed or max(y_l, y_r) > 0.96:
            self.samples.clear()
            self._reset_latch()
            return 0.0

        self._last_valid_ts = now
        self.samples.append((now, y_l, y_r))

        if len(self.samples) < 5 or (self.samples[-1][0] - self.samples[0][0]) < 0.14:
            if (now - self._last_hit_ts) <= self.latch_sec:
                return max(0.68, self._last_score * 0.94)
            return 0.0

        ys_l = [s[1] for s in self.samples]
        ys_r = [s[2] for s in self.samples]
        diffs = [s[1] - s[2] for s in self.samples]
        sums = [s[1] + s[2] for s in self.samples]

        amp_l = max(ys_l) - min(ys_l)
        amp_r = max(ys_r) - min(ys_r)
        amp_diff = max(diffs) - min(diffs)
        amp_sum = max(sums) - min(sums)

        # Require BOTH hands to move vertically and predominantly in opposite (anti-phase) directions
        both_moving = min(amp_l, amp_r) >= 0.030
        anti_phase = (amp_diff >= max(amp_l, amp_r) * 1.12) and (amp_diff >= amp_sum * 0.72)

        reversals = 0
        last_dir = 0
        for i in range(1, len(diffs)):
            step = diffs[i] - diffs[i - 1]
            if abs(step) < 0.008:
                continue
            cur_dir = 1 if step > 0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir

        if both_moving and anti_phase and (
            (reversals >= 1 and amp_diff >= 0.10) or (reversals >= 2 and amp_diff >= 0.072)
        ):
            score = min(1.0, 0.72 + amp_diff * 1.8 + min(reversals, 4) * 0.06)
            self._last_hit_ts = now
            self._last_score = score
            return score

        # Short momentum latch keeps 6-7 steady across turnaround dead-zones while continuing to pump
        if (now - self._last_hit_ts) <= self.latch_sec and amp_diff >= 0.045:
            return max(0.68, self._last_score * 0.94)

        # Pre-trigger ramp signal (0.35..0.55) suppresses static Khaby Lame while starting the first pump
        if both_moving and anti_phase and amp_diff >= 0.055:
            return min(0.55, 0.35 + amp_diff * 1.8)

        return 0.0


# Dynamic motion memes whose tracker already integrates temporal evidence across frames
_FAST_DYNAMIC_MEMES = frozenset({"six_seven_kid"})


class MemeSmoother:
    """Rolling majority-vote + temporal hysteresis filter to eliminate false flashes."""

    def __init__(
        self,
        enter_sec: float = 0.28,
        exit_grace_sec: float = 0.36,
        vote_window: int = 7,
        min_votes: int = 5,
    ):
        self.enter_sec = enter_sec
        self.exit_grace_sec = exit_grace_sec
        self.vote_window = vote_window
        self.min_votes = min_votes
        self.votes: deque[str | None] = deque(maxlen=vote_window)

        self.active_id: str | None = None
        self.active_conf: float = 0.0
        self.active_reason: str = "Đang chờ tạo dáng..."
        self.active_source: str = "auto"
        self.last_active_seen: float = 0.0
        self.pending_id: str | None = None
        self.pending_since: float = 0.0

    def update(
        self,
        now: float,
        raw_id: str | None,
        conf: float,
        reason: str,
        source: str = "auto",
    ) -> tuple[str | None, float, str, float, str]:
        self.votes.append(raw_id)

        # Compute majority candidate over recent frames
        non_none = [v for v in self.votes if v is not None]
        voted_id: str | None = None
        voted_count = 0
        if non_none:
            voted_id, voted_count = Counter(non_none).most_common(1)[0]

        active_grace = (
            max(self.exit_grace_sec, 0.62)
            if self.active_id in _FAST_DYNAMIC_MEMES
            else self.exit_grace_sec
        )

        if raw_id is None:
            if voted_id != self.active_id:
                self.pending_id = None
            if self.active_id is not None and (now - self.last_active_seen) > active_grace:
                self.active_id = None
                self.active_conf = 0.0
                self.active_reason = "Đang chờ tạo dáng..."
                self.active_source = "auto"
            return self.active_id, self.active_conf, self.active_reason, 0.0, self.active_source

        if raw_id == self.active_id:
            self.last_active_seen = now
            self.active_conf = conf
            self.active_reason = reason
            self.active_source = source
            self.pending_id = None
            return self.active_id, self.active_conf, self.active_reason, 1.0, self.active_source

        # New candidate different from active_id
        if raw_id != self.pending_id:
            self.pending_id = raw_id
            self.pending_since = now

        elapsed = now - self.pending_since
        if raw_id in _FAST_DYNAMIC_MEMES:
            # Already temporally validated over multiple frames by motion tracker -> avoid double delay
            needed = 0.03
            req_votes = 2
        else:
            needed = self.enter_sec if conf >= 0.85 else self.enter_sec * 1.2
            req_votes = self.min_votes

        cand_votes = sum(1 for v in self.votes if v == raw_id)
        time_prog = min(1.0, elapsed / max(needed, 1e-3))
        vote_prog = min(1.0, cand_votes / max(req_votes, 1))
        progress = min(time_prog, vote_prog)

        # Require BOTH sustained hold time AND vote consensus
        if raw_id in _FAST_DYNAMIC_MEMES:
            votes_ok = cand_votes >= req_votes
        else:
            votes_ok = (voted_id == raw_id) and (
                voted_count >= req_votes or (len(self.votes) < req_votes and voted_count == len(self.votes))
            )
        if elapsed >= needed and votes_ok:
            self.active_id = raw_id
            self.active_conf = conf
            self.active_reason = reason
            self.active_source = source
            self.last_active_seen = now
            self.pending_id = None
            return self.active_id, self.active_conf, self.active_reason, 1.0, self.active_source

        return self.active_id, self.active_conf, self.active_reason, progress, self.active_source


class MemeDetector:
    """V3 Hybrid Real-Time Pipeline:
    MediaPipe (Face + GestureRecognizer + Pose Full) + YOLO11n Cup
    + Option 1 EmotiEffLib ONNX + Option 2 LibreFace 2.0 AU ONNX + Speech Gate + Personal ML.
    """

    def __init__(
        self,
        models_dir: Path | str | None = None,
        profile_path: Path | str | None = None,
        cup_detect_every: int = 4,
        cup_persist_sec: float = 0.50,
        face_expr_every: int = 2,
        video_mode: bool = True,
        detection_mode: str = "hybrid",  # "hybrid", "personal", "auto"
        face_expressions_enabled: bool = True,
    ):
        self.models_dir = (
            Path(models_dir) if models_dir is not None else Path(__file__).resolve().parent.parent / "models"
        )
        self.cup_detect_every = max(1, cup_detect_every)
        self.cup_persist_sec = cup_persist_sec
        self.face_expr_every = max(1, face_expr_every)
        self.video_mode = video_mode
        self.detection_mode = detection_mode
        self.face_expressions_enabled = face_expressions_enabled

        cpu_delegate = mp_python.BaseOptions.Delegate.CPU
        run_mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE

        self.face_landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.models_dir / "face_landmarker.task"),
                    delegate=cpu_delegate,
                ),
                running_mode=run_mode,
                num_faces=1,
                min_face_detection_confidence=0.50,
                min_face_presence_confidence=0.50,
                min_tracking_confidence=0.50,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

        # Upgraded: Google ML GestureRecognizer (outputs BOTH 21 landmarks AND ML gesture scores!)
        self.gesture_recognizer = vision.GestureRecognizer.create_from_options(
            vision.GestureRecognizerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.models_dir / "gesture_recognizer.task"),
                    delegate=cpu_delegate,
                ),
                running_mode=run_mode,
                num_hands=2,
                min_hand_detection_confidence=0.58,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.50,
            )
        )

        # Upgraded: PoseLandmarker Full
        pose_path = self.models_dir / "pose_landmarker_full.task"
        if not pose_path.exists():
            pose_path = self.models_dir / "pose_landmarker_lite.task"
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(pose_path),
                    delegate=cpu_delegate,
                ),
                running_mode=run_mode,
                num_poses=1,
                min_pose_detection_confidence=0.50,
                min_pose_presence_confidence=0.50,
                min_tracking_confidence=0.50,
            )
        )

        # Upgraded: YOLO11n ONNX specialized for COCO cup / wine glass (2 threads to avoid CPU contention)
        self.cup_detector = YoloCupDetector(
            model_path=self.models_dir / "yolo11n.onnx",
            score_threshold=0.44,
            num_threads=2,
        )

        # Upgraded V3: Option 1 (EmotiEffLib ONNX) + Option 2 (LibreFace 2.0 FACS AU ONNX)
        self.face_expr_analyzer = DualFaceExpressionAnalyzer(models_dir=self.models_dir, num_threads=2)

        # Personal Baseline + Few-Shot ML Classifier (V3 with LibreFace 512-dim AU embedding fusion)
        self.personal = PersonalMemeClassifier(profile_path=profile_path)

        # Dedicated pools: 3 MediaPipe workers + 2 non-blocking background ONNX workers (YOLO + FaceExpr)
        self._pool = ThreadPoolExecutor(max_workers=3)
        self._bg_pool = ThreadPoolExecutor(max_workers=2)
        self._bg_cup_fut = None
        self._bg_fx_fut = None
        self.motion_tracker = SixSevenMotionTracker()
        self.speech_tracker = SpeechMotionTracker()
        self.smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)

        self._frame_idx = 0
        self._last_ts_ms = 0
        self._last_cups: list[CupBox] = []
        self._last_cup_time = 0.0
        self._cup_streak = 0
        self._last_face_expr: FaceExpressionSignals | None = None
        self._eyes_closed_since: float | None = None
        self._fps_times: deque[float] = deque(maxlen=25)

    def reset_temporal_state(self):
        self.motion_tracker = SixSevenMotionTracker()
        self.speech_tracker = SpeechMotionTracker()
        self.smoother = MemeSmoother(enter_sec=0.28, exit_grace_sec=0.36, vote_window=7, min_votes=5)
        self._last_cups = []
        self._last_cup_time = 0.0
        self._cup_streak = 0
        self._last_face_expr = None
        self._eyes_closed_since = None
        self._bg_cup_fut = None
        self._bg_fx_fut = None

    def extract_signals(
        self,
        bgr_frame: np.ndarray,
        now: float | None = None,
        force_cup_check: bool = False,
        force_face_expr_check: bool = False,
    ) -> FrameSignals:
        if now is None:
            now = time.monotonic()
        self._frame_idx += 1

        h_img, w_img = bgr_frame.shape[:2]
        # 480px width matches MediaPipe's internal 192-256px CNNs with ~40% less resize/RGB overhead
        mp_target_w = 480 if self.video_mode else 640
        if w_img > mp_target_w:
            scale = mp_target_w / float(w_img)
            mp_bgr = cv2.resize(bgr_frame, (mp_target_w, max(1, int(h_img * scale))), interpolation=cv2.INTER_AREA)
        else:
            mp_bgr = bgr_frame
        rgb = cv2.cvtColor(mp_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        run_cup = force_cup_check or (self.cup_detect_every <= 1) or (self._frame_idx % self.cup_detect_every == 1)

        if self.video_mode:
            ts_ms = max(self._last_ts_ms + 1, int(now * 1000.0))
            self._last_ts_ms = ts_ms
            fut_face = self._pool.submit(self.face_landmarker.detect_for_video, mp_img, ts_ms)
            fut_hand = self._pool.submit(self.gesture_recognizer.recognize_for_video, mp_img, ts_ms)
            fut_pose = self._pool.submit(self.pose_landmarker.detect_for_video, mp_img, ts_ms)
        else:
            fut_face = self._pool.submit(self.face_landmarker.detect, mp_img)
            fut_hand = self._pool.submit(self.gesture_recognizer.recognize, mp_img)
            fut_pose = self._pool.submit(self.pose_landmarker.detect, mp_img)

        # In real-time video mode, run YOLO11n Cup asynchronously in background so it NEVER stalls 30 FPS!
        sync_cup_fut = None
        if force_cup_check or not self.video_mode:
            if run_cup:
                cup_bgr = (
                    cv2.resize(bgr_frame, (640, max(1, int(h_img * 640.0 / w_img))), interpolation=cv2.INTER_AREA)
                    if w_img > 640
                    else bgr_frame
                )
                sync_cup_fut = self._bg_pool.submit(self.cup_detector.detect, cup_bgr)
        else:
            # Harvest completed async YOLO cup job (0 ms wait) and schedule next if idle
            if self._bg_cup_fut is not None and self._bg_cup_fut.done():
                try:
                    detected_cups = self._bg_cup_fut.result()
                except Exception:
                    detected_cups = []
                self._bg_cup_fut = None
                if detected_cups:
                    self._cup_streak += 1
                    if self._cup_streak >= 2:
                        self._last_cups = detected_cups
                        self._last_cup_time = now
                else:
                    self._cup_streak = 0
                    if (now - self._last_cup_time) > self.cup_persist_sec:
                        self._last_cups = []
            if run_cup and self._bg_cup_fut is None:
                cup_bgr = (
                    cv2.resize(bgr_frame, (640, max(1, int(h_img * 640.0 / w_img))), interpolation=cv2.INTER_AREA)
                    if w_img > 640
                    else bgr_frame.copy()
                )
                self._bg_cup_fut = self._bg_pool.submit(self.cup_detector.detect, cup_bgr)

        # 1. Face + 52 Blendshapes
        face_feat: FaceFeatures | None = None
        face_res = fut_face.result()
        if face_res.face_landmarks:
            raw_lms = [(lm.x, lm.y, lm.z) for lm in face_res.face_landmarks[0]]
            bs: dict[str, float] = {}
            if face_res.face_blendshapes:
                bs = {cat.category_name: float(cat.score) for cat in face_res.face_blendshapes[0]}
            mat = (
                np.asarray(face_res.facial_transformation_matrixes[0], dtype=np.float64)
                if face_res.facial_transformation_matrixes
                else None
            )
            face_feat = extract_face_features(raw_lms, bs, mat)

            if bs.get("eyeBlinkLeft", 0.0) >= 0.64 and bs.get("eyeBlinkRight", 0.0) >= 0.64:
                if self._eyes_closed_since is None:
                    self._eyes_closed_since = now
            else:
                self._eyes_closed_since = None
        else:
            self._eyes_closed_since = None

        eyes_closed_dur = (now - self._eyes_closed_since) if self._eyes_closed_since is not None else 0.0

        # 2. Hands + ML GestureRecognizer
        hands_feat: list[HandFeatures] = []
        hand_res = fut_hand.result()
        if hand_res.hand_landmarks:
            for i, h_lms in enumerate(hand_res.hand_landmarks):
                raw_h = [(lm.x, lm.y, lm.z) for lm in h_lms]
                label = "Unknown"
                if hand_res.handedness and i < len(hand_res.handedness) and hand_res.handedness[i]:
                    label = hand_res.handedness[i][0].category_name
                g_name = "None"
                g_score = 0.0
                g_scores: dict[str, float] = {}
                if hand_res.gestures and i < len(hand_res.gestures) and hand_res.gestures[i]:
                    top_g = hand_res.gestures[i][0]
                    g_name = top_g.category_name or "None"
                    g_score = float(top_g.score)
                    for g in hand_res.gestures[i]:
                        if g.category_name:
                            g_scores[g.category_name] = float(g.score)
                hands_feat.append(extract_hand_features(raw_h, label, g_name, g_score, g_scores))

        # 3. Pose Full (2D normalized + 3D metric world landmarks in meters)
        pose_feat: PoseFeatures | None = None
        pose_res = fut_pose.result()
        if pose_res.pose_landmarks:
            world_lms: list[tuple[float, float, float, float]] = []
            if getattr(pose_res, "pose_world_landmarks", None):
                world_lms = [
                    (lm.x, lm.y, lm.z, float(lm.visibility)) for lm in pose_res.pose_world_landmarks[0]
                ]
            pose_feat = PoseFeatures(
                landmarks=[(lm.x, lm.y, float(lm.visibility)) for lm in pose_res.pose_landmarks[0]],
                world_landmarks=world_lms,
            )

        # 4. YOLO11n Cup detection (synchronous in image/test mode; async harvested above in video mode)
        if sync_cup_fut is not None:
            detected_cups = sync_cup_fut.result()
            if detected_cups:
                self._cup_streak += 1
                if force_cup_check or self._cup_streak >= 2:
                    self._last_cups = detected_cups
                    self._last_cup_time = now
            else:
                self._cup_streak = 0
                if (now - self._last_cup_time) > self.cup_persist_sec:
                    self._last_cups = []

        active_cups = self._last_cups if (now - self._last_cup_time) <= self.cup_persist_sec else []
        held_cup = is_cup_held(active_cups, hands_feat, pose_feat)

        # 5. Dynamic 6-7 motion tracker (hands + Pose wrist fallback) + Speech/Jaw-Motion rejection gate
        six_seven_score = self.motion_tracker.update(now, hands_feat, pose=pose_feat, face=face_feat)
        is_talking, jaw_std = self.speech_tracker.update(now, face_feat)

        # 6. Option 1 (EmotiEffLib) + Option 2 (LibreFace FACS AU) on face crop
        #    In real-time video mode, run asynchronously in background so it NEVER adds +22ms to frame latency!
        if face_feat is None or not self.face_expressions_enabled:
            self._last_face_expr = None
        elif force_face_expr_check or not self.video_mode:
            self._last_face_expr = self.face_expr_analyzer.analyze(bgr_frame, face_feat.landmarks)
        else:
            if self._bg_fx_fut is not None and self._bg_fx_fut.done():
                try:
                    self._last_face_expr = self._bg_fx_fut.result()
                except Exception:
                    pass
                self._bg_fx_fut = None
            want_fx = (
                self._last_face_expr is None
                or self.face_expr_every <= 1
                or (self._frame_idx % self.face_expr_every == 1)
            )
            if want_fx and self._bg_fx_fut is None:
                # Pass compact 480px copy (face crop is 224x224 anyway) to minimize copy overhead
                self._bg_fx_fut = self._bg_pool.submit(
                    self.face_expr_analyzer.analyze,
                    mp_bgr.copy(),
                    face_feat.landmarks,
                )

        return FrameSignals(
            face=face_feat,
            hands=hands_feat,
            pose=pose_feat,
            cups=active_cups,
            cup_is_held=held_cup,
            six_seven_score=six_seven_score,
            eyes_closed_duration=eyes_closed_dur,
            face_expr=self._last_face_expr,
            is_talking=is_talking,
            jaw_motion_std=jaw_std,
            aspect_ratio=float(w_img) / max(float(h_img), 1.0),
        )

    def process_frame(self, bgr_frame: np.ndarray, now: float | None = None) -> DetectionResult:
        if now is None:
            now = time.monotonic()

        self._fps_times.append(now)
        fps = 0.0
        if len(self._fps_times) >= 2:
            dt = self._fps_times[-1] - self._fps_times[0]
            if dt > 1e-3:
                fps = (len(self._fps_times) - 1) / dt

        signals = self.extract_signals(bgr_frame, now=now)

        raw_id: str | None = None
        raw_conf = 0.0
        raw_reason = "Đang chờ tạo dáng..."
        candidates: list[tuple[str, float, str]] = []
        src = "auto"

        # Personal Few-Shot ML Classifier check (for hybrid / personal modes)
        if self.detection_mode in ("hybrid", "personal") and self.personal.trained_meme_ids():
            p_id, p_conf, p_reason = self.personal.predict(
                signals,
                face_expressions_enabled=self.face_expressions_enabled,
            )
            if p_id is not None:
                raw_id, raw_conf, raw_reason = p_id, p_conf, p_reason
                candidates = [(p_id, p_conf, p_reason)]
                src = "personal"

        # V3 Auto ML+Rule Engine (for hybrid fallback or auto-only mode)
        if raw_id is None and self.detection_mode in ("hybrid", "auto"):
            auto_id, auto_conf, auto_reason, auto_cands = classify_meme(
                signals,
                baseline=self.personal.baseline,
                face_expressions_enabled=self.face_expressions_enabled,
            )
            # In hybrid mode, if user personally trained a meme, let Personal ML own it
            # (reduces false rules firing on poses the user explicitly re-taught!)
            if (
                self.detection_mode == "hybrid"
                and auto_id is not None
                and auto_id in self.personal.trained_meme_ids()
                and self.personal.sample_count(NEUTRAL_CLASS) >= 8
            ):
                # Suppress auto rule for personally re-taught meme when personal ML rejected it!
                auto_id, auto_conf, auto_reason = None, 0.0, "Đang chờ tạo dáng..."
            raw_id, raw_conf, raw_reason, candidates = auto_id, auto_conf, auto_reason, auto_cands
            src = "auto"

        active_id, active_conf, active_reason, progress, active_src = self.smoother.update(
            now, raw_id, raw_conf, raw_reason, src
        )

        return DetectionResult(
            active_meme_id=active_id,
            raw_meme_id=raw_id,
            confidence=active_conf if active_id else raw_conf,
            reason=active_reason if active_id else raw_reason,
            signals=signals,
            candidates=candidates,
            fps=fps,
            hold_progress=progress,
            source=active_src if active_id else src,
        )

    def close(self):
        self._pool.shutdown(wait=True)
        self._bg_pool.shutdown(wait=True)
        self.face_landmarker.close()
        self.gesture_recognizer.close()
        self.pose_landmarker.close()
        self.cup_detector.close()
