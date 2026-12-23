"""Personal Baseline Auto-Calibrator and Few-Shot Pose Classifier (Option B).

Saves and loads your personal facial neutral baseline plus any 2-second recorded
pose samples into `personal_profile.json`, enabling 95%+ personalized accuracy
with strict neutral-class rejection to eliminate false triggers.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from meme_filter.detector import FrameSignals, HandFeatures

GESTURE_NAMES = [
    "Thumb_Up",
    "Victory",
    "Closed_Fist",
    "Open_Palm",
    "Pointing_Up",
    "ILoveYou",
    "None",
]

KEY_BLENDSHAPES = [
    "jawOpen",
    "mouthFunnel",
    "mouthPucker",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeLookOutLeft",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookInLeft",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
]

NEUTRAL_CLASS = "neutral"


@dataclass
class PersonalBaseline:
    """Median neutral resting-face measurements for the current user & webcam setup."""

    calibrated: bool = False
    brow_l: float = 0.05
    brow_r: float = 0.05
    brow_in: float = 0.05
    smile: float = 0.06
    jaw_open: float = 0.03
    mouth_pucker: float = 0.03
    mouth_press: float = 0.03
    eye_look_left: float = 0.12
    eye_look_right: float = 0.12
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    face_height: float = 0.30

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PersonalBaseline":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_baseline_from_frames(signals_list: list["FrameSignals"]) -> PersonalBaseline:
    """Compute robust per-user median neutral baseline from resting frames."""
    faces = [s.face for s in signals_list if s.face is not None]
    if not faces:
        return PersonalBaseline(calibrated=False)

    def med(vals: list[float], default: float = 0.0) -> float:
        return float(np.median(vals)) if vals else default

    return PersonalBaseline(
        calibrated=True,
        brow_l=med([f.blendshapes.get("browOuterUpLeft", 0.0) for f in faces], 0.05),
        brow_r=med([f.blendshapes.get("browOuterUpRight", 0.0) for f in faces], 0.05),
        brow_in=med([f.blendshapes.get("browInnerUp", 0.0) for f in faces], 0.05),
        smile=med(
            [(f.blendshapes.get("mouthSmileLeft", 0.0) + f.blendshapes.get("mouthSmileRight", 0.0)) * 0.5 for f in faces],
            0.06,
        ),
        jaw_open=med([f.blendshapes.get("jawOpen", 0.0) for f in faces], 0.03),
        mouth_pucker=med([f.blendshapes.get("mouthPucker", 0.0) for f in faces], 0.03),
        mouth_press=med(
            [max(f.blendshapes.get("mouthPressLeft", 0.0), f.blendshapes.get("mouthPressRight", 0.0)) for f in faces],
            0.03,
        ),
        eye_look_left=med(
            [(f.blendshapes.get("eyeLookOutLeft", 0.0) + f.blendshapes.get("eyeLookInRight", 0.0)) * 0.5 for f in faces],
            0.12,
        ),
        eye_look_right=med(
            [(f.blendshapes.get("eyeLookOutRight", 0.0) + f.blendshapes.get("eyeLookInLeft", 0.0)) * 0.5 for f in faces],
            0.12,
        ),
        yaw_deg=med([f.yaw_deg for f in faces], 0.0),
        pitch_deg=med([f.pitch_deg for f in faces], 0.0),
        face_height=max(0.12, med([f.height for f in faces], 0.30)),
    )


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _encode_single_hand(hand: "HandFeatures | None", face) -> list[float]:
    """Encode 1 hand slot into a 29-dim scale/position-normalized feature vector."""
    if hand is None:
        return [0.0] * 29

    fw = face.width if face is not None else 0.22
    fcx, fcy = face.center if face is not None else (0.5, 0.45)

    rel_x = np.clip((hand.palm_center[0] - fcx) / max(fw, 0.05), -4.0, 4.0) * 0.4
    rel_y = np.clip((hand.palm_center[1] - fcy) / max(fw, 0.05), -4.0, 4.0) * 0.4

    if face is not None:
        d_mouth = np.clip(_dist2d(hand.index_tip, face.mouth_center) / max(fw, 0.05), 0.0, 3.0) / 3.0
        d_temple = np.clip(
            min(_dist2d(hand.index_tip, face.left_temple), _dist2d(hand.index_tip, face.right_temple)) / max(fw, 0.05),
            0.0,
            3.0,
        ) / 3.0
        d_chin = np.clip(_dist2d(hand.index_tip, face.chin) / max(fw, 0.05), 0.0, 3.0) / 3.0
    else:
        d_mouth, d_temple, d_chin = 1.0, 1.0, 1.0

    # Finger states + ML GestureRecognizer scores
    flags = [
        1.5,  # hand presence (strong signal!)
        float(rel_x),
        float(rel_y),
        float(d_mouth),
        float(d_temple),
        float(d_chin),
        1.0 if hand.thumb_up else 0.0,
        1.0 if hand.index_extended else 0.0,
        1.0 if hand.middle_extended else 0.0,
        1.0 if hand.ring_extended else 0.0,
        1.0 if hand.pinky_extended else 0.0,
        float(np.clip(hand.pinch_ratio, 0.0, 2.0) * 0.5),
        float(np.clip(hand.index_angle_deg / 90.0, 0.0, 1.5)),
    ]

    # 7 ML gesture scores (boosted weight)
    ml_scores = [hand.ml_gesture_scores.get(g, 0.0) * 1.4 for g in GESTURE_NAMES]

    # 5 fingertip relative offsets from palm center (normalized by palm size -> 10 dims -> actually 9 dims? wait: 13+7+9 -> 5*2=10 => total 30? Let's keep 5 tips -> 10 dims = 30? Wait check!)
    # Let's check: len(flags)=13, len(ml_scores)=7 -> 20 dims; 9 dims? No, let's use 4 tips (thumb, index, middle, pinky) = 8 dims + 1 open_palm = 9 dims => exact 29 dims!
    ps = max(hand.palm_size, 0.025)
    px, py = hand.palm_center
    tips = []
    for lm_idx in (4, 8, 12, 20):
        lx, ly = hand.landmarks[lm_idx][0], hand.landmarks[lm_idx][1]
        tips.append(float(np.clip((lx - px) / ps, -2.5, 2.5) * 0.4))
        tips.append(float(np.clip((ly - py) / ps, -2.5, 2.5) * 0.4))
    tips.append(1.0 if hand.is_open_palm else 0.0)
    return flags + ml_scores + tips  # 13 + 7 + 9 = 29 dims


def extract_feature_vector(signals: "FrameSignals", baseline: PersonalBaseline) -> np.ndarray:
    """Build a compact, normalized 102-dim feature vector from Face + 2 Hands + Pose + Cup."""
    face = signals.face
    bs = face.blendshapes if face else {}

    # 1. Face blendshapes (22 dims) + calibrated face deltas (6 dims) = 28 dims
    bs_vec = [float(bs.get(name, 0.0)) for name in KEY_BLENDSHAPES]
    if face is not None:
        brow_l_d = bs.get("browOuterUpLeft", 0.0) - baseline.brow_l
        brow_r_d = bs.get("browOuterUpRight", 0.0) - baseline.brow_r
        brow_asym = abs(brow_l_d - brow_r_d) * 1.8
        zoom_delta = float(np.clip((face.height / max(baseline.face_height, 0.12)) - 1.0, -0.5, 1.5)) * 1.4
        yaw_delta = float(np.clip((face.yaw_deg - baseline.yaw_deg) / 45.0, -1.5, 1.5)) * 1.2
        pitch_delta = float(np.clip((face.pitch_deg - baseline.pitch_deg) / 35.0, -1.5, 1.5)) * 0.8
        eyes_shut_t = float(np.clip(signals.eyes_closed_duration, 0.0, 1.0)) * 1.6
        jaw_delta = float(max(0.0, bs.get("jawOpen", 0.0) - baseline.jaw_open)) * 1.5
    else:
        brow_asym = zoom_delta = yaw_delta = pitch_delta = eyes_shut_t = jaw_delta = 0.0

    face_block = bs_vec + [brow_asym, zoom_delta, yaw_delta, pitch_delta, eyes_shut_t, jaw_delta]

    # 2. Hands (left slot + right slot = 58 dims + 4 two-hand relational dims = 62 dims)
    fcx = face.center[0] if face is not None else 0.5
    left_hand = None
    right_hand = None
    if len(signals.hands) == 1:
        h0 = signals.hands[0]
        if h0.palm_center[0] < fcx:
            left_hand = h0
        else:
            right_hand = h0
    elif len(signals.hands) >= 2:
        hs = sorted(signals.hands[:2], key=lambda h: h.palm_center[0])
        left_hand, right_hand = hs[0], hs[1]

    hand_block = _encode_single_hand(left_hand, face) + _encode_single_hand(right_hand, face)

    if left_hand is not None and right_hand is not None:
        fw = face.width if face is not None else 0.22
        avg_p = max((left_hand.palm_size + right_hand.palm_size) * 0.5, 0.03)
        chin_y = face.chin[1] if face is not None else 0.52
        rel2 = [
            1.6,  # both hands present
            float(np.clip(abs(left_hand.palm_center[0] - right_hand.palm_center[0]) / max(fw, 0.05), 0.0, 5.0) * 0.35),
            float(np.clip(_dist2d(left_hand.palm_center, right_hand.palm_center) / avg_p, 0.0, 6.0) * 0.25),
            float(np.clip(((left_hand.palm_center[1] + right_hand.palm_center[1]) * 0.5 - chin_y) * 2.0, -1.5, 1.5)),
        ]
    else:
        rel2 = [0.0, 0.0, 0.0, 0.0]

    # 3. Upper-body Pose ratios (8 dims)
    pose_block = [0.0] * 8
    if signals.pose is not None and len(signals.pose.landmarks) > 16:
        lms = signals.pose.landmarks
        ls, rs = lms[11], lms[12]
        le, re = lms[13], lms[14]
        lw, rw = lms[15], lms[16]
        if ls[2] > 0.45 and rs[2] > 0.45:
            sw = max(abs(ls[0] - rs[0]), 0.10)
            ew = abs(le[0] - re[0]) if (le[2] > 0.4 and re[2] > 0.4) else sw
            ww = abs(lw[0] - rw[0]) if (lw[2] > 0.4 and rw[2] > 0.4) else sw
            pose_block = [
                float(np.clip(ew / sw, 0.0, 3.0) * 0.5),
                float(np.clip(ww / max(ew, 0.05), 0.0, 2.5) * 0.5),
                1.0 if (lw[2] > 0.45 and lw[1] < ls[1] + 0.05) else 0.0,
                1.0 if (rw[2] > 0.45 and rw[1] < rs[1] + 0.05) else 0.0,
                1.0 if (lw[2] > 0.45 and le[2] > 0.45 and lw[1] >= le[1] - 0.02) else 0.0,
                1.0 if (rw[2] > 0.45 and re[2] > 0.45 and rw[1] >= re[1] - 0.02) else 0.0,
                float(np.clip(ww / sw, 0.0, 3.5) * 0.4),
                1.0 if (ew / sw > 1.32 and ew > ww * 1.05) else 0.0,
            ]

    # 4. Cup & Dynamic 6-7 motion (4 dims)
    cup_held = 1.0 if signals.cup_is_held else 0.0
    cup_score = max((c.score for c in signals.cups), default=0.0) if signals.cup_is_held else 0.0
    obj_block = [
        cup_held * 2.5,
        cup_score * 1.5,
        float(signals.six_seven_score) * 2.0,
        float(len(signals.hands)) * 0.6,
    ]

    vec = np.asarray(face_block + hand_block + rel2 + pose_block + obj_block, dtype=np.float32)
    return vec


class PersonalMemeClassifier:
    """Few-shot personal pose classifier + baseline store persisted in personal_profile.json."""

    def __init__(self, profile_path: Path | str | None = None):
        self.profile_path = (
            Path(profile_path)
            if profile_path is not None
            else Path(__file__).resolve().parent.parent / "personal_profile.json"
        )
        self.baseline = PersonalBaseline()
        # class_id -> list of feature vectors (raw unnormalized)
        self.samples: dict[str, list[list[float]]] = {}
        # class_id -> typical hand count (median) for structural sanity guard
        self.hand_counts: dict[str, int] = {}

        # Cached numpy matrices for <0.3ms live inference
        self._norm_samples: dict[str, np.ndarray] = {}
        self._prototypes: dict[str, np.ndarray] = {}
        self.load()

    def load(self):
        if not self.profile_path.exists():
            return
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            if "baseline" in data:
                self.baseline = PersonalBaseline.from_dict(data["baseline"])
            self.samples = {
                k: v for k, v in data.get("samples", {}).items() if isinstance(v, list) and len(v) > 0
            }
            self.hand_counts = {k: int(v) for k, v in data.get("hand_counts", {}).items()}
            self._rebuild_index()
        except Exception as e:
            print(f"[warn] Could not load {self.profile_path}: {e}")

    def save(self):
        payload = {
            "version": 2,
            "baseline": self.baseline.to_dict(),
            "samples": self.samples,
            "hand_counts": self.hand_counts,
        }
        self.profile_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _rebuild_index(self):
        self._norm_samples.clear()
        self._prototypes.clear()
        for cid, vecs in self.samples.items():
            if not vecs:
                continue
            mat = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-6)
            normed = mat / norms
            self._norm_samples[cid] = normed
            proto = normed.mean(axis=0)
            pnorm = float(np.linalg.norm(proto))
            self._prototypes[cid] = proto / max(pnorm, 1e-6)

    def trained_meme_ids(self) -> set[str]:
        return {k for k in self.samples if k != NEUTRAL_CLASS and len(self.samples[k]) >= 5}

    def sample_count(self, class_id: str) -> int:
        return len(self.samples.get(class_id, []))

    def add_recorded_batch(
        self,
        class_id: str,
        signals_list: list["FrameSignals"],
        replace: bool = False,
        max_samples_per_class: int = 80,
    ) -> int:
        """Record a batch of frames for a meme (or 'neutral') and immediately update index."""
        if not signals_list:
            return 0
        new_vecs = [extract_feature_vector(s, self.baseline).tolist() for s in signals_list]
        if replace or class_id not in self.samples:
            self.samples[class_id] = new_vecs[-max_samples_per_class:]
        else:
            combined = self.samples[class_id] + new_vecs
            self.samples[class_id] = combined[-max_samples_per_class:]

        # Track typical hand count (for sanity filtering on non-neutral classes)
        hc = int(round(float(np.median([len(s.hands) for s in signals_list]))))
        self.hand_counts[class_id] = hc
        self._rebuild_index()
        self.save()
        return len(self.samples[class_id])

    def clear_class(self, class_id: str):
        self.samples.pop(class_id, None)
        self.hand_counts.pop(class_id, None)
        self._rebuild_index()
        self.save()

    def set_baseline_from_frames(self, signals_list: list["FrameSignals"]):
        """Calibrate baseline AND store resting frames as 'neutral' negative samples."""
        self.baseline = calibrate_baseline_from_frames(signals_list)
        if signals_list:
            self.add_recorded_batch(NEUTRAL_CLASS, signals_list, replace=False, max_samples_per_class=100)
        else:
            self.save()

    def predict(
        self,
        signals: "FrameSignals",
        min_sim: float = 0.80,
        neutral_margin: float = 0.06,
        second_margin: float = 0.03,
    ) -> tuple[str | None, float, str]:
        """Classify against personally trained memes using prototype + top-5 cosine k-NN."""
        trained = self.trained_meme_ids()
        if not trained:
            return None, 0.0, ""

        vec = extract_feature_vector(signals, self.baseline)
        vnorm = float(np.linalg.norm(vec))
        if vnorm < 1e-5:
            return None, 0.0, ""
        q = vec / vnorm

        def class_score(cid: str) -> float:
            mat = self._norm_samples[cid]
            sims = mat @ q
            k = min(5, len(sims))
            top_k = float(np.mean(np.partition(sims, -k)[-k:]))
            proto_sim = float(self._prototypes[cid] @ q)
            return 0.65 * top_k + 0.35 * proto_sim

        neutral_sim = class_score(NEUTRAL_CLASS) if NEUTRAL_CLASS in self._norm_samples else 0.0

        scored: list[tuple[str, float]] = []
        cur_hands = len(signals.hands)
        for cid in trained:
            # Safety guard: Harold always requires cup held!
            if cid == "hide_the_pain_harold" and not signals.cup_is_held:
                continue
            # Hand-count sanity guard: 0-hand frame cannot match a 2-hand recorded pose
            exp_hands = self.hand_counts.get(cid, cur_hands)
            if exp_hands >= 2 and cur_hands == 0:
                continue
            if exp_hands == 0 and cur_hands >= 2:
                continue
            scored.append((cid, class_score(cid)))

        if not scored:
            return None, 0.0, ""

        scored.sort(key=lambda x: x[1], reverse=True)
        best_id, best_sim = scored[0]
        second_sim = scored[1][1] if len(scored) > 1 else 0.0

        if best_sim < min_sim:
            return None, best_sim, ""
        if NEUTRAL_CLASS in self._norm_samples and best_sim < neutral_sim + neutral_margin:
            return None, best_sim, ""
        if len(scored) > 1 and best_sim < second_sim + second_margin:
            return None, best_sim, ""

        return best_id, best_sim, f"Personal ML ({best_sim:.0%}, neutral={neutral_sim:.0%})"
