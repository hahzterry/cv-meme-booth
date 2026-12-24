"""Personal Baseline Auto-Calibrator and Few-Shot Pose + Facial Expression Classifier (V3).

Combines:
- Calibrated MediaPipe Blendshapes + Hands + Pose + YOLO Cup structured features
- Option 1: EmotiEffLib (8 AffectNet emotions + Valence/Arousal)
- Option 2: LibreFace 2.0 (12 FACS AU presence + 12 AU intensities + 512-dim ResNet-18 AU embedding)

Persists cleanly into `personal_profile.json` (backwards-compatible with v2 profiles).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from meme_filter.face_expression import AU_INTENSITY_IDS, AU_PRESENCE_IDS, EMOTION_NAMES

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

FACE_MEME_IDS: frozenset[str] = frozenset(
    {
        "the_rock_eyebrow",
        "monkey_puppet",
        "surprised_pikachu",
        "speed_trying_not_to_laugh",
        "megamind_no_bitches",
        "chill_guy",
    }
)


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
    iris_gaze_x: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    face_height: float = 0.30
    au12_pre: float = 0.10
    au1_pre: float = 0.08
    au4_pre: float = 0.10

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

    fxs = [s.face_expr for s in signals_list if s.face_expr is not None and s.face_expr.has_au]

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
        iris_gaze_x=med([getattr(f, "iris_gaze_x", 0.0) for f in faces], 0.0),
        yaw_deg=med([f.yaw_deg for f in faces], 0.0),
        pitch_deg=med([f.pitch_deg for f in faces], 0.0),
        face_height=max(0.12, med([f.height for f in faces], 0.30)),
        au12_pre=med([fx.au_presence.get(12, 0.10) for fx in fxs], 0.10),
        au1_pre=med([fx.au_presence.get(1, 0.08) for fx in fxs], 0.08),
        au4_pre=med([fx.au_presence.get(4, 0.10) for fx in fxs], 0.10),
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
        d_temple = (
            np.clip(
                min(_dist2d(hand.index_tip, face.left_temple), _dist2d(hand.index_tip, face.right_temple))
                / max(fw, 0.05),
                0.0,
                3.0,
            )
            / 3.0
        )
        d_chin = np.clip(_dist2d(hand.index_tip, face.chin) / max(fw, 0.05), 0.0, 3.0) / 3.0
    else:
        d_mouth, d_temple, d_chin = 1.0, 1.0, 1.0

    flags = [
        1.5,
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

    ml_scores = [hand.ml_gesture_scores.get(g, 0.0) * 1.4 for g in GESTURE_NAMES]

    ps = max(hand.palm_size, 0.025)
    px, py = hand.palm_center
    tips = []
    for lm_idx in (4, 8, 12, 20):
        lx, ly = hand.landmarks[lm_idx][0], hand.landmarks[lm_idx][1]
        tips.append(float(np.clip((lx - px) / ps, -2.5, 2.5) * 0.4))
        tips.append(float(np.clip((ly - py) / ps, -2.5, 2.5) * 0.4))
    tips.append(1.0 if hand.is_open_palm else 0.0)
    return flags + ml_scores + tips


def extract_feature_vector(signals: "FrameSignals", baseline: PersonalBaseline) -> np.ndarray:
    """Build a normalized 137-dim structured feature vector:
    Face BS (29) + Hands (62) + Pose (8) + Cup/Motion (4) + EmotiEffLib (10) + LibreFace AU (24).
    """
    face = signals.face
    bs = face.blendshapes if face else {}

    # 1. Face blendshapes (22) + calibrated deltas + iris gaze (7) = 29 dims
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
        iris_delta = float(np.clip((getattr(face, "iris_gaze_x", 0.0) - baseline.iris_gaze_x) * 2.5, -1.8, 1.8))
    else:
        brow_asym = zoom_delta = yaw_delta = pitch_delta = eyes_shut_t = jaw_delta = iris_delta = 0.0

    face_block = bs_vec + [brow_asym, zoom_delta, yaw_delta, pitch_delta, eyes_shut_t, jaw_delta, iris_delta]

    # 2. Hands (left slot + right slot = 58 dims + 4 relational dims = 62 dims)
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
            1.6,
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

    # 5. Option 1 (EmotiEffLib 10 dims) + Option 2 (LibreFace FACS AU 24 dims) = 34 dims
    fx = getattr(signals, "face_expr", None)
    if fx is not None and fx.has_emotion:
        emo_block = [float(fx.emotions.get(e, 0.0)) * 0.9 for e in EMOTION_NAMES] + [
            float(np.clip(fx.valence, -1.0, 1.0)) * 0.5,
            float(np.clip(fx.arousal, -1.0, 1.0)) * 0.5,
        ]
    else:
        emo_block = [0.0] * 10

    if fx is not None and fx.has_au:
        au_pre_block = [float(fx.au_presence.get(au, 0.0)) * 0.85 for au in AU_PRESENCE_IDS]
        au_int_block = [float(fx.au_intensity.get(au, 0.0) / 5.0) * 1.1 for au in AU_INTENSITY_IDS]
        au_block = au_pre_block + au_int_block
    else:
        au_block = [0.0] * 24

    vec = np.asarray(
        face_block + hand_block + rel2 + pose_block + obj_block + emo_block + au_block,
        dtype=np.float32,
    )
    return vec


class PersonalMemeClassifier:
    """Few-shot personal pose + dual-embedding facial expression classifier persisted in personal_profile.json."""

    def __init__(self, profile_path: Path | str | None = None):
        self.profile_path = (
            Path(profile_path)
            if profile_path is not None
            else Path(__file__).resolve().parent.parent / "personal_profile.json"
        )
        self.baseline = PersonalBaseline()
        # class_id -> list of structured feature vectors
        self.samples: dict[str, list[list[float]]] = {}
        # class_id -> list of 512-dim LibreFace ResNet-18 AU appearance embeddings (for 0-hand face expressions!)
        self.au_embeddings: dict[str, list[list[float]]] = {}
        # class_id -> typical hand count (median) for structural sanity guard
        self.hand_counts: dict[str, int] = {}

        # Cached numpy matrices for <0.4ms live inference
        self._norm_samples: dict[str, np.ndarray] = {}
        self._prototypes: dict[str, np.ndarray] = {}
        self._au_norm_samples: dict[str, np.ndarray] = {}
        self._au_prototypes: dict[str, np.ndarray] = {}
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
            self.au_embeddings = {
                k: v for k, v in data.get("au_embeddings", {}).items() if isinstance(v, list) and len(v) > 0
            }
            self.hand_counts = {k: int(v) for k, v in data.get("hand_counts", {}).items()}
            self._rebuild_index()
        except Exception as e:
            print(f"[warn] Could not load {self.profile_path}: {e}")

    def save(self):
        payload = {
            "version": 3,
            "baseline": self.baseline.to_dict(),
            "samples": self.samples,
            "au_embeddings": self.au_embeddings,
            "hand_counts": self.hand_counts,
        }
        self.profile_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _rebuild_index(self):
        self._norm_samples.clear()
        self._prototypes.clear()
        self._au_norm_samples.clear()
        self._au_prototypes.clear()

        for cid, vecs in self.samples.items():
            if not vecs:
                continue
            # Keep consistent vector length within a class (handles v2->v3 seamless migration)
            target_dim = len(vecs[-1])
            aligned = [v for v in vecs if len(v) == target_dim]
            if not aligned:
                continue
            mat = np.asarray(aligned, dtype=np.float32)
            norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
            normed = mat / norms
            self._norm_samples[cid] = normed
            proto = normed.mean(axis=0)
            self._prototypes[cid] = proto / max(float(np.linalg.norm(proto)), 1e-6)

        for cid, embs in self.au_embeddings.items():
            if not embs:
                continue
            mat = np.asarray(embs, dtype=np.float32)
            if mat.ndim != 2 or mat.shape[1] != 512:
                continue
            norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
            normed = mat / norms
            self._au_norm_samples[cid] = normed
            proto = normed.mean(axis=0)
            self._au_prototypes[cid] = proto / max(float(np.linalg.norm(proto)), 1e-6)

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
        """Record a batch of frames for a meme (or 'neutral') including LibreFace 512-dim AU embeddings."""
        if not signals_list:
            return 0
        new_vecs = [extract_feature_vector(s, self.baseline).tolist() for s in signals_list]
        cur_dim = len(new_vecs[0])
        existing = [v for v in self.samples.get(class_id, []) if len(v) == cur_dim]
        if replace or not existing:
            self.samples[class_id] = new_vecs[-max_samples_per_class:]
        else:
            self.samples[class_id] = (existing + new_vecs)[-max_samples_per_class:]

        # Store compact subset (up to 30 frames) of 512-dim LibreFace AU embeddings for face-expression matching
        new_au = [
            np.round(s.face_expr.au_embedding, 4).tolist()
            for s in signals_list
            if getattr(s, "face_expr", None) is not None and s.face_expr.au_embedding is not None
        ]
        if new_au:
            if replace or class_id not in self.au_embeddings:
                self.au_embeddings[class_id] = new_au[-30:]
            else:
                self.au_embeddings[class_id] = (self.au_embeddings[class_id] + new_au)[-30:]

        hc = int(round(float(np.median([len(s.hands) for s in signals_list]))))
        self.hand_counts[class_id] = hc
        self._rebuild_index()
        self.save()
        return len(self.samples[class_id])

    def clear_class(self, class_id: str):
        self.samples.pop(class_id, None)
        self.au_embeddings.pop(class_id, None)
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
        face_expressions_enabled: bool = True,
    ) -> tuple[str | None, float, str]:
        """Classify against personally trained memes using structured cosine k-NN + LibreFace 512-dim AU fusion."""
        trained = self.trained_meme_ids()
        if not trained:
            return None, 0.0, ""

        vec = extract_feature_vector(signals, self.baseline)
        vnorm = float(np.linalg.norm(vec))
        if vnorm < 1e-5:
            return None, 0.0, ""
        q = vec / vnorm
        q_dim = len(q)

        fx = getattr(signals, "face_expr", None)
        q_au = fx.au_embedding if (fx is not None and fx.au_embedding is not None) else None

        def struct_score(cid: str) -> float:
            mat = self._norm_samples.get(cid)
            if mat is None:
                return 0.0
            # Backwards-compatible slice if an old v2 (102-dim) sample coexists with v3 (137-dim)
            if mat.shape[1] != q_dim:
                d = min(mat.shape[1], q_dim)
                q_sub = vec[:d]
                qn = float(np.linalg.norm(q_sub))
                if qn < 1e-5:
                    return 0.0
                q_sub = q_sub / qn
                m_sub = mat[:, :d]
                m_sub = m_sub / np.maximum(np.linalg.norm(m_sub, axis=1, keepdims=True), 1e-6)
                sims = m_sub @ q_sub
                k = min(5, len(sims))
                return float(np.mean(np.partition(sims, -k)[-k:]))
            sims = mat @ q
            k = min(5, len(sims))
            top_k = float(np.mean(np.partition(sims, -k)[-k:]))
            proto_sim = float(self._prototypes[cid] @ q)
            return 0.65 * top_k + 0.35 * proto_sim

        def au_emb_score(cid: str) -> float | None:
            if q_au is None or cid not in self._au_norm_samples:
                return None
            mat = self._au_norm_samples[cid]
            sims = mat @ q_au
            k = min(5, len(sims))
            top_k = float(np.mean(np.partition(sims, -k)[-k:]))
            proto_sim = float(self._au_prototypes[cid] @ q_au)
            return 0.60 * top_k + 0.40 * proto_sim

        cur_hands = len(signals.hands)
        neutral_struct = struct_score(NEUTRAL_CLASS) if NEUTRAL_CLASS in self._norm_samples else 0.0
        neutral_au = au_emb_score(NEUTRAL_CLASS)

        scored: list[tuple[str, float, float]] = []
        for cid in trained:
            if not face_expressions_enabled and cid in FACE_MEME_IDS:
                continue
            if cid in FACE_MEME_IDS and getattr(signals, "is_talking", False):
                continue
            if cid == "hide_the_pain_harold" and not signals.cup_is_held:
                continue
            exp_hands = self.hand_counts.get(cid, cur_hands)
            if exp_hands >= 2 and cur_hands == 0:
                continue
            if exp_hands == 0 and cur_hands >= 2:
                continue

            s_struct = struct_score(cid)
            s_au = au_emb_score(cid) if (exp_hands == 0 and cur_hands == 0) else None
            if s_au is not None:
                fused = 0.55 * s_struct + 0.45 * s_au
                n_ref = (0.55 * neutral_struct + 0.45 * neutral_au) if neutral_au is not None else neutral_struct
            else:
                fused = s_struct
                n_ref = neutral_struct
            scored.append((cid, fused, n_ref))

        if not scored:
            return None, 0.0, ""

        scored.sort(key=lambda x: x[1], reverse=True)
        best_id, best_sim, best_neutral = scored[0]
        second_sim = scored[1][1] if len(scored) > 1 else 0.0

        if best_sim < min_sim:
            return None, best_sim, ""
        if NEUTRAL_CLASS in self._norm_samples and best_sim < best_neutral + neutral_margin:
            return None, best_sim, ""
        if len(scored) > 1 and best_sim < second_sim + second_margin:
            return None, best_sim, ""

        return best_id, best_sim, f"Personal ML ({best_sim:.0%}, neutral={best_neutral:.0%})"
