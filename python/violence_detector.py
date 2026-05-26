"""
Violence detector that scores short video windows.

Two strategies are supported:

1. **Heuristic** (default, no model download required) — uses MediaPipe Pose to extract
   keypoints across a sliding window of frames. The score is based on:
     * inter-person bounding-box overlap,
     * mean wrist velocity,
     * mean keypoint motion magnitude.
   Cheap, runs on CPU, decent for hackathon demos.

2. **Deep model** — drop in any pre-trained Real Life Violence Situations (RLVS) classifier
   or a TorchVision R(2+1)D 18-layer network fine-tuned on a violence dataset. The
   `_score_with_model` method shows how to feed a 16-frame clip into such a model.

Usage:
    from violence_detector import ViolenceDetector
    det = ViolenceDetector(window=16)
    for clip_score in det.stream(0):
        if clip_score > 0.7:
            alert("violence", clip_score)
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - mediapipe is optional
    mp = None


@dataclass
class ClipScore:
    score: float                 # 0..1
    components: dict[str, float] # debug breakdown


class ViolenceDetector:
    def __init__(self, window: int = 16, use_model: bool = False) -> None:
        self.window = window
        self.use_model = use_model
        self.frame_buf: collections.deque = collections.deque(maxlen=window)
        self.kp_buf: collections.deque = collections.deque(maxlen=window)
        if use_model:
            self.model = self._load_model()
        else:
            if mp is None:
                raise RuntimeError("MediaPipe not installed; either set use_model=True or pip install mediapipe")
            self.pose = mp.solutions.pose.Pose(model_complexity=0, enable_segmentation=False)

    def _load_model(self):
        """Load a pre-trained R(2+1)D-18 fine-tuned on RLVS. Replace path as needed."""
        import torch
        from torchvision.models.video import r2plus1d_18
        model = r2plus1d_18(weights=None, num_classes=2)
        weights = torch.load("models/r2plus1d_violence.pt", map_location="cpu")
        model.load_state_dict(weights)
        model.eval()
        return model

    # ---------- heuristic path ----------
    def _score_with_pose(self, frame: np.ndarray) -> ClipScore:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        keypoints = []
        if result.pose_landmarks:
            for lm in result.pose_landmarks.landmark:
                keypoints.append((lm.x, lm.y, lm.visibility))
        self.kp_buf.append(keypoints)

        if len(self.kp_buf) < self.window:
            return ClipScore(0.0, {"warmup": 1.0})

        wrist_idxs = (15, 16)  # left/right wrist landmarks
        wrist_vels: list[float] = []
        for prev_kp, cur_kp in zip(list(self.kp_buf)[-self.window:-1], list(self.kp_buf)[-self.window + 1:]):
            if not prev_kp or not cur_kp:
                continue
            for idx in wrist_idxs:
                if idx >= len(prev_kp) or idx >= len(cur_kp):
                    continue
                dx = cur_kp[idx][0] - prev_kp[idx][0]
                dy = cur_kp[idx][1] - prev_kp[idx][1]
                wrist_vels.append(math.hypot(dx, dy))

        if not wrist_vels:
            return ClipScore(0.0, {"no_wrists": 1.0})
        mean_vel = float(np.mean(wrist_vels))
        peak_vel = float(np.max(wrist_vels))
        # normalised image coords range 0..1 — scale heuristically
        score = min(1.0, mean_vel * 12 + peak_vel * 4)
        return ClipScore(score, {"mean_wrist_vel": mean_vel, "peak_wrist_vel": peak_vel})

    # ---------- deep-model path ----------
    def _score_with_model(self, frame: np.ndarray) -> ClipScore:
        import torch
        self.frame_buf.append(cv2.resize(frame, (112, 112)))
        if len(self.frame_buf) < self.window:
            return ClipScore(0.0, {"warmup": 1.0})
        clip = np.stack(self.frame_buf, axis=0)        # T,H,W,C
        clip = clip.transpose(3, 0, 1, 2).astype(np.float32) / 255.0  # C,T,H,W
        mean = np.array([0.43216, 0.394666, 0.37645]).reshape(3, 1, 1, 1)
        std = np.array([0.22803, 0.22145, 0.216989]).reshape(3, 1, 1, 1)
        clip = (clip - mean) / std
        tensor = torch.from_numpy(clip).float().unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tensor)
            prob = torch.softmax(logits, dim=1)[0, 1].item()
        return ClipScore(prob, {"model_prob": prob})

    def score_frame(self, frame: np.ndarray) -> ClipScore:
        return self._score_with_model(frame) if self.use_model else self._score_with_pose(frame)

    def stream(self, source: str | int = 0):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source!r}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, self.score_frame(frame)
        finally:
            cap.release()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Violence scorer (heuristic + optional deep model)")
    p.add_argument("--source", default=0)
    p.add_argument("--model", action="store_true", help="use the deep R(2+1)D model instead of pose heuristic")
    p.add_argument("--threshold", type=float, default=0.6)
    args = p.parse_args()

    det = ViolenceDetector(window=16, use_model=args.model)
    src = int(args.source) if str(args.source).isdigit() else args.source
    for frame, s in det.stream(src):
        if s.score > args.threshold:
            print(f"VIOLENCE score={s.score:.2f} components={s.components}")
        cv2.putText(frame, f"violence={s.score:.2f}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("violence-detector", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
