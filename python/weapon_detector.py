"""
Weapon detector using YOLOv8.

Loads a YOLOv8 model (default: ultralytics yolov8n.pt which has knife class via COCO)
and emits structured detections for weapons and persons. For production use you would
fine-tune YOLOv8 on a weapons dataset such as the Sohas, Mock-Attack, or KNIVES-V1 sets.

Usage:
    from weapon_detector import WeaponDetector
    det = WeaponDetector(weights="yolov8n.pt")
    for event in det.stream("rtsp://camera.local/stream"):
        print(event)
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Iterator

import cv2
import numpy as np
from ultralytics import YOLO


WEAPON_CLASSES = {"knife", "scissors", "baseball bat", "gun", "pistol", "rifle"}
PERSON_CLASS = "person"


@dataclass
class Detection:
    cls: str
    score: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    ts: float


class WeaponDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.4, iou: float = 0.45, device: str = "auto") -> None:
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.names: dict[int, str] = self.model.names

    def detect_frame(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(frame, conf=self.conf, iou=self.iou, device=self.device, verbose=False)[0]
        now = time.time()
        out: list[Detection] = []
        for box in results.boxes:
            cls_idx = int(box.cls.item())
            name = self.names.get(cls_idx, str(cls_idx))
            if name not in WEAPON_CLASSES and name != PERSON_CLASS:
                continue
            score = float(box.conf.item())
            xyxy = tuple(int(v) for v in box.xyxy[0].tolist())
            out.append(Detection(cls=name, score=score, box=xyxy, ts=now))
        return out

    def stream(self, source: str | int = 0) -> Iterator[tuple[np.ndarray, list[Detection]]]:
        """Yield (frame, detections) tuples from a webcam index, file path, or RTSP/HTTP URL."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source!r}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                detections = self.detect_frame(frame)
                yield frame, detections
        finally:
            cap.release()

    @staticmethod
    def annotate(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
        out = frame.copy()
        for d in detections:
            x1, y1, x2, y2 = d.box
            colour = (0, 0, 255) if d.cls in WEAPON_CLASSES else (255, 140, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
            label = f"{d.cls} {d.score:.2f}"
            cv2.putText(out, label, (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Weapon detector reference (YOLOv8)")
    p.add_argument("--source", default=0, help="webcam index, file path, or RTSP URL")
    p.add_argument("--weights", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.4)
    args = p.parse_args()

    detector = WeaponDetector(weights=args.weights, conf=args.conf)
    src = int(args.source) if str(args.source).isdigit() else args.source
    for frame, dets in detector.stream(src):
        weapons = [d for d in dets if d.cls in WEAPON_CLASSES]
        if weapons:
            for d in weapons:
                print(f"[{d.ts:.3f}] WEAPON {d.cls} ({d.score:.2f}) at {d.box}")
        cv2.imshow("weapon-detector", WeaponDetector.annotate(frame, dets))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
