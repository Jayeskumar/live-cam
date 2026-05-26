"""
Criminal-database face matcher.

Builds a 128-d encoding for every reference image under a directory tree where
folder names are subject identifiers, then matches every face it sees in a video
stream against that database using Euclidean distance.

Directory convention:
    criminals/
        john_smith/
            mugshot_2019.jpg
            cctv_2020.png
        jane_doe/
            arrest.jpg

Usage:
    from face_matcher import FaceMatcher
    fm = FaceMatcher.from_directory("./criminals")
    for frame, hits in fm.stream(0):
        for hit in hits:
            print(f"MATCH {hit.name} dist={hit.distance:.3f}")
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import face_recognition
import numpy as np


@dataclass
class Match:
    name: str
    distance: float
    box: tuple[int, int, int, int]  # top, right, bottom, left (face_recognition convention)
    ts: float


class FaceMatcher:
    def __init__(self, encodings: dict[str, list[np.ndarray]], threshold: float = 0.55) -> None:
        self.encodings = encodings
        self.threshold = threshold
        self._flat_names: list[str] = []
        self._flat_vecs: list[np.ndarray] = []
        for name, vecs in encodings.items():
            for v in vecs:
                self._flat_names.append(name)
                self._flat_vecs.append(v)
        self._matrix = np.stack(self._flat_vecs) if self._flat_vecs else np.zeros((0, 128))

    @classmethod
    def from_directory(cls, root: str | Path, threshold: float = 0.55) -> "FaceMatcher":
        encodings: dict[str, list[np.ndarray]] = {}
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(root)
        for subject_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            vecs: list[np.ndarray] = []
            for img_path in sorted(subject_dir.glob("*")):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue
                image = face_recognition.load_image_file(str(img_path))
                encs = face_recognition.face_encodings(image)
                if not encs:
                    print(f"WARN: no face found in {img_path}")
                    continue
                vecs.append(encs[0])
            if vecs:
                encodings[subject_dir.name] = vecs
                print(f"loaded subject={subject_dir.name} refs={len(vecs)}")
        return cls(encodings, threshold=threshold)

    def match_frame(self, frame: np.ndarray, downscale: float = 0.5) -> list[Match]:
        if self._matrix.shape[0] == 0:
            return []
        small = cv2.resize(frame, (0, 0), fx=downscale, fy=downscale) if downscale != 1.0 else frame
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        if not boxes:
            return []
        encs = face_recognition.face_encodings(rgb, known_face_locations=boxes)
        now = time.time()
        out: list[Match] = []
        for box, enc in zip(boxes, encs):
            distances = np.linalg.norm(self._matrix - enc, axis=1)
            j = int(distances.argmin())
            dist = float(distances[j])
            if dist < self.threshold:
                t, r, b, l = box
                if downscale != 1.0:
                    inv = 1.0 / downscale
                    t, r, b, l = int(t * inv), int(r * inv), int(b * inv), int(l * inv)
                out.append(Match(name=self._flat_names[j], distance=dist, box=(t, r, b, l), ts=now))
        return out

    def stream(self, source: str | int = 0, every: int = 5):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source!r}")
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                hits = self.match_frame(frame) if i % every == 0 else []
                yield frame, hits
                i += 1
        finally:
            cap.release()

    @staticmethod
    def annotate(frame: np.ndarray, hits: list[Match]) -> np.ndarray:
        out = frame.copy()
        for h in hits:
            t, r, b, l = h.box
            cv2.rectangle(out, (l, t), (r, b), (181, 87, 255), 2)
            label = f"{h.name} d={h.distance:.2f}"
            cv2.putText(out, label, (l, max(0, t - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (181, 87, 255), 2)
        return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Criminal face matcher")
    p.add_argument("--db", required=True, help="directory of subject folders")
    p.add_argument("--source", default=0)
    p.add_argument("--threshold", type=float, default=0.55)
    args = p.parse_args()

    fm = FaceMatcher.from_directory(args.db, threshold=args.threshold)
    src = int(args.source) if str(args.source).isdigit() else args.source
    for frame, hits in fm.stream(src):
        for h in hits:
            print(f"[{h.ts:.3f}] MATCH {h.name} dist={h.distance:.3f}")
        cv2.imshow("face-matcher", FaceMatcher.annotate(frame, hits))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
