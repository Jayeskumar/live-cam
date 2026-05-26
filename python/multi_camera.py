"""
Multi-camera orchestrator.

Spawns one worker process per camera source, each running the full detection
pipeline (weapon + violence + face) independently. Events are pushed onto a
shared queue and aggregated/dispatched from the main process.

Sources can be webcam indexes, RTSP URLs, or HTTP MJPEG streams. CCTV decks
typically expose an RTSP endpoint per channel — list those URLs in cameras.yml.

Usage:
    python multi_camera.py --config cameras.yml --watchlist ./criminals
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import yaml  # type: ignore  # pip install pyyaml if missing

from weapon_detector import WeaponDetector, WEAPON_CLASSES
from violence_detector import ViolenceDetector
from face_matcher import FaceMatcher
from alert_dispatcher import AlertDispatcher


@dataclass
class CameraConfig:
    name: str
    source: str | int
    threshold_violence: float = 0.65
    threshold_face: float = 0.55
    threshold_weapon: float = 0.4
    display: bool = False


@dataclass
class Event:
    camera: str
    kind: str            # 'weapon' | 'violence' | 'watchlist'
    score: float
    detail: str
    ts: float
    box: tuple[int, int, int, int] | None = None
    subject: str | None = None


def camera_worker(cfg: CameraConfig, watchlist_dir: str | None, out_q: mp.Queue, stop_evt: mp.Event) -> None:
    """Detection pipeline for a single camera. Runs in its own process."""
    print(f"[{cfg.name}] starting on {cfg.source!r}")
    weapon = WeaponDetector(conf=cfg.threshold_weapon)
    violence = ViolenceDetector(window=16, use_model=False)
    matcher: FaceMatcher | None = None
    if watchlist_dir:
        matcher = FaceMatcher.from_directory(watchlist_dir, threshold=cfg.threshold_face)

    src = int(cfg.source) if str(cfg.source).isdigit() else cfg.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        out_q.put(Event(camera=cfg.name, kind="error", score=0.0, detail=f"failed to open {cfg.source}", ts=time.time()))
        return

    frame_idx = 0
    try:
        while not stop_evt.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            now = time.time()

            for d in weapon.detect_frame(frame):
                if d.cls in WEAPON_CLASSES:
                    out_q.put(Event(camera=cfg.name, kind="weapon", score=d.score,
                                    detail=d.cls, ts=now, box=d.box))

            score = violence.score_frame(frame)
            if score.score > cfg.threshold_violence:
                out_q.put(Event(camera=cfg.name, kind="violence", score=score.score,
                                detail=json.dumps(score.components), ts=now))

            if matcher and frame_idx % 5 == 0:
                for hit in matcher.match_frame(frame):
                    t, r, b, l = hit.box
                    out_q.put(Event(camera=cfg.name, kind="watchlist", score=1.0 - hit.distance,
                                    detail=f"dist={hit.distance:.3f}", ts=now,
                                    box=(l, t, r, b), subject=hit.name))

            if cfg.display:
                cv2.imshow(cfg.name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop_evt.set()
            frame_idx += 1
    finally:
        cap.release()
        if cfg.display:
            cv2.destroyWindow(cfg.name)
        print(f"[{cfg.name}] stopped")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="YAML file describing cameras")
    p.add_argument("--watchlist", default=None, help="directory of subject folders")
    p.add_argument("--display", action="store_true", help="show each camera window")
    args = p.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text())
    cameras = [CameraConfig(display=args.display, **c) for c in raw.get("cameras", [])]
    if not cameras:
        raise SystemExit("No cameras in config")

    ctx = mp.get_context("spawn")
    out_q: mp.Queue = ctx.Queue()
    stop_evt = ctx.Event()
    procs: list[mp.Process] = []
    for cfg in cameras:
        proc = ctx.Process(target=camera_worker, args=(cfg, args.watchlist, out_q, stop_evt), daemon=True)
        proc.start()
        procs.append(proc)

    dispatcher = AlertDispatcher.from_env()
    signal.signal(signal.SIGINT, lambda *_: stop_evt.set())

    try:
        while not stop_evt.is_set():
            try:
                evt: Event = out_q.get(timeout=0.5)
            except queue.Empty:
                continue
            print(f"[{evt.camera}] {evt.kind.upper()} score={evt.score:.2f} {evt.detail}")
            dispatcher.dispatch(asdict(evt))
    finally:
        stop_evt.set()
        for p_ in procs:
            p_.join(timeout=3)


if __name__ == "__main__":
    main()
