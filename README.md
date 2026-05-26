# SentryEye

**Multi-camera real-time threat & criminal-detection console.**

Hackathon-ready system that runs entirely in a browser (hostable on GitHub Pages) **and** ships with a parallel Python reference stack for production deployments.

> **Live demo:** https://jayeskumar.github.io/live-cam/

---

## What it detects

| Module | Description |
| --- | --- |
| **Weapon** | Knife / scissors / baseball bat / firearm (with fine-tune) |
| **Fight** | Two persons in close contact with high inter-frame motion |
| **Punch** | High wrist velocity + arm extension (pose-based) |
| **Watchlist face match** | Live face matched against an in-browser criminal database |
| **Loitering** | Person dwelling in a tight area for too long |
| **Restricted zone breach** | Person crossing a user-drawn polygon |
| **Crowd** | More than N persons in view |
| **Running** | Person bbox center velocity above threshold |

Each detection produces a banner + sound + OS notification + auto-downloaded snapshot + log entry. Cooldowns prevent flooding.

## Quick start (browser)

```bash
# clone & serve any static file server (the demo is pure HTML/JS)
python3 -m http.server 8000
# then open http://localhost:8000
```

Or just visit the live URL above.

1. Click **+ Add camera** (defaults to one tile open). Choose **Webcam** or **Upload video file**.
2. Hit **Start all** to load models and begin detection.
3. Add suspect photos under **Watchlist** (use multi-select to add several reference photos per person), then tick the **Face** detection module.
4. Click **Draw zone** on a tile to outline a forbidden polygon — click points, double-click to finish.
5. Watch alerts pour into the right-hand event log. Use **Download .txt** for the full incident report.

All inference runs locally — *no frames are sent to a server.* The watchlist database lives only in the current browser tab.

## Python reference stack (production)

The browser stack is convenient for demos, but for real CCTV you want a box near the cameras. The `python/` directory mirrors every browser module with a production-grade equivalent:

```
python/
├── weapon_detector.py        YOLOv8-based weapon / person detection
├── violence_detector.py      Pose heuristic OR R(2+1)D-18 deep classifier
├── face_matcher.py           face_recognition / dlib 128-d matching against a directory of subjects
├── multi_camera.py           multiprocessing orchestrator — one process per camera
├── alert_dispatcher.py       stdout · file · webhook · Twilio SMS · SMTP email
├── cameras.example.yml       sample multi-camera config (webcam, RTSP, MJPEG)
└── requirements.txt
```

Run the multi-camera orchestrator:

```bash
pip install -r python/requirements.txt
python python/multi_camera.py --config python/cameras.example.yml --watchlist ./criminals
```

Configure external alert sinks via environment variables (or a `.env` file):

```
WEBHOOK_URL=https://hooks.slack.com/services/...
TWILIO_SID=...
TWILIO_TOKEN=...
TWILIO_FROM=+1...
TWILIO_TO=+1...
SMTP_HOST=smtp.gmail.com
SMTP_USER=alerts@yourdomain.com
SMTP_PASS=...
ALERT_TO=ops@yourdomain.com
```

## Architecture writeup

The `notebooks/explanation.ipynb` notebook walks through everything: detector internals, model choices, tracking, the alert pipeline, performance notes, and the future-work roadmap. Open it in JupyterLab or render it directly on GitHub.

## Multiple cameras

* **Browser:** click **+ Add camera** as many times as needed. Each tile owns its own detection state; models are shared. 4 tiles is comfortable on an M1 laptop.
* **Python:** list every camera (webcam index, RTSP URL, or MJPEG URL) in `cameras.example.yml`. Each gets its own worker process.

## Tech stack

* **Object detection** — COCO-SSD (browser) / YOLOv8 (python)
* **Pose estimation** — MoveNet MultiPose Lightning (browser) / MediaPipe Pose (python)
* **Face recognition** — face-api.js (browser) / face_recognition + dlib (python)
* **UI** — vanilla HTML/CSS/JS; no build step
* **Hosting** — GitHub Pages (HTTPS so the camera & notification APIs work)

## Hosting on GitHub Pages

The repo is already configured. Push to `main`, enable Pages on `/` and the URL becomes `https://<user>.github.io/<repo>/`. First load downloads ~15 MB of model weights from jsDelivr; subsequent loads are cached.

For airgapped demos: vendor the face-api weights into `model/` and switch the `loadFromUri` calls in `assets/app.js`.

## Limitations & honesty

* COCO's `knife` class is trained on kitchen knives — fine-tune YOLOv8 on a weapon-specific dataset for any serious use.
* "Fight" and "punch" detection are **heuristics**, not trained action classifiers. A real deployment would use R(2+1)D or VideoMAE.
* Face recognition from a single mugshot is sensitive to pose & lighting. Add 2–3 references per subject for better recall.
* This is a hackathon prototype. Don't deploy it as the sole layer of a real security system.

## License

MIT. See `LICENSE`.
