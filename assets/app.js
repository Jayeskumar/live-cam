/*
 * SentryEye — multi-camera criminal-detection console
 * Runs entirely in the browser. Loads object/pose/face models from jsDelivr.
 * Each CameraTile owns its own video, overlay and per-stream detection state.
 * The global App orchestrates models, watchlist, settings and the unified event log.
 */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const FACE_CDN = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.13/model/';
  const ALERT_COOLDOWN_MS = 4000;
  const WEAPON_CLASSES = new Set(['knife', 'scissors', 'baseball bat']);
  const SUSPICIOUS_OBJECTS = new Set(['backpack', 'handbag', 'suitcase']);
  const SKELETON_PAIRS = [
    ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
    ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'],
    ['left_shoulder', 'right_shoulder'], ['left_hip', 'right_hip'],
    ['left_shoulder', 'left_hip'], ['right_shoulder', 'right_hip'],
    ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'],
    ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
  ];
  const KIND_FREQ = { weapon: 880, knife: 880, fight: 660, punch: 1000, watchlist: 540, loiter: 420, zone: 520, crowd: 720, run: 600 };

  // ---------- App ----------
  class App {
    constructor() {
      this.objModel = null;
      this.poseDetector = null;
      this.faceModelsLoaded = false;
      this.faceLoading = null;
      this.watchlist = [];
      this.tiles = new Map();
      this.tileSeq = 0;
      this.logEntries = [];
      this.lastAlertGlobal = {};
      this.audioCtx = null;
      this.settings = this.readSettings();
      this.bindUI();
    }

    bindUI() {
      const onSlider = (id, valId, fmt = (v) => v) => {
        const el = $(id), out = $(valId);
        el.addEventListener('input', () => { out.textContent = fmt(el.value); this.settings = this.readSettings(); });
      };
      onSlider('sensitivity', 'sensVal', (v) => parseFloat(v).toFixed(2));
      onSlider('motion', 'motionVal');
      onSlider('punchVel', 'punchVal');
      onSlider('faceThresh', 'faceVal', (v) => parseFloat(v).toFixed(2));
      onSlider('loiterSecs', 'loiterVal');
      onSlider('crowdThresh', 'crowdVal');
      onSlider('runVel', 'runVal');

      ['modWeapon','modFight','modPunch','modFace','modLoiter','modZone','modCrowd','modRun',
       'optBanner','optSound','optNotify','optSnap'].forEach((id) => {
        $(id).addEventListener('change', () => { this.settings = this.readSettings(); });
      });

      $('modFace').addEventListener('change', async () => {
        if ($('modFace').checked && !this.faceModelsLoaded) {
          try { await this.loadFaceModels(); }
          catch (e) {
            setStatus($('msFace'), 'fail', 'fail');
            $('modFace').checked = false;
            alert('Face models failed to load: ' + e.message);
          }
        }
      });

      $('addTile').addEventListener('click', () => this.addTile());
      $('startAll').addEventListener('click', () => this.startAll());
      $('stopAll').addEventListener('click', () => this.stopAll());

      $('watchAdd').addEventListener('click', () => this.handleWatchAdd());
      $('clearLog').addEventListener('click', () => this.clearLog());
      $('downloadLog').addEventListener('click', () => this.downloadLog());
    }

    readSettings() {
      return {
        sensitivity: parseFloat($('sensitivity').value),
        motion: parseFloat($('motion').value),
        punchVel: parseFloat($('punchVel').value),
        faceThresh: parseFloat($('faceThresh').value),
        loiterSecs: parseFloat($('loiterSecs').value),
        crowdThresh: parseFloat($('crowdThresh').value),
        runVel: parseFloat($('runVel').value),
        mods: {
          weapon: $('modWeapon').checked,
          fight: $('modFight').checked,
          punch: $('modPunch').checked,
          face: $('modFace').checked,
          loiter: $('modLoiter').checked,
          zone: $('modZone').checked,
          crowd: $('modCrowd').checked,
          run: $('modRun').checked,
        },
        notify: {
          banner: $('optBanner').checked,
          sound: $('optSound').checked,
          os: $('optNotify').checked,
          snap: $('optSnap').checked,
        },
      };
    }

    async ensureObjModel() {
      if (this.objModel) return;
      setStatus($('msObj'), 'loading…', 'pending');
      this.objModel = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
      setStatus($('msObj'), 'ready', 'ready');
    }
    async ensurePoseModel() {
      if (this.poseDetector) return;
      setStatus($('msPose'), 'loading…', 'pending');
      this.poseDetector = await poseDetection.createDetector(
        poseDetection.SupportedModels.MoveNet,
        {
          modelType: poseDetection.movenet.modelType.MULTIPOSE_LIGHTNING,
          enableTracking: true,
          trackerType: poseDetection.TrackerType.BoundingBox,
        }
      );
      setStatus($('msPose'), 'ready', 'ready');
    }
    loadFaceModels() {
      if (this.faceModelsLoaded) return Promise.resolve();
      if (this.faceLoading) return this.faceLoading;
      setStatus($('msFace'), 'loading…', 'pending');
      this.faceLoading = (async () => {
        await faceapi.nets.tinyFaceDetector.loadFromUri(FACE_CDN);
        await faceapi.nets.faceLandmark68Net.loadFromUri(FACE_CDN);
        await faceapi.nets.faceRecognitionNet.loadFromUri(FACE_CDN);
        this.faceModelsLoaded = true;
        setStatus($('msFace'), 'ready', 'ready');
      })();
      return this.faceLoading;
    }

    addTile() {
      const id = ++this.tileSeq;
      const tile = new CameraTile(id, this);
      this.tiles.set(id, tile);
      const grid = $('grid');
      grid.insertBefore(tile.el, $('addTile'));
      this.updateCamCount();
    }
    removeTile(id) {
      const tile = this.tiles.get(id);
      if (!tile) return;
      tile.stop();
      tile.el.remove();
      this.tiles.delete(id);
      this.updateCamCount();
    }
    updateCamCount() { $('msCam').textContent = this.tiles.size.toString(); }

    async startAll() {
      try {
        await this.ensureObjModel();
        await this.ensurePoseModel();
        if ($('modFace').checked) await this.loadFaceModels();
      } catch (e) { console.error(e); }
      for (const tile of this.tiles.values()) tile.start();
    }
    stopAll() { for (const tile of this.tiles.values()) tile.stop(); }

    async handleWatchAdd() {
      const name = $('watchName').value.trim();
      const files = $('watchFile').files;
      if (!name || !files || files.length === 0) { alert('Provide a name AND select at least one image.'); return; }
      const btn = $('watchAdd');
      btn.disabled = true; btn.textContent = 'Loading…';
      try {
        await this.loadFaceModels();
        let added = 0;
        for (const file of files) {
          try { await this.addWatchEntry(file, name); added++; }
          catch (e) { console.warn('skip', file.name, e); }
        }
        if (added === 0) throw new Error('No face detected in any image');
        $('watchName').value = ''; $('watchFile').value = '';
        this.logEvent('-', 'info', `Watchlist + ${added} ref(s) for "${name}"`);
        if (!$('modFace').checked) { $('modFace').checked = true; this.settings = this.readSettings(); }
      } catch (e) {
        alert('Failed: ' + e.message);
      } finally {
        btn.disabled = false; btn.textContent = 'Add';
      }
    }

    async addWatchEntry(file, name) {
      const img = await faceapi.bufferToImage(file);
      const detection = await faceapi
        .detectSingleFace(img, new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.4 }))
        .withFaceLandmarks()
        .withFaceDescriptor();
      if (!detection) throw new Error('No face found');
      const thumb = makeThumb(img, detection.detection.box);
      this.watchlist.push({ id: cryptoId(), name, descriptor: detection.descriptor, thumb });
      this.renderWatchlist();
    }

    renderWatchlist() {
      const el = $('watchList');
      if (this.watchlist.length === 0) {
        el.innerHTML = '<div class="empty">No suspects loaded.</div>';
        return;
      }
      const grouped = {};
      for (const w of this.watchlist) (grouped[w.name] = grouped[w.name] || []).push(w);
      el.innerHTML = '';
      for (const name of Object.keys(grouped)) {
        const refs = grouped[name];
        const div = document.createElement('div');
        div.className = 'watch-item';
        const img = document.createElement('img'); img.src = refs[0].thumb;
        const meta = document.createElement('div'); meta.style.flex = '1';
        const n = document.createElement('div'); n.className = 'name'; n.textContent = name;
        const m = document.createElement('div'); m.className = 'meta'; m.textContent = `${refs.length} reference${refs.length > 1 ? 's' : ''}`;
        meta.append(n, m);
        const btn = document.createElement('button'); btn.textContent = 'Remove';
        btn.onclick = () => { this.watchlist = this.watchlist.filter((w) => w.name !== name); this.renderWatchlist(); };
        div.append(img, meta, btn);
        el.appendChild(div);
      }
    }

    handleAlert(tile, key, kind, label, message) {
      const k = `${tile.id}::${key}`;
      const now = performance.now();
      if (this.lastAlertGlobal[k] && now - this.lastAlertGlobal[k] < ALERT_COOLDOWN_MS) return;
      this.lastAlertGlobal[k] = now;
      tile.alertCount++;
      tile.updateStats();
      tile.flashAlert();
      this.logEvent(tile.label(), kind, message);
      tile.showBanner(message);
      this.beep(kind);
      this.osNotify(`[${tile.label()}] ${message}`);
      if (this.settings.notify.snap) tile.saveSnapshot(label);
    }

    logEvent(cam, kind, message) {
      const ts = new Date();
      this.logEntries.push({ iso: ts.toISOString(), cam, kind, message });
      const logEl = $('log');
      if (logEl.querySelector('.empty')) logEl.innerHTML = '';
      const entry = document.createElement('div');
      entry.className = 'entry';
      entry.innerHTML =
        `<span class="ts">${ts.toLocaleTimeString()}</span>` +
        `<span class="cam">[${escapeHtml(cam)}]</span>` +
        `<span class="${kind}">${escapeHtml(message)}</span>`;
      logEl.prepend(entry);
      while (logEl.children.length > 300) logEl.removeChild(logEl.lastChild);
      $('logCount').textContent = this.logEntries.length.toString();
      console.warn(`[${ts.toISOString()}] [${cam}] ${kind.toUpperCase()}: ${message}`);
    }

    clearLog() {
      this.logEntries = [];
      $('log').innerHTML = '<div class="empty">No events yet.</div>';
      $('logCount').textContent = '0';
    }
    downloadLog() {
      const text = this.logEntries.map((e) => `[${e.iso}] [${e.cam}] ${e.kind.toUpperCase()}: ${e.message}`).join('\n');
      const blob = new Blob([text || 'No events.'], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = `sentryeye_log_${new Date().toISOString().replace(/[:.]/g, '-')}.txt`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    beep(kind) {
      if (!this.settings.notify.sound) return;
      try {
        this.audioCtx = this.audioCtx || new (window.AudioContext || window.webkitAudioContext)();
        const o = this.audioCtx.createOscillator();
        const g = this.audioCtx.createGain();
        o.type = 'square';
        o.frequency.value = KIND_FREQ[kind] || 660;
        g.gain.value = 0.1;
        o.connect(g).connect(this.audioCtx.destination);
        const t = this.audioCtx.currentTime;
        o.start(t);
        o.frequency.setValueAtTime(o.frequency.value, t);
        o.frequency.setValueAtTime(o.frequency.value * 1.35, t + 0.1);
        o.stop(t + 0.28);
      } catch (e) {}
    }
    osNotify(message) {
      if (!this.settings.notify.os) return;
      if (!('Notification' in window) || Notification.permission !== 'granted') return;
      new Notification('SentryEye alert', { body: message });
    }
  }

  // ---------- CameraTile ----------
  class CameraTile {
    constructor(id, app) {
      this.id = id;
      this.app = app;
      this.stream = null;
      this.running = false;
      this.lastFrameTime = 0;
      this.frameCount = 0;
      this.prevGray = null;
      this.poseHistory = new Map(); // id -> {wrists, centers, firstSeen}
      this.cachedFaces = [];
      this.zones = []; // [{points:[{nx,ny}]}]
      this.drawingZone = null;
      this.alertCount = 0;
      this.lastBannerTimer = null;
      this.buildDom();
    }

    label() { return this.input.value || `Cam ${this.id}`; }

    buildDom() {
      const root = document.createElement('div');
      root.className = 'tile empty';
      root.innerHTML = `
        <div class="tile-header">
          <input class="label" type="text" value="Cam ${this.id}">
          <select class="src">
            <option value="webcam">Webcam</option>
            <option value="file">Video file</option>
          </select>
          <button class="src-btn secondary">Select</button>
          <button class="x">✕</button>
        </div>
        <div class="tile-body">
          <video playsinline muted autoplay></video>
          <canvas class="overlay"></canvas>
          <div class="tile-badge"><span class="dot"></span><span class="badge-text">idle</span></div>
          <div class="tile-banner">⚠ ALERT</div>
          <div class="tile-zone-tools">
            <button class="z-draw">Draw zone</button>
            <button class="z-clear secondary">Clear zones</button>
          </div>
        </div>
        <div class="tile-stats">
          <span class="fps">—</span>
          <span class="counts">persons: 0</span>
          <span class="faces">faces: 0</span>
          <span class="alerts">alerts: 0</span>
        </div>`;
      this.el = root;
      this.input = root.querySelector('.label');
      this.srcSelect = root.querySelector('.src');
      this.srcBtn = root.querySelector('.src-btn');
      this.video = root.querySelector('video');
      this.canvas = root.querySelector('canvas.overlay');
      this.ctx = this.canvas.getContext('2d');
      this.badge = root.querySelector('.tile-badge');
      this.badgeText = root.querySelector('.badge-text');
      this.banner = root.querySelector('.tile-banner');
      this.fpsEl = root.querySelector('.fps');
      this.countsEl = root.querySelector('.counts');
      this.facesEl = root.querySelector('.faces');
      this.alertsEl = root.querySelector('.alerts');

      root.querySelector('button.x').addEventListener('click', () => this.app.removeTile(this.id));
      this.srcBtn.addEventListener('click', () => this.handleSourceSelect());
      root.querySelector('.z-draw').addEventListener('click', () => this.beginZoneDraw());
      root.querySelector('.z-clear').addEventListener('click', () => { this.zones = []; });
      this.canvas.addEventListener('click', (e) => this.onCanvasClick(e));
      this.canvas.addEventListener('dblclick', () => this.finishZoneDraw());
    }

    setBadge(text, live) { this.badgeText.textContent = text; this.badge.classList.toggle('live', !!live); }
    showBanner(msg) {
      if (!this.app.settings.notify.banner) return;
      this.banner.textContent = '⚠ ' + msg;
      this.banner.classList.add('show');
      clearTimeout(this.lastBannerTimer);
      this.lastBannerTimer = setTimeout(() => this.banner.classList.remove('show'), 2200);
    }
    flashAlert() {
      this.el.classList.remove('alert-flash');
      void this.el.offsetWidth;
      this.el.classList.add('alert-flash');
    }
    updateStats() { this.alertsEl.textContent = `alerts: ${this.alertCount}`; }

    async handleSourceSelect() {
      const kind = this.srcSelect.value;
      if (kind === 'webcam') {
        try {
          await navigator.mediaDevices.getUserMedia({ video: true, audio: false }).then((s) => s.getTracks().forEach((t) => t.stop()));
          const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
          let deviceId = devs[0]?.deviceId;
          if (devs.length > 1) {
            const choice = prompt('Pick camera:\n' + devs.map((d, i) => `${i + 1}: ${d.label || 'camera ' + (i + 1)}`).join('\n'), '1');
            const idx = (parseInt(choice, 10) || 1) - 1;
            if (devs[idx]) deviceId = devs[idx].deviceId;
          }
          this.stream = await navigator.mediaDevices.getUserMedia({ video: { deviceId: deviceId ? { exact: deviceId } : undefined, width: 1280, height: 720 }, audio: false });
          this.video.srcObject = this.stream;
          this.el.classList.remove('empty');
          this.setBadge('webcam', true);
          if (!this.running) this.start();
        } catch (e) { alert('Camera error: ' + e.message); }
      } else if (kind === 'file') {
        const f = document.createElement('input'); f.type = 'file'; f.accept = 'video/*';
        f.onchange = () => {
          if (!f.files[0]) return;
          this.stopStream();
          this.video.srcObject = null;
          this.video.src = URL.createObjectURL(f.files[0]);
          this.video.loop = true;
          this.video.play();
          this.el.classList.remove('empty');
          this.setBadge('file', true);
          if (!this.running) this.start();
        };
        f.click();
      }
    }

    stopStream() {
      if (this.stream) { this.stream.getTracks().forEach((t) => t.stop()); this.stream = null; }
      if (this.video.src) { URL.revokeObjectURL(this.video.src); this.video.removeAttribute('src'); this.video.load(); }
    }

    async start() {
      if (this.running) return;
      try { await this.app.ensureObjModel(); await this.app.ensurePoseModel(); }
      catch (e) { console.error(e); return; }
      if ('Notification' in window && Notification.permission === 'default') Notification.requestPermission();
      this.running = true;
      this.setBadge('live', true);
      this.app.logEvent(this.label(), 'info', 'tile started');
      requestAnimationFrame(() => this.loop());
    }
    stop() {
      if (!this.running) return;
      this.running = false;
      this.stopStream();
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
      this.setBadge('stopped', false);
      this.app.logEvent(this.label(), 'info', 'tile stopped');
    }

    // ---- zone drawing ----
    beginZoneDraw() { this.drawingZone = { points: [] }; this.setBadge('drawing zone… click points, dblclick to finish', false); }
    finishZoneDraw() {
      if (this.drawingZone && this.drawingZone.points.length >= 3) {
        this.zones.push(this.drawingZone);
        this.app.logEvent(this.label(), 'info', `zone defined (${this.drawingZone.points.length} pts)`);
      }
      this.drawingZone = null;
      this.setBadge('live', true);
    }
    onCanvasClick(e) {
      if (!this.drawingZone) return;
      const rect = this.canvas.getBoundingClientRect();
      const sx = this.canvas.width / rect.width, sy = this.canvas.height / rect.height;
      const x = (e.clientX - rect.left) * sx, y = (e.clientY - rect.top) * sy;
      this.drawingZone.points.push({ nx: x / this.canvas.width, ny: y / this.canvas.height });
    }

    // ---- main per-frame loop ----
    async loop() {
      if (!this.running) return;
      const now = performance.now();
      if (this.lastFrameTime) this.fpsEl.textContent = `${(1000 / (now - this.lastFrameTime)).toFixed(1)} fps`;
      this.lastFrameTime = now;
      this.frameCount++;

      const vw = this.video.videoWidth || 0, vh = this.video.videoHeight || 0;
      if (vw === 0 || vh === 0 || this.video.readyState < 2) { requestAnimationFrame(() => this.loop()); return; }
      if (this.canvas.width !== vw) this.canvas.width = vw;
      if (this.canvas.height !== vh) this.canvas.height = vh;
      this.ctx.clearRect(0, 0, vw, vh);
      this.drawZones();

      const set = this.app.settings;
      let predictions = [];
      try { predictions = await this.app.objModel.detect(this.video, 25, set.sensitivity); } catch (e) {}

      const persons = [], weapons = [], suspicious = [];
      for (const p of predictions) {
        const box = { x: p.bbox[0], y: p.bbox[1], w: p.bbox[2], h: p.bbox[3], score: p.score, cls: p.class };
        if (p.class === 'person') persons.push(box);
        else if (WEAPON_CLASSES.has(p.class)) weapons.push(box);
        else if (SUSPICIOUS_OBJECTS.has(p.class)) suspicious.push(box);
      }
      this.countsEl.textContent = `persons: ${persons.length}`;

      // Weapons
      if (set.mods.weapon) {
        for (const w of weapons) {
          drawBox(this.ctx, w, '#ff3b3b', `${w.cls} ${(w.score * 100).toFixed(0)}%`);
          this.app.handleAlert(this, 'weapon_' + w.cls, 'weapon', `weapon_${w.cls.replace(/\s/g, '_')}`, `Weapon: ${w.cls} (${(w.score * 100).toFixed(0)}%)`);
        }
      }
      for (const p of persons) drawBox(this.ctx, p, '#4f8cff', `person ${(p.score * 100).toFixed(0)}%`);
      for (const s of suspicious) drawBox(this.ctx, s, '#888', s.cls);

      // Crowd
      if (set.mods.crowd && persons.length >= set.crowdThresh) {
        this.app.handleAlert(this, 'crowd', 'crowd', 'crowd', `Crowd of ${persons.length} persons (threshold ${set.crowdThresh})`);
      }

      // Pose-based modules
      let poses = [];
      if ((set.mods.punch || set.mods.loiter || set.mods.run || set.mods.zone) && persons.length > 0) {
        try { poses = await this.app.poseDetector.estimatePoses(this.video, { flipHorizontal: false }); } catch (e) {}
        for (const pose of poses) drawSkeleton(this.ctx, pose);
        this.updatePoseHistory(poses, now);
        if (set.mods.punch) this.detectPunches(poses, now);
        if (set.mods.loiter) this.detectLoitering(now);
        if (set.mods.run) this.detectRunning(now);
        if (set.mods.zone && this.zones.length > 0) this.detectZoneBreach(poses);
      } else {
        // pose-history cleanup when modules off
        if (this.poseHistory.size > 0) this.poseHistory.clear();
      }

      // Fight
      if (set.mods.fight && persons.length >= 2) {
        const small = { w: Math.max(1, Math.floor(vw / 4)), h: Math.max(1, Math.floor(vh / 4)) };
        const currGray = getGrayFromVideo(this.video, small.w, small.h);
        let triggered = false;
        for (let i = 0; i < persons.length && !triggered; i++) {
          for (let j = i + 1; j < persons.length && !triggered; j++) {
            const { iou: iouVal, overlap } = iou(persons[i], persons[j]);
            if (iouVal > 0.05 && overlap) {
              const scaled = {
                x: overlap.x * (small.w / vw), y: overlap.y * (small.h / vh),
                w: overlap.w * (small.w / vw), h: overlap.h * (small.h / vh),
              };
              const m = motionInRegion(this.prevGray, currGray, scaled);
              if (m > set.motion) {
                drawBox(this.ctx, overlap, '#ffb020', `FIGHT m=${m.toFixed(0)}`);
                this.app.handleAlert(this, 'fight', 'fight', 'fight', `Possible fight (motion=${m.toFixed(0)})`);
                triggered = true;
              } else {
                drawBox(this.ctx, overlap, '#666', `contact m=${m.toFixed(0)}`);
              }
            }
          }
        }
        this.prevGray = currGray;
      } else {
        this.prevGray = null;
      }

      // Face / watchlist
      if (set.mods.face && this.app.faceModelsLoaded && this.app.watchlist.length > 0 && this.frameCount % 6 === 0) {
        await this.runFaceMatch();
      }
      this.drawFaces(set.faceThresh);

      requestAnimationFrame(() => this.loop());
    }

    updatePoseHistory(poses, now) {
      const seen = new Set();
      for (const pose of poses) {
        const id = pose.id ?? this.fallbackId(pose);
        seen.add(id);
        const entry = this.poseHistory.get(id) || { centers: [], wrists: { left: null, right: null }, firstSeen: now };
        const box = boundingBoxFromPose(pose);
        if (box) {
          entry.centers.push({ x: box.x + box.w / 2, y: box.y + box.h / 2, box, t: now });
          while (entry.centers.length > 0 && now - entry.centers[0].t > 60_000) entry.centers.shift();
        }
        this.poseHistory.set(id, entry);
      }
      for (const id of [...this.poseHistory.keys()]) if (!seen.has(id)) this.poseHistory.delete(id);
    }
    fallbackId(pose) {
      const b = boundingBoxFromPose(pose);
      if (!b) return Math.random();
      return Math.round(b.x / 30) * 1000 + Math.round(b.y / 30);
    }

    detectPunches(poses, now) {
      const velThresh = this.app.settings.punchVel;
      for (const pose of poses) {
        const id = pose.id ?? this.fallbackId(pose);
        const hist = this.poseHistory.get(id);
        const kp = Object.fromEntries(pose.keypoints.map((k) => [k.name, k]));
        for (const side of ['left', 'right']) {
          const wrist = kp[`${side}_wrist`], shoulder = kp[`${side}_shoulder`], elbow = kp[`${side}_elbow`];
          if (!wrist || wrist.score < 0.3) { hist.wrists[side] = null; continue; }
          const prev = hist.wrists[side];
          const cur = { x: wrist.x, y: wrist.y, t: now };
          hist.wrists[side] = cur;
          if (prev && shoulder?.score > 0.3 && elbow?.score > 0.3) {
            const dt = (now - prev.t) / 1000;
            if (dt > 0.01 && dt < 0.4) {
              const vel = Math.hypot(cur.x - prev.x, cur.y - prev.y) / dt;
              const armLen = Math.hypot(elbow.x - shoulder.x, elbow.y - shoulder.y) + Math.hypot(wrist.x - elbow.x, wrist.y - elbow.y);
              const extension = Math.hypot(wrist.x - shoulder.x, wrist.y - shoulder.y);
              const ratio = extension / Math.max(1, armLen);
              if (vel > velThresh && ratio > 0.7) {
                drawBox(this.ctx, { x: wrist.x - 28, y: wrist.y - 28, w: 56, h: 56 }, '#b557ff', `PUNCH ${vel.toFixed(0)}`);
                this.app.handleAlert(this, `punch_${id}_${side}`, 'punch', `punch_${side}`,
                  `Punch (${side}, ${vel.toFixed(0)} px/s)`);
              }
            }
          }
        }
      }
    }

    detectRunning(now) {
      const velThresh = this.app.settings.runVel;
      for (const [id, hist] of this.poseHistory) {
        if (hist.centers.length < 5) continue;
        const recent = hist.centers.slice(-5);
        const dt = (recent[recent.length - 1].t - recent[0].t) / 1000;
        if (dt < 0.3) continue;
        const dx = recent[recent.length - 1].x - recent[0].x;
        const dy = recent[recent.length - 1].y - recent[0].y;
        const vel = Math.hypot(dx, dy) / dt;
        if (vel > velThresh) {
          const last = recent[recent.length - 1].box;
          drawBox(this.ctx, last, '#2ee0d3', `RUN ${vel.toFixed(0)} px/s`);
          this.app.handleAlert(this, `run_${id}`, 'run', `run`, `Running detected (${vel.toFixed(0)} px/s)`);
        }
      }
    }

    detectLoitering(now) {
      const windowMs = this.app.settings.loiterSecs * 1000;
      for (const [id, hist] of this.poseHistory) {
        const dwell = now - hist.firstSeen;
        if (dwell < windowMs) continue;
        const inWindow = hist.centers.filter((c) => now - c.t <= windowMs);
        if (inWindow.length < 5) continue;
        const xs = inWindow.map((c) => c.x), ys = inWindow.map((c) => c.y);
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        if ((maxX - minX) < 100 && (maxY - minY) < 100) {
          const last = inWindow[inWindow.length - 1].box;
          drawBox(this.ctx, last, '#2ee0d3', `LOITER ${(dwell / 1000).toFixed(0)}s`);
          this.app.handleAlert(this, `loiter_${id}`, 'loiter', `loiter`, `Loitering (~${(dwell / 1000).toFixed(0)}s in tight area)`);
        }
      }
    }

    detectZoneBreach(poses) {
      const vw = this.canvas.width, vh = this.canvas.height;
      for (const zone of this.zones) {
        const polyPx = zone.points.map((p) => ({ x: p.nx * vw, y: p.ny * vh }));
        for (const pose of poses) {
          const kp = Object.fromEntries(pose.keypoints.map((k) => [k.name, k]));
          const ankles = [kp.left_ankle, kp.right_ankle, kp.left_hip, kp.right_hip].filter((k) => k && k.score > 0.3);
          if (ankles.length === 0) continue;
          for (const a of ankles) {
            if (pointInPolygon(a.x, a.y, polyPx)) {
              const id = pose.id ?? this.fallbackId(pose);
              const box = boundingBoxFromPose(pose);
              if (box) drawBox(this.ctx, box, '#2ee0d3', 'ZONE BREACH');
              this.app.handleAlert(this, `zone_${id}`, 'zone', 'zone', 'Person entered restricted zone');
              break;
            }
          }
        }
      }
    }

    async runFaceMatch() {
      try {
        const detections = await faceapi
          .detectAllFaces(this.video, new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.5 }))
          .withFaceLandmarks()
          .withFaceDescriptors();
        this.cachedFaces = detections.map((d) => {
          let best = { dist: Infinity, name: null };
          for (const entry of this.app.watchlist) {
            const dist = faceapi.euclideanDistance(d.descriptor, entry.descriptor);
            if (dist < best.dist) best = { dist, name: entry.name };
          }
          return { box: d.detection.box, best };
        });
      } catch (e) { this.cachedFaces = []; }
    }
    drawFaces(thresh) {
      this.facesEl.textContent = `faces: ${this.cachedFaces.length}`;
      for (const f of this.cachedFaces) {
        const b = { x: f.box.x, y: f.box.y, w: f.box.width, h: f.box.height };
        if (f.best.name && f.best.dist < thresh) {
          drawBox(this.ctx, b, '#b557ff', `${f.best.name} (${f.best.dist.toFixed(2)})`);
          this.app.handleAlert(this, `watch_${f.best.name}`, 'watchlist', `watchlist_${f.best.name.replace(/\s/g, '_')}`,
            `Watchlist HIT: ${f.best.name} (dist ${f.best.dist.toFixed(2)})`);
        } else {
          drawBox(this.ctx, b, '#666', 'face');
        }
      }
    }

    drawZones() {
      const vw = this.canvas.width, vh = this.canvas.height;
      const all = [...this.zones];
      if (this.drawingZone) all.push(this.drawingZone);
      for (const zone of all) {
        const pts = zone.points.map((p) => ({ x: p.nx * vw, y: p.ny * vh }));
        if (pts.length === 0) continue;
        this.ctx.fillStyle = 'rgba(46, 224, 211, 0.15)';
        this.ctx.strokeStyle = '#2ee0d3';
        this.ctx.lineWidth = 2;
        this.ctx.beginPath();
        this.ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) this.ctx.lineTo(pts[i].x, pts[i].y);
        if (zone !== this.drawingZone) this.ctx.closePath();
        if (zone !== this.drawingZone) this.ctx.fill();
        this.ctx.stroke();
        for (const p of pts) { this.ctx.fillStyle = '#2ee0d3'; this.ctx.beginPath(); this.ctx.arc(p.x, p.y, 3, 0, Math.PI * 2); this.ctx.fill(); }
      }
    }

    saveSnapshot(label) {
      const c = document.createElement('canvas');
      c.width = this.canvas.width; c.height = this.canvas.height;
      const cctx = c.getContext('2d');
      cctx.drawImage(this.video, 0, 0, c.width, c.height);
      cctx.drawImage(this.canvas, 0, 0);
      c.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        const ts = new Date().toISOString().replace(/[:.]/g, '-');
        a.href = url; a.download = `sentryeye_${this.label().replace(/\s/g, '_')}_${label}_${ts}.png`;
        document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }, 'image/png');
    }
  }

  // ---------- utilities ----------
  function setStatus(el, text, cls) { el.textContent = text; el.className = cls; }
  function escapeHtml(s) { return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
  function cryptoId() { return Math.random().toString(36).slice(2) + Date.now().toString(36); }
  function iou(a, b) {
    const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
    if (x2 <= x1 || y2 <= y1) return { iou: 0, overlap: null };
    const inter = (x2 - x1) * (y2 - y1);
    return { iou: inter / (a.w * a.h + b.w * b.h - inter), overlap: { x: x1, y: y1, w: x2 - x1, h: y2 - y1 } };
  }
  function getGrayFromVideo(video, w, h) {
    const tmp = document.createElement('canvas');
    tmp.width = w; tmp.height = h;
    const tctx = tmp.getContext('2d', { willReadFrequently: true });
    tctx.drawImage(video, 0, 0, w, h);
    const img = tctx.getImageData(0, 0, w, h);
    const gray = new Uint8ClampedArray(w * h);
    for (let i = 0, j = 0; i < img.data.length; i += 4, j++) {
      gray[j] = (img.data[i] * 0.299 + img.data[i + 1] * 0.587 + img.data[i + 2] * 0.114) | 0;
    }
    return { gray, w, h };
  }
  function motionInRegion(prev, curr, region) {
    if (!prev || prev.w !== curr.w || prev.h !== curr.h) return 0;
    const { w, h } = curr;
    const x0 = Math.max(0, Math.floor(region.x)), y0 = Math.max(0, Math.floor(region.y));
    const x1 = Math.min(w, Math.floor(region.x + region.w)), y1 = Math.min(h, Math.floor(region.y + region.h));
    if (x1 <= x0 || y1 <= y0) return 0;
    let sum = 0, count = 0;
    for (let y = y0; y < y1; y += 2) for (let x = x0; x < x1; x += 2) {
      sum += Math.abs(curr.gray[y * w + x] - prev.gray[y * w + x]); count++;
    }
    return count ? sum / count : 0;
  }
  function drawBox(ctx, p, color, label) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(p.x, p.y, p.w, p.h);
    if (label) {
      ctx.font = 'bold 13px sans-serif';
      const pad = 3, tw = ctx.measureText(label).width;
      ctx.fillStyle = color;
      ctx.fillRect(p.x, p.y - 18, tw + pad * 2, 18);
      ctx.fillStyle = '#fff';
      ctx.fillText(label, p.x + pad, p.y - 5);
    }
  }
  function drawSkeleton(ctx, pose) {
    const kp = Object.fromEntries(pose.keypoints.map((k) => [k.name, k]));
    ctx.strokeStyle = 'rgba(46, 224, 113, 0.85)';
    ctx.lineWidth = 2;
    for (const [a, b] of SKELETON_PAIRS) {
      const ka = kp[a], kb = kp[b];
      if (ka && kb && ka.score > 0.3 && kb.score > 0.3) {
        ctx.beginPath(); ctx.moveTo(ka.x, ka.y); ctx.lineTo(kb.x, kb.y); ctx.stroke();
      }
    }
    for (const k of pose.keypoints) if (k.score > 0.3) {
      ctx.fillStyle = '#2ecc71'; ctx.beginPath(); ctx.arc(k.x, k.y, 3, 0, Math.PI * 2); ctx.fill();
    }
  }
  function boundingBoxFromPose(pose) {
    const valid = pose.keypoints.filter((k) => k.score > 0.3);
    if (valid.length < 3) return null;
    const xs = valid.map((k) => k.x), ys = valid.map((k) => k.y);
    const x = Math.min(...xs), y = Math.min(...ys);
    return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
  }
  function pointInPolygon(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i].x, yi = poly[i].y, xj = poly[j].x, yj = poly[j].y;
      const intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }
  function makeThumb(img, box) {
    const canvas = document.createElement('canvas');
    canvas.width = 88; canvas.height = 88;
    const ctx = canvas.getContext('2d');
    const pad = Math.min(box.width, box.height) * 0.25;
    ctx.drawImage(img,
      Math.max(0, box.x - pad), Math.max(0, box.y - pad),
      box.width + pad * 2, box.height + pad * 2,
      0, 0, 88, 88);
    return canvas.toDataURL('image/jpeg', 0.8);
  }

  window.addEventListener('DOMContentLoaded', () => {
    const app = new App();
    window.SentryEye = app;
    // boot with one tile so the UI isn't empty
    app.addTile();
  });
})();
