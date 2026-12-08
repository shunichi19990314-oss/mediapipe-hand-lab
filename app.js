// mediapipe-hand-lab — app.js
// Browser app: MediaPipe Hand Landmarker (via CDN) + webcam tracking,
// with a built-in simulator fallback so the demo never goes blank when
// the model, the CDN or the camera is unavailable.
import {
  HAND_CONNECTIONS,
  classifyGesture,
  countExtendedFingers,
  pinchDistance,
  handSize,
  smoothLandmarks,
  syntheticLandmarks,
  boundingBox,
  GESTURE_LABELS,
} from './hand.js';

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const VISION_CDN =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';

const $ = (id) => document.getElementById(id);
const els = {
  video: $('video'),
  canvas: $('overlay'),
  status: $('status'),
  statusDot: $('status-dot'),
  gesture: $('gesture'),
  gestureEn: $('gesture-en'),
  fingers: $('fingers'),
  pinch: $('pinch'),
  fps: $('fps'),
  hands: $('hands'),
  log: $('log'),
  mode: $('mode'),
  btnCamera: $('btn-camera'),
  btnSim: $('btn-sim'),
  btnStop: $('btn-stop'),
  btnExport: $('btn-export'),
  btnClear: $('btn-clear'),
  lang: $('btn-lang'),
  simSelect: $('sim-gesture'),
  simNote: $('sim-note'),
};

const state = {
  mode: 'idle', // idle | loading | camera | simulator
  landmarker: null,
  stream: null,
  raf: 0,
  lastVideoTime: -1,
  smoothed: null,
  lastGesture: null,
  gestureSince: 0,
  frames: 0,
  fpsTime: performance.now(),
  fps: 0,
  simGesture: 'open_palm',
  simT: 0,
  logEntries: [],
  lang: 'en',
};

const I18N = {
  en: {
    title: 'MediaPipe Hand Lab',
    subtitle: 'Real-time hand tracking & gesture recognition — 100% in your browser',
    startCamera: 'Start camera',
    simulator: 'Simulator',
    stop: 'Stop',
    exportJson: 'Export JSON',
    clearLog: 'Clear log',
    simGesture: 'Simulated gesture',
    simNote: 'Simulator: no camera or model needed. The skeleton is generated locally.',
    live: 'Live',
    loadingModel: 'Loading hand model…',
    cameraOn: 'Camera tracking',
    simOn: 'Simulator running',
    stopped: 'Stopped',
    modelFailed: 'Model failed to load — switched to simulator',
    cameraDenied: 'Camera unavailable — switched to simulator',
    noHand: 'Show your hand to the camera',
    gesture: 'Gesture',
    fingers: 'Fingers up',
    pinch: 'Pinch distance',
    fps: 'FPS',
    hands: 'Hands',
    logTitle: 'Gesture log',
    logEmpty: 'Gesture changes will appear here.',
    exportEmpty: 'No landmarks captured yet.',
    langBtn: '日本語',
  },
  ja: {
    title: 'MediaPipe Hand Lab',
    subtitle: 'リアルタイム手追跡＆ジェスチャー認識 — すべてブラウザ内で完結',
    startCamera: 'カメラ開始',
    simulator: 'シミュレータ',
    stop: '停止',
    exportJson: 'JSONを出力',
    clearLog: 'ログを消去',
    simGesture: 'シミュレーションするジェスチャー',
    simNote: 'シミュレータ：カメラもモデルも不要。骨格はローカルで生成します。',
    live: 'ライブ',
    loadingModel: '手モデルを読み込み中…',
    cameraOn: 'カメラで追跡中',
    simOn: 'シミュレータ実行中',
    stopped: '停止中',
    modelFailed: 'モデルの読み込みに失敗 — シミュレータに切替',
    cameraDenied: 'カメラが使えません — シミュレータに切替',
    noHand: 'カメラに手をかざしてください',
    gesture: 'ジェスチャー',
    fingers: '上がっている指',
    pinch: 'ピンチ距離',
    fps: 'FPS',
    hands: '手の数',
    logTitle: 'ジェスチャーログ',
    logEmpty: 'ジェスチャーの変化がここに表示されます。',
    exportEmpty: 'まだランドマークを取得していません。',
    langBtn: 'English',
  },
};

const GESTURE_JA = {
  open_palm: 'パー（手のひら）',
  fist: 'グー（拳）',
  point: '指さし',
  peace: 'ピース',
  thumbs_up: 'サムズアップ',
  pinch: 'ピンチ',
  rock: 'ロックオン',
  four: '4本指',
  unknown: '不明',
};

function t(key) {
  return I18N[state.lang][key];
}

function applyLang() {
  document.documentElement.lang = state.lang === 'ja' ? 'ja' : 'en';
  for (const [key, el] of Object.entries({
    title: document.querySelector('h1'),
    subtitle: document.querySelector('.subtitle'),
  })) {
    if (el) el.textContent = t(key);
  }
  els.btnCamera.textContent = t('startCamera');
  els.btnSim.textContent = t('simulator');
  els.btnStop.textContent = t('stop');
  els.btnExport.textContent = t('exportJson');
  els.btnClear.textContent = t('clearLog');
  els.lang.textContent = t('langBtn');
  document.querySelector('label[for="sim-gesture"]').textContent = t('simGesture');
  els.simNote.textContent = t('simNote');
  document.querySelector('.log-title').textContent = t('logTitle');
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  renderGesture(state.lastGesture);
}

function setStatus(text, ok) {
  els.status.textContent = text;
  els.statusDot.className = 'dot ' + (ok ? 'ok' : 'warn');
}

function drawLandmarks(lm, mirror = true) {
  const ctx = els.canvas.getContext('2d');
  const w = els.canvas.width;
  const h = els.canvas.height;
  ctx.clearRect(0, 0, w, h);
  const px = (p) => ({ x: (mirror ? 1 - p.x : p.x) * w, y: p.y * h });

  ctx.lineWidth = 2;
  ctx.strokeStyle = '#38bdf8';
  for (const [a, b] of HAND_CONNECTIONS) {
    const pa = px(lm[a]);
    const pb = px(lm[b]);
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  }
  for (const p of lm) {
    const q = px(p);
    ctx.beginPath();
    ctx.arc(q.x, q.y, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#f472b6';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  const bb = boundingBox(lm);
  ctx.strokeStyle = 'rgba(56,189,248,0.5)';
  ctx.setLineDash([6, 4]);
  ctx.strokeRect(
    (mirror ? 1 - bb.maxX : bb.minX) * w,
    bb.minY * h,
    bb.width * w,
    bb.height * h,
  );
  ctx.setLineDash([]);
}

function renderGesture(gesture) {
  const label = gesture
    ? state.lang === 'ja'
      ? GESTURE_JA[gesture] ?? gesture
      : GESTURE_LABELS[gesture] ?? gesture
    : '—';
  els.gesture.textContent = label;
  els.gestureEn.textContent = gesture ? GESTURE_LABELS[gesture] ?? gesture : '';
}

function pushLog(gesture) {
  const now = new Date();
  const time = now.toLocaleTimeString(state.lang === 'ja' ? 'ja-JP' : 'en-US', { hour12: false });
  const entry = { time, gesture };
  state.logEntries.unshift(entry);
  if (state.logEntries.length > 30) state.logEntries.pop();
  els.log.innerHTML = state.logEntries
    .map(
      (e) =>
        `<div class="log-row"><span class="log-time">${e.time}</span><span>${GESTURE_LABELS[e.gesture] ?? e.gesture}</span></div>`,
    )
    .join('');
}

function updateStats(lm, gesture) {
  els.fingers.textContent = String(countExtendedFingers(lm));
  const pd = pinchDistance(lm);
  els.pinch.textContent = Number.isFinite(pd) ? pd.toFixed(2) : '—';
  els.hands.textContent = '1';
  if (gesture !== state.lastGesture) {
    if (gesture && gesture !== 'unknown') pushLog(gesture);
    state.lastGesture = gesture;
    state.gestureSince = performance.now();
  }
  renderGesture(gesture);
}

function tickFps() {
  state.frames += 1;
  const now = performance.now();
  if (now - state.fpsTime >= 1000) {
    state.fps = Math.round((state.frames * 1000) / (now - state.fpsTime));
    els.fps.textContent = String(state.fps);
    state.frames = 0;
    state.fpsTime = now;
  }
}

function processFrame(lm) {
  state.smoothed = smoothLandmarks(state.smoothed, lm, 0.5);
  const gesture = classifyGesture(state.smoothed);
  drawLandmarks(state.smoothed, state.mode === 'camera');
  updateStats(state.smoothed, gesture);
  tickFps();
}

async function loadLandmarker() {
  if (state.landmarker) return state.landmarker;
  const vision = await import(VISION_CDN);
  const fileset = await vision.FilesetResolver.forVisionTasks(
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm',
  );
  state.landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  return state.landmarker;
}

async function startCamera() {
  stopAll(false);
  state.mode = 'loading';
  setStatus(t('loadingModel'), false);
  try {
    const landmarker = await loadLandmarker();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    state.stream = stream;
    els.video.srcObject = stream;
    await els.video.play();
    els.canvas.width = els.video.videoWidth || 640;
    els.canvas.height = els.video.videoHeight || 480;
    state.mode = 'camera';
    state.smoothed = null;
    setStatus(t('cameraOn'), true);
    els.mode.textContent = t('live');
    const loop = () => {
      if (state.mode !== 'camera') return;
      if (els.video.currentTime !== state.lastVideoTime) {
        state.lastVideoTime = els.video.currentTime;
        const res = landmarker.detectForVideo(els.video, performance.now());
        if (res.landmarks && res.landmarks.length > 0) {
          processFrame(res.landmarks[0]);
        } else {
          tickFps();
          els.gesture.textContent = t('noHand');
        }
      }
      state.raf = requestAnimationFrame(loop);
    };
    loop();
  } catch (err) {
    console.warn('Camera/model failed, falling back to simulator:', err);
    setStatus(err.name === 'NotAllowedError' || err.name === 'NotFoundError' ? t('cameraDenied') : t('modelFailed'), false);
    startSimulator();
  }
}

function startSimulator() {
  stopAll(false);
  state.mode = 'simulator';
  state.smoothed = null;
  state.simT = 0;
  els.canvas.width = 640;
  els.canvas.height = 480;
  setStatus(t('simOn'), true);
  els.mode.textContent = t('simulator');
  let last = performance.now();
  const loop = (now) => {
    if (state.mode !== 'simulator') return;
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    state.simT += dt;
    const lm = syntheticLandmarks(state.simGesture, state.simT);
    processFrame(lm);
    state.raf = requestAnimationFrame(loop);
  };
  state.raf = requestAnimationFrame(loop);
}

function stopAll(updateUi = true) {
  cancelAnimationFrame(state.raf);
  if (state.stream) {
    state.stream.getTracks().forEach((tr) => tr.stop());
    state.stream = null;
  }
  if (state.mode !== 'idle' && updateUi) {
    state.mode = 'idle';
    setStatus(t('stopped'), false);
    els.mode.textContent = '—';
    const ctx = els.canvas.getContext('2d');
    ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
    renderGesture(null);
    els.fingers.textContent = '—';
    els.pinch.textContent = '—';
    els.fps.textContent = '—';
    els.hands.textContent = '0';
  } else if (updateUi) {
    state.mode = 'idle';
  }
}

function exportJson() {
  if (!state.smoothed) {
    alert(t('exportEmpty'));
    return;
  }
  const payload = {
    exportedAt: new Date().toISOString(),
    gesture: state.lastGesture,
    landmarks: state.smoothed,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `hand-landmarks-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

els.btnCamera.addEventListener('click', startCamera);
els.btnSim.addEventListener('click', startSimulator);
els.btnStop.addEventListener('click', () => stopAll());
els.btnExport.addEventListener('click', exportJson);
els.btnClear.addEventListener('click', () => {
  state.logEntries = [];
  els.log.innerHTML = `<div class="log-empty">${t('logEmpty')}</div>`;
});
els.simSelect.addEventListener('change', (e) => {
  state.simGesture = e.target.value;
  state.smoothed = null;
});
els.lang.addEventListener('click', () => {
  state.lang = state.lang === 'en' ? 'ja' : 'en';
  applyLang();
});

// Resize canvas to its displayed size on load.
function fitCanvas() {
  const rect = els.canvas.getBoundingClientRect();
  if (rect.width > 0) {
    els.canvas.width = Math.round(rect.width);
    els.canvas.height = Math.round(rect.width * 0.75);
  }
}
window.addEventListener('resize', fitCanvas);
fitCanvas();
applyLang();
els.log.innerHTML = `<div class="log-empty">${t('logEmpty')}</div>`;

// Auto-start the simulator so the page is never blank: the core experience
// (skeleton + gesture classification) works with zero permissions.
startSimulator();
