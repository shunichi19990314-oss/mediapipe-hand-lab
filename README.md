# MediaPipe Hand Lab

Real-time hand tracking and gesture recognition that runs **entirely in your browser** — powered by Google's [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) (Tasks Vision), with a built-in simulator fallback so the demo never goes blank.

**Live demo:** https://shunichi19990314-oss.github.io/mediapipe-hand-lab/

## What's new

Most MediaPipe hand demos stop at "draw the skeleton". This one goes further:

- **Gesture recognition built from scratch** — the 21-landmark pose is classified into Open Palm, Fist, Point, Peace, Thumbs Up, Pinch, Rock On and more by a dependency-free classifier in `hand.js` (distance-from-wrist finger test, orientation-independent, so a rotated hand still works).
- **Pinch detection** — normalized thumb–index distance, so pinch works at any distance from the camera.
- **Landmark smoothing** — exponential moving average over the landmark stream removes jitter without lag.
- **Simulator fallback** — if the model, the CDN or the camera is unavailable, a procedurally generated hand (with a gentle wave animation) takes over, so the skeleton, gestures and stats keep working with zero permissions. The simulator uses the same classifier, and its poses are the test suite's ground truth.
- **Privacy by design** — the camera feed never leaves the device; the model runs on-device (WebGL delegate).

## Features

- Webcam hand tracking: 21-point skeleton overlay, bounding box, live FPS
- Gesture classification with a change log and JSON export of landmarks
- Finger count, pinch distance, multi-hand ready (tracks up to 2 hands)
- Simulator mode: pick a gesture and watch the classifier work without a camera
- English UI with a 日本語 toggle

## How it works

```
webcam ──▶ MediaPipe Hand Landmarker (CDN, ~8 MB model, GPU delegate)
              │ 21 landmarks / frame
              ▼
        hand.js: smoothLandmarks (EMA) → classifyGesture / pinchDistance
              ▼
        canvas skeleton + gesture card + log
              │
   (no camera/model) ──▶ syntheticLandmarks() simulator feeds the same pipeline
```

## Usage

1. Open the demo (or `index.html` from any static server — camera needs a secure context, so `https://` or `localhost`).
2. Click **Start camera** and allow camera access. Hold your hand up and try the gestures.
3. No camera? Click **Simulator** and switch gestures from the dropdown.
4. **Export JSON** downloads the current smoothed landmarks.

## Development

```sh
npm test   # node:test — 12 tests for the classifier, simulator and smoothing
```

No build step, no dependencies. `hand.js` is a plain ES module; `app.js` dynamically imports MediaPipe Tasks Vision from jsDelivr only when the camera starts.

## 日本語

ブラウザだけで動くリアルタイム手追跡＆ジェスチャー認識ツールです。MediaPipe Hand Landmarker（Tasks Vision）を使い、21点の骨格表示・ジェスチャー分類（パー／グー／指さし／ピース／サムズアップ／ピンチ等）・ピンチ距離・指の本数を表示します。ジェスチャー分類・平滑化・シミュレータはすべて自作の依存ゼロJavaScript（`hand.js`）です。カメラ・モデル・CDNが使えない環境では内蔵シミュレータが自動で動き、デモが真っ白になることはありません。カメラ映像が外部に送信されることはありません。

## License

MIT
