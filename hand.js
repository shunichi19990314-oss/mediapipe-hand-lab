// mediapipe-hand-lab — hand.js
// Pure, dependency-free hand-pose logic for MediaPipe's 21 hand landmarks.
// No DOM, no network: every function here is unit-testable in Node.
//
// MediaPipe hand landmark indices:
//   0 wrist
//   1-4  thumb  (CMC, MCP, IP, TIP)
//   5-8  index  (MCP, PIP, DIP, TIP)
//   9-12 middle (MCP, PIP, DIP, TIP)
//   13-16 ring  (MCP, PIP, DIP, TIP)
//   17-20 pinky (MCP, PIP, DIP, TIP)

export const FINGERS = {
  thumb: [1, 2, 3, 4],
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20],
};

export const FINGER_ORDER = ['thumb', 'index', 'middle', 'ring', 'pinky'];

// Skeleton connections for drawing (pairs of landmark indices).
export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export function dist(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** Hand size: wrist to middle-finger MCP, used to normalize distances. */
export function handSize(lm) {
  return dist(lm[0], lm[9]);
}

/**
 * Is a finger extended? A finger counts as extended when its tip is
 * clearly farther from the wrist than its PIP joint is. This is
 * orientation-independent (works for a rotated hand), unlike a naive
 * "tip is above PIP" test in image coordinates.
 */
export function isFingerExtended(lm, finger) {
  const [mcp, pip, , tip] = FINGERS[finger];
  void mcp;
  const tipD = dist(lm[tip], lm[0]);
  const pipD = dist(lm[pip], lm[0]);
  return tipD > pipD * 1.08;
}

/** Map of finger name -> boolean, for all five fingers. */
export function fingerStates(lm) {
  const out = {};
  for (const f of FINGER_ORDER) out[f] = isFingerExtended(lm, f);
  return out;
}

/** Number of extended fingers (0-5). */
export function countExtendedFingers(lm) {
  return FINGER_ORDER.filter((f) => isFingerExtended(lm, f)).length;
}

/**
 * Pinch distance between thumb tip and index tip, normalized by hand size.
 * < ~0.35 means the two fingertips are touching (a pinch).
 */
export function pinchDistance(lm) {
  const size = handSize(lm);
  if (size === 0) return Infinity;
  return dist(lm[4], lm[8]) / size;
}

export function isPinching(lm) {
  return pinchDistance(lm) < 0.35;
}

/**
 * Classify a hand pose into a named gesture.
 * Priority: pinch beats the finger-count gestures, because a pinch is
 * usually performed with the other fingers curled or relaxed.
 */
export function classifyGesture(lm) {
  if (!lm || lm.length < 21) return 'unknown';
  const s = fingerStates(lm);
  const extended = FINGER_ORDER.filter((f) => s[f]);
  const pinch = isPinching(lm);

  if (pinch && FINGER_ORDER.filter((f) => s[f]).length >= 2) return 'pinch';
  if (extended.length === 5) return 'open_palm';
  if (extended.length === 0) return 'fist';
  if (extended.length === 1 && s.index) return 'point';
  if (extended.length === 1 && s.thumb) return 'thumbs_up';
  if (extended.length === 2 && s.index && s.middle) return 'peace';
  if (extended.length === 2 && s.index && s.pinky) return 'rock';
  if (extended.length === 4 && !s.thumb) return 'four';
  return 'unknown';
}

export const GESTURE_LABELS = {
  open_palm: 'Open Palm',
  fist: 'Fist',
  point: 'Point',
  peace: 'Peace',
  thumbs_up: 'Thumbs Up',
  pinch: 'Pinch',
  rock: 'Rock On',
  four: 'Four Fingers',
  unknown: 'Unknown',
};

/**
 * Exponential moving average smoothing for a landmark stream.
 * `prev` is the previous smoothed frame (array of 21 points) or null.
 * Returns a new array; never mutates its inputs.
 */
export function smoothLandmarks(prev, current, alpha = 0.5) {
  if (!prev) return current.map((p) => ({ ...p }));
  return current.map((p, i) => ({
    x: prev[i].x + alpha * (p.x - prev[i].x),
    y: prev[i].y + alpha * (p.y - prev[i].y),
    z: (prev[i].z ?? 0) + alpha * ((p.z ?? 0) - (prev[i].z ?? 0)),
  }));
}

/**
 * Generate synthetic 21-point landmarks for a named gesture.
 * Used by the built-in simulator (when no camera / model is available)
 * and by the test suite as ground truth for the classifier.
 *
 * The hand faces the camera, palm roughly upright. `t` (seconds) adds a
 * gentle wave so the simulator looks alive. Coordinates are normalized
 * [0, 1] image space, y pointing down.
 *
 * Finger geometry: each finger is a chain of 4 joints. An extended finger
 * points up (-y); a curled finger bends toward the palm in steps.
 */
export function syntheticLandmarks(gesture, t = 0) {
  const wave = Math.sin(t * 1.6) * 0.02;
  const cx = 0.5 + wave;
  const cy = 0.62;
  const lm = Array.from({ length: 21 }, () => ({ x: cx, y: cy, z: 0 }));

  lm[0] = { x: cx, y: cy, z: 0 }; // wrist

  // Finger bases spread across the palm top; thumb sits to the left.
  const bases = {
    thumb: { x: cx - 0.09, y: cy - 0.03, angle: -0.9 },
    index: { x: cx - 0.055, y: cy - 0.09, angle: 0 },
    middle: { x: cx - 0.018, y: cy - 0.10, angle: 0 },
    ring: { x: cx + 0.02, y: cy - 0.095, angle: 0 },
    pinky: { x: cx + 0.055, y: cy - 0.08, angle: 0 },
  };
  const lengths = { thumb: 0.05, index: 0.075, middle: 0.085, ring: 0.08, pinky: 0.06 };

  // Which fingers are extended for each gesture.
  const extendedByGesture = {
    open_palm: ['thumb', 'index', 'middle', 'ring', 'pinky'],
    fist: [],
    point: ['index'],
    peace: ['index', 'middle'],
    thumbs_up: ['thumb'],
    pinch: ['index', 'middle', 'ring', 'pinky'], // thumb+index tips meet
    rock: ['index', 'pinky'],
    four: ['index', 'middle', 'ring', 'pinky'],
    unknown: ['index'],
  };
  const extended = new Set(extendedByGesture[gesture] ?? ['index']);

  for (const finger of FINGER_ORDER) {
    const [a, b, c, d] = FINGERS[finger];
    const base = bases[finger];
    const len = lengths[finger];
    const isExt = extended.has(finger);
    // Extended: joints march straight up. Curled: each joint bends
    // progressively toward the palm (angle grows per joint).
    let angle = base.angle + (finger === 'thumb' && isExt ? 0.35 : 0);
    let px = base.x;
    let py = base.y;
    const joints = [a, b, c, d];
    for (let j = 0; j < 4; j++) {
      const step = len / 4;
      // Direction: up is -y. Curl rotates the direction toward +x (inward).
      const curl = isExt ? 0 : 0.85 * (j + 1);
      const dir = angle + curl;
      px += Math.sin(dir) * step;
      py -= Math.cos(dir) * step;
      lm[joints[j]] = { x: px, y: py, z: 0 };
    }
  }

  // Pinch: pull the thumb tip and index tip together.
  if (gesture === 'pinch') {
    const mid = {
      x: (lm[4].x + lm[8].x) / 2,
      y: (lm[4].y + lm[8].y) / 2,
    };
    lm[4] = { ...mid, z: 0 };
    lm[8] = { ...mid, z: 0 };
  }

  return lm;
}

/** Bounding box of a landmark set, in normalized coordinates. */
export function boundingBox(lm) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of lm) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }
  return { minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY };
}
