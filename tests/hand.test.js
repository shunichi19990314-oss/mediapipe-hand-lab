import test from 'node:test';
import assert from 'node:assert/strict';
import {
  classifyGesture,
  countExtendedFingers,
  fingerStates,
  pinchDistance,
  isPinching,
  handSize,
  smoothLandmarks,
  syntheticLandmarks,
  boundingBox,
  HAND_CONNECTIONS,
  GESTURE_LABELS,
} from '../hand.js';

test('synthetic landmarks are 21 points in normalized space', () => {
  for (const g of ['open_palm', 'fist', 'point', 'peace', 'thumbs_up', 'pinch', 'rock', 'four']) {
    const lm = syntheticLandmarks(g);
    assert.equal(lm.length, 21);
    for (const p of lm) {
      assert.ok(p.x >= 0 && p.x <= 1, `x out of range for ${g}`);
      assert.ok(p.y >= 0 && p.y <= 1, `y out of range for ${g}`);
    }
  }
});

test('classifier round-trips every synthetic gesture', () => {
  const cases = {
    open_palm: 'open_palm',
    fist: 'fist',
    point: 'point',
    peace: 'peace',
    thumbs_up: 'thumbs_up',
    pinch: 'pinch',
    rock: 'rock',
    four: 'four',
  };
  for (const [input, expected] of Object.entries(cases)) {
    assert.equal(classifyGesture(syntheticLandmarks(input)), expected, input);
  }
});

test('classifier rejects short landmark arrays', () => {
  assert.equal(classifyGesture(null), 'unknown');
  assert.equal(classifyGesture([]), 'unknown');
  assert.equal(classifyGesture([{ x: 0, y: 0 }]), 'unknown');
});

test('finger states match the gesture definition', () => {
  const open = fingerStates(syntheticLandmarks('open_palm'));
  assert.deepEqual(open, { thumb: true, index: true, middle: true, ring: true, pinky: true });
  const fist = fingerStates(syntheticLandmarks('fist'));
  assert.deepEqual(fist, { thumb: false, index: false, middle: false, ring: false, pinky: false });
  const peace = fingerStates(syntheticLandmarks('peace'));
  assert.equal(peace.index, true);
  assert.equal(peace.middle, true);
  assert.equal(peace.ring, false);
  assert.equal(peace.pinky, false);
});

test('finger counts are correct per gesture', () => {
  assert.equal(countExtendedFingers(syntheticLandmarks('open_palm')), 5);
  assert.equal(countExtendedFingers(syntheticLandmarks('fist')), 0);
  assert.equal(countExtendedFingers(syntheticLandmarks('point')), 1);
  assert.equal(countExtendedFingers(syntheticLandmarks('peace')), 2);
  assert.equal(countExtendedFingers(syntheticLandmarks('rock')), 2);
});

test('pinch detection: only the pinch pose pinches', () => {
  assert.equal(isPinching(syntheticLandmarks('pinch')), true);
  assert.equal(isPinching(syntheticLandmarks('open_palm')), false);
  assert.equal(isPinching(syntheticLandmarks('point')), false);
  const d = pinchDistance(syntheticLandmarks('pinch'));
  assert.ok(d < 0.1, `pinch distance ${d} should be near zero`);
  const dOpen = pinchDistance(syntheticLandmarks('open_palm'));
  assert.ok(dOpen > 0.5, `open palm pinch distance ${dOpen} should be large`);
});

test('hand size is positive and stable across gestures', () => {
  for (const g of ['open_palm', 'fist', 'point', 'peace']) {
    const s = handSize(syntheticLandmarks(g));
    assert.ok(s > 0.02 && s < 0.3, `${g}: hand size ${s}`);
  }
});

test('smoothing converges and does not mutate inputs', () => {
  const a = syntheticLandmarks('fist', 0);
  const b = syntheticLandmarks('open_palm', 0);
  const smoothed = smoothLandmarks(a, b, 0.5);
  assert.equal(smoothed.length, 21);
  // Midpoint between the two frames for the index tip.
  const mid = (a[8].x + b[8].x) / 2;
  assert.ok(Math.abs(smoothed[8].x - mid) < 1e-9);
  // Inputs untouched.
  assert.notEqual(smoothed[8], b[8]);
  assert.equal(b[8].x, syntheticLandmarks('open_palm', 0)[8].x);
  // Null previous frame returns a copy of current.
  const first = smoothLandmarks(null, b);
  assert.deepEqual(first, b);
  assert.notEqual(first[0], b[0]);
  // Repeated smoothing converges toward the target.
  let cur = a;
  for (let i = 0; i < 20; i++) cur = smoothLandmarks(cur, b, 0.5);
  assert.ok(Math.abs(cur[8].x - b[8].x) < 1e-4);
});

test('synthetic hand waves over time but keeps its gesture', () => {
  const lm0 = syntheticLandmarks('peace', 0);
  const lm1 = syntheticLandmarks('peace', 2.5);
  assert.notEqual(lm0[0].x, lm1[0].x); // wrist moves with the wave
  assert.equal(classifyGesture(lm0), 'peace');
  assert.equal(classifyGesture(lm1), 'peace');
});

test('bounding box encloses all landmarks', () => {
  const lm = syntheticLandmarks('open_palm');
  const bb = boundingBox(lm);
  assert.ok(bb.minX <= bb.maxX && bb.minY <= bb.maxY);
  assert.ok(bb.width > 0.05 && bb.height > 0.05);
  for (const p of lm) {
    assert.ok(p.x >= bb.minX && p.x <= bb.maxX);
    assert.ok(p.y >= bb.minY && p.y <= bb.maxY);
  }
});

test('hand connections reference valid indices', () => {
  assert.ok(HAND_CONNECTIONS.length >= 20);
  for (const [a, b] of HAND_CONNECTIONS) {
    assert.ok(a >= 0 && a < 21 && b >= 0 && b < 21);
  }
});

test('every classified gesture has a label', () => {
  for (const g of ['open_palm', 'fist', 'point', 'peace', 'thumbs_up', 'pinch', 'rock', 'four', 'unknown']) {
    assert.ok(typeof GESTURE_LABELS[g] === 'string' && GESTURE_LABELS[g].length > 0, g);
  }
});
