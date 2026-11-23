import test from "node:test";
import assert from "node:assert/strict";
import { HOME_VIEW, fitMechanismView, interpolateView } from "./camera.js";
import { screenPose } from "./kinematics.js";

const parameters = { a: 0.3, b: 1.2, c: 1.1, u: 0.7, v: 0.3 };
const fits = (p, v) =>
  p[0] >= v[0] - 1e-8 &&
  p[1] >= v[1] - 1e-8 &&
  p[0] <= v[0] + v[2] + 1e-8 &&
  p[1] <= v[1] + v[3] + 1e-8;

test("All joints and signed pen offsets fit across the whole motion", () => {
  const geometry = {
    parameters,
    assembly_branch: 1,
    local_to_screen_matrix: [760, 230, 230, -760, -1100, 1300],
  };
  const raw = [
    [450, 400],
    [560, 470],
  ];
  const view = fitMechanismView(geometry, raw);
  assert.ok(view[2] > HOME_VIEW[2]);
  assert.ok(Math.abs(view[2] / view[3] - HOME_VIEW[2] / HOME_VIEW[3]) < 1e-12);
  for (let i = 0; i <= 4000; i++) {
    for (const point of Object.values(screenPose(geometry, (i * 2 * Math.PI) / 4000))) {
      assert.ok(fits(point, view));
    }
  }
  assert.ok(raw.every((p) => fits(p, view)));
});

test("An already visible mechanism keeps the original view", () => {
  const geometry = {
    parameters,
    assembly_branch: 1,
    local_to_screen_matrix: [90, 0, 0, -90, 450, 500],
  };
  assert.deepEqual(fitMechanismView(geometry, [[500, 450]]), HOME_VIEW);
});

test("Zoom and return are smooth, monotonic and retain the original drawing view", () => {
  const expanded = [-1000, -900, 6000, 5400];
  assert.deepEqual(interpolateView(HOME_VIEW, expanded, 0), HOME_VIEW);
  assert.deepEqual(interpolateView(expanded, HOME_VIEW, 1), HOME_VIEW);
  let lastWidth = HOME_VIEW[2];
  for (let i = 0; i <= 100; i++) {
    const view = interpolateView(HOME_VIEW, expanded, i / 100);
    assert.ok(view[2] >= lastWidth);
    assert.ok(fits([HOME_VIEW[0], HOME_VIEW[1]], view));
    assert.ok(fits([HOME_VIEW[2], HOME_VIEW[3]], view));
    assert.ok(Math.abs(view[2] / view[3] - 10 / 9) < 1e-12);
    lastWidth = view[2];
  }
  const initialDelta = interpolateView(HOME_VIEW, expanded, 0.0001)[2] - HOME_VIEW[2];
  assert.ok(initialDelta < 0.000001); // 过渡端点速度与加速度均为零。
});
