import test from "node:test";
import assert from "node:assert/strict";
import { solveFourBar, applyMatrix, screenPose } from "./kinematics.js";
const p = { a: 0.3, b: 1.2, c: 1.1, u: 0.7, v: 0.3 };
const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

test("Every frame closes all links on both fixed branches", () => {
  for (const branch of [1, -1])
    for (let i = 0; i <= 2000; i++) {
      const pose = solveFourBar(p, (i * 2 * Math.PI) / 2000, branch);
      for (const [name, ends] of [
        ["a", ["A", "B"]],
        ["b", ["B", "C"]],
        ["c", ["C", "D"]],
      ]) {
        assert.ok(Math.abs(distance(pose[ends[0]], pose[ends[1]]) - p[name]) < 1e-12);
      }
      const r = [pose.D[0] - pose.B[0], pose.D[1] - pose.B[1]];
      const w = [pose.C[0] - pose.B[0], pose.C[1] - pose.B[1]];
      assert.ok(branch * (r[0] * w[1] - r[1] * w[0]) > 0);
    }
});

test("One transform preserves the mechanism and P with a negative v and u outside BC", () => {
  const p = { a: 0.642, b: 1.559, c: 1.667, u: -0.308, v: -0.615 };
  const s = 185,
    phi = 0.91;
  const matrix = [
    s * Math.cos(phi),
    -s * Math.sin(phi),
    -s * Math.sin(phi),
    -s * Math.cos(phi),
    520,
    300,
  ];
  const geometry = { parameters: p, assembly_branch: 1, local_to_screen_matrix: matrix };
  for (let i = 0; i <= 720; i++) {
    const theta = (i * 2 * Math.PI) / 720;
    const local = solveFourBar(p, theta);
    const screen = screenPose(geometry, theta);
    for (const name of ["A", "B", "C", "D", "P"])
      assert.deepEqual(screen[name], applyMatrix(local[name], matrix));
    assert.ok(Math.abs(distance(screen.B, screen.C) - p.b * s) < 1e-10);
    assert.ok(Math.abs(distance(screen.B, screen.P) - Math.hypot(p.u, p.v) * s) < 1e-10);
  }
});
