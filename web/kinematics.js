/** 每帧沿用 V1 圆交点计算。 */
export function solveFourBar(p, theta, branch = 1) {
  if (branch !== 1 && branch !== -1) throw new Error("Invalid assembly branch");
  const { a, b, c, u, v } = p;
  const B = [a * Math.cos(theta), a * Math.sin(theta)];
  const rvec = [1 - B[0], -B[1]];
  const r = Math.hypot(...rvec);
  const x = (b * b - c * c + r * r) / (2 * r);
  const h2 = b * b - x * x;
  if (r < 1e-12 || h2 < -1e-12 || !Number.isFinite(h2)) {
    throw new Error("The mechanism does not close");
  }
  const h = Math.sqrt(Math.max(0, h2));
  const q = rvec.map((value) => value / r);
  const C = [B[0] + x * q[0] - branch * h * q[1], B[1] + x * q[1] + branch * h * q[0]];
  const e = [(C[0] - B[0]) / b, (C[1] - B[1]) / b];
  const P = [B[0] + u * e[0] - v * e[1], B[1] + u * e[1] + v * e[0]];
  return { A: [0, 0], B, C, D: [1, 0], P };
}

export function applyMatrix(point, matrix) {
  const [a, b, c, d, e, f] = matrix;
  return [a * point[0] + c * point[1] + e, b * point[0] + d * point[1] + f];
}

export function motorAngles(control, phase) {
  if (control.representation === "fourier") {
    return control.offset.map((offset, motor) => {
      let theta = offset + phase * 2 * Math.PI * control.winding[motor];
      for (let i = 0; i < control.cos[motor].length; i++) {
        const x = phase * 2 * Math.PI * (i + 1);
        theta += control.cos[motor][i] * Math.cos(x) + control.sin[motor][i] * Math.sin(x);
      }
      return theta;
    });
  }
  const cycles = Math.floor(phase),
    u = phase - cycles;
  const knots = control.knots;
  let lo = 0,
    hi = knots.length - 2;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (knots[mid] <= u) lo = mid;
    else hi = mid - 1;
  }
  const x = u - knots[lo];
  return control.coefficients.map(
    (coeff, motor) =>
      ((coeff[lo][0] * x + coeff[lo][1]) * x + coeff[lo][2]) * x +
      coeff[lo][3] +
      cycles * 2 * Math.PI * control.winding[motor],
  );
}

export function solveFiveBar(p, angles, branch) {
  const { left_proximal: l1, left_distal: l2, right_proximal: r1, right_distal: r2 } = p;
  const B = [l1 * Math.cos(angles[0]), l1 * Math.sin(angles[0])];
  const C = [1 + r1 * Math.cos(angles[1]), r1 * Math.sin(angles[1])];
  const v = [C[0] - B[0], C[1] - B[1]],
    distance = Math.hypot(...v);
  const x = (l2 * l2 - r2 * r2 + distance * distance) / (2 * distance);
  const h2 = l2 * l2 - x * x;
  if (distance < 1e-12 || h2 < -1e-12 || !Number.isFinite(h2) || ![1, -1].includes(branch)) {
    throw new Error("The five-bar mechanism does not close");
  }
  const q = v.map((value) => value / distance),
    h = branch * Math.sqrt(Math.max(0, h2));
  const P = [B[0] + x * q[0] - h * q[1], B[1] + x * q[1] + h * q[0]];
  return { A: [0, 0], B, P, C, D: [1, 0] };
}

export function screenPose(geometry, theta) {
  const local =
    geometry.mode === "dual_drive"
      ? solveFiveBar(
          geometry.parameters,
          motorAngles(geometry.control, theta / (2 * Math.PI)),
          geometry.assembly_branch,
        )
      : solveFourBar(geometry.parameters, theta, geometry.assembly_branch);
  return Object.fromEntries(
    Object.entries(local).map(([key, point]) => [
      key,
      applyMatrix(point, geometry.local_to_screen_matrix),
    ]),
  );
}
