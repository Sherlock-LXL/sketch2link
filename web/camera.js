import { screenPose } from "./kinematics.js";

export const HOME_VIEW = Object.freeze([0, 0, 1000, 900]);

export function fitMechanismView(geometry, raw, home = HOME_VIEW, padding = 48) {
  let minX = home[0] + padding, minY = home[1] + padding;
  let maxX = home[0] + home[2] - padding, maxY = home[1] + home[3] - padding;
  function include(point) {
    minX = Math.min(minX, point[0]); minY = Math.min(minY, point[1]);
    maxX = Math.max(maxX, point[0]); maxY = Math.max(maxY, point[1]);
  }
  raw.forEach(include);
  // Fit the whole motion envelope before playback, rather than chase the moving pen.
  for (let i = 0; i <= 1440; i++) {
    Object.values(screenPose(geometry, i * 2 * Math.PI / 1440)).forEach(include);
  }
  minX -= padding; minY -= padding; maxX += padding; maxY += padding;
  if (minX >= home[0] && minY >= home[1] &&
      maxX <= home[0] + home[2] && maxY <= home[1] + home[3]) return [...home];
  const aspect = home[2] / home[3];
  const width = Math.max(maxX - minX, (maxY - minY) * aspect);
  const height = width / aspect;
  return [(minX + maxX - width) / 2, (minY + maxY - height) / 2, width, height];
}

export function interpolateView(from, to, progress) {
  if (progress <= 0) return [...from];
  if (progress >= 1) return [...to];
  const t = progress;
  const eased = t * t * t * (10 + t * (-15 + 6 * t));
  const width = from[2] * Math.exp(Math.log(to[2] / from[2]) * eased);
  const height = from[3] * Math.exp(Math.log(to[3] / from[3]) * eased);
  // Tie panning to the zoom factor so the original view stays inside expanding views.
  const pan = Math.abs(to[2] - from[2]) > 1e-9 ? (width - from[2]) / (to[2] - from[2]) : eased;
  const cx = from[0] + from[2] / 2 + ((to[0] + to[2] / 2) - (from[0] + from[2] / 2)) * pan;
  const cy = from[1] + from[3] / 2 + ((to[1] + to[3] / 2) - (from[1] + from[3] / 2)) * pan;
  return [cx - width / 2, cy - height / 2, width, height];
}
