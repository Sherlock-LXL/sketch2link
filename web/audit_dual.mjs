/** 以 Python 参考状态独立核对发布的浏览器控制器与正运动学。 */
import fs from "node:fs";
import { screenPose } from "./kinematics.js";
const payload = JSON.parse(fs.readFileSync(0, "utf8"));
let maxError = 0;
for (const item of payload.cases) {
  const geometry = item.geometry;
  for (const frame of item.reference) {
    const actual = screenPose(geometry, frame.phase * 2 * Math.PI);
    for (const name of ["A", "B", "P", "C", "D"]) {
      maxError = Math.max(
        maxError,
        Math.hypot(
          actual[name][0] - frame.screen[name][0],
          actual[name][1] - frame.screen[name][1],
        ),
      );
    }
  }
}
if (maxError > 1e-8) throw new Error(`JavaScript/Python FK mismatch: ${maxError}`);
process.stdout.write(
  JSON.stringify({ success: true, maximum_pose_error_svg: maxError, cases: payload.cases.length }),
);
