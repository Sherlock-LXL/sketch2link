import { screenPose, solveFourBar } from "./kinematics.js";
import { HOME_VIEW, fitMechanismView, interpolateView } from "./camera.js";
import { predict, predictionTimeout, exportDesign } from "./engine.js";

const $ = (id) => document.getElementById(id);
const canvas = $("drawing-canvas");
const app = $("app");
const TAU = Math.PI * 2;
const DRAW_SECONDS = 8;
const REVEAL_SECONDS = 1.25;
const ZOOM_OUT_SECONDS = 0.95;
const ZOOM_BACK_SECONDS = 1.15;
const MAX_ANGLE_STEP = TAU / 720;
const state = {
  mode: "classic",
  raw: [],
  drawing: false,
  result: null,
  phase: "empty",
  theta: 0,
  reveal: 0,
  paused: false,
  trace: [],
  lastTime: null,
  request: null,
  sequence: 0,
  camera: { expanded: [...HOME_VIEW], transition: null, manualExpanded: false },
};
const playIcon = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m7 4 9 6-9 6z"/></svg>';
const pauseIcon =
  '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4h3v12H6zm5 0h3v12h-3z"/></svg>';

function status(message, tone = "neutral") {
  $("status-text").textContent = message;
  $("status").dataset.tone = tone;
}

function setPhase(phase) {
  state.phase = phase;
  app.dataset.phase = phase;
  updateControls();
}

function updateControls() {
  const active = ["fitting", "assembling", "playing", "returning"].includes(state.phase);
  $("generate-button").disabled =
    state.raw.length < 3 || state.phase === "loading" || state.drawing;
  $("generate-button").querySelector("span").textContent =
    state.phase === "loading" ? "生成中…" : "生成机构";
  $("play-button").disabled = !state.result || ["candidate", "loading"].includes(state.phase);
  $("replay-button").disabled = !state.result || ["candidate", "loading"].includes(state.phase);
  $("export-button").disabled = !state.result;
  document.querySelectorAll("[data-mode]").forEach((button) => {
    button.disabled = state.drawing;
    button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
  });
  $("camera-button").disabled = active || state.phase === "loading";
  $("play-button").innerHTML = active && !state.paused ? pauseIcon : playIcon;
  $("play-button").setAttribute(
    "aria-label",
    active && !state.paused ? "暂停" : state.paused ? "继续" : "播放",
  );
  app.dataset.paused = String(state.paused);
  $("step-draw").classList.toggle("active", ["empty", "drawing", "ready"].includes(state.phase));
  $("step-build").classList.toggle(
    "active",
    ["loading", "fitting", "assembling", "candidate"].includes(state.phase),
  );
  $("step-play").classList.toggle(
    "active",
    ["playing", "returning", "complete"].includes(state.phase),
  );
  updateCandidateCard();
}

const pointsAttribute = (points) => points.map((p) => `${p[0]},${p[1]}`).join(" ");
function updateTarget(closed = true) {
  const points = closed && state.raw.length > 2 ? [...state.raw, state.raw[0]] : state.raw;
  $("target-trajectory").setAttribute("points", pointsAttribute(points));
}

function hideMechanism() {
  $("mechanism").toggleAttribute("hidden", true);
  $("mechanism").setAttribute("visibility", "hidden");
  document.querySelectorAll("#mechanism .assembly-part").forEach((part) => {
    part.style.opacity = "0";
  });
}

function reset() {
  state.request?.abort();
  state.request = null;
  state.sequence++;
  state.raw = [];
  state.result = null;
  state.drawing = false;
  state.paused = false;
  state.theta = 0;
  state.reveal = 0;
  state.trace = [];
  state.lastTime = null;
  state.camera.transition = null;
  state.camera.expanded = [...HOME_VIEW];
  state.camera.manualExpanded = false;
  $("target-trajectory").setAttribute("points", "");
  $("mechanical-trace").setAttribute("points", "");
  hideMechanism();
  $("empty-state").hidden = false;
  $("canvas-hint").hidden = true;
  $("loading-state").hidden = true;
  $("candidate-card").hidden = true;
  $("progress").hidden = true;
  $("camera-button").hidden = true;
  $("camera-button").textContent = "查看全机构 ↗";
  canvas.setAttribute("viewBox", HOME_VIEW.join(" "));
  canvas.dataset.camera = "idle";
  canvas.dataset.theta = "0";
  canvas.dataset.tracePoints = "0";
  setPhase("empty");
  status("等待绘制闭合轨迹。");
}

function drawingPoint(event) {
  const point = new DOMPoint(event.clientX, event.clientY);
  const matrix = canvas.getScreenCTM();
  if (!matrix) return null;
  const local = point.matrixTransform(matrix.inverse());
  return [local.x, local.y];
}

function addPoint(event) {
  const point = drawingPoint(event);
  if (!point) return;
  const previous = state.raw.at(-1);
  if (!previous || point[0] !== previous[0] || point[1] !== previous[1]) {
    state.raw.push(point);
  }
}

canvas.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.button !== 0) return;
  event.preventDefault();
  reset();
  state.drawing = true;
  canvas.setPointerCapture(event.pointerId);
  $("empty-state").hidden = true;
  addPoint(event);
  setPhase("drawing");
  status("正在绘制，松开后自动闭合。");
  updateTarget(false);
});

canvas.addEventListener("pointermove", (event) => {
  if (!state.drawing) return;
  const events = event.getCoalescedEvents?.() || [];
  for (const point of events.length ? events : [event]) addPoint(point);
  updateTarget(false);
});

function finishDrawing(event) {
  if (!state.drawing) return;
  if (event.type !== "pointercancel") addPoint(event);
  state.drawing = false;
  if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  updateTarget(true);
  if (state.raw.length < 3) {
    reset();
    status("点数不足，请绘制闭合轨迹。");
  } else {
    $("canvas-hint").hidden = false;
    setPhase("ready");
    status("轨迹已闭合，可生成机构。");
  }
}
canvas.addEventListener("pointerup", finishDrawing);
canvas.addEventListener("pointercancel", finishDrawing);

function fitText() {
  const error = state.result.prediction.fit.trajectory_rmse * 100;
  const text = `RMS 偏差 ${error < 0.1 ? "< 0.1" : error.toFixed(1)}%`;
  const max = state.result.prediction.fit.max_local_deviation;
  return max === undefined
    ? text
    : `${text} · 最大偏差 ${max * 100 < 0.1 ? "< 0.1" : (max * 100).toFixed(1)}%`;
}

function updateCandidateCard() {
  const low = state.result?.prediction.status === "LOW_CONFIDENCE";
  const suggestComplex = low && state.result.mode === "classic";
  $("candidate-card").hidden = !low || (!suggestComplex && state.phase !== "candidate");
  $("candidate-title").textContent = suggestComplex ? "简易模式误差较大" : "拟合质量不足";
  $("candidate-description").textContent = low
    ? `${fitText()} · ${suggestComplex ? "可尝试复杂模式。" : "可预览最佳候选。"}`
    : "";
  $("switch-complex-button").hidden = !suggestComplex;
  $("preview-button").hidden = state.phase !== "candidate";
}

async function generate() {
  if (state.raw.length < 3 || state.phase === "loading") return;
  const sequence = ++state.sequence;
  const controller = new AbortController();
  state.request?.abort();
  state.request = controller;
  state.result = null;
  state.trace = [];
  state.lastTime = null;
  state.paused = false;
  state.camera.transition = null;
  canvas.dataset.camera = "idle";
  $("mechanical-trace").setAttribute("points", "");
  hideMechanism();
  $("camera-button").hidden = true;
  $("canvas-hint").hidden = true;
  $("empty-state").hidden = true;
  $("candidate-card").hidden = true;
  $("loading-state").hidden = false;
  $("progress").hidden = true;
  setPhase("loading");
  status("正在预测参数并优化轨迹。");
  const timeout = setTimeout(() => controller.abort("timeout"), predictionTimeout);
  try {
    const result = await predict(
      { mode: state.mode, points: state.raw, coordinate_system: "screen_y_down", closed: true },
      controller.signal,
      (message) => {
        if (sequence === state.sequence) status(message);
      },
    );
    if (sequence !== state.sequence) return;
    if (!result.geometry) {
      const reason =
        result.prediction?.status === "INVALID_INPUT"
          ? "曲线太接近直线或一个点，请画出有二维范围的闭合曲线。"
          : result.message || "暂时没有找到可以连续运动的机构，请换一条曲线。";
      throw new Error(reason);
    }
    state.result = result;
    state.camera.expanded = fitMechanismView(result.geometry, state.raw);
    $("camera-button").hidden = state.camera.expanded.every((v, i) => v === HOME_VIEW[i]);
    if (result.prediction.status === "LOW_CONFIDENCE") {
      setPhase("candidate");
      status(`拟合质量不足 · ${fitText()} · 可预览候选`, "warning");
    } else {
      status(`机构有效 · ${fitText()}`, "success");
      startAnimation();
    }
  } catch (error) {
    if (sequence !== state.sequence) return;
    setPhase("ready");
    status(error.name === "AbortError" ? "等待超时，请重试生成机构。" : error.message, "error");
    $("canvas-hint").hidden = false;
  } finally {
    clearTimeout(timeout);
    if (sequence === state.sequence) {
      $("loading-state").hidden = true;
      state.request = null;
      updateControls();
    }
  }
}

function setPoint(id, p) {
  $(id).setAttribute("cx", p[0]);
  $(id).setAttribute("cy", p[1]);
}
function setLine(id, p, q) {
  const line = $(id);
  line.setAttribute("x1", p[0]);
  line.setAttribute("y1", p[1]);
  line.setAttribute("x2", q[0]);
  line.setAttribute("y2", q[1]);
}
function renderPose() {
  if (!state.result) return;
  const pose = screenPose(state.result.geometry, state.theta);
  const { A, B, C, D, P } = pose;
  const dual = state.result.mode === "dual_drive";
  setLine("ground-link", A, D);
  setLine("link-AB", A, B);
  setLine("link-BC", B, dual ? P : C);
  setLine("link-CD", C, D);
  setLine("link-CP", C, P);
  for (const name of ["A", "D"]) {
    setPoint(`motor-${name}`, pose[name]);
  }
  for (const name of ["A", "B", "C", "D"]) setPoint(`joint-${name}`, pose[name]);
  setPoint("pen-tip", P);
  setPoint("pen-halo", P);
  $("pen-support").setAttribute("points", pointsAttribute([B, P, C]));
  for (const name of ["A", "D"]) {
    $(`label-${name}`).setAttribute("x", pose[name][0] + 10);
    $(`label-${name}`).setAttribute("y", pose[name][1] + 18);
  }
  const length = Math.hypot(D[0] - A[0], D[1] - A[1]);
  const dx = (D[0] - A[0]) / length,
    dy = (D[1] - A[1]) / length;
  const hatch = [];
  for (let i = 0; i <= 10; i++) {
    const x = A[0] + ((D[0] - A[0]) * i) / 10;
    const y = A[1] + ((D[1] - A[1]) * i) / 10;
    hatch.push(`M${x - 3 * dy},${y + 3 * dx}l${-8 * dy - 5 * dx},${8 * dx - 5 * dy}`);
  }
  $("ground-hatch").setAttribute("d", hatch.join(""));
  canvas.dataset.theta = String(state.theta);
  canvas.dataset.tracePoints = String(state.trace.length);
}

function renderAssembly() {
  const fraction = state.reveal / REVEAL_SECONDS;
  const parts =
    state.result?.mode === "dual_drive"
      ? ["ground-part", "crank-part", "coupler-part", "rocker-part", "distal-part", "pen-part"]
      : ["ground-part", "crank-part", "coupler-part", "rocker-part", "pen-part"];
  parts.forEach((id, i) => {
    const value = Math.min(1, Math.max(0, (fraction - (i * 0.8) / (parts.length - 1)) / 0.2));
    $(id).style.opacity = value * value * (3 - 2 * value);
  });
}

function startAnimation() {
  if (!state.result) return;
  state.theta = 0;
  state.reveal = 0;
  state.paused = false;
  state.trace = [];
  state.camera.manualExpanded = false;
  $("mechanical-trace").setAttribute("points", "");
  hideMechanism();
  const dual = state.result.mode === "dual_drive";
  $("distal-part").toggleAttribute("hidden", !dual);
  $("pen-support").toggleAttribute("hidden", dual);
  for (const name of ["A", "D"]) $(`motor-${name}`).toggleAttribute("hidden", !dual);
  $("progress").hidden = false;
  state.lastTime = null;
  renderPose();
  renderAssembly();
  $("mechanism").setAttribute("visibility", "visible");
  $("mechanism").toggleAttribute("hidden", false);
  const needsZoom = !state.camera.expanded.every((v, i) => v === HOME_VIEW[i]);
  if (needsZoom) {
    setPhase("fitting");
    moveCamera(state.camera.expanded, ZOOM_OUT_SECONDS, "fitting", () => setPhase("assembling"));
  } else {
    setPhase("assembling");
    moveCamera(HOME_VIEW, ZOOM_OUT_SECONDS, "manual");
  }
}

function moveCamera(to, duration, stage, done = null) {
  const from = canvas.getAttribute("viewBox").split(/\s+/).map(Number);
  if (from.every((v, i) => v === to[i])) {
    canvas.dataset.camera = "idle";
    state.camera.transition = null;
    done?.();
    return;
  }
  state.camera.transition = { from, to: [...to], elapsed: 0, duration, stage, done };
  canvas.dataset.camera = stage;
}

function advanceCamera(dt) {
  const transition = state.camera.transition;
  if (!transition) return;
  transition.elapsed = Math.min(transition.duration, transition.elapsed + dt);
  const view = interpolateView(
    transition.from,
    transition.to,
    transition.elapsed / transition.duration,
  );
  canvas.setAttribute("viewBox", view.join(" "));
  if (transition.elapsed === transition.duration) {
    state.camera.transition = null;
    canvas.dataset.camera = "idle";
    transition.done?.();
  }
}

function completePlayback() {
  setPhase("complete");
  const lowQuality = state.result.prediction.status === "LOW_CONFIDENCE";
  status(
    lowQuality
      ? `候选预览完成 · 拟合质量不足 · ${fitText()}`
      : `绘制完成 · 机构有效 · ${fitText()}`,
    lowQuality ? "warning" : "success",
  );
}

function appendTrace(toTheta) {
  const step = state.result.mode === "dual_drive" ? TAU / 4096 : MAX_ANGLE_STEP;
  while (state.theta < toTheta) {
    state.theta = Math.min(toTheta, state.theta + step);
    state.trace.push(screenPose(state.result.geometry, state.theta).P);
  }
  // 轨迹采样使用可见画笔相同的正运动学与坐标变换。
  $("mechanical-trace").setAttribute("points", pointsAttribute(state.trace));
}

function updateProgress() {
  const value =
    state.phase === "fitting"
      ? (state.camera.transition?.elapsed || 0) / ZOOM_OUT_SECONDS
      : state.phase === "assembling"
        ? state.reveal / REVEAL_SECONDS
        : state.theta / TAU;
  $("motion-label").textContent = state.paused
    ? "已暂停"
    : state.phase === "fitting"
      ? "调整视图"
      : state.phase === "returning"
        ? "返回轨迹视图"
        : state.phase === "assembling"
          ? "装配机构"
          : state.phase === "complete"
            ? "绘制完成"
            : "机构绘图中";
  $("progress-percent").textContent = `${Math.round(value * 100)}%`;
  $("progress-fill").style.width = `${value * 100}%`;
}

function animate(now) {
  const dt =
    state.lastTime === null ? 0 : Math.min(0.05, Math.max(0, (now - state.lastTime) / 1000));
  state.lastTime = now;
  try {
    if (!state.paused && state.result) {
      advanceCamera(dt);
      if (state.phase === "assembling") {
        state.reveal = Math.min(REVEAL_SECONDS, state.reveal + dt);
        renderAssembly();
        if (state.reveal === REVEAL_SECONDS) {
          state.trace = [screenPose(state.result.geometry, 0).P];
          $("mechanical-trace").setAttribute("points", pointsAttribute(state.trace));
          setPhase("playing");
        }
      } else if (state.phase === "playing") {
        const speed = Number($("speed-slider").value);
        appendTrace(Math.min(TAU, state.theta + ((dt * TAU) / DRAW_SECONDS) * speed));
        renderPose();
        if (state.theta >= TAU) {
          setPhase("returning");
          moveCamera(HOME_VIEW, ZOOM_BACK_SECONDS, "returning", completePlayback);
        }
      }
    }
    if (
      state.result &&
      ["fitting", "assembling", "playing", "returning", "complete"].includes(state.phase)
    )
      updateProgress();
  } catch (error) {
    state.paused = true;
    status("机构运动出现异常，请重新生成。", "error");
    updateControls();
  }
  requestAnimationFrame(animate);
}

$("clear-button").addEventListener("click", reset);
$("generate-button").addEventListener("click", generate);
$("preview-button").addEventListener("click", startAnimation);
$("replay-button").addEventListener("click", startAnimation);
$("play-button").addEventListener("click", () => {
  if (state.phase === "complete") {
    startAnimation();
    return;
  }
  state.paused = !state.paused;
  updateControls();
  updateProgress();
});
$("speed-slider").addEventListener("input", () => {
  $("speed-output").value = `${$("speed-slider").value}×`;
});
$("show-target").addEventListener("change", () => {
  $("target-trajectory").style.visibility = $("show-target").checked ? "visible" : "hidden";
});
$("show-trace").addEventListener("change", () => {
  $("mechanical-trace").style.visibility = $("show-trace").checked ? "visible" : "hidden";
});
$("export-button").addEventListener("click", () => {
  if (!state.result) return;
  exportDesign(state.result);
});

function loadExample(name) {
  reset();
  const points = [];
  for (let i = 0; i < 256; i++) {
    const theta = (i * TAU) / 256;
    if (name === "ellipse" || name === "vertical") {
      points.push(
        name === "ellipse"
          ? [500 + 195 * Math.cos(theta), 450 + 83 * Math.sin(theta)]
          : [500 + 83 * Math.cos(theta), 450 + 195 * Math.sin(theta)],
      );
    } else if (name === "flower" || name === "butterfly") {
      const r = 145 * (1 + 0.3 * Math.cos(5 * theta));
      points.push(
        name === "flower"
          ? [500 + r * Math.cos(theta), 450 + r * Math.sin(theta)]
          : [500 + 160 * Math.sin(2 * theta), 450 + 145 * Math.sin(theta)],
      );
    } else {
      const p =
        name === "crossing"
          ? { a: 0.642, b: 1.559, c: 1.667, u: -0.308, v: -0.615 }
          : { a: 0.58, b: 1.35, c: 1.1, u: 2.3, v: 0.9 };
      points.push(solveFourBar(p, theta).P);
    }
  }
  if (!["ellipse", "vertical", "flower", "butterfly"].includes(name)) {
    const mean = [0, 0];
    points.forEach((p) => {
      mean[0] += p[0] / points.length;
      mean[1] += p[1] / points.length;
    });
    const xs = points.map((p) => p[0]),
      ys = points.map((p) => p[1]);
    const scale = Math.min(
      370 / (Math.max(...xs) - Math.min(...xs)),
      290 / (Math.max(...ys) - Math.min(...ys)),
    );
    state.raw = points.map((p) => [500 + (p[0] - mean[0]) * scale, 450 - (p[1] - mean[1]) * scale]);
  } else state.raw = points;
  updateTarget();
  $("empty-state").hidden = true;
  $("canvas-hint").hidden = false;
  setPhase("ready");
  status("示例已载入，可生成机构。");
  closeExamples();
}
function closeExamples() {
  $("examples-menu").hidden = true;
  $("examples-button").setAttribute("aria-expanded", "false");
}
$("examples-button").addEventListener("click", () => {
  $("examples-menu").hidden = !$("examples-menu").hidden;
  $("examples-button").setAttribute("aria-expanded", String(!$("examples-menu").hidden));
});
document
  .querySelectorAll("[data-example]")
  .forEach((button) => button.addEventListener("click", () => loadExample(button.dataset.example)));
$("empty-example").addEventListener("click", () => loadExample("ellipse"));
$("camera-button").addEventListener("click", () => {
  if (!state.result) return;
  state.camera.manualExpanded = !state.camera.manualExpanded;
  moveCamera(
    state.camera.manualExpanded ? state.camera.expanded : HOME_VIEW,
    ZOOM_OUT_SECONDS,
    "manual",
  );
  $("camera-button").textContent = state.camera.manualExpanded ? "返回绘图视图 ↙" : "查看全机构 ↗";
});
document.addEventListener("click", (event) => {
  if (!event.target.closest(".example-menu")) closeExamples();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeExamples();
});
function selectMode(mode) {
  if (state.mode === mode) return;
  const raw = state.raw;
  reset();
  state.mode = mode;
  state.raw = raw;
  updateTarget();
  if (raw.length >= 3) {
    $("empty-state").hidden = true;
    $("canvas-hint").hidden = false;
    setPhase("ready");
    status("轨迹已保留，可生成所选机构。");
  }
  $("mode-description").textContent =
    state.mode === "dual_drive"
      ? "双电机五杆机构 · 绘制闭合轨迹，生成机构并对比实际描迹。"
      : "单电机四杆机构 · 绘制闭合轨迹，生成机构并对比实际描迹。";
  $("metric-description").textContent =
    state.mode === "dual_drive"
      ? "复杂模式误差为双向点到轮廓距离，按目标 RMS 半径归一化；导出含毫米尺寸与双电机时序。"
      : "简易模式误差为对齐采样点的均方根距离，按目标 RMS 半径归一化。";
  updateControls();
}
document
  .querySelectorAll("[data-mode]")
  .forEach((button) => button.addEventListener("click", () => selectMode(button.dataset.mode)));
$("switch-complex-button").addEventListener("click", () => selectMode("dual_drive"));
updateControls();
requestAnimationFrame(animate);
