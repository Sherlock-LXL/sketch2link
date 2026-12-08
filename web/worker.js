/** 运行时、源码与模型文件均从本站目录提供。 */
const base = new URL("../", self.location.href);
let runtime = null,
  queue = Promise.resolve();
const loaded = new Set();

async function bytes(path, activity = () => {}) {
  const response = await fetch(new URL(path, base));
  if (!response.ok) throw new Error(`计算文件加载失败：${path} (${response.status})`);
  const reader = response.body.getReader(), chunks = [];
  let size = 0, lastActivity = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    if (performance.now() - lastActivity >= 1000) {
      activity();
      lastActivity = performance.now();
    }
  }
  const result = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { result.set(chunk, offset); offset += chunk.length; }
  return result;
}

async function initialize(progress, timing) {
  if (runtime) return runtime;
  progress("首次使用，正在加载计算环境…", "initialization");
  let start = performance.now();
  importScripts(new URL("runtime/pyodide.js", base).href);
  const py = await loadPyodide({ indexURL: new URL("runtime/", base).href });
  timing.environment_initialization_ms = performance.now() - start;
  start = performance.now();
  progress("正在加载数值计算库…", "initialization");
  await py.loadPackage(["numpy", "scipy"]);
  timing.numeric_packages_load_ms = performance.now() - start;
  start = performance.now();
  py.FS.mkdirTree("/app/checkpoints");
  py.unpackArchive(await bytes("python.zip"), "zip", { extractDir: "/app" });
  await py.runPythonAsync(
    "import sys\nsys.path.insert(0, '/app')\nfrom sketch2link.browser import predict_json, load_model",
  );
  timing.source_import_ms = performance.now() - start;
  runtime = py;
  return py;
}

async function run({ id, payload }) {
  const started = performance.now();
  const mode = payload.mode === "dual_drive" ? "dual_drive" : "classic";
  const timing = {
    cold_runtime: !runtime, model_cache_hit: loaded.has(mode),
    environment_initialization_ms: 0, numeric_packages_load_ms: 0, source_import_ms: 0,
    model_download_ms: 0, model_load_ms: 0,
  };
  const progress = (message, stage) => self.postMessage({ id, type: "progress", message, stage });
  const activity = (stage) => self.postMessage({ id, type: "activity", stage });
  try {
    const py = await initialize(progress, timing);
    if (!loaded.has(mode)) {
      progress("正在加载已训练模型…", "model");
      const start = performance.now();
      const paths = [
        `${mode}.npz`, `${mode}.json`,
        ...(mode === "classic" ? ["train_bank.npz", "train_bank.json"] : []),
      ];
      for (const path of paths)
        py.FS.writeFile(`/app/checkpoints/${path}`, await bytes(`models/${path}`, () => activity("model")));
      timing.model_download_ms = performance.now() - start;
      py.globals.set("model_mode", mode);
      try {
        timing.model_load_ms = await py.runPythonAsync("load_model(model_mode)");
        loaded.add(mode); // 下载与模型构造都成功后才缓存。
      } finally {
        py.globals.delete("model_mode");
      }
    }
    progress("正在预测参数并优化轨迹。", "compute");
    py.globals.set("request_json", JSON.stringify(payload));
    let packet;
    try {
      packet = JSON.parse(await py.runPythonAsync("predict_json(request_json)"));
    } finally {
      py.globals.delete("request_json");
    }
    packet.design_id = crypto.randomUUID();
    packet.performance = { ...packet.performance, ...timing,
      worker_total_ms: performance.now() - started };
    self.postMessage({ id, type: "result", packet });
  } catch (error) {
    self.postMessage({
      id, type: "error", resetWorker: !runtime,
      message: error.message || "机构计算失败，请重试。",
    });
  }
}

// Pyodide 不允许并发运行 Python；取消时由主线程终止整个 Worker。
self.onmessage = ({ data }) => { queue = queue.then(() => run(data)); };
