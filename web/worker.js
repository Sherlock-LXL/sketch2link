/* All runtime, source and model files are served from this site's own directory. */
const base = new URL("../", self.location.href);
let runtime = null;
const loaded = new Set();

async function bytes(path) {
  const response = await fetch(new URL(path, base));
  if (!response.ok) throw new Error(`计算文件加载失败：${path} (${response.status})`);
  return new Uint8Array(await response.arrayBuffer());
}

async function initialize(progress) {
  if (runtime) return runtime;
  progress("首次使用，正在加载计算环境…");
  importScripts(new URL("runtime/pyodide.js", base).href);
  const py = await loadPyodide({ indexURL: new URL("runtime/", base).href });
  progress("正在加载数值计算库…");
  await py.loadPackage(["numpy", "scipy"]);
  py.FS.mkdirTree("/app/checkpoints");
  py.unpackArchive(await bytes("python.zip"), "zip", { extractDir: "/app" });
  await py.runPythonAsync("import sys\nsys.path.insert(0, '/app')\nfrom sketch2link.browser import predict_json");
  runtime = py;
  return py;
}

self.onmessage = async ({ data: { id, payload } }) => {
  const progress = message => self.postMessage({ id, type: "progress", message });
  try {
    const py = await initialize(progress);
    const mode = payload.mode === "dual_drive" ? "dual_drive" : "classic";
    if (!loaded.has(mode)) {
      progress("正在加载已训练模型…");
      const paths = [`${mode}.npz`, `${mode}.json`,
        ...(mode === "classic" ? ["train_bank.npz", "train_bank.json"] : [])];
      for (const path of paths) {
        py.FS.writeFile(`/app/checkpoints/${path}`, await bytes(`models/${path}`));
      }
      loaded.add(mode);
    }
    progress("正在预测参数并优化轨迹。");
    py.globals.set("request_json", JSON.stringify(payload));
    const packet = JSON.parse(await py.runPythonAsync("predict_json(request_json)"));
    py.globals.delete("request_json");
    packet.design_id = crypto.randomUUID();
    self.postMessage({ id, type: "result", packet });
  } catch (error) {
    self.postMessage({ id, type: "error", message: error.message || "机构计算失败，请重试。" });
  }
};
