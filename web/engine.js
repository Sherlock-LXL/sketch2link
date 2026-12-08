const STATIC = document.querySelector('meta[name="sketch2link-engine"]')?.content === "browser";
let worker = null,
  nextId = 0;
const pending = new Map();

export const predictionTimeout = STATIC ? 90000 : 30000;
const stageTimeout = { initialization: 45000, model: 20000, compute: 25000 };

function stopWorker() {
  worker?.terminate();
  worker = null;
  for (const request of pending.values()) {
    request.cleanup();
    request.reject(new DOMException("计算已取消。", "AbortError"));
  }
  pending.clear();
}

function getWorker() {
  if (worker) return worker;
  worker = new Worker(new URL("./worker.js", import.meta.url));
  worker.onmessage = ({ data }) => {
    const request = pending.get(data.id);
    if (!request) return;
    if (data.type === "progress" || data.type === "activity") {
      request.setStage(data.stage, data.type === "activity");
      if (data.type === "progress") request.progress(data.message);
      return;
    }
    pending.delete(data.id);
    request.cleanup();
    if (data.type === "error") {
      request.reject(new Error(data.message));
      if (data.resetWorker) stopWorker();
    } else request.resolve(data.packet);
  };
  worker.onerror = (event) => {
    for (const request of pending.values()) {
      request.cleanup();
      request.reject(new Error(event.message || "计算环境加载失败，请重试。"));
    }
    pending.clear();
    worker?.terminate();
    worker = null;
  };
  return worker;
}

export async function predict(payload, signal, progress = () => {}) {
  if (!STATIC) {
    const response = await fetch(new URL("../api/predict", import.meta.url), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    const packet = await response.json();
    if (!response.ok && !packet.prediction) throw new Error(packet.message || "机构计算失败。");
    return packet;
  }
  if (signal.aborted) throw new DOMException("计算已取消。", "AbortError");
  return new Promise((resolve, reject) => {
    const id = ++nextId;
    const abort = () => stopWorker();
    let timer = null, stage = null;
    pending.set(id, {
      resolve,
      reject,
      progress,
      setStage: (next, activity = false) => {
        if (!stageTimeout[next] || (next === stage && !activity)) return;
        if (activity && (next !== stage || next === "compute")) return;
        stage = next;
        clearTimeout(timer);
        timer = setTimeout(stopWorker, stageTimeout[next]);
      },
      cleanup: () => {
        clearTimeout(timer);
        signal.removeEventListener("abort", abort);
      },
    });
    signal.addEventListener("abort", abort, { once: true });
    getWorker().postMessage({ id, payload });
  });
}

export function exportDesign(packet) {
  const blob = new Blob([JSON.stringify(packet, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "Sketch2Link-mechanism.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
