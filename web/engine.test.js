import test from "node:test";
import assert from "node:assert/strict";

test("Active downloads renew only the loading watchdog; computation stays bounded and retry works", async () => {
  const original = { document: globalThis.document, Worker: globalThis.Worker,
    setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout };
  const timers = new Map();
  let nextTimer = 0, currentWorker;
  globalThis.document = { querySelector: () => ({ content: "browser" }) };
  globalThis.Worker = class {
    constructor() { currentWorker = this; }
    postMessage(message) { this.id = message.id; }
    terminate() { this.terminated = true; }
  };
  globalThis.setTimeout = (fn, ms) => { timers.set(++nextTimer, { fn, ms }); return nextTimer; };
  globalThis.clearTimeout = (id) => timers.delete(id);
  try {
    const { predict, predictionTimeout } = await import("./engine.js");
    assert.equal(predictionTimeout, 90000);
    const controller = new AbortController();
    const result = predict({}, controller.signal);
    const send = (type, stage) => currentWorker.onmessage({ data: { id: currentWorker.id, type, stage } });
    send("progress", "model");
    const firstTimer = nextTimer;
    send("activity", "model");
    assert.ok(!timers.has(firstTimer));
    assert.equal(timers.get(nextTimer).ms, 20000);
    send("progress", "compute");
    const computeTimer = nextTimer;
    send("activity", "compute");
    send("activity", "model");
    assert.equal(nextTimer, computeTimer);
    assert.equal(timers.get(computeTimer).ms, 25000);
    timers.get(computeTimer).fn();
    await assert.rejects(result, { name: "AbortError" });
    assert.ok(currentWorker.terminated);
    const retry = predict({}, controller.signal);
    currentWorker.onmessage({ data: { id: currentWorker.id, type: "result", packet: { valid: true } } });
    assert.deepEqual(await retry, { valid: true });
    assert.equal(timers.size, 0);
  } finally {
    Object.assign(globalThis, original);
  }
});
