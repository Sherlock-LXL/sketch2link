"""真实 UI、导出结果与 Worker 降速校准。运行 python -m web.performance_audit --help。"""

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import threading
import time
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout


class RendererQuota:
    """仅暂停本次启动的 Chromium renderer；结束时始终恢复进程。"""

    def __init__(self, pids, rate):
        self.pids, self.rate = pids, rate
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def notify(self, action):
        for pid in self.pids:
            try:
                os.kill(pid, action)
            except ProcessLookupError:
                pass

    def run(self):
        try:
            while not self.done.wait(0.04):
                self.notify(signal.SIGSTOP)
                if self.done.wait(0.04 * (self.rate - 1)):
                    break
                self.notify(signal.SIGCONT)
        finally:
            self.notify(signal.SIGCONT)

    def start(self):
        self.thread.start()

    def stop(self):
        self.done.set()
        self.thread.join(timeout=2)
        self.notify(signal.SIGCONT)


def worker_probe(page):
    return page.evaluate("""async () => {
      const source=`self.onmessage=()=>{
        const t=performance.now();let s=0;
        for(let i=0;i<20000000;i++)s+=Math.sin(i*.001);
        postMessage({ms:performance.now()-t,value:s});
      }`;
      const url=URL.createObjectURL(new Blob([source],{type:"text/javascript"}));
      const worker=new Worker(url);
      try {
        return await new Promise((resolve,reject)=>{
          worker.onmessage=e=>resolve(e.data.ms);
          worker.onerror=e=>reject(new Error(e.message));
          worker.postMessage(null);
        });
      } finally {worker.terminate();URL.revokeObjectURL(url);}
    }""")


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {"engine": args.engine, "cpu_rate_requested": args.cpu,
              "mobile_viewport": args.mobile, "cases": [], "errors": []}
    quota = None
    with sync_playwright() as pw:
        engine = pw.chromium if args.engine == "chrome" else getattr(pw, args.engine)
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        launch = {"executable_path": str(chrome)} if args.engine == "chrome" and chrome.exists() else {}
        device = {"viewport": {"width": 390, "height": 844} if args.mobile
                  else {"width": 1280, "height": 1000}, "accept_downloads": True}
        if args.mobile:
            device.update(has_touch=True, device_scale_factor=2)
            if args.engine != "firefox":
                device["is_mobile"] = True
        context = None
        if args.firefox_profile:
            if args.engine != "firefox":
                raise ValueError("--firefox-profile requires --engine firefox")
            context = engine.launch_persistent_context(
                args.firefox_profile, headless=True, timeout=15000, **device,
                firefox_user_prefs={"browser.shell.checkDefaultBrowser": False},
            )
            browser = context.browser
        else:
            browser = engine.launch(headless=True, **launch)
        try:
            report["browser_version"] = browser.version
            context = context or browser.new_context(**device)
            page = context.new_page()
            page.on("pageerror", lambda error: report["errors"].append(str(error)))
            page.goto(args.url)
            page.locator("#generate-button").wait_for()
            report["worker_probe_normal_ms"] = statistics.median(worker_probe(page) for _ in range(3))
            if args.cpu > 1:
                if args.engine not in ("chrome", "chromium") or os.name != "posix":
                    raise ValueError("Worker process quota requires Chromium on macOS/Linux")
                session = browser.new_browser_cdp_session()
                processes = session.send("SystemInfo.getProcessInfo")["processInfo"]
                pids = [int(p["id"]) for p in processes if p["type"] == "renderer"]
                if not pids:
                    raise ValueError("No owned renderer process found")
                quota = RendererQuota(pids, args.cpu)
                quota.start()
                report["worker_probe_throttled_ms"] = statistics.median(worker_probe(page) for _ in range(3))
                report["worker_measured_slowdown"] = (
                    report["worker_probe_throttled_ms"] / report["worker_probe_normal_ms"]
                )
                report["throttle_method"] = "owned-renderer-process-duty-cycle"
            else:
                report["throttle_method"] = "none"
            presets = page.locator("[data-example]").evaluate_all("nodes=>nodes.map(n=>n.dataset.example)")
            cold = True
            for mode in [args.mode] if args.mode else ["classic", "dual_drive"]:
                page.locator("#mode-classic" if mode == "classic" else "#mode-dual").click()
                names = [args.only] if args.only else presets
                if args.repeat_ellipse and names[0] == "ellipse":
                    names = [names[0], *names]
                for index, name in enumerate(names):
                    page.locator("#examples-button").click()
                    page.locator(f'[data-example="{name}"]').click()
                    start = time.perf_counter()
                    page.locator("#generate-button").click()
                    record = {"mode": mode, "preset": name, "repeat": index, "cold_request": cold}
                    limit = args.cold_limit if cold else args.warm_limit
                    try:
                        page.wait_for_function("document.querySelector('#app').dataset.phase!=='loading'",
                                               timeout=limit * 1000)
                        record.update(elapsed_ms=1000 * (time.perf_counter() - start),
                                      phase=page.locator("#app").get_attribute("data-phase"),
                                      ui_status=page.locator("#status-text").inner_text())
                        if page.locator("#status").get_attribute("data-tone") == "error":
                            record["returned"] = False
                        else:
                            if record["phase"] == "candidate":
                                page.locator("#preview-button").click()
                            with page.expect_download() as download:
                                page.locator("#export-button").click()
                            path = output / f"{mode}-{name}-{index}.json"
                            download.value.save_as(path)
                            packet = json.loads(path.read_text())
                            prediction = packet["prediction"]
                            record.update(returned=bool(packet.get("geometry")),
                                          prediction_status=prediction["status"],
                                          kinematic_valid=prediction["mechanism"]["validation"]["valid"],
                                          rmse=prediction["fit"]["trajectory_rmse"],
                                          performance=packet.get("performance"),
                                          web_elapsed_ms=packet.get("web_elapsed_ms"))
                            cold = False
                    except PlaywrightTimeout:
                        record.update(elapsed_ms=1000 * (time.perf_counter() - start),
                                      returned=False, audit_deadline_s=limit)
                        page.locator("#clear-button").click()
                        cold = True
                    report["cases"].append(record)
                    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
                    print(json.dumps({k: v for k, v in record.items() if k != "performance"}), flush=True)
            report["completed"] = True
            (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            assert not report["errors"] and all(c["returned"] and c["kinematic_valid"] for c in report["cases"])
        finally:
            if quota:
                quota.stop()
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--engine", default="chrome", choices=["chrome", "chromium", "firefox", "webkit"])
    parser.add_argument("--cpu", type=float, default=1)
    parser.add_argument("--mobile", action="store_true")
    parser.add_argument("--only")
    parser.add_argument("--mode", choices=["classic", "dual_drive"])
    parser.add_argument("--cold-limit", type=float, default=90)
    parser.add_argument("--warm-limit", type=float, default=30)
    parser.add_argument("--repeat-ellipse", action="store_true")
    parser.add_argument("--firefox-profile", help="Independent profile in an authorized temporary directory")
    run(parser.parse_args())
