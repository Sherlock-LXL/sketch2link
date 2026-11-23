"""以原生指针重放真实手绘，验收双驱 FK、电机、镜头与界面。"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from playwright.sync_api import sync_playwright
from .e2e import draw, generate, finish, trace_matches_tip
from .check_camera import MONITOR, hold_paused
from sketch2link.dual_drive.control import contour_metrics
from sketch2link.normalization import normalize_curve

AUDIT = """
window.__dualAudit={frames:0,maxTipError:0,history:[]};
document.addEventListener('DOMContentLoaded',()=>{
 const svg=document.getElementById('drawing-canvas');
 new MutationObserver(()=>{
  if(document.getElementById('app').dataset.phase!=='playing')return;
  const lines=['ground-link','link-AB','link-BC','link-CD','link-CP'].map(id=>{
   const l=document.getElementById(id);
   return Math.hypot(l.x2.baseVal.value-l.x1.baseVal.value,l.y2.baseVal.value-l.y1.baseVal.value);
  });
  const trace=document.getElementById('mechanical-trace').points,tip=document.getElementById('pen-tip');
  if(!trace.numberOfItems)return;
  const last=trace.getItem(trace.numberOfItems-1),a=window.__dualAudit;
  a.frames++;a.maxTipError=Math.max(a.maxTipError,Math.hypot(+tip.getAttribute('cx')-last.x,+tip.getAttribute('cy')-last.y));
  a.history.push(lines);
 }).observe(svg,{subtree:true,attributes:true});
});
"""


def scaled_human(record, radius=150):
    raw = np.array(record["points_screen"])
    raw -= raw.mean(0)
    return raw / np.sqrt(np.mean(np.sum(raw**2, axis=1))) * radius + [500, 450]


def run(url="http://127.0.0.1:8000", output="results/dual_drive/browser"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    human = json.loads(Path("examples/hand_drawn_test.json").read_text())["records"]
    demo = next(r for r in human if r["category"] == "flower")
    cases, errors = [], []

    def save_progress():
        (output / "browser_progress.json").write_text(
            json.dumps({"cases": cases, "console_errors": errors}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    started = time.perf_counter()
    with sync_playwright() as pw:
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        browser = pw.chromium.launch(
            headless=True, **({"executable_path": chrome} if Path(chrome).exists() else {})
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 1000},
            accept_downloads=True,
            record_video_dir=str(output / "video"),
            record_video_size={"width": 1280, "height": 1000},
        )
        context.add_init_script(AUDIT)
        context.add_init_script(MONITOR)
        page = context.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url, wait_until="networkidle")
        assert page.locator("[data-mode]").count() == 2
        assert page.locator("#mode-classic").get_attribute("aria-pressed") == "true"
        page.locator("#mode-dual").click()
        assert page.locator("#mode-dual").get_attribute("aria-pressed") == "true"
        page.screenshot(path=str(output / "01_dual_ready.png"), full_page=True)
        raw = scaled_human(demo, 235)  # FK 包络超出初始视口，用于验收自动缩放。
        blue = draw(page, np.r_[raw, raw[:1]])
        page.screenshot(path=str(output / "02_human_drawing.png"), full_page=True)
        # 切换模式时保留原始笔画坐标。
        page.locator("#mode-classic").click()
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        page.locator("#mode-dual").click()
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        packet = generate(page)
        assert packet["mode"] == "dual_drive"
        assert packet["prediction"]["status"] == "SUCCESS"
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase==='fitting'", timeout=3000
        )
        page.get_by_role("button", name="暂停", exact=True).click()
        hold_paused(page)
        page.set_viewport_size({"width": 980, "height": 850})
        hold_paused(page)
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.get_by_role("button", name="继续", exact=True).click()
        page.wait_for_function(
            "Number(getComputedStyle(document.querySelector('#ground-part')).opacity)>.25 && "
            "Number(getComputedStyle(document.querySelector('#crank-part')).opacity)<.01",
            timeout=4000,
        )
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase==='playing'", timeout=4000
        )
        page.wait_for_function("Number(document.querySelector('#drawing-canvas').dataset.theta)>.8")
        page.get_by_role("button", name="暂停", exact=True).click()
        hold_paused(page)
        theta = float(page.locator("#drawing-canvas").get_attribute("data-theta"))
        server = page.request.get(
            url
            + f"/api/designs/{packet['design_id']}/state?t="
            + str(theta / (2 * np.pi) * packet["control"]["duration_s"])
        ).json()
        pose_error = 0.0
        for name in ("A", "B", "C", "D", "P"):
            node = page.locator("#pen-tip" if name == "P" else "#joint-" + name)
            xy = [float(node.get_attribute("cx")), float(node.get_attribute("cy"))]
            pose_error = max(
                pose_error, float(np.linalg.norm(np.array(xy) - server["screen"][name]))
            )
        assert pose_error < 1e-8
        trace_matches_tip(page)
        page.screenshot(path=str(output / "03_real_five_bar.png"), full_page=True)
        for checkbox, target in [
            ("#show-target", "#target-trajectory"),
            ("#show-trace", "#mechanical-trace"),
        ]:
            page.locator(checkbox).uncheck()
            assert page.locator(target).evaluate("e=>getComputedStyle(e).visibility") == "hidden"
            page.locator(checkbox).check()
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        assert page.locator("#speed-output").text_content() == "3×"
        page.get_by_role("button", name="继续", exact=True).click()
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase==='returning'", timeout=12000
        )
        page.get_by_role("button", name="暂停", exact=True).click()
        hold_paused(page)
        full_trace = page.locator("#mechanical-trace").get_attribute("points")
        page.get_by_role("button", name="继续", exact=True).click()
        finish(page)
        assert page.locator("#drawing-canvas").get_attribute("viewBox") == "0 0 1000 900"
        assert page.locator("#mechanical-trace").get_attribute("points") == full_trace
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        trace_matches_tip(page)
        page.screenshot(path=str(output / "04_actual_comparison.png"), full_page=True)
        actual = np.array([[float(x) for x in value.split(",")] for value in full_trace.split()])
        original = np.array(packet["input"]["points_screen"])
        _, meta = normalize_curve(original * [1, -1])
        visible_fit = contour_metrics(
            meta.normalize(actual * [1, -1]), meta.normalize(original * [1, -1])
        )
        assert visible_fit["trajectory_rmse"] < 0.01 and visible_fit["max_local_deviation"] < 0.03
        audit = page.evaluate("()=>window.__dualAudit")
        p = packet["geometry"]["parameters"]
        expected = [
            1.0,
            p["left_proximal"],
            p["left_distal"],
            p["right_proximal"],
            p["right_distal"],
        ]
        rod_error = max(
            max(abs(x - y * frame[0]) for x, y in zip(frame, expected))
            for frame in audit["history"]
        )
        assert rod_error < 0.0003
        assert audit["frames"] > 60 and audit["maxTipError"] < 0.0003
        camera = page.evaluate("()=>window.__cameraCheck")
        assert camera["maxOverflow"] == 0.0
        cases.append(
            {
                "name": "real_human_flower_full_motion_and_export",
                "status": "PASS",
                "human_key_id": demo["key_id"],
                "human_source": demo["source_url"],
                "source_is_synthetic": False,
                "visible_trace_metrics": visible_fit,
                "animation_frames": audit["frames"],
                "maximum_rod_residual_svg": rod_error,
                "maximum_pen_trace_error_svg": audit["maxTipError"],
                "maximum_JS_Python_pose_error_svg": pose_error,
                "maximum_joint_overflow_css_px": camera["maxOverflow"],
                "original_stroke_preserved": True,
                "pause_zoom_return_resize_speed_toggles": "PASS",
            }
        )
        save_progress()
        with page.expect_download() as download:
            page.get_by_role("button", name="导出机构", exact=True).click()
        download.value.save_as(str(output / "web_prediction_export.json"))
        exported = json.loads((output / "web_prediction_export.json").read_text())
        assert exported["cad"]["motor_data"] == packet["motor_data"]
        page.get_by_role("button", name="重新播放", exact=True).click()
        assert page.locator("#mechanical-trace").get_attribute("points") == ""
        finish(page)
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        cases.append({"name": "dual_replay_identical_stroke", "status": "PASS"})
        save_progress()
        video = page.video
        context.close()
        shutil.copyfile(video.path(), output / "human_drawing_to_dual_drive.webm")
        context = browser.new_context(viewport={"width": 1280, "height": 1000})
        page = context.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url, wait_until="networkidle")
        page.locator("#mode-dual").click()
        for record in human:
            raw = scaled_human(record, 120)
            original = draw(page, np.r_[raw, raw[:1]])
            packet = generate(page)
            assert packet["prediction"]["status"] == "SUCCESS"
            assert page.locator("#target-trajectory").get_attribute("points") == original
            assert packet["prediction"]["mechanism"]["validation"]["valid"]
            cases.append(
                {
                    "name": "actual_human_" + record["key_id"],
                    "category": record["category"],
                    "status": "PASS",
                    "fit": packet["prediction"]["fit"],
                    "representation": packet["control"]["representation"],
                }
            )
            save_progress()
            page.get_by_role("button", name="重新绘制", exact=True).click()
        page.set_viewport_size({"width": 390, "height": 844})
        page.locator("#examples-button").click()
        page.locator('[data-example="butterfly"]').click()
        generate(page)
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        finish(page)
        assert page.evaluate("()=>document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(output / "05_mobile_dual.png"), full_page=True)
        cases.append({"name": "mobile_butterfly_full_real_motion", "status": "PASS"})
        save_progress()
        page.get_by_role("button", name="重新绘制", exact=True).click()
        blue = draw(page, np.c_[np.linspace(300, 600, 40), np.full(40, 450)])
        page.get_by_role("button", name="生成机构", exact=True).click()
        page.wait_for_function("document.querySelector('#status').dataset.tone==='error'")
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        cases.append({"name": "dual_degenerate_input_preserved_rejected", "status": "PASS"})
        save_progress()
        assert not errors, errors
        context.close()
        browser.close()
    import imageio_ffmpeg

    conversion = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i",
            str(output / "human_drawing_to_dual_drive.webm"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output / "human_drawing_to_dual_drive.mp4"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    (output / "video_conversion.log").write_bytes(conversion.stdout + conversion.stderr)
    conversion.check_returncode()
    report = {
        "success": True,
        "url": url,
        "cases": cases,
        "console_errors": errors,
        "real_checkpoint": True,
        "prediction_mocks": False,
        "elapsed_s": time.perf_counter() - started,
    }
    (output / "browser_e2e.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", default="results/dual_drive/browser")
    args = parser.parse_args()
    run(args.url, args.output)
