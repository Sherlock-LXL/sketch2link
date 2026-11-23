"""Chrome 指针、HTTP 与动画验收，并录制演示。

在仓库根目录运行：python -m web.e2e --url http://127.0.0.1:8000
浏览器脚本只读取状态，交互使用鼠标、键盘与元素定位。
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from playwright.sync_api import sync_playwright
from sketch2link.kinematics import simulate

AUDIT_SCRIPT = """
window.__motionAudit = {frames:0, maxTipError:0, maxRodError:0, history:[]};
document.addEventListener('DOMContentLoaded', () => {
  const canvas = document.querySelector('#drawing-canvas');
  new MutationObserver(() => {
    if (document.querySelector('#app')?.dataset.phase !== 'playing') return;
    const tip = document.querySelector('#pen-tip');
    const points = document.querySelector('#mechanical-trace').points;
    if (!points.numberOfItems) return;
    const last = points.getItem(points.numberOfItems-1);
    const error = Math.hypot(Number(tip.getAttribute('cx'))-last.x, Number(tip.getAttribute('cy'))-last.y);
    const audit = window.__motionAudit;
    audit.frames++;
    audit.maxTipError = Math.max(audit.maxTipError,error);
    const lengths = ['ground-link','link-AB','link-BC','link-CD'].map(id=>{
      const line=document.getElementById(id);
      return Math.hypot(line.x2.baseVal.value-line.x1.baseVal.value,line.y2.baseVal.value-line.y1.baseVal.value);
    });
    audit.history.push({theta:Number(canvas.dataset.theta),lengths});
  }).observe(canvas,{subtree:true,attributes:true});
});
"""


def draw(page, points):
    # 读取实际 SVG 镜头，在 CSS 屏幕坐标中使用原生指针。
    matrix = page.locator("#drawing-canvas").evaluate(
        "e=>{const m=e.getScreenCTM();return [m.a,m.b,m.c,m.d,m.e,m.f]}"
    )
    a, b, c, d, e, f = matrix
    screen = [(a * x + c * y + e, b * x + d * y + f) for x, y in points]
    page.mouse.move(*screen[0])
    page.mouse.down()
    for point in screen[1:]:
        page.mouse.move(*point)
    page.mouse.up()
    assert page.locator("#app").get_attribute("data-phase") == "ready"
    return page.locator("#target-trajectory").get_attribute("points")


def generate(page):
    with page.expect_response(
        lambda r: r.url.endswith("/api/predict") and r.request.method == "POST", timeout=45000
    ) as response:
        page.get_by_role("button", name="生成机构", exact=True).click()
    actual = response.value
    assert actual.status == 200, actual.text()[:300]
    return actual.json()


def finish(page):
    page.wait_for_function(
        "document.querySelector('#app').dataset.phase === 'complete'", timeout=20000
    )


def trace_matches_tip(page):
    result = page.evaluate("""() => {
      const p=document.querySelector('#mechanical-trace').points;
      const tip=document.querySelector('#pen-tip');
      const end=p.getItem(p.numberOfItems-1);
      return Math.hypot(Number(tip.getAttribute('cx'))-end.x,Number(tip.getAttribute('cy'))-end.y);
    }""")
    assert result < 0.0002  # SVGPoint 使用 float32，属性与 FK 使用 float64。
    return result


def run(url, output, chrome=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cases, console_errors = [], []
    with sync_playwright() as pw:
        options = {"headless": True}
        if chrome:
            options["executable_path"] = chrome
        browser = pw.chromium.launch(**options)
        context = browser.new_context(
            viewport={"width": 1280, "height": 1000},
            device_scale_factor=1,
            record_video_dir="/tmp/sketch2link-browser-video",
            record_video_size={"width": 1280, "height": 1000},
            accept_downloads=True,
        )
        context.add_init_script(AUDIT_SCRIPT)
        page = context.new_page()
        page.on("pageerror", lambda error: console_errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        page.locator("#mode-classic").click()
        page.screenshot(path=str(output / "01_ready.png"), full_page=True)
        assert page.get_by_role("button", name="生成机构", exact=True).is_disabled()
        t = np.arange(160) * 2 * np.pi / 160
        ellipse = np.c_[500 + 195 * np.cos(t), 450 + 83 * np.sin(t)]
        original = draw(page, np.r_[ellipse, ellipse[:1]])
        page.screenshot(path=str(output / "02_user_drawing.png"), full_page=True)
        packet = generate(page)
        assert packet["prediction"]["status"] == "SUCCESS"
        page.wait_for_function(
            "Number(getComputedStyle(document.querySelector('#ground-part')).opacity)>.25 && "
            "Number(getComputedStyle(document.querySelector('#crank-part')).opacity)<.01",
            timeout=3000,
        )
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase === 'playing'", timeout=4000
        )
        page.wait_for_function("Number(document.querySelector('#drawing-canvas').dataset.theta)>.4")
        page.get_by_role("button", name="暂停", exact=True).click()
        paused_theta = page.locator("#drawing-canvas").get_attribute("data-theta")
        page.screenshot(path=str(output / "03_paused_mechanism.png"), full_page=True)
        tip_error = trace_matches_tip(page)
        page.set_viewport_size({"width": 1100, "height": 850})
        assert page.locator("#target-trajectory").get_attribute("points") == original
        assert page.locator("#drawing-canvas").get_attribute("data-theta") == paused_theta
        page.locator("#show-target").uncheck()
        assert (
            page.locator("#target-trajectory").evaluate("e=>getComputedStyle(e).visibility")
            == "hidden"
        )
        page.locator("#show-target").check()
        page.locator("#show-trace").uncheck()
        assert (
            page.locator("#mechanical-trace").evaluate("e=>getComputedStyle(e).visibility")
            == "hidden"
        )
        page.locator("#show-trace").check()
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        assert page.locator("#speed-output").text_content() == "3×"
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.get_by_role("button", name="继续", exact=True).click()
        finish(page)
        assert page.locator("#target-trajectory").get_attribute("points") == original
        assert float(page.locator("#drawing-canvas").get_attribute("data-theta")) == 2 * np.pi
        trace_matches_tip(page)
        page.screenshot(path=str(output / "04_completed_comparison.png"), full_page=True)
        audit = page.evaluate("() => window.__motionAudit")
        p = packet["geometry"]["parameters"]
        expected = [1, p["a"], p["b"], p["c"]]
        rod_error = 0
        for frame in audit["history"]:
            scale = frame["lengths"][0]
            rod_error = max(
                rod_error, max(abs(a - b * scale) for a, b in zip(frame["lengths"], expected))
            )
        assert audit["frames"] > 60
        assert audit["maxTipError"] < 0.0002
        assert rod_error < 0.0002
        cases.append(
            {
                "name": "native_pointer_full_flow_pause_resize_speed_toggles",
                "status": "PASS",
                "fit_error": packet["prediction"]["fit"]["trajectory_rmse"],
                "web_elapsed_ms": packet["web_elapsed_ms"],
                "captured_animation_frames": audit["frames"],
                "maximum_pen_trace_error_svg_units": audit["maxTipError"],
                "maximum_rod_residual_svg_units": rod_error,
                "original_blue_points_preserved": True,
                "visible_mechanism_overflow": packet["web_selection"]["overflow_svg_units"],
            }
        )
        with page.expect_download() as download:
            page.get_by_role("button", name="导出机构", exact=True).click()
        download.value.save_as(str(output / "web_prediction_export.json"))
        exported = json.loads((output / "web_prediction_export.json").read_text())
        assert exported["input"]["points_screen"] == packet["input"]["points_screen"]
        assert exported["cad"]["manufacturing"]["ground_length_mm"] == 100
        page.get_by_role("button", name="重新播放", exact=True).click()
        assert page.locator("#app").get_attribute("data-phase") in ("fitting", "assembling")
        assert page.locator("#mechanical-trace").get_attribute("points") == ""
        finish(page)
        assert page.locator("#target-trajectory").get_attribute("points") == original
        cases.append({"name": "replay_and_real_CAD_export", "status": "PASS"})
        page.get_by_role("button", name="重新绘制", exact=True).click()
        assert page.locator("#target-trajectory").get_attribute("points") == ""
        assert page.locator("#mechanical-trace").get_attribute("points") == ""
        video = page.video
        context.close()
        shutil.copyfile(video.path(), output / "drawing_to_mechanism.webm")

        context = browser.new_context(viewport={"width": 1280, "height": 1000})
        page = context.new_page()
        page.on("pageerror", lambda error: console_errors.append(str(error)))
        page.goto(url, wait_until="networkidle")
        page.locator("#mode-classic").click()
        variations = [
            ("translated", ellipse + [85, -60]),
            (
                "rotated_scaled",
                (ellipse - [500, 450])
                @ np.array([[math.cos(0.7), -math.sin(0.7)], [math.sin(0.7), math.cos(0.7)]])
                * 0.75
                + [500, 450],
            ),
            ("vertical_ellipse", np.c_[500 + 83 * np.cos(t), 450 + 195 * np.sin(t)]),
            ("different_start_reverse", np.roll(ellipse[::-1], 43, axis=0)),
        ]
        for name, raw in variations:
            original = draw(page, np.r_[raw, raw[:1]])
            packet = generate(page)
            assert packet["prediction"]["status"] == "SUCCESS"
            assert packet["prediction"]["fit"]["trajectory_rmse"] <= 0.05
            assert page.locator("#target-trajectory").get_attribute("points") == original
            page.get_by_role("button", name="暂停", exact=True).click()
            cases.append(
                {
                    "name": name,
                    "status": "PASS",
                    "fit_error": packet["prediction"]["fit"]["trajectory_rmse"],
                    "original_points_preserved": True,
                }
            )
            page.get_by_role("button", name="重新绘制", exact=True).click()
        for name, p in [
            ("asymmetric", [0.58, 1.35, 1.1, 2.3, 0.9]),
            ("self_intersection", [0.642, 1.559, 1.667, -0.308, -0.615]),
        ]:
            points = simulate(p, n=160)
            points -= points.mean(0)
            factor = min(320 / np.ptp(points[:, 0]), 260 / np.ptp(points[:, 1]))
            raw = points * np.array([factor, -factor]) + [500, 450]
            original = draw(page, np.r_[raw, raw[:1]])
            packet = generate(page)
            assert packet["prediction"]["status"] == "SUCCESS"
            assert page.locator("#target-trajectory").get_attribute("points") == original
            cases.append(
                {
                    "name": name,
                    "status": "PASS",
                    "fit_error": packet["prediction"]["fit"]["trajectory_rmse"],
                }
            )
            page.get_by_role("button", name="重新绘制", exact=True).click()
        r = 130 * (1 + 0.35 * np.cos(5 * t))
        star = np.c_[500 + r * np.cos(t), 450 + r * np.sin(t)]
        original = draw(page, np.r_[star, star[:1]])
        packet = generate(page)
        assert packet["prediction"]["status"] == "LOW_CONFIDENCE"
        assert page.locator("#app").get_attribute("data-phase") == "candidate"
        assert page.get_by_role("button", name="预览最佳候选").is_visible()
        page.screenshot(path=str(output / "05_low_confidence.png"), full_page=True)
        page.get_by_role("button", name="预览最佳候选").click()
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        finish(page)
        assert "拟合质量不足" in page.locator("#status-text").text_content()
        assert page.locator("#target-trajectory").get_attribute("points") == original
        trace_matches_tip(page)
        cases.append(
            {
                "name": "low_confidence_truthful_preview",
                "status": "PASS",
                "fit_error": packet["prediction"]["fit"]["trajectory_rmse"],
            }
        )
        if page.locator("#camera-button").is_visible():
            old = page.locator("#target-trajectory").get_attribute("points")
            page.locator("#camera-button").click()
            page.wait_for_function(
                "document.querySelector('#drawing-canvas').getAttribute('viewBox') !== '0 0 1000 900'"
            )
            assert page.locator("#target-trajectory").get_attribute("points") == old
            page.locator("#camera-button").click()
            page.wait_for_function(
                "document.querySelector('#drawing-canvas').getAttribute('viewBox') === '0 0 1000 900'"
            )
            cases.append(
                {"name": "explicit_camera_only_original_coordinates_unchanged", "status": "PASS"}
            )
        page.get_by_role("button", name="重新绘制", exact=True).click()
        original = draw(page, np.c_[np.linspace(340, 660, 50), np.full(50, 450)])
        page.get_by_role("button", name="生成机构", exact=True).click()
        page.wait_for_function(
            "document.querySelector('#status').dataset.tone === 'error'", timeout=15000
        )
        assert page.locator("#target-trajectory").get_attribute("points") == original
        cases.append({"name": "degenerate_input_preserved_and_rejected", "status": "PASS"})
        page.set_viewport_size({"width": 390, "height": 844})
        page.get_by_role("button", name="重新绘制", exact=True).click()
        page.locator("#empty-example").click()
        generate(page)
        finish(page)
        page.screenshot(path=str(output / "06_mobile_result.png"), full_page=True)
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
        cases.append({"name": "mobile_390px_actual_generation_and_animation", "status": "PASS"})
        assert not console_errors, console_errors
        context.close()
        browser.close()
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(output / "drawing_to_mechanism.webm"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output / "drawing_to_mechanism.mp4"),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except ImportError:
        pass  # 原始录像以 WebM 交付。
    report = {
        "url": url,
        "browser": "Chrome via Playwright; actual native pointer events",
        "prediction_mocks": False,
        "cases": cases,
        "console_errors": console_errors,
        "elapsed_s": time.perf_counter() - started,
        "demo": "drawing_to_mechanism.mp4",
        "success": True,
    }
    (output / "browser_e2e.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", default="results/v1_1")
    parser.add_argument(
        "--chrome", default="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    args = parser.parse_args()
    run(args.url, args.output, args.chrome if Path(args.chrome).exists() else None)
