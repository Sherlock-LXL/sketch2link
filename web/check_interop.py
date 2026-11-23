"""浏览器回归：JS/Python 姿态一致性与推理取消。"""

import json
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from .e2e import draw, generate, finish


def run():
    output = Path("results/browser/interop")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        browser = pw.chromium.launch(
            headless=True, **({"executable_path": str(chrome)} if chrome.exists() else {})
        )
        page = browser.new_page(viewport={"width": 1280, "height": 1000})
        page.goto("http://127.0.0.1:8000", wait_until="networkidle")
        page.locator("#mode-classic").click()
        t = np.arange(140) * 2 * np.pi / 140
        raw = np.c_[500 + 420 * np.cos(t), 450 + 178 * np.sin(t)]
        blue = draw(page, np.r_[raw, raw[:1]])
        packet = generate(page)
        page.wait_for_function("document.querySelector('#app').dataset.phase === 'playing'")
        page.get_by_role("button", name="暂停", exact=True).click()
        theta = float(page.locator("#drawing-canvas").get_attribute("data-theta"))
        server_pose = page.request.get(
            f"http://127.0.0.1:8000/api/designs/{packet['design_id']}/state?theta={theta}"
        ).json()["screen"]
        error = 0
        for name in ("A", "B", "C", "D", "P"):
            node = page.locator("#pen-tip" if name == "P" else f"#joint-{name}")
            position = [float(node.get_attribute("cx")), float(node.get_attribute("cy"))]
            error = max(error, float(np.linalg.norm(np.asarray(position) - server_pose[name])))
        assert error < 1e-8
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        page.get_by_role("button", name="继续", exact=True).click()
        finish(page)
        assert page.locator("#drawing-canvas").get_attribute("viewBox") == "0 0 1000 900"
        camera_checked = False
        if page.locator("#camera-button").is_visible():
            page.locator("#camera-button").click()
            page.wait_for_function(
                "document.querySelector('#drawing-canvas').getAttribute('viewBox') !== '0 0 1000 900'"
            )
            assert page.locator("#target-trajectory").get_attribute("points") == blue
            page.locator("#camera-button").click()
            page.wait_for_function(
                "document.querySelector('#drawing-canvas').getAttribute('viewBox') === '0 0 1000 900'"
            )
            camera_checked = True
        assert camera_checked, "large actual user sketch should expose full-mechanism camera"
        page.get_by_role("button", name="重新绘制", exact=True).click()
        ellipse = np.c_[500 + 195 * np.cos(t), 450 + 83 * np.sin(t)]
        draw(page, np.r_[ellipse, ellipse[:1]])
        page.get_by_role("button", name="生成机构", exact=True).click()
        assert page.locator("#app").get_attribute("data-phase") == "loading"
        page.get_by_role("button", name="重新绘制", exact=True).click()
        assert page.locator("#app").get_attribute("data-phase") == "empty"
        new_raw = np.c_[500 + 83 * np.cos(t), 450 + 195 * np.sin(t)]
        new_blue = draw(page, np.r_[new_raw, new_raw[:1]])
        new_packet = generate(page)
        assert new_packet["prediction"]["status"] == "SUCCESS"
        assert page.locator("#target-trajectory").get_attribute("points") == new_blue
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        finish(page)
        assert page.locator("#target-trajectory").get_attribute("points") == new_blue
        assert page.locator("#app").get_attribute("data-phase") == "complete"
        browser.close()
    result = {
        "success": True,
        "maximum_JS_Python_pose_difference_svg_units": error,
        "explicit_camera_and_return_preserve_original": camera_checked,
        "redraw_while_real_inference_pending": "PASS",
        "new_prediction_is_not_overwritten_by_stale_result": "PASS",
    }
    (output / "browser_interop.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
