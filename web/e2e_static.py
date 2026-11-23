"""在 GitHub Pages 子目录验收浏览器 ML 与物理推理。"""

import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlparse
import numpy as np
from playwright.sync_api import sync_playwright
from .e2e import draw, finish, trace_matches_tip
from sketch2link.service import states
from sketch2link.kinematics import PARAMETER_NAMES
from sketch2link.dual_drive.inference import transformed_states
from sketch2link.dual_drive.kinematics import LENGTH_NAMES
from sketch2link.dual_drive.control import contour_metrics
from sketch2link.normalization import normalize_curve


def generate(page, output, name):
    started = time.perf_counter()
    page.locator("#generate-button").click()
    page.wait_for_function(
        "document.querySelector('#app').dataset.phase!=='loading'", timeout=300000
    )
    assert page.locator("#status").get_attribute("data-tone") != "error", page.locator(
        "#status-text"
    ).inner_text()
    with page.expect_download() as download:
        page.locator("#export-button").click()
    path = output / f"{name}.json"
    download.value.save_as(path)
    return json.loads(path.read_text()), time.perf_counter() - started


def assert_hidden(page):
    assert page.locator("#target-trajectory").get_attribute("points") == ""
    assert page.locator("#mechanical-trace").get_attribute("points") == ""
    assert page.locator("#mechanism").evaluate("e=>getComputedStyle(e).display") == "none"
    assert page.locator("#export-button").is_disabled()


def run(url, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    errors, requests, cases = [], [], []
    with sync_playwright() as pw:
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        browser = pw.chromium.launch(
            headless=True, **({"executable_path": str(chrome)} if chrome.exists() else {})
        )
        page = browser.new_page(viewport={"width": 1280, "height": 1000}, accept_downloads=True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda request: requests.append(request.url))
        page.goto(url)
        assert page.locator("#mode-classic").get_attribute("aria-pressed") == "true"
        page.locator("#empty-example").click()
        page.locator("#generate-button").click()
        page.wait_for_function("document.querySelector('#app').dataset.phase==='loading'")
        page.locator("#clear-button").click()
        assert_hidden(page)
        cases.append({"name": "cancel_first_runtime_load_and_reset", "status": "PASS"})
        page.locator("#empty-example").click()
        blue = page.locator("#target-trajectory").get_attribute("points")
        packet, elapsed = generate(page, output, "classic")
        assert packet["mode"] == "classic" and packet["prediction"]["status"] == "SUCCESS"
        assert (
            packet["input"]["points_screen"]
            == [[float(x) for x in point.split(",")] for point in blue.split()][:-1]
        )
        verify_motion(page, packet, blue)
        page.screenshot(path=str(output / "classic.png"), full_page=True)
        cases.append(
            {
                "name": "classic_trained_model_real_motion_export",
                "status": "PASS",
                "elapsed_s": elapsed,
                "rms": packet["prediction"]["fit"]["trajectory_rmse"],
            }
        )
        page.locator("#clear-button").click()
        assert_hidden(page)
        page.locator("#examples-button").click()
        page.locator('[data-example="flower"]').click()
        blue = page.locator("#target-trajectory").get_attribute("points")
        packet, elapsed = generate(page, output, "classic_flower")
        assert packet["prediction"]["status"] == "LOW_CONFIDENCE"
        assert page.locator("#switch-complex-button").is_visible()
        page.locator("#preview-button").click()
        assert page.locator("#switch-complex-button").is_visible()
        page.locator("#switch-complex-button").click()
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        packet, elapsed = generate(page, output, "dual_flower")
        assert packet["mode"] == "dual_drive" and packet["prediction"]["status"] == "SUCCESS"
        assert len(packet["cad"]["motor_data"]["time_s"]) == 721
        verify_motion(page, packet, blue)
        page.screenshot(path=str(output / "dual_flower.png"), full_page=True)
        cases.append(
            {
                "name": "low_confidence_hint_switch_preserves_target_dual_ML_physics",
                "status": "PASS",
                "elapsed_s": elapsed,
                "rms": packet["prediction"]["fit"]["trajectory_rmse"],
            }
        )
        human = json.loads(Path("examples/hand_drawn_test.json").read_text())["records"]
        record = next(record for record in human if record["category"] == "flower")
        raw = np.asarray(record["points_screen"], float)
        raw -= raw.mean(0)
        raw = raw / np.sqrt(np.mean(np.sum(raw**2, axis=1))) * 150 + [500, 450]
        blue = draw(page, np.r_[raw, raw[:1]])
        packet, elapsed = generate(page, output, "dual_human")
        assert packet["prediction"]["status"] == "SUCCESS"
        verify_motion(page, packet, blue)
        actual = np.asarray(
            [
                [float(x) for x in point.split(",")]
                for point in page.locator("#mechanical-trace").get_attribute("points").split()
            ]
        )
        target = np.asarray(packet["input"]["points_screen"])
        _, meta = normalize_curve(target * [1, -1])
        metrics = contour_metrics(
            meta.normalize(actual * [1, -1]), meta.normalize(target * [1, -1])
        )
        assert metrics["trajectory_rmse"] < 0.01 and metrics["max_local_deviation"] < 0.03
        page.screenshot(path=str(output / "dual_human.png"), full_page=True)
        cases.append(
            {
                "name": "real_human_stroke_actual_visible_FK_contour",
                "status": "PASS",
                "key_id": record["key_id"],
                "elapsed_s": elapsed,
                **metrics,
            }
        )
        page.locator("#replay-button").click()
        assert page.locator("#mechanical-trace").get_attribute("points") == ""
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        page.locator("#clear-button").click()
        assert_hidden(page)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("()=>document.documentElement.scrollWidth<=innerWidth")
        page.locator("#examples-button").click()
        page.locator('[data-example="butterfly"]').click()
        blue = page.locator("#target-trajectory").get_attribute("points")
        packet, elapsed = generate(page, output, "dual_butterfly")
        assert packet["prediction"]["status"] == "SUCCESS"
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        finish(page)
        assert page.locator("#target-trajectory").get_attribute("points") == blue
        trace_matches_tip(page)
        page.screenshot(path=str(output / "mobile.png"), full_page=True)
        page.locator("#clear-button").click()
        assert_hidden(page)
        cases.append(
            {"name": "mobile_butterfly_replay_and_reset", "status": "PASS", "elapsed_s": elapsed}
        )
        browser.close()
    assert not errors, errors
    origin = urlparse(url)
    assert not [request for request in requests if urlparse(request).netloc != origin.netloc]
    assert not [request for request in requests if "/api/" in request]
    result = {
        "success": True,
        "url": url,
        "cases": cases,
        "page_errors": errors,
        "external_requests": 0,
        "backend_requests": 0,
        "trained_models": True,
        "mock_predictions": False,
    }
    (output / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def verify_motion(page, packet, blue):
    if page.locator("#app").get_attribute("data-phase") in ("fitting", "assembling", "playing"):
        page.get_by_role("button", name="暂停", exact=True).click()
    geometry = packet["geometry"]
    theta = float(page.locator("#drawing-canvas").get_attribute("data-theta"))
    if packet["mode"] == "classic":
        pose = states(
            [geometry["parameters"][key] for key in PARAMETER_NAMES],
            geometry["assembly_branch"],
            geometry["local_to_screen_matrix"],
            [theta],
        )[0]["screen"]
    else:
        pose = transformed_states(
            [geometry["parameters"][key] for key in LENGTH_NAMES],
            packet["control"],
            geometry["local_to_screen_matrix"],
            [theta / (2 * np.pi)],
        )[0]["screen"]
    for name, point in pose.items():
        node = page.locator("#pen-tip" if name == "P" else "#joint-" + name)
        np.testing.assert_allclose(
            [float(node.get_attribute("cx")), float(node.get_attribute("cy"))], point, atol=1e-8
        )
    if page.locator("#play-button").get_attribute("aria-label") == "继续":
        page.get_by_role("button", name="继续", exact=True).click()
    page.locator("#speed-slider").focus()
    page.locator("#speed-slider").press("End")
    finish(page)
    assert page.locator("#target-trajectory").get_attribute("points") == blue
    assert page.locator("#drawing-canvas").get_attribute("viewBox") == "0 0 1000 900"
    trace_matches_tip(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8090/sketch2link/")
    parser.add_argument("--output", default="results/static")
    args = parser.parse_args()
    run(args.url, args.output)
