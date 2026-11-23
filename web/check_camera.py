"""用浏览器原生交互验收自动缩放、暂停继续与重新绘制。"""

import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from playwright.sync_api import sync_playwright
from .e2e import draw, generate, finish, trace_matches_tip

MONITOR = """
window.__cameraCheck={frames:0,samples:[],maxOverflow:0,maxPenError:0};
document.addEventListener('DOMContentLoaded',()=>{
  function observe(){
    const a=window.__cameraCheck,svg=document.querySelector('#drawing-canvas'),app=document.querySelector('#app');
    a.frames++;
    if(svg&&app){
      const phase=app.dataset.phase;
      if(['fitting','playing','returning'].includes(phase)){
        const view=svg.getAttribute('viewBox').split(/\\s+/).map(Number);
        a.samples.push({phase,view,theta:Number(svg.dataset.theta||0)});
        if(phase==='playing'){
          const matrix=svg.getScreenCTM(),bounds=svg.getBoundingClientRect();
          for(const name of ['joint-A','joint-B','joint-C','joint-D','pen-tip']){
            const node=document.getElementById(name);
            const p=new DOMPoint(Number(node.getAttribute('cx')),Number(node.getAttribute('cy'))).matrixTransform(matrix);
            a.maxOverflow=Math.max(a.maxOverflow,bounds.left-p.x,p.x-bounds.right,bounds.top-p.y,p.y-bounds.bottom);
          }
          const points=document.querySelector('#mechanical-trace').points;
          if(points.numberOfItems){
            const last=points.getItem(points.numberOfItems-1),tip=document.querySelector('#pen-tip');
            a.maxPenError=Math.max(a.maxPenError,Math.hypot(Number(tip.getAttribute('cx'))-last.x,Number(tip.getAttribute('cy'))-last.y));
          }
        }
      }
    }
    requestAnimationFrame(observe);
  }
  requestAnimationFrame(observe);
});
"""


def hold_paused(page):
    before = page.locator("#drawing-canvas").get_attribute("viewBox")
    theta = page.locator("#drawing-canvas").get_attribute("data-theta")
    frames = page.evaluate("() => window.__cameraCheck.frames")
    page.wait_for_function("(n)=>window.__cameraCheck.frames>n+8", arg=frames, timeout=2000)
    assert page.locator("#drawing-canvas").get_attribute("viewBox") == before
    assert page.locator("#drawing-canvas").get_attribute("data-theta") == theta


def run():
    output = Path("results/browser/camera")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        browser = pw.chromium.launch(
            headless=True, **({"executable_path": str(chrome)} if chrome.exists() else {})
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 1000},
            record_video_dir="/tmp/sketch2link-camera-video",
            record_video_size={"width": 1280, "height": 1000},
        )
        context.add_init_script(MONITOR)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:8000", wait_until="networkidle")
        page.locator("#mode-classic").click()
        assert page.title() == "Sketch2Link"
        assert not page.locator("h1,.eyebrow,.header-note").count()
        t = np.arange(150) * 2 * np.pi / 150
        raw = np.c_[500 + 420 * np.cos(t), 450 + 178 * np.sin(t)]
        original = draw(page, np.r_[raw, raw[:1]])
        original_bounds = page.locator("#target-trajectory").bounding_box()
        generate(page)
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase==='fitting' && "
            "document.querySelector('#drawing-canvas').viewBox.baseVal.width>1030",
            timeout=5000,
        )
        page.get_by_role("button", name="暂停", exact=True).click()
        hold_paused(page)
        page.set_viewport_size({"width": 980, "height": 850})
        hold_paused(page)
        assert page.locator("#target-trajectory").get_attribute("points") == original
        page.set_viewport_size({"width": 1280, "height": 1000})
        page.get_by_role("button", name="继续", exact=True).click()
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase==='playing'", timeout=5000
        )
        page.get_by_role("button", name="暂停", exact=True).click()
        trace_matches_tip(page)
        page.screenshot(path=str(output / "zoomed_mechanism.png"), full_page=True)
        page.locator("#speed-slider").focus()
        page.locator("#speed-slider").press("End")
        page.get_by_role("button", name="继续", exact=True).click()
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase==='returning' && "
            "document.querySelector('#drawing-canvas').dataset.camera==='returning'",
            timeout=10000,
        )
        page.get_by_role("button", name="暂停", exact=True).click()
        assert float(page.locator("#drawing-canvas").get_attribute("data-theta")) == 2 * np.pi
        completed_trace = page.locator("#mechanical-trace").get_attribute("points")
        hold_paused(page)
        page.get_by_role("button", name="继续", exact=True).click()
        finish(page)
        assert page.locator("#drawing-canvas").get_attribute("viewBox") == "0 0 1000 900"
        assert page.locator("#target-trajectory").get_attribute("points") == original
        assert page.locator("#mechanical-trace").get_attribute("points") == completed_trace
        returned_bounds = page.locator("#target-trajectory").bounding_box()
        for key in ("x", "y", "width", "height"):
            assert abs(original_bounds[key] - returned_bounds[key]) < 0.001, (
                key,
                original_bounds,
                returned_bounds,
            )
        page.screenshot(path=str(output / "returned_comparison.png"), full_page=True)
        audit = page.evaluate("() => window.__cameraCheck")
        fitting = [s["view"][2] for s in audit["samples"] if s["phase"] == "fitting"]
        returning = [s["view"][2] for s in audit["samples"] if s["phase"] == "returning"]
        assert len(set(fitting)) > 10 and len(set(returning)) > 10
        assert all(b >= a - 1e-8 for a, b in zip(fitting, fitting[1:]))
        assert all(b <= a + 1e-8 for a, b in zip(returning, returning[1:]))
        assert audit["maxOverflow"] == 0
        assert audit["maxPenError"] < 0.0002
        page.get_by_role("button", name="重新播放", exact=True).click()
        page.wait_for_function(
            "document.querySelector('#app').dataset.phase==='fitting'", timeout=2000
        )
        page.get_by_role("button", name="重新绘制", exact=True).click()
        assert page.locator("#app").get_attribute("data-phase") == "empty"
        assert page.locator("#drawing-canvas").get_attribute("viewBox") == "0 0 1000 900"
        assert page.locator("#target-trajectory").get_attribute("points") == ""
        assert not errors, errors
        video = page.video
        context.close()
        shutil.copyfile(video.path(), output / "auto_camera.webm")
        browser.close()
    import imageio_ffmpeg

    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i",
            str(output / "auto_camera.webm"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output / "auto_camera.mp4"),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    report = {
        "success": True,
        "smooth_zoom_out_distinct_frames": len(set(fitting)),
        "smooth_return_distinct_frames": len(set(returning)),
        "maximum_joint_overflow_css_px_during_drawing": audit["maxOverflow"],
        "maximum_pen_trace_error_svg_units": audit["maxPenError"],
        "pause_during_zoom_and_return": "PASS",
        "resize_during_paused_zoom": "PASS",
        "original_drawing_coordinates_and_screen_bounds_restored": "PASS",
        "trace_frozen_during_return": "PASS",
        "replay_and_clear_during_zoom": "PASS",
        "plain_UI_copy": "PASS",
        "page_errors": errors,
    }
    (output / "camera_acceptance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
