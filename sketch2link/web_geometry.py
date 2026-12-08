"""画布可见性只用于镜头适配，不触发第二轮机构搜索。"""

import time
import numpy as np
from .normalization import rotation
from .kinematics import forward, PARAMETER_NAMES


def footprint(prediction, width=1000.0, height=900.0):
    m = prediction["mechanism"]
    p = [m["parameters"][key] for key in PARAMETER_NAMES]
    sample = forward(p, np.linspace(0, 2 * np.pi, 65), m["assembly_branch"])
    points = np.r_[sample["B"], sample["C"], sample["P"], [[0, 0], [1, 0]]]
    placement = prediction["placement"]
    points = points @ rotation(placement["angle_rad"]).T * placement["input_units_per_ground"]
    points += placement["origin_input"]
    points[:, 1] *= -1
    lo, hi = points.min(0), points.max(0)
    overflow = max(0.0, 20 - lo[0], 20 - lo[1], hi[0] - width + 20, hi[1] - height + 20)
    return float(overflow), float(np.linalg.norm(hi - lo))


def choose_visible_solution(model, prediction):
    """保留最佳有效拟合；沿用前端完整运动范围镜头。"""
    start = time.perf_counter()
    overflow, _ = footprint(prediction)
    elapsed = 1000 * (time.perf_counter() - start)
    return prediction, {
        "selection": "best_fit_camera",
        "overflow_svg_units": overflow,
        "extra_candidates": 0,
        "elapsed_ms": elapsed,
    }
