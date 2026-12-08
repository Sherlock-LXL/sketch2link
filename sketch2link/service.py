"""与传输方式无关的校验与物理预测数据包。"""

import math
import time
import numpy as np
from .kinematics import forward, PARAMETER_NAMES, validate
from .web_geometry import choose_visible_solution
from .budget import SearchBudget


def screen_matrix(placement):
    s, phi = placement["input_units_per_ground"], placement["angle_rad"]
    ox, oy = placement["origin_input"]
    return [s * math.cos(phi), -s * math.sin(phi), -s * math.sin(phi), -s * math.cos(phi), ox, -oy]


def transform_points(points, matrix):
    a, b, c, d, e, f = matrix
    p = np.asarray(points, dtype=float)
    return np.stack([a * p[..., 0] + c * p[..., 1] + e, b * p[..., 0] + d * p[..., 1] + f], axis=-1)


def states(parameters, branch, matrix, angles):
    angles = np.atleast_1d(angles)
    result = forward(parameters, angles, branch)
    local = {
        "A": np.zeros((len(angles), 2)),
        "B": result["B"],
        "C": result["C"],
        "D": np.tile([1.0, 0.0], (len(angles), 1)),
        "P": result["P"],
    }
    if not result["feasible"].all():
        raise ValueError("mechanism does not close at requested angle")
    screen = {name: transform_points(points, matrix) for name, points in local.items()}
    return [
        {
            "theta_rad": float(theta),
            "local": {name: value[i].tolist() for name, value in local.items()},
            "screen": {name: value[i].tolist() for name, value in screen.items()},
        }
        for i, theta in enumerate(angles)
    ]


def cad_payload(prediction):
    m = prediction["mechanism"]
    p = [m["parameters"][key] for key in PARAMETER_NAMES]
    local = states(p, m["assembly_branch"], [1, 0, 0, 1, 0, 0], [0])[0]["local"]
    length = m["manufacturing"]["ground_length_mm"]
    return {
        "schema_version": "1.0",
        "mode": "classic",
        "status": prediction["status"],
        "unit": "mm",
        "topology": [["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]],
        "fixed_joints": ["A", "D"],
        "pen_attached_to": "BC",
        "assembly_branch": m["assembly_branch"],
        "theta0_rad": 0.0,
        "parameters_normalized": m["parameters"],
        "manufacturing": m["manufacturing"],
        "joints_at_theta0_normalized": local,
        "joints_at_theta0_mm": {
            name: (np.asarray(point) * length).tolist() for name, point in local.items()
        },
        "sketch_placement": prediction["placement"],
        "trajectory_rmse": prediction["fit"]["trajectory_rmse"],
    }


def validate_request(payload):
    if not isinstance(payload, dict):
        raise ValueError("请提供 JSON 格式的闭合轨迹。")
    mode = payload.get("mode", "classic")
    if mode not in ("classic", "dual_drive"):
        raise ValueError("mode 必须为 classic 或 dual_drive。")
    points = np.asarray(payload.get("points"), dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 100000:
        raise ValueError("请绘制至少三个点的闭合曲线。")
    if not np.isfinite(points).all():
        raise ValueError("轨迹包含无效坐标，请重新绘制。")
    if payload.get("coordinate_system", "screen_y_down") != "screen_y_down":
        raise ValueError("Web 接口需要 screen_y_down 坐标。")
    if payload.get("closed", True) is not True:
        raise ValueError("请提供闭合轨迹。")
    frame_count = payload.get("simulation_frames", 721)
    if type(frame_count) is not int or not 2 <= frame_count <= 2049:
        raise ValueError("simulation_frames 必须为 2–2049 的整数。")
    ground_mm = payload.get("ground_length_mm")
    if ground_mm is not None:
        ground_mm = float(ground_mm)
        if not math.isfinite(ground_mm) or ground_mm <= 0:
            raise ValueError("物理机架长度必须为正数。")
    return mode, points, frame_count, ground_mm


def predict_packet(payload, model, dual_model, budget=None):
    started = time.perf_counter()
    mode, points, frame_count, ground_mm = validate_request(payload)
    budget = budget or SearchBudget()
    if mode == "dual_drive":
        return dual_model.predict(
            points, ground_length_mm=ground_mm or 100.0, frame_count=frame_count, budget=budget
        )
    result = model.predict(points * [1.0, -1.0], input_unit="px",
                           ground_length_mm=ground_mm, budget=budget)
    if result["normalization"] is not None:
        result["normalization"]["reversed"] = bool(result["normalization"]["reversed"])
    selection = None
    if result["mechanism"] is not None:
        result, selection = choose_visible_solution(model, result)
    result["mode"] = "classic"
    packet = {
        "api_version": "1.1",
        "mode": "classic",
        "prediction": result,
        "input": {
            "points_screen": points.tolist(),
            "coordinate_system": "screen_y_down",
            "drawing_unit": "svg_unit",
            "closed": True,
            "normalization_cartesian": result["normalization"],
        },
    }
    if result["mechanism"] is None:
        return packet
    mechanism = result["mechanism"]
    validation_start = time.perf_counter()
    p = [mechanism["parameters"][key] for key in PARAMETER_NAMES]
    if not validate(p, mechanism["assembly_branch"]).valid:
        raise ValueError("机构不能连续运动。")
    matrix = screen_matrix(result["placement"])
    simulation = states(
        p, mechanism["assembly_branch"], matrix, np.linspace(0, 2 * np.pi, frame_count)
    )
    screen_points = np.asarray(
        [point for frame in simulation for point in frame["screen"].values()]
    )
    lo, hi = screen_points.min(0), screen_points.max(0)
    selection["overflow_svg_units"] = float(
        max(0, 20 - lo[0], 20 - lo[1], hi[0] - 980, hi[1] - 880)
    )
    packet.update(
        performance={
            **result["fit"]["timing"],
            "visibility_reselection_ms": selection["elapsed_ms"],
            "final_kinematics_validation_ms": 1000 * (time.perf_counter() - validation_start),
            "search_budget_seconds": budget.seconds,
            "search_budget_exhausted": budget.exhausted,
            "total_compute_ms": 1000 * (time.perf_counter() - started),
        },
        web_elapsed_ms=1000 * (time.perf_counter() - started),
        web_selection=selection,
        geometry={
            "mode": "classic",
            "parameters": mechanism["parameters"],
            "ground_normalized": 1.0,
            "assembly_branch": mechanism["assembly_branch"],
            "local_to_screen_matrix": matrix,
            "matrix_convention": "SVG [a,b,c,d,e,f]: (ax+cy+e,bx+dy+f)",
            "initial": simulation[0],
        },
        simulation={
            "method": "circle_intersection_v1",
            "period_rad": 2 * np.pi,
            "frame_count": frame_count,
            "frames": simulation,
            "interpolation_policy": "Solve real kinematics at each animation angle; do not interpolate joints.",
        },
        cad=cad_payload(result),
    )
    return packet
