"""模型几何初始化 → 真实 IK 优化 → 电机控制核验。"""

from pathlib import Path
import time
import numpy as np
from ..normalization import normalize_curve, resample_closed, rotation, TrajectoryError
from .design import optimize_geometry, heuristic, lengths_normalized, GEOMETRY_NAMES
from .control import build_control, evaluate_control
from .kinematics import forward, LENGTH_NAMES
from ..budget import SearchBudget

ROOT = Path(__file__).resolve().parents[2]


def screen_transform(placement):
    scale, angle = placement["input_units_per_ground"], placement["angle_rad"]
    ox, oy = placement["origin_input"]
    return [
        float(scale * np.cos(angle)),
        float(-scale * np.sin(angle)),
        float(-scale * np.sin(angle)),
        float(-scale * np.cos(angle)),
        float(ox),
        float(-oy),
    ]


def transformed_states(lengths, control, matrix, u):
    theta = evaluate_control(control, np.atleast_1d(u))
    state = forward(lengths, theta, control["assembly_branch"])
    a, b, c, d, e, f = matrix
    frames = []
    for i, value in enumerate(np.atleast_1d(u)):
        local = {name: state[name][i].tolist() for name in ("A", "B", "P", "C", "D")}
        screen = {
            name: [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f] for name, p in local.items()
        }
        frames.append(
            {
                "time_s": float(value * control["duration_s"]),
                "phase": float(value),
                "theta_rad": theta[i].tolist(),
                "local": local,
                "screen": screen,
            }
        )
    return frames


class DualPredictor:
    def __init__(self, checkpoint=None):
        load_start = time.perf_counter()
        path = Path(checkpoint) if checkpoint else ROOT / "checkpoints/dual_drive/mlp_v2.pt"
        self.numpy_model = path.suffix == ".npz"
        if self.numpy_model:
            from ..numpy_model import NumpyMLP

            self.model = NumpyMLP(path)
            self.config = self.model.config
        else:
            import torch
            from .model import GeometryMLP

            torch.set_num_threads(4)
            self.model = GeometryMLP()
            data = torch.load(path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(data["state_dict"])
            self.model.eval()
            self.config = data["config"]
        self.load_ms = 1000 * (time.perf_counter() - load_start)

    def initialize(self, canonical):
        if self.numpy_model:
            return self.model(canonical)[0].astype(float)
        import torch

        with torch.no_grad():
            return (
                self.model(torch.tensor(canonical, dtype=torch.float32)[None])[0]
                .numpy()
                .astype(float)
            )

    def fit(self, canonical, raw_canonical, use_ml=True, force_spline=False, budget=None):
        start = time.perf_counter()
        budget = budget or SearchBudget()
        initial = self.initialize(canonical) if use_ml else None
        timing = {"mlp_inference_ms": 1000 * (time.perf_counter() - start),
                  "candidate_retrieval_ms": 0, "visibility_reselection_ms": 0}
        optimizer_start = time.perf_counter()
        design = optimize_geometry(canonical, initial=initial, use_ml=use_ml, budget=budget)
        timing["numerical_optimization_ms"] = 1000 * (time.perf_counter() - optimizer_start)
        g = design["geometry"]
        errors = []
        control_start = time.perf_counter()
        retry_optimization_ms = 0
        for candidate in [
            g,
            heuristic(raw_canonical, clearance=1.8, span_factor=0.9, ratio=0.48),
            heuristic(raw_canonical, clearance=2.4, span_factor=1.0, ratio=0.5),
        ]:
            try:
                plan = build_control(candidate, raw_canonical, force_spline=force_spline)
                g = candidate
                break
            except ValueError as exc:
                errors.append(str(exc))
        else:
            # 原始轮廓可能超出 64 点模型摘要的包络。
            optimizer_start = time.perf_counter()
            design = optimize_geometry(resample_closed(raw_canonical, 256),
                                       use_ml=False, budget=budget)
            retry_optimization_ms = 1000 * (time.perf_counter() - optimizer_start)
            timing["numerical_optimization_ms"] += retry_optimization_ms
            g = design["geometry"]
            plan = build_control(g, raw_canonical, force_spline=force_spline)
            design["used_fallback"] = True
        timing["control_generation_ms"] = (
            1000 * (time.perf_counter() - control_start) - plan["validation_ms"]
            - retry_optimization_ms
        )
        timing["final_kinematics_validation_ms"] = plan["validation_ms"]
        timing["final_validation_samples"] = plan["validation_samples"]
        return {
            "geometry": g,
            "plan": plan,
            "optimization": design,
            "initial_geometry": initial,
            "control_retry_reasons": errors,
            "elapsed_ms": 1000 * (time.perf_counter() - start),
            "timing": timing,
        }

    def predict(
        self,
        points_screen,
        ground_length_mm=100.0,
        use_ml=True,
        force_spline=False,
        frame_count=721,
        budget=None,
    ):
        start = time.perf_counter()
        budget = budget or SearchBudget()
        raw = np.asarray(points_screen, dtype=float)
        try:
            canonical, meta = normalize_curve(raw * [1.0, -1.0])
            raw_canonical = meta.normalize(raw * [1.0, -1.0])
            fit = self.fit(canonical, raw_canonical, use_ml=use_ml,
                           force_spline=force_spline, budget=budget)
        except (ValueError, TrajectoryError) as exc:
            return {
                "api_version": "2.0",
                "mode": "dual_drive",
                "prediction": {
                    "schema_version": "2.0",
                    "mode": "dual_drive",
                    "status": "INVALID_INPUT"
                    if isinstance(exc, TrajectoryError)
                    else "SIMULATION_FAILURE",
                    "message": str(exc),
                    "mechanism": None,
                    "fit": None,
                },
                "input": {"points_screen": raw.tolist(), "coordinate_system": "screen_y_down"},
            }
        g, plan = fit["geometry"], fit["plan"]
        metadata = {**meta.to_dict(), "reversed": bool(meta.reversed)}
        lengths = lengths_normalized(g)
        canonical_origin = g[5:7] - np.array([g[4] / 2, 0.0]) @ rotation(g[7]).T
        origin = meta.restore(canonical_origin)
        angle = meta.angle + g[7]
        placement = {
            "origin_input": origin.tolist(),
            "angle_rad": float(angle),
            "input_units_per_ground": float(meta.scale * g[4]),
            "equation": "X_cartesian = origin_input + scale * R(angle_rad) * X_local",
        }
        matrix = screen_transform(placement)
        frames = transformed_states(
            lengths, plan["control"], matrix, np.linspace(0, 1, frame_count)
        )
        mm = float(ground_length_mm)
        links = dict(
            zip(("AB", "BP", "DC", "CP", "AD"), [float(value * mm) for value in lengths] + [mm])
        )
        metrics = plan["metrics"]
        status = (
            "SUCCESS"
            if metrics["trajectory_rmse"] <= 0.01 and metrics["max_local_deviation"] <= 0.03
            else "LOW_CONFIDENCE"
        )
        prediction = {
            "schema_version": "2.0",
            "mode": "dual_drive",
            "mechanism_type": "five_bar_parallel",
            "status": status,
            "input_unit": "svg_unit",
            "normalization": metadata,
            "placement": placement,
            "elapsed_ms": 1000 * (time.perf_counter() - start),
            "mechanism": {
                "ground_length_normalized": 1.0,
                "parameters": dict(zip(LENGTH_NAMES, map(float, lengths))),
                "assembly_branch": plan["control"]["assembly_branch"],
                "elbow_branches": [1, -1],
                "degree_of_freedom": 2,
                "drive": {
                    "actuated_joints": ["A", "D"],
                    "positive_direction": "CCW",
                    "theta0_rad": plan["motor_data"]["theta_rad"][0],
                    "period_s": plan["control"]["duration_s"],
                },
                "manufacturing": {"ground_length_mm": mm, "links_mm": links},
                "validation": plan["validity"],
            },
            "fit": {
                **metrics,
                "acceptance_threshold": 0.01,
                "max_deviation_threshold": 0.03,
                "fit_score": max(0.0, 1 - metrics["trajectory_rmse"] / 0.05),
                "score_is_probability": False,
                "metric": "symmetric point-to-polyline RMS/max in target RMS units; no fitted post-transform",
            },
            "optimization": {
                "initialization": fit["optimization"]["initialization"],
                "optimizer_nfev": fit["optimization"]["optimizer_nfev"],
                "used_fallback": fit["optimization"]["used_fallback"],
                "loss_terms": fit["optimization"]["loss_terms"],
                "canonical_geometry": dict(zip(GEOMETRY_NAMES, map(float, g))),
                "control_retry_reasons": fit["control_retry_reasons"],
                "search_budget_exhausted": budget.exhausted,
            },
        }
        cad = {
            "schema_version": "2.0",
            "mode": "dual_drive",
            "status": status,
            "unit": "mm",
            "topology": [["A", "B"], ["B", "P"], ["P", "C"], ["C", "D"], ["D", "A"]],
            "fixed_joints": ["A", "D"],
            "motor_joints": ["A", "D"],
            "pen_joint": "P",
            "parameters_normalized": prediction["mechanism"]["parameters"],
            "manufacturing": prediction["mechanism"]["manufacturing"],
            "assembly_branch": plan["control"]["assembly_branch"],
            "elbow_branches": [1, -1],
            "joints_at_t0_mm": {
                name: (np.asarray(value) * mm).tolist()
                for name, value in frames[0]["local"].items()
            },
            "motor_data": plan["motor_data"],
            "control": plan["control"],
            "note": "kinematic checks only; collisions, motor torque, inertia, strength and fabrication tolerances require CAD review",
        }
        screen_points = np.array([p for frame in frames for p in frame["screen"].values()])
        lo, hi = screen_points.min(0), screen_points.max(0)
        return {
            "api_version": "2.0",
            "mode": "dual_drive",
            "prediction": prediction,
            "input": {
                "points_screen": raw.tolist(),
                "coordinate_system": "screen_y_down",
                "drawing_unit": "svg_unit",
                "closed": True,
                "normalization_cartesian": metadata,
            },
            "geometry": {
                "mode": "dual_drive",
                "mechanism_type": "five_bar_parallel",
                "parameters": prediction["mechanism"]["parameters"],
                "ground_normalized": 1.0,
                "assembly_branch": plan["control"]["assembly_branch"],
                "elbow_branches": [1, -1],
                "local_to_screen_matrix": matrix,
                "initial": frames[0],
                "control": plan["control"],
            },
            "simulation": {
                "method": "five_bar_circle_intersection",
                "period_rad": 2 * np.pi,
                "duration_s": plan["control"]["duration_s"],
                "frame_count": len(frames),
                "frames": frames,
            },
            "control": plan["control"],
            "motor_data": plan["motor_data"],
            "compact_experiments": plan["compact_experiments"],
            "path_details": plan["path_details"],
            "cad": cad,
            "web_elapsed_ms": 1000 * (time.perf_counter() - start),
            "performance": {
                **fit["timing"],
                "search_budget_seconds": budget.seconds,
                "search_budget_exhausted": budget.exhausted,
                "total_compute_ms": 1000 * (time.perf_counter() - start),
            },
            "web_selection": {
                "overflow_svg_units": float(
                    max(0, 20 - lo[0], 20 - lo[1], hi[0] - 980, hi[1] - 880)
                ),
                "selection": "ml_geometry+actual_IK+verified_motor_control"
                if use_ml
                else "kinematics_only",
            },
        }
