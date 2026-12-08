"""MLP 预测、训练集候选检索与真实运动学最小二乘优化。"""

import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from .parameterization import encode_numpy, decode_numpy
from .normalization import normalize_curve, resample_closed, rotation, TrajectoryError
from .metrics import align_curves, invariant_descriptor, unit_curve, periodic_shift
from .kinematics import forward, simulate, validate, PARAMETER_NAMES
from .budget import SearchBudget, SearchExhausted


def build_bank(dataset, output):
    from .train import file_sha256

    d = np.load(dataset)
    ids = np.flatnonzero(d["split"] == 0)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        parameters=d["parameters"][ids],
        curves=d["curves"][ids],
        descriptors=d["descriptors"][ids],
        source_ids=ids,
        group_ids=d["group_id"][ids],
    )
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "dataset_sha256": file_sha256(dataset),
                "split": "train only",
                "size": len(ids),
                "contains_validation_or_test": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def path_from_parameters(p):
    return unit_curve(resample_closed(simulate(p, checked=False, n=256), 64))


def refine_parameters(initial, target, max_nfev=80, budget=None, max_calls=None):
    """优化五个构造参数、连续 SO(2) 角度与弧长相位。"""
    source = path_from_parameters(initial)
    _, before, alignment = align_curves(source, target, fractional=True)
    reverse = alignment["reversed"]
    x0 = np.r_[
        np.clip(
            encode_numpy(initial),
            [1e-6, 1e-6, -0.999999, 1e-6, 1e-6],
            [0.999999, 0.999999, 0.999999, 0.999999, 0.999999],
        ),
        alignment["angle"],
        alignment["shift"] + alignment.get("fractional_shift", 0),
    ]
    calls, best_x, best_loss = 0, x0.copy(), float("inf")
    max_calls = max_calls or max_nfev * 8

    def residual(x):
        nonlocal calls, best_x, best_loss
        if budget is not None:
            budget.check()
        if calls >= max_calls:
            raise SearchExhausted("residual_call_budget")
        calls += 1
        p = decode_numpy(x[:5])
        source = path_from_parameters(p)
        if reverse:
            source = source[::-1]
        aligned = periodic_shift(source, x[6]) @ rotation(x[5]).T
        value = (aligned - target).ravel()
        loss = float(value @ value)
        if loss < best_loss:
            best_x, best_loss = x.copy(), loss
        return value

    result, termination = None, None
    try:
        result = least_squares(
            residual,
            x0,
            bounds=([0, 0, -1, 0, 0, -np.inf, -np.inf], [1, 1, 1, 1, 1, np.inf, np.inf]),
            x_scale=[0.3, 0.3, 0.3, 0.3, 0.3, 1, 4],
            max_nfev=max_nfev,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
        )
    except (SearchExhausted, ValueError, FloatingPointError) as exc:
        termination = str(exc)
    p = decode_numpy(best_x[:5])
    validity = validate(p)
    after = (
        align_curves(path_from_parameters(p), target, fractional=True)[1]
        if validity.valid
        else float("inf")
    )
    if after > before:
        p, after, validity = np.asarray(initial), before, validate(initial)
    return (
        p,
        after,
        {
            "nfev": int(result.nfev) if result is not None else None,
            "residual_calls": calls,
            "solver_converged": bool(result is not None and result.success),
            "solver_status": int(result.status) if result is not None else None,
            "termination_reason": termination,
            "initial_rmse": before,
            "final_rmse": after,
            "valid": validity.valid,
        },
    )


class Predictor:
    def __init__(self, checkpoint="checkpoints/mlp_v1.pt", bank="checkpoints/train_bank.npz"):
        load_start = time.perf_counter()
        self.numpy_model = str(checkpoint).endswith(".npz")
        if self.numpy_model:
            from .numpy_model import NumpyMLP

            self.model = NumpyMLP(checkpoint)
            self.config = self.model.config
        else:
            import torch
            from .model import InverseMLP

            torch.set_num_threads(4)
            self.model = InverseMLP()
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.eval()
            self.config = ckpt["config"]
        # NPZ 每次索引都会解压，缓存候选库以复用。
        if bank is not None:
            manifest_path = Path(bank).with_suffix(".json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["dataset_sha256"] != self.config["dataset_sha256"] or manifest.get(
                "contains_validation_or_test", True
            ):
                raise ValueError("candidate bank provenance does not match the trained checkpoint")
            with np.load(bank) as data:
                self.bank = {key: data[key] for key in data.files}
        else:
            self.bank = None
        self.tree = cKDTree(self.bank["descriptors"]) if self.bank is not None else None
        self.load_ms = 1000 * (time.perf_counter() - load_start)

    def baseline(self, normalized):
        if self.numpy_model:
            return self.model(normalized)[0].astype(float)
        import torch

        with torch.no_grad():
            return (
                self.model(
                    torch.tensor(np.asarray(normalized).reshape(1, 128), dtype=torch.float32)
                )[0]
                .numpy()
                .astype(float)
            )

    def fit_normalized(self, target, optimize=True, candidates=3, max_nfev=64,
                       threshold=0.05, budget=None):
        start = time.perf_counter()
        budget = budget or SearchBudget()
        initial = self.baseline(target)
        timing = {"mlp_inference_ms": 1000 * (time.perf_counter() - start)}
        retrieval_start = time.perf_counter()
        validity = validate(initial)
        initial_error = (
            align_curves(path_from_parameters(initial), target, fractional=True)[1]
            if validity.valid
            else float("inf")
        )
        choices = [(initial_error, initial, "mlp")]
        if optimize and self.tree is not None:
            _, ids = self.tree.query(
                invariant_descriptor(target), k=min(32, len(self.bank["parameters"]))
            )
            for i in np.atleast_1d(ids):
                try:
                    budget.check()
                except SearchExhausted:
                    break
                error = align_curves(self.bank["curves"][i], target)[1]
                choices.append(
                    (error, self.bank["parameters"][i].astype(float), "training_candidate")
                )
        # 同时优化 MLP 初值与少量多样训练候选。
        retrieved = sorted(choices[1:], key=lambda c: c[0])[:candidates]
        timing["candidate_retrieval_ms"] = 1000 * (time.perf_counter() - retrieval_start)
        optimization_start = time.perf_counter()
        attempts, scored = [], []
        for _, p, source in choices[:1] + retrieved:
            validity = validate(p)
            if not validity.valid:
                continue
            error = align_curves(path_from_parameters(p), target, fractional=True)[1]
            scored.append((error, p, source))
            if optimize:
                try:
                    budget.check()
                except SearchExhausted:
                    break
                refined, refined_error, info = refine_parameters(p, target, max_nfev, budget)
                attempts.append({"source": source, **info})
                if np.isfinite(refined_error):
                    scored.append((refined_error, refined, source + "_optimized"))
            # 有效初值已保存；一次有限优化达到原阈值后不再启动其他搜索。
            if scored and min(c[0] for c in scored) <= threshold:
                break
        if not scored:
            raise ValueError("no physically valid candidate")
        best_error, best, source = min(scored, key=lambda c: c[0])
        timing["numerical_optimization_ms"] = 1000 * (time.perf_counter() - optimization_start)
        return {
            "parameters": best,
            "error": best_error,
            "baseline_parameters": initial,
            "baseline_error": initial_error,
            "best_candidate_before_optimization": min(c[0] for c in choices),
            "selected_source": source,
            "optimization_attempts": attempts,
            "search_budget_exhausted": budget.exhausted,
            "timing": timing,
            "elapsed_ms": 1000 * (time.perf_counter() - start),
        }

    def predict(
        self,
        points,
        input_unit="arbitrary",
        ground_length_mm=None,
        optimize=True,
        threshold=0.05,
        max_nfev=64,
        budget=None,
    ):
        start = time.perf_counter()
        if ground_length_mm is not None and (
            not np.isfinite(ground_length_mm) or ground_length_mm <= 0
        ):
            raise ValueError("ground_length_mm must be positive")
        if input_unit not in ("mm", "cm", "m", "px", "arbitrary"):
            raise ValueError("unsupported input unit")
        if not 0 < threshold <= 0.2:
            raise ValueError("threshold must lie in (0,.2]")
        try:
            target, meta = normalize_curve(points)
        except TrajectoryError as exc:
            return {
                "schema_version": "1.0",
                "mechanism_type": "four_bar",
                "status": "INVALID_INPUT",
                "message": str(exc),
                "mechanism": None,
                "fit": None,
                "normalization": None,
                "placement": None,
                "input_unit": input_unit,
                "elapsed_ms": (time.perf_counter() - start) * 1000,
            }
        try:
            fit = self.fit_normalized(target, optimize=optimize, max_nfev=max_nfev,
                                      threshold=threshold, budget=budget)
        except ValueError as exc:
            return {
                "schema_version": "1.0",
                "mechanism_type": "four_bar",
                "status": "SIMULATION_FAILURE",
                "message": str(exc),
                "mechanism": None,
                "fit": None,
                "normalization": meta.to_dict(),
                "placement": None,
                "input_unit": input_unit,
                "elapsed_ms": (time.perf_counter() - start) * 1000,
            }
        p = fit["parameters"]
        raw = simulate(p, n=256)
        predicted, pmeta = normalize_curve(raw)
        aligned, error, alignment = align_curves(predicted, target, fractional=True)
        world_angle = meta.angle - pmeta.angle + alignment["angle"]
        world_angle = float(np.arctan2(np.sin(world_angle), np.cos(world_angle)))
        scale = meta.scale / pmeta.scale
        origin = (
            np.asarray(meta.center) - np.asarray(pmeta.center) @ rotation(world_angle).T * scale
        )
        mm_per_unit = {"mm": 1.0, "cm": 10.0, "m": 1000.0}.get(input_unit)
        ground_mm = float(
            ground_length_mm
            if ground_length_mm is not None
            else scale * mm_per_unit
            if mm_per_unit is not None
            else 100.0
        )
        status = "SUCCESS" if error <= threshold else "LOW_CONFIDENCE"
        return {
            "schema_version": "1.0",
            "mechanism_type": "four_bar",
            "status": status,
            "message": (
                "trajectory fit meets threshold; CAD checks still required"
                if status == "SUCCESS"
                else "four-bar fit exceeds threshold; do not treat as accepted design"
            ),
            "input_unit": input_unit,
            "normalization": meta.to_dict(),
            "mechanism": {
                "ground_length_normalized": 1.0,
                "parameters": dict(zip(PARAMETER_NAMES, map(float, p))),
                "assembly_branch": 1,
                "drive": {"theta0_rad": 0.0, "direction": "CCW", "full_revolution": True},
                "manufacturing": {
                    "ground_length_mm": ground_mm,
                    "links_mm": {
                        "AB": float(p[0] * ground_mm),
                        "BC": float(p[1] * ground_mm),
                        "CD": float(p[2] * ground_mm),
                        "AD": ground_mm,
                    },
                    "pen_offset_mm": {"u": float(p[3] * ground_mm), "v": float(p[4] * ground_mm)},
                    "scale_policy": (
                        "explicit_ground"
                        if ground_length_mm is not None
                        else "fit_input_units"
                        if mm_per_unit is not None
                        else "default_100mm_ground"
                    ),
                },
                "validation": validate(p).to_dict(),
            },
            "placement": {
                "origin_input": origin.tolist(),
                "angle_rad": world_angle,
                "input_units_per_ground": float(scale),
                "equation": "X_input = origin_input + input_units_per_ground * R(angle_rad) * X_local",
                "phase_shift_samples": float(
                    alignment["shift"] + alignment.get("fractional_shift", 0)
                ),
                "traversal_reversed_for_comparison": alignment["reversed"],
            },
            "fit": {
                "trajectory_rmse": error,
                "acceptance_threshold": threshold,
                "fit_score": max(0.0, 1 - error / 0.2),
                "score_is_probability": False,
                "baseline_rmse": fit["baseline_error"],
                "selected_source": fit["selected_source"],
                "optimization_attempts": fit["optimization_attempts"],
                "search_budget_exhausted": fit["search_budget_exhausted"],
                "timing": fit["timing"],
                "normalized_target": target.tolist(),
                "normalized_simulation_aligned": aligned.tolist(),
                "metric": "RMS Euclidean point error / target RMS radius; SO(2), cyclic Fourier phase, traversal",
            },
            "elapsed_ms": (time.perf_counter() - start) * 1000,
        }
