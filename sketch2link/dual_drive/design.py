"""按目标形状初始化几何，并使用真实 IK 优化。"""

import numpy as np
from scipy.optimize import minimize
from ..normalization import rotation
from .kinematics import inverse, validate_path
from ..budget import SearchBudget, SearchExhausted

# 四杆长、基座跨度、中心 x/y 与基座角，以目标 RMS 为长度单位。
GEOMETRY_NAMES = (
    "left_proximal",
    "left_distal",
    "right_proximal",
    "right_distal",
    "base_span",
    "base_x",
    "base_y",
    "base_angle",
)
LOWER = np.array([0.35, 0.35, 0.35, 0.35, 0.6, -1.5, -5.5, -0.8])
UPPER = np.array([4.5, 4.5, 4.5, 4.5, 4.0, 1.5, -0.3, 0.8])


def local_target(geometry, canonical):
    g = np.asarray(geometry)
    return (canonical - g[5:7]) @ rotation(g[7]) / g[4] + [0.5, 0.0]


def canonical_points(geometry, local):
    g = np.asarray(geometry)
    return (np.asarray(local) - [0.5, 0.0]) @ rotation(g[7]).T * g[4] + g[5:7]


def lengths_normalized(geometry):
    return np.asarray(geometry[:4]) / geometry[4]


def heuristic(canonical, clearance=0.9, span_factor=0.8, ratio=0.50):
    p = np.asarray(canonical)
    span = np.clip(np.ptp(p[:, 0]) * span_factor, 0.6, 3.8)
    center = np.array([0.0, max(-5.3, p[:, 1].min() - clearance)])
    A, D = center + [-span / 2, 0], center + [span / 2, 0]
    rl, rr = np.linalg.norm(p - A, axis=1), np.linalg.norm(p - D, axis=1)
    # 两侧允许不同杆长，构造候选后仍独立校验。
    left_total, right_total = rl.max() * 1.18 + 0.15, rr.max() * 1.18 + 0.15
    g = [
        left_total * ratio,
        left_total * (1 - ratio),
        right_total * ratio,
        right_total * (1 - ratio),
        span,
        *center,
        0.0,
    ]
    return np.clip(g, LOWER, UPPER)


def geometry_loss(geometry, canonical, detailed=False):
    g = np.asarray(geometry)
    q = local_target(g, canonical)
    ik = inverse(lengths_normalized(g), q)
    reach = np.maximum(0.06 - ik["reach_margin"], 0)
    serial = np.maximum(0.18 - ik["serial_margin"], 0)
    parallel = np.maximum(0.18 - ik["parallel_margin"], 0)
    branch_flip = float(np.any(np.sign(ik["assembly_cross"]) != np.sign(ik["assembly_cross"][0])))
    angles = ik["angles"]
    velocity = np.diff(angles, axis=0) * len(q)
    acceleration = np.diff(velocity, axis=0) * len(q)
    loss = (
        180 * np.mean(reach**2)
        + 80 * np.mean(serial**2)
        + 100 * np.mean(parallel**2)
        + 20 * branch_flip
        + 0.025 * np.sum(g[:4] ** 2)
        + 0.015 * g[4] ** 2
        + 0.004 * np.sum(g[5:7] ** 2)
        + 0.01 * g[7] ** 2
        + 0.001 * np.mean(velocity**2)
        + 0.0000005 * np.mean(acceleration**2)
    )
    if detailed:
        return float(loss), {
            "reach_penalty": float(np.mean(reach**2)),
            "serial_penalty": float(np.mean(serial**2)),
            "parallel_penalty": float(np.mean(parallel**2)),
            "branch_flip_penalty": branch_flip,
            "velocity_energy": float(np.mean(velocity**2)),
            "acceleration_energy": float(np.mean(acceleration**2)),
        }
    return float(loss)


def optimize_geometry(canonical, initial=None, use_ml=False, maxiter=None, budget=None):
    p = np.asarray(canonical)
    budget = budget or SearchBudget()
    seeds = [np.asarray(initial)] if initial is not None else []
    if not use_ml or not seeds:
        seeds += [
            heuristic(p, clearance=c, span_factor=s, ratio=r)
            for c, s, r in [(1.2, 0.9, 0.5), (1.8, 0.8, 0.48), (0.8, 1.1, 0.5), (2.2, 0.65, 0.48)]
        ]
    candidates, nfev = [], 0

    def retain(g):
        local = local_target(g, p)
        # 保留原有闭合线段加密校验。
        dense = np.concatenate(
            [local * (1 - t) + np.roll(local, -1, axis=0) * t for t in np.arange(8) / 8]
        )
        dense = dense.reshape(8, len(local), 2).transpose(1, 0, 2).reshape(-1, 2)
        dense = np.r_[dense, dense[:1]]
        validity = validate_path(lengths_normalized(g), dense)
        if validity["valid"]:
            candidates.append((geometry_loss(g, p), np.asarray(g).copy(), validity))

    for seed in seeds:
        seed = np.clip(seed, LOWER, UPPER)
        retain(seed)
        calls, best, best_loss = 0, seed.copy(), float("inf")
        max_calls = 600 if use_ml else 900

        def objective(g):
            nonlocal calls, best, best_loss
            budget.check()
            if calls >= max_calls:
                raise SearchExhausted("geometry_call_budget")
            calls += 1
            loss = geometry_loss(g, p)
            if loss < best_loss:
                best, best_loss = g.copy(), loss
            return loss

        try:
            minimize(
                objective, seed, method="L-BFGS-B", bounds=list(zip(LOWER, UPPER)),
                options={"maxiter": maxiter or (28 if use_ml else 65),
                         "ftol": 1e-7, "maxls": 12, "maxfun": max_calls},
            )
        except (SearchExhausted, ValueError, FloatingPointError):
            pass
        nfev += calls
        retain(best)
        if candidates:
            break
    if not candidates and use_ml:
        fallback = optimize_geometry(p, use_ml=False, maxiter=maxiter, budget=budget)
        fallback["optimizer_nfev"] += nfev
        fallback["used_fallback"] = True
        return fallback
    if not candidates:
        raise ValueError("NO_FEASIBLE_GEOMETRY")
    loss, g, validity = min(candidates, key=lambda item: item[0])
    return {
        "geometry": g,
        "loss": loss,
        "validation": validity,
        "optimizer_nfev": nfev,
        "initialization": "ml" if use_ml else "kinematics",
        "used_fallback": False,
        "search_budget_exhausted": budget.exhausted,
        "loss_terms": geometry_loss(g, p, detailed=True)[1],
    }
