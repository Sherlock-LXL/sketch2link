"""基于圆交点的四杆运动学，使用固定装配分支。"""

from dataclasses import dataclass, asdict
import numpy as np

PARAMETER_NAMES = ("a", "b", "c", "u", "v")
LOWER = np.array([0.12, 0.20, 0.20, -0.5, -1.4])
UPPER = np.array([0.65, 2.34, 2.34, 2.8, 1.4])
DOMAIN_MARGIN = 0.08


@dataclass
class Validity:
    valid: bool
    code: str
    reason: str
    full_rotation: bool = False
    min_closure_margin: float = 0.0
    min_intersection_height: float = 0.0
    min_transmission_sine: float = 0.0
    max_link_residual: float = 0.0
    max_step: float = 0.0
    samples: int = 0

    def to_dict(self):
        return asdict(self)


def forward(parameters, theta, branch=1):
    """输入 (5,) 或 (...,5)，返回 (...,T,2) 的 B、C、P 与有限可行性掩码。"""
    p = np.asarray(parameters, dtype=float)
    if p.shape[-1] != 5:
        raise ValueError("parameters must end in five values")
    if branch not in (-1, 1):
        raise ValueError("branch must be +1 or -1")
    angles = np.atleast_1d(np.asarray(theta, dtype=float))
    a, b, c, u, v = [p[..., i, None] for i in range(5)]
    B = np.stack([a * np.cos(angles), a * np.sin(angles)], axis=-1)
    rvec = np.array([1.0, 0.0]) - B
    r = np.linalg.norm(rvec, axis=-1)
    safe_r = np.maximum(r, 1e-15)
    direction = rvec / safe_r[..., None]
    normal = np.stack([-direction[..., 1], direction[..., 0]], axis=-1)
    x = (b * b - c * c + r * r) / (2 * safe_r)
    h2 = b * b - x * x
    feasible = (h2 >= 0) & (r > 1e-12) & np.isfinite(h2)
    h = np.sqrt(np.maximum(h2, 0))
    C = B + x[..., None] * direction + branch * h[..., None] * normal
    e = (C - B) / np.maximum(b[..., None], 1e-15)
    n = np.stack([-e[..., 1], e[..., 0]], axis=-1)
    P = B + u[..., None] * e + v[..., None] * n
    return {"B": B, "C": C, "P": P, "feasible": feasible, "height": h}


def validate(parameters, branch=1, samples=721, design_domain=True):
    p = np.asarray(parameters, dtype=float)
    if p.shape != (5,) or not np.isfinite(p).all():
        return Validity(False, "INVALID_PARAMETERS", "five finite parameters required")
    if branch not in (-1, 1):
        return Validity(False, "INVALID_BRANCH", "branch must be +1 or -1")
    a, b, c, _, _ = p
    if min(a, b, c) <= 0:
        return Validity(False, "INVALID_LENGTH", "link lengths must be positive")
    if design_domain and (
        np.any(p < LOWER - 1e-7) or np.any(p > UPPER + 1e-7) or b + c > 3.8 + 1e-7
    ):
        return Validity(False, "OUT_OF_DOMAIN", "parameters outside V1 design domain")
    # 计算输入转一周时 B、D 距离的精确区间。
    rmin, rmax = abs(1 - a), 1 + a
    slack = float(min(b + c - rmax, rmin - abs(b - c)))
    if slack <= 1e-6:
        return Validity(
            False,
            "NO_FULL_ROTATION",
            "circle closure fails or toggles during full rotation",
            min_closure_margin=slack,
        )
    theta = np.linspace(0, 2 * np.pi, samples)  # 保留端点以检查连续性。
    state = forward(p, theta, branch)
    if not state["feasible"].all():
        return Validity(False, "NON_CLOSURE", "actual full-cycle simulation failed")
    B, C, P = state["B"], state["C"], state["P"]
    e = (C - B) / b
    f = (np.array([1.0, 0.0]) - C) / c
    transmission = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    height = float(state["height"].min())
    residual = float(
        max(
            np.max(np.abs(np.linalg.norm(C - B, axis=1) - b)),
            np.max(np.abs(np.linalg.norm(C - [1, 0], axis=1) - c)),
            np.max(np.abs(np.linalg.norm(B, axis=1) - a)),
        )
    )
    maxstep = float(np.max(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    info = dict(
        full_rotation=True,
        min_closure_margin=slack,
        min_intersection_height=height,
        min_transmission_sine=float(transmission.min()),
        max_link_residual=residual,
        max_step=maxstep,
        samples=samples,
    )
    if height < 0.03 or transmission.min() < 0.04:
        return Validity(
            False, "NEAR_SINGULAR", "circle tangency or poor transmission margin", **info
        )
    cross = (np.array([1.0, 0.0]) - B)[:, 0] * (C - B)[:, 1] - (np.array([1.0, 0.0]) - B)[:, 1] * (
        C - B
    )[:, 0]
    if (
        np.any(cross * branch <= 0)
        or maxstep > 40 * (2 * np.pi / (samples - 1))
        or np.linalg.norm(C[-1] - C[0]) > 1e-9
        or np.linalg.norm(P[-1] - P[0]) > 1e-9
    ):
        return Validity(
            False, "DISCONTINUOUS_BRANCH", "branch sign or cycle continuity failed", **info
        )
    if residual > 1e-8 or not np.isfinite(P).all():
        return Validity(False, "NUMERICAL_FAILURE", "link residual or nonfinite state", **info)
    centered = P - P.mean(axis=0)
    eig = np.linalg.eigvalsh(centered.T @ centered / len(P))
    if eig[-1] < 1e-8 or eig[0] < eig[-1] * 1e-8:
        return Validity(False, "DEGENERATE_TRAJECTORY", "pen path has no usable 2D extent", **info)
    return Validity(True, "VALID", "full revolution simulated with fixed branch", **info)


def simulate(parameters, branch=1, n=256, checked=True):
    validity = validate(parameters, branch) if checked else None
    if checked and not validity.valid:
        raise ValueError(validity.code + ": " + validity.reason)
    return forward(parameters, np.arange(n) * 2 * np.pi / n, branch)["P"]


def sample_parameters(rng, count):
    """在严格曲柄摇杆参数域内构造采样。"""
    a = rng.uniform(0.12, 0.65, count)
    total = rng.uniform(1 + a + DOMAIN_MARGIN, 3.8)
    delta = rng.uniform(-(1 - a - DOMAIN_MARGIN), 1 - a - DOMAIN_MARGIN)
    return np.c_[
        a,
        (total + delta) / 2,
        (total - delta) / 2,
        rng.uniform(-0.5, 2.8, count),
        rng.uniform(-1.4, 1.4, count),
    ]


def physical_transform(points, ground_length, angle, origin):
    from .normalization import rotation

    return np.asarray(points) @ rotation(angle).T * ground_length + origin
