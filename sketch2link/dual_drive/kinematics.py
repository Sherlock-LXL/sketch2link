"""A-B-P-C-D 五杆：A=(0,0)、D=(1,0)，两驱动角以弧度表示。"""

import numpy as np

LENGTH_NAMES = ("left_proximal", "left_distal", "right_proximal", "right_distal")


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def forward(lengths, angles, branch=1):
    lengths = np.asarray(lengths, dtype=float)
    angles = np.asarray(angles, dtype=float)
    if lengths.shape != (4,) or np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("four positive finite link lengths required")
    if angles.shape[-1] != 2 or branch not in (-1, 1):
        raise ValueError("two motor angles and branch +/-1 required")
    l1, l2, r1, r2 = lengths
    B = l1 * np.stack([np.cos(angles[..., 0]), np.sin(angles[..., 0])], axis=-1)
    C = [1.0, 0.0] + r1 * np.stack([np.cos(angles[..., 1]), np.sin(angles[..., 1])], axis=-1)
    v = C - B
    distance = np.linalg.norm(v, axis=-1)
    safe = np.maximum(distance, 1e-15)
    q = v / safe[..., None]
    x = (l2 * l2 - r2 * r2 + distance * distance) / (2 * safe)
    h2 = l2 * l2 - x * x
    feasible = (distance > 1e-10) & (h2 >= 0) & np.isfinite(h2)
    n = np.stack([-q[..., 1], q[..., 0]], axis=-1)
    P = B + x[..., None] * q + branch * np.sqrt(np.maximum(h2, 0))[..., None] * n
    return {
        "A": np.zeros_like(B),
        "B": B,
        "P": P,
        "C": C,
        "D": np.broadcast_to([1.0, 0.0], B.shape).copy(),
        "feasible": feasible,
        "intersection_height": np.sqrt(np.maximum(h2, 0)),
    }


def inverse(lengths, points, elbow_branches=(1, -1), unwrap=True):
    lengths, points = np.asarray(lengths, float), np.asarray(points, float)
    if lengths.shape != (4,) or np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("four positive finite lengths required")
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("finite Nx2 target points required")
    if any(s not in (-1, 1) for s in elbow_branches):
        raise ValueError("elbow branches must be +/-1")
    angles, reachable, margins = [], np.ones(len(points), dtype=bool), []
    for origin, proximal, distal, sign in [
        (np.array([0.0, 0.0]), lengths[0], lengths[1], elbow_branches[0]),
        (np.array([1.0, 0.0]), lengths[2], lengths[3], elbow_branches[1]),
    ]:
        vec = points - origin
        distance = np.linalg.norm(vec, axis=1)
        safe = np.maximum(distance, 1e-15)
        cosine = (proximal**2 + distance**2 - distal**2) / (2 * proximal * safe)
        reachable &= (distance > 1e-10) & (np.abs(cosine) <= 1 + 1e-12)
        margins.append(np.minimum(proximal + distal - distance, distance - abs(proximal - distal)))
        theta = np.arctan2(vec[:, 1], vec[:, 0]) + sign * np.arccos(np.clip(cosine, -1, 1))
        angles.append(np.unwrap(theta) if unwrap else theta)
    angles = np.stack(angles, axis=1)
    B = lengths[0] * np.c_[np.cos(angles[:, 0]), np.sin(angles[:, 0])]
    C = [1.0, 0.0] + lengths[2] * np.c_[np.cos(angles[:, 1]), np.sin(angles[:, 1])]
    left, right = (points - B) / lengths[1], (points - C) / lengths[3]
    serial_left = np.abs(cross(B / lengths[0], left))
    serial_right = np.abs(cross((C - [1, 0]) / lengths[2], right))
    determinant = cross(left, right)
    assembly_cross = cross(C - B, points - B)
    return {
        "angles": angles,
        "B": B,
        "C": C,
        "reachable": reachable,
        "reach_margin": np.minimum(*margins),
        "serial_margin": np.minimum(serial_left, serial_right),
        "parallel_margin": np.abs(determinant),
        "parallel_determinant": determinant,
        "assembly_cross": assembly_cross,
    }


def validate_path(lengths, points, elbow_branches=(1, -1), singular_margin=0.10):
    try:
        ik = inverse(lengths, points, elbow_branches)
    except ValueError as exc:
        return {"valid": False, "code": "INVALID_INPUT", "reason": str(exc)}
    info = {
        "valid": False,
        "code": "UNREACHABLE",
        "reason": "target exceeds an arm annulus",
        "reachable_fraction": float(ik["reachable"].mean()),
        "min_reach_margin": float(ik["reach_margin"].min()),
        "min_serial_margin": float(ik["serial_margin"].min()),
        "min_parallel_margin": float(ik["parallel_margin"].min()),
        "elbow_branches": list(elbow_branches),
    }
    if not ik["reachable"].all():
        return info
    if ik["serial_margin"].min() < singular_margin:
        return {**info, "code": "SERIAL_SINGULARITY", "reason": "one arm approaches collinearity"}
    if ik["parallel_margin"].min() < singular_margin:
        return {
            **info,
            "code": "PARALLEL_SINGULARITY",
            "reason": "distal arms approach parallel collinearity",
        }
    signs = np.sign(ik["assembly_cross"])
    if np.any(signs != signs[0]) or signs[0] == 0:
        return {**info, "code": "BRANCH_FLIP", "reason": "assembly branch cannot stay fixed"}
    fk = forward(lengths, ik["angles"], int(signs[0]))
    error = float(np.max(np.linalg.norm(fk["P"] - points, axis=1)))
    maxstep = float(np.max(np.abs(np.diff(ik["angles"], axis=0)))) if len(points) > 1 else 0.0
    if not fk["feasible"].all() or error > 1e-8:
        return {
            **info,
            "code": "FK_MISMATCH",
            "reason": "actual circle intersection does not reproduce target",
        }
    if maxstep > 0.45:
        return {
            **info,
            "code": "ANGLE_DISCONTINUITY",
            "reason": "sampled motor angle changes too rapidly",
        }
    return {
        **info,
        "valid": True,
        "code": "VALID",
        "reason": "reachable, fixed branch, non-singular motion",
        "assembly_branch": int(signs[0]),
        "max_fk_error": error,
        "max_angle_step_rad": maxstep,
    }


def velocity_jacobian(lengths, angles, branch=1):
    state = forward(lengths, np.asarray(angles), branch)
    l1, l2, r1, r2 = lengths
    left, right = (state["P"] - state["B"]) / l2, (state["P"] - state["C"]) / r2
    theta = np.asarray(angles)
    normals = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
    H = np.stack([left, right], axis=-2)
    gains = np.stack(
        [
            l1 * np.sum(left * normals[..., 0, :], axis=-1),
            r1 * np.sum(right * normals[..., 1, :], axis=-1),
        ],
        axis=-1,
    )
    rhs = np.zeros_like(H)
    rhs[..., 0, 0], rhs[..., 1, 1] = gains[..., 0], gains[..., 1]
    return np.linalg.solve(H, rhs)


def workspace(lengths, xlim=(-3, 4), ylim=(-2, 4), resolution=120, elbow_branches=(1, -1)):
    x, y = np.meshgrid(np.linspace(*xlim, resolution), np.linspace(*ylim, resolution))
    points = np.c_[x.ravel(), y.ravel()]
    ik = inverse(lengths, points, elbow_branches)
    physical = ik["reachable"] & (ik["serial_margin"] >= 0.1) & (ik["parallel_margin"] >= 0.1)
    return {
        "x": x,
        "y": y,
        "reachable": ik["reachable"].reshape(x.shape),
        "non_singular": physical.reshape(x.shape),
        "note": "pointwise kinematics only; excludes neither collisions nor fabrication limits",
    }
