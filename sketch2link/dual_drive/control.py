"""C2 绘制路径、连续双电机 IK 与经核验的 Fourier 或周期样条控制。"""

import time
import numpy as np
from scipy.interpolate import BPoly, PPoly, CubicSpline
from ..normalization import clean_curve
from .kinematics import inverse, forward, validate_path
from .design import local_target, canonical_points, lengths_normalized


def polyline_distance(points, line):
    p, line = np.asarray(points), np.asarray(line)
    start, end = line, np.roll(line, -1, axis=0)
    vec = end - start
    square = np.maximum(np.sum(vec * vec, axis=1), 1e-24)
    result = []
    for chunk in np.array_split(p, max(1, int(np.ceil(len(p) / 96)))):
        delta = chunk[:, None] - start
        t = np.clip(np.sum(delta * vec, axis=2) / square, 0, 1)
        distance = np.linalg.norm(delta - t[..., None] * vec, axis=2)
        result.extend(distance.min(axis=1))
    return np.asarray(result)


def contour_metrics(actual, target):
    d1, d2 = polyline_distance(actual, target), polyline_distance(target, actual)
    return {
        "trajectory_rmse": float(np.sqrt((np.mean(d1 * d1) + np.mean(d2 * d2)) / 2)),
        "max_local_deviation": float(max(d1.max(), d2.max())),
    }


def drawing_path(points, anchors=256):
    p, _ = clean_curve(points)
    vec = np.roll(p, -1, axis=0) - p
    length = np.linalg.norm(vec, axis=1)
    total = length.sum()
    cumulative = np.r_[0.0, np.cumsum(length) / total]
    cosine = np.sum(vec * np.roll(vec, 1, axis=0), axis=1) / np.maximum(
        length * np.roll(length, 1), 1e-15
    )
    corners = (cosine < np.cos(np.pi / 4)) & (
        np.minimum(length, np.roll(length, 1)) > total * 0.001
    )
    u = np.unique(np.r_[np.arange(anchors) / anchors, cumulative[:-1][corners]])
    positions = np.c_[
        np.interp(u, cumulative, np.r_[p[:, 0], p[0, 0]]),
        np.interp(u, cumulative, np.r_[p[:, 1], p[0, 1]]),
    ]
    prev = np.r_[u[-1] - 1, u[:-1]]
    nxt = np.r_[u[1:], u[0] + 1]
    dp, dn = u - prev, nxt - u
    velocity = (np.roll(positions, -1, axis=0) - np.roll(positions, 1, axis=0)) / (dp + dn)[:, None]
    acceleration = (
        2
        * (
            (np.roll(positions, -1, axis=0) - positions) / dn[:, None]
            - (positions - np.roll(positions, 1, axis=0)) / dp[:, None]
        )
        / (dp + dn)[:, None]
    )
    for value in cumulative[:-1][corners]:
        idx = int(np.argmin(np.abs(u - value)))
        velocity[idx] = 0.0
        acceleration[idx] = 0.0
    values = [[pos, vel, acc] for pos, vel, acc in zip(positions, velocity, acceleration)]
    spline = BPoly.from_derivatives(np.r_[u, 1.0], values + [values[0]])
    return PPoly.from_bernstein_basis(spline), {
        "anchors": len(u),
        "sharp_corners": int(corners.sum()),
    }


def unwrap_periodic(angles):
    angles = np.unwrap(np.asarray(angles), axis=0)
    winding = np.rint((angles[-1] - angles[0]) / (2 * np.pi)).astype(int)
    closure = angles[-1] - angles[0] - 2 * np.pi * winding
    if np.max(np.abs(closure)) > 1e-6:
        raise ValueError("MOTOR_CYCLE_NOT_CLOSED")
    return angles, winding


def evaluate_control(control, u, derivative=0):
    u = np.atleast_1d(np.asarray(u, float))
    if control["representation"] == "fourier":
        cos, sin = np.asarray(control["cos"]), np.asarray(control["sin"])
        k = np.arange(1, cos.shape[1] + 1) * 2 * np.pi
        phase = u[:, None] * k
        if derivative == 0:
            result = np.asarray(control["offset"]) + u[:, None] * (
                2 * np.pi * np.asarray(control["winding"])
            )
            return result + np.cos(phase) @ cos.T + np.sin(phase) @ sin.T
        if derivative == 1:
            return (
                2 * np.pi * np.asarray(control["winding"])
                + (-np.sin(phase) * k) @ cos.T
                + (np.cos(phase) * k) @ sin.T
            )
        return (-np.cos(phase) * k * k) @ cos.T + (-np.sin(phase) * k * k) @ sin.T
    knots, coefficients = np.asarray(control["knots"]), np.asarray(control["coefficients"])
    poly = PPoly(coefficients.transpose(2, 1, 0), knots)
    cycles = np.floor(u)
    value = poly(u - cycles, nu=derivative)
    if derivative == 0:
        value += cycles[:, None] * 2 * np.pi * np.asarray(control["winding"])
    return value


def motor_representation(angles, u, geometry, reference, force_spline=False):
    angles, winding = unwrap_periodic(angles)
    residual = angles - u[:, None] * 2 * np.pi * winding
    residual[-1] = residual[0]
    spline = CubicSpline(u, residual, bc_type="periodic")
    coefficients = spline.c.copy()
    coefficients[2] += 2 * np.pi * winding
    coefficients[3] += u[:-1, None] * 2 * np.pi * winding
    fallback = {
        "representation": "periodic_spline",
        "knots": u.tolist(),
        "coefficients": coefficients.transpose(2, 1, 0).tolist(),
        "winding": winding.tolist(),
        "degree": 3,
    }
    checks = []
    query = np.unique(np.r_[np.linspace(0, 1, 4097), reference.x])
    desired = reference(query)
    lengths = lengths_normalized(geometry)
    base_validation = validate_path(lengths, local_target(geometry, desired))
    if not base_validation["valid"]:
        raise ValueError(base_validation["code"])
    branch = base_validation["assembly_branch"]
    spectrum = np.fft.rfft(residual[:-1], axis=0) / len(residual[:-1])
    if not force_spline:
        for order in (8, 16, 32, 64, 128, 256):
            if order >= len(spectrum):
                break
            control = {
                "representation": "fourier",
                "order": order,
                "offset": spectrum[0].real.tolist(),
                "cos": (2 * spectrum[1 : order + 1].real.T).tolist(),
                "sin": (-2 * spectrum[1 : order + 1].imag.T).tolist(),
                "winding": winding.tolist(),
            }
            theta = evaluate_control(control, query)
            state = forward(lengths, theta, branch)
            actual = canonical_points(geometry, state["P"])
            error = np.linalg.norm(actual - desired, axis=1)
            check = {
                "order": order,
                "rms": float(np.sqrt(np.mean(error**2))),
                "max": float(error.max()),
                "closed_fraction": float(state["feasible"].mean()),
            }
            checks.append(check)
            if check["rms"] < 0.0008 and check["max"] < 0.0025 and state["feasible"].all():
                validity = validate_path(lengths, state["P"])
                if validity["valid"]:
                    return control, checks
    return fallback, checks


def build_control(
    geometry, target, duration=8.0, omega_limit=1.5, alpha_limit=3.0, force_spline=False
):
    target = np.asarray(target)
    # 保留尖角，仅在轮廓误差需要时加密。
    path, details = drawing_path(target)
    query = np.linspace(0, 1, 2049)
    for anchors in (256, 512, 1024):
        path, details = drawing_path(target, anchors)
        check = contour_metrics(path(np.linspace(0, 1, 2049))[:-1], target)
        if check["max_local_deviation"] < 0.004:
            break
    desired = path(query)
    lengths = lengths_normalized(geometry)
    local = local_target(geometry, desired)
    validity = validate_path(lengths, local)
    if not validity["valid"]:
        raise ValueError(validity["code"])
    ik = inverse(lengths, local)
    # 有拐角时保留样条候选，并检查 Fourier 重建。
    control, compact_checks = motor_representation(
        ik["angles"], query, geometry, path, force_spline=force_spline
    )
    dense_u = np.unique(np.r_[np.linspace(0, 1, 4097), path.x])
    validation_start = time.perf_counter()
    angles = evaluate_control(control, dense_u)
    actual = forward(lengths, angles, validity["assembly_branch"])
    reconstructed_validity = validate_path(lengths, actual["P"])
    if not reconstructed_validity["valid"] or not actual["feasible"].all():
        raise ValueError("INVALID_CONTROL_RECONSTRUCTION")
    actual_canonical = canonical_points(geometry, actual["P"])
    metrics = contour_metrics(actual_canonical[:-1], target)
    validation_ms = 1000 * (time.perf_counter() - validation_start)
    ref_error = np.linalg.norm(actual_canonical - path(dense_u), axis=1)
    velocity_u, acceleration_u = (
        evaluate_control(control, dense_u, 1),
        evaluate_control(control, dense_u, 2),
    )
    duration = max(
        duration,
        float(np.max(np.abs(velocity_u))) / omega_limit,
        np.sqrt(float(np.max(np.abs(acceleration_u))) / alpha_limit),
    )
    control.update(
        duration_s=float(duration),
        omega_limit_rad_s=omega_limit,
        alpha_limit_rad_s2=alpha_limit,
        angle_unit="rad",
        time_unit="s",
        elbow_branches=[1, -1],
        assembly_branch=validity["assembly_branch"],
    )
    sample_u = np.linspace(0, 1, 721)
    theta = evaluate_control(control, sample_u)
    state = forward(lengths, theta, validity["assembly_branch"])
    motor_data = {
        "time_s": (sample_u * duration).tolist(),
        "theta_rad": theta.tolist(),
        "omega_rad_s": (evaluate_control(control, sample_u, 1) / duration).tolist(),
        "alpha_rad_s2": (evaluate_control(control, sample_u, 2) / duration**2).tolist(),
    }
    end_velocity = evaluate_control(control, [0, 1], 1) / duration
    end_acceleration = evaluate_control(control, [0, 1], 2) / duration**2
    metrics.update(
        control_tracking_rms=float(np.sqrt(np.mean(ref_error**2))),
        control_tracking_max=float(ref_error.max()),
        max_motor_speed_rad_s=float(np.max(np.abs(velocity_u))) / duration,
        max_motor_acceleration_rad_s2=float(np.max(np.abs(acceleration_u))) / duration**2,
        cyclic_velocity_mismatch=float(np.max(np.abs(end_velocity[0] - end_velocity[1]))),
        cyclic_acceleration_mismatch=float(
            np.max(np.abs(end_acceleration[0] - end_acceleration[1]))
        ),
    )
    return {
        "control": control,
        "motor_data": motor_data,
        "states": state,
        "validity": reconstructed_validity,
        "metrics": metrics,
        "validation_ms": validation_ms,
        "validation_samples": len(dense_u),
        "compact_experiments": compact_checks,
        "path_details": details,
        "dense_u": dense_u,
        "dense_actual_canonical": actual_canonical,
    }
