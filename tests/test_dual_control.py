import numpy as np
from sketch2link.dual_drive.design import optimize_geometry
from sketch2link.dual_drive.control import build_control, evaluate_control, unwrap_periodic
from sketch2link.dual_drive.kinematics import validate_path


def test_real_control_and_compaction():
    t = np.arange(160) * 2 * np.pi / 160
    target = np.c_[np.cos(t), 0.7 * np.sin(t)]
    geometry = optimize_geometry(target[::2])["geometry"]
    result = build_control(geometry, target)
    assert result["validity"]["valid"]
    assert result["metrics"]["trajectory_rmse"] < 0.003
    assert result["metrics"]["max_local_deviation"] < 0.006
    assert result["metrics"]["max_motor_speed_rad_s"] <= 1.5 + 1e-10
    assert result["metrics"]["max_motor_acceleration_rad_s2"] <= 3 + 1e-10
    assert result["metrics"]["cyclic_velocity_mismatch"] < 1e-8
    assert result["metrics"]["cyclic_acceleration_mismatch"] < 1e-8
    assert result["compact_experiments"]


def test_corners_do_not_force_low_order_fourier():
    target = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], float)
    geometry = optimize_geometry(target)["geometry"]
    result = build_control(geometry, target, force_spline=True)
    assert result["control"]["representation"] == "periodic_spline"
    assert result["path_details"]["sharp_corners"] == 4
    assert result["metrics"]["max_local_deviation"] < 0.006


def test_real_full_winding_is_allowed():
    t = np.linspace(0, 2 * np.pi, 513)
    target = np.c_[0.5 + 3 * np.cos(t), 3 * np.sin(t)]
    geometry = np.array([2.0, 2.0, 2.0, 2.0, 1.0, 0.5, 0.0, 0.0])
    result = build_control(geometry, target, force_spline=True)
    assert result["control"]["winding"] == [1, 1]
    theta = evaluate_control(result["control"], [0, 1])
    np.testing.assert_allclose(theta[1] - theta[0], [2 * np.pi, 2 * np.pi], atol=1e-8)
