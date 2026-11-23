import numpy as np
import pytest
from sketch2link.dual_drive.kinematics import (
    inverse,
    forward,
    validate_path,
    velocity_jacobian,
    workspace,
)
from sketch2link.dual_drive.design import (
    heuristic,
    local_target,
    lengths_normalized,
    optimize_geometry,
)


def target():
    t = np.linspace(0, 2 * np.pi, 513)
    return np.c_[0.45 * np.cos(t) + 0.5, 0.25 * np.sin(t) + 1.3]


def test_inverse_forward_and_fixed_branches():
    lengths = [1.1, 1.2, 1.15, 1.25]
    p = target()
    for elbows in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
        ik = inverse(lengths, p, elbows)
        assert ik["reachable"].all()
        signs = np.sign(ik["assembly_cross"])
        if np.all(signs == signs[0]):
            fk = forward(lengths, ik["angles"], int(signs[0]))
            np.testing.assert_allclose(fk["P"], p, atol=1e-12)
            for link, a, b in [(0, "A", "B"), (1, "B", "P"), (2, "D", "C"), (3, "C", "P")]:
                np.testing.assert_allclose(
                    np.linalg.norm(fk[a] - fk[b], axis=1), lengths[link], atol=1e-12
                )
    result = validate_path(lengths, p)
    assert result["valid"], result


def test_unreachable_and_serial_singularity():
    assert validate_path([1, 1, 1, 1], [[0.5, 4], [0.6, 4]])["code"] == "UNREACHABLE"
    assert validate_path([1, 1, 1, 1], [[0, 0], [0.1, 0]])["code"] == "UNREACHABLE"
    result = validate_path([1, 1, 1, 1], [[2, 0], [1.999999, 0.000001]])
    assert result["code"] == "SERIAL_SINGULARITY"


def test_velocity_jacobian_matches_actual_fk():
    lengths = [1.1, 1.2, 1.15, 1.25]
    p = target()[31:32]
    ik = inverse(lengths, p)
    branch = int(np.sign(ik["assembly_cross"][0]))
    theta = ik["angles"][0]
    J = velocity_jacobian(lengths, theta, branch)
    for i in range(2):
        d = np.zeros(2)
        d[i] = 1e-6
        numerical = (
            forward(lengths, theta + d, branch)["P"] - forward(lengths, theta - d, branch)["P"]
        ) / (2e-6)
        np.testing.assert_allclose(J[:, i], numerical, atol=1e-8)


def test_workspace_is_not_fabrication_certification():
    result = workspace([1.1, 1.2, 1.15, 1.25], resolution=40)
    assert result["reachable"].any()
    assert np.all(result["non_singular"] <= result["reachable"])
    assert "collisions" in result["note"]


def test_geometry_optimizer_runs_real_inverse():
    t = np.arange(64) * 2 * np.pi / 64
    p = np.c_[np.cos(t), 0.7 * np.sin(t)]
    result = optimize_geometry(p)
    assert result["validation"]["valid"]
    assert result["optimizer_nfev"] > 0
