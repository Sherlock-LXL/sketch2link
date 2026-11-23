import numpy as np
import pytest
from sketch2link.normalization import normalize_curve, rotation, TrajectoryError
from sketch2link.metrics import shape_error


def curve(kind, n=512):
    t = np.arange(n) * 2 * np.pi / n
    if kind == "ellipse":
        return np.c_[2 * np.cos(t), 0.7 * np.sin(t)]
    if kind == "circle":
        return np.c_[np.cos(t), np.sin(t)]
    if kind == "near_circle":
        return np.c_[1.002 * np.cos(t), np.sin(t)]
    return np.c_[
        np.cos(t) + 0.28 * np.cos(2 * t) + 0.08 * np.sin(3 * t),
        0.65 * np.sin(t) + 0.15 * np.sin(2 * t),
    ]


@pytest.mark.parametrize("kind", ["ellipse", "circle", "near_circle", "asymmetric"])
def test_equivalence_and_roundtrip(kind):
    p = curve(kind)
    q, m = normalize_curve(p)
    for angle, scale, offset, start, reverse in [
        (0.73, 3.7, [10, -4], 0, False),
        (0, 0.2, [-7, 12], 117, False),
        (1.92, 5, [3, 8], 253, True),
    ]:
        modified = np.roll(p, start, axis=0)
        if reverse:
            modified = modified[::-1]
        modified = modified @ rotation(angle).T * scale + offset
        r, meta = normalize_curve(modified)
        # 近圆形保留旋转等价类，并计入插值误差。
        tolerance = 0.004 if kind in ("circle", "near_circle") else 2e-8
        assert shape_error(q, r) < tolerance
        if kind == "asymmetric":
            np.testing.assert_allclose(q, r, atol=2e-8)
        np.testing.assert_allclose(meta.restore(meta.normalize(modified)), modified, atol=1e-10)
        np.testing.assert_allclose(meta.normalize(meta.restore(r)), r, atol=1e-10)
        np.testing.assert_allclose(r.mean(axis=0), 0, atol=1e-12)
        assert abs(np.mean((r * r).sum(axis=1)) - 1) < 1e-12
        assert np.linalg.norm(r[0] - r[-1]) > 0.01
    assert m.rotation_ambiguity == (
        "continuous"
        if kind in ("circle", "near_circle")
        else "twofold"
        if kind == "ellipse"
        else "none"
    )


def test_start_direction_are_separate():
    p = curve("asymmetric")
    a, ma = normalize_curve(p)
    b, mb = normalize_curve(np.roll(p[::-1], 93, axis=0))
    np.testing.assert_allclose(a, b, atol=1e-10)
    assert ma.reversed != mb.reversed


def test_duplicate_and_nonfinite_handling():
    p = curve("ellipse")
    duplicated = np.r_[p[:30], p[29:30], [[np.nan, 2]], p[30:], p[:1]]
    q, m = normalize_curve(duplicated)
    ref, _ = normalize_curve(p)
    np.testing.assert_allclose(q, ref, atol=1e-10)
    assert "removed_nonfinite_points" in m.warnings
    assert "removed_consecutive_duplicates" in m.warnings


@pytest.mark.parametrize(
    "p",
    [
        [[0, 0], [0, 0], [0, 0]],
        [[0, 0], [1, 0], [2, 0]],
        [[0, 0], [1, 1]],
        [[np.nan, 0], [1, 0], [0, 1]],
    ],
)
def test_reject_degenerate(p):
    with pytest.raises(TrajectoryError):
        normalize_curve(p)


def test_outlier_requires_explicit_policy():
    p = curve("ellipse")
    p[10] = [1000, 1000]
    with pytest.raises(TrajectoryError, match="outlier"):
        normalize_curve(p)
    q, m = normalize_curve(p, outliers="drop")
    assert q.shape == (64, 2)
    assert "removed_extreme_outliers" in m.warnings


def test_distance_does_not_reflect():
    p, _ = normalize_curve(curve("asymmetric"))
    reflected = p * [1, -1]
    assert shape_error(p, reflected) > 0.03
