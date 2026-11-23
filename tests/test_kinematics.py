import numpy as np
from sketch2link.kinematics import forward, validate, sample_parameters, simulate

P = [0.3, 1.2, 1.1, 0.7, 0.3]


def test_link_closure_pen_and_branch():
    theta = np.linspace(0, 2 * np.pi, 2001)
    for branch in (-1, 1):
        result = validate(P, branch, samples=2001)
        assert result.valid, result
        assert result.max_link_residual < 1e-12
        s = forward(P, theta, branch)
        np.testing.assert_allclose(np.linalg.norm(s["B"], axis=1), P[0], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(s["C"] - s["B"], axis=1), P[1], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(s["C"] - [1, 0], axis=1), P[2], atol=1e-12)
        e = (s["C"] - s["B"]) / P[1]
        np.testing.assert_allclose(s["P"], s["B"] + 0.7 * e + 0.3 * np.c_[-e[:, 1], e[:, 0]])
        r, w = [1, 0] - s["B"], s["C"] - s["B"]
        assert np.all(branch * (r[:, 0] * w[:, 1] - r[:, 1] * w[:, 0]) > 0)
        np.testing.assert_allclose(s["P"][0], s["P"][-1], atol=1e-12)


def test_actual_rotation_over_grashof():
    # 满足 Grashof，但此倒置机构中的输入杆 a 不是曲柄。
    p = [1.5, 0.3, 1.1, 0.2, 0]
    lengths = sorted([1, *p[:3]])
    assert lengths[0] + lengths[3] <= lengths[1] + lengths[2]
    assert validate(p, design_domain=False).code == "NO_FULL_ROTATION"
    assert validate([0.3, 0.5, 0.5, 0.2, 0], design_domain=False).code == "NO_FULL_ROTATION"
    assert validate([0.3, 0.7, 0.6, 0.2, 0], design_domain=False).code == "NO_FULL_ROTATION"
    assert validate([-0.1, 1, 1, 0, 0]).code == "INVALID_LENGTH"
    assert validate(P, 0).code == "INVALID_BRANCH"
    assert validate([np.nan] * 5).code == "INVALID_PARAMETERS"


def test_constructive_domain_and_batch_forward():
    p = sample_parameters(np.random.default_rng(42), 150)
    for row in p:
        assert validate(row).valid
    batched = forward(p[:4], np.arange(256) * 2 * np.pi / 256)
    for i in range(4):
        np.testing.assert_allclose(batched["P"][i], simulate(p[i]))


def test_degenerate_pen_path_rejected():
    # b=c、a<1 且 u=v=0 描出非退化曲柄圆。
    assert validate([0.3, 1.2, 1.2, 0, 0]).valid
    # 笔尖固定于 D 的平行四边形属于死点构型，予以排除。
    assert not validate([0.3, 1, 0.3, 1, 0], design_domain=False).valid
