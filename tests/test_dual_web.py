"""已训练 V2 的 HTTP 推理、放置、控制器/FK 与机械导出。"""

import numpy as np
import pytest
from sketch2link.web import create_app
from sketch2link.dual_drive.control import contour_metrics, evaluate_control
from sketch2link.dual_drive.kinematics import forward, LENGTH_NAMES
from sketch2link.normalization import normalize_curve, rotation


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


@pytest.mark.parametrize(
    "angle,scale,center,reverse",
    [
        (0.0, 100.0, [500, 450], False),
        (0.8, 70.0, [340, 300], True),
        (1.5, 140.0, [610, 520], False),
    ],
)
def test_real_five_bar_placement_control_and_export(client, angle, scale, center, reverse):
    t = np.arange(180) * 2 * np.pi / 180
    r = 1 + 0.3 * np.cos(5 * t)
    raw = np.c_[r * np.cos(t), r * np.sin(t)] @ rotation(angle).T * scale + center
    if reverse:
        raw = np.roll(raw[::-1], 47, axis=0)
    packet = client.post(
        "/api/predict",
        json={"mode": "dual_drive", "points": raw.tolist(), "ground_length_mm": 120.0},
    ).json
    assert packet["prediction"]["status"] == "SUCCESS"
    np.testing.assert_array_equal(packet["input"]["points_screen"], raw)
    geometry, control = packet["geometry"], packet["control"]
    lengths = [geometry["parameters"][name] for name in LENGTH_NAMES]
    matrix = geometry["local_to_screen_matrix"]
    linear = np.array([[matrix[0], matrix[2]], [matrix[1], matrix[3]]])
    s = np.linalg.svd(linear)[1]
    np.testing.assert_allclose(s, [s[0], s[0]], atol=1e-10)
    for frame in packet["simulation"]["frames"]:
        joints = {k: np.array(v) for k, v in frame["screen"].items()}
        for length, (a, b) in zip(
            lengths + [1.0], [("A", "B"), ("B", "P"), ("D", "C"), ("C", "P"), ("A", "D")]
        ):
            assert abs(np.linalg.norm(joints[a] - joints[b]) - length * s[0]) < 1e-8
    _, meta = normalize_curve(raw * [1, -1])
    actual = np.array([f["screen"]["P"] for f in packet["simulation"]["frames"]])
    metrics = contour_metrics(meta.normalize(actual * [1, -1]), meta.normalize(raw * [1, -1]))
    assert metrics["trajectory_rmse"] < 0.004
    assert metrics["max_local_deviation"] < 0.01
    u = 0.337
    query = client.get(f"/api/designs/{packet['design_id']}/state?t={u * control['duration_s']}")
    theta = evaluate_control(control, [u])
    reference = forward(lengths, theta, geometry["assembly_branch"])
    np.testing.assert_allclose(query.json["local"]["P"], reference["P"][0], atol=1e-12)
    assert client.get(f"/api/designs/{packet['design_id']}/state?t=nan").status_code == 400
    exported = client.get(f"/api/designs/{packet['design_id']}/export").json
    assert exported["cad"]["manufacturing"]["ground_length_mm"] == 120.0
    assert len(exported["cad"]["motor_data"]["time_s"]) == 721
    csv = client.get(f"/api/designs/{packet['design_id']}/export?format=csv")
    assert csv.status_code == 200
    assert len(csv.text.splitlines()) == 722


def test_modes_and_degenerate_input(client):
    assert client.get("/api/health").json["modes"] == ["classic", "dual_drive"]
    assert (
        client.post(
            "/api/predict", json={"mode": "other", "points": [[0, 0], [1, 0], [0, 1]]}
        ).status_code
        == 400
    )
    response = client.post(
        "/api/predict", json={"mode": "dual_drive", "points": [[0, 0], [1, 0], [2, 0]]}
    )
    assert response.status_code == 422
    assert response.json["prediction"]["status"] == "INVALID_INPUT"


@pytest.mark.parametrize("mode", ["classic", "dual_drive"])
def test_zero_signed_area_self_intersection_is_json_safe(client, mode):
    t = np.arange(256) * 2 * np.pi / 256
    raw = np.c_[500 + 160 * np.sin(2 * t), 450 + 145 * np.sin(t)]
    response = client.post("/api/predict", json={"mode": mode, "points": raw.tolist()})
    assert response.status_code == 200
    assert isinstance(response.json["prediction"]["normalization"]["reversed"], bool)
    assert response.json["prediction"]["mechanism"]["validation"]["valid"]
