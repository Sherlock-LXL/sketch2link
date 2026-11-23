"""使用实际 checkpoint 验收 V1.1 适配器。"""

import ast
import hashlib
from pathlib import Path
import numpy as np
import pytest
from sketch2link.web import create_app, states, screen_matrix
from sketch2link.kinematics import simulate, PARAMETER_NAMES
from sketch2link.normalization import rotation
from sketch2link.metrics import align_curves

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def input_curve(p=(0.3, 1.2, 1.1, 0.7, 0.3), angle=0, scale=120, center=(500, 310)):
    curve = simulate(p) @ rotation(angle).T
    curve -= curve.mean(axis=0)
    return curve * np.array([scale, -scale]) + center


@pytest.mark.parametrize(
    "angle,scale,center,roll,reverse",
    [
        (0, 120, (500, 310), 0, False),
        (0.83, 75, (650, 390), 0, False),
        (1.4, 160, (320, 230), 97, True),
        (0, 120, (500, 310), 53, True),
    ],
)
def test_similarity_restores_entire_mechanism(client, angle, scale, center, roll, reverse):
    raw = np.roll(input_curve(angle=angle, scale=scale, center=center), roll, axis=0)
    if reverse:
        raw = raw[::-1]
    response = client.post("/api/predict", json={"points": raw.tolist()})
    assert response.status_code == 200
    result = response.json
    assert result["prediction"]["status"] == "SUCCESS"
    np.testing.assert_array_equal(result["input"]["points_screen"], raw)
    matrix = result["geometry"]["local_to_screen_matrix"]
    # 相似变换与屏幕 y 翻转具有相等奇异值。
    linear = np.array([[matrix[0], matrix[2]], [matrix[1], matrix[3]]])
    singular = np.linalg.svd(linear)[1]
    assert abs(singular[0] - singular[1]) < 1e-10
    p = result["geometry"]["parameters"]
    s = singular[0]
    screen = np.array([f["screen"]["P"] for f in result["simulation"]["frames"]])
    from sketch2link.normalization import resample_closed

    assert align_curves(resample_closed(screen), resample_closed(raw), fractional=True)[1] < 0.05
    # 独立检查位置与尺寸，保留实际放置误差。
    a, b = resample_closed(screen), resample_closed(raw)
    radius = np.sqrt(np.mean(np.sum((b - b.mean(0)) ** 2, axis=1)))
    assert np.linalg.norm(a.mean(0) - b.mean(0)) / radius < 0.01
    assert abs(np.sqrt(np.mean(np.sum((a - a.mean(0)) ** 2, axis=1))) / radius - 1) < 0.01
    for f in result["simulation"]["frames"]:
        joints = {name: np.array(point) for name, point in f["screen"].items()}
        for name, ends in {"a": ("A", "B"), "b": ("B", "C"), "c": ("C", "D")}.items():
            assert abs(np.linalg.norm(joints[ends[0]] - joints[ends[1]]) - p[name] * s) < 1e-9
        assert abs(np.linalg.norm(joints["A"] - joints["D"]) - s) < 1e-9
    theta = 0.537
    query = client.get(f"/api/designs/{result['design_id']}/state?theta={theta}")
    reference = states([p[key] for key in PARAMETER_NAMES], 1, matrix, [theta])[0]
    assert query.json == reference
    export = client.get(f"/api/designs/{result['design_id']}/export")
    assert export.status_code == 200
    assert export.json["cad"]["manufacturing"]["ground_length_mm"] == 100


@pytest.mark.parametrize("vertical", [False, True])
def test_horizontal_vertical_ellipses(client, vertical):
    t = np.arange(256) * 2 * np.pi / 256
    raw = (
        np.c_[85 * np.cos(t), 195 * np.sin(t)]
        if vertical
        else np.c_[195 * np.cos(t), 85 * np.sin(t)]
    )
    result = client.post("/api/predict", json={"points": (raw + [500, 310]).tolist()}).json
    assert result["prediction"]["status"] == "SUCCESS"
    assert result["prediction"]["fit"]["trajectory_rmse"] <= 0.05


def test_self_intersection_and_low_quality(client):
    crossing = input_curve((0.642, 1.559, 1.667, -0.308, -0.615))
    result = client.post("/api/predict", json={"points": crossing.tolist()}).json
    assert result["prediction"]["status"] == "SUCCESS"
    assert result["prediction"]["mechanism"]["validation"]["valid"]
    t = np.arange(256) * 2 * np.pi / 256
    r = 120 * (1 + 0.35 * np.cos(5 * t))
    star = np.c_[500 + r * np.cos(t), 310 + r * np.sin(t)]
    result = client.post("/api/predict", json={"points": star.tolist()}).json
    assert result["prediction"]["status"] == "LOW_CONFIDENCE"
    assert result["prediction"]["fit"]["trajectory_rmse"] > 0.1
    assert result["geometry"]  # 未通过验收的候选仍可按实际状态预览。


@pytest.mark.parametrize(
    "payload",
    [
        {"points": [[0, 0], [1, 0]]},
        {"points": [[0, 0], [1, 0], [2, 0]]},
        {"points": [[0, 0], [1, 1], [0, 1]], "closed": False},
        {"points": [[0, 0], [1, 1], [0, 1]], "ground_length_mm": -1},
    ],
)
def test_invalid_input_is_handled(client, payload):
    response = client.post("/api/predict", json=payload)
    assert response.status_code in (400, 422)


def test_classic_physics_and_trained_artifacts_unchanged():
    # 源码比较语法树，允许排版与说明文字变化；模型仍按原始字节核验。
    source_expected = {
        "sketch2link/kinematics.py": "13329cbe1fc663f81e52254f42550dc06082776d91d97a2d5b4f196bc859850c",
        "sketch2link/normalization.py": "92fd06cb76805672a2e911c7902bed66c2ec77015e7512c2aafbf0102f2ee4a4",
        "sketch2link/metrics.py": "34f0b6be12d8a2a1bd55db639d112e24efb2e6615345c31513fc31629a9aa545",
    }
    for name, digest in source_expected.items():
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    node.body = node.body[1:]
                if hasattr(node, "type_params") and not node.type_params:
                    del node.type_params
        syntax = ast.dump(tree, include_attributes=False).encode()
        assert hashlib.sha256(syntax).hexdigest() == digest

    artifact_expected = {
        "checkpoints/mlp_v1.pt": "4cc11551e7faa8408861f26e96306cc832636dc3270174281337d34d4d94045b",
        "checkpoints/train_bank.npz": "f7b2df8f6728bb9c187be41ec0ace9c1001093bd020ad3623fd7640e46eea453",
    }
    for name, digest in artifact_expected.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
