"""V1.1 adapter acceptance tests with the actual checkpoint; no prediction mocks."""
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


def input_curve(p=(.3, 1.2, 1.1, .7, .3), angle=0, scale=120, center=(500, 310)):
    curve = simulate(p) @ rotation(angle).T
    curve -= curve.mean(axis=0)
    return curve*np.array([scale, -scale])+center


@pytest.mark.parametrize("angle,scale,center,roll,reverse", [
    (0, 120, (500, 310), 0, False),
    (.83, 75, (650, 390), 0, False),
    (1.4, 160, (320, 230), 97, True),
    (0, 120, (500, 310), 53, True),
])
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
    # A similarity + screen y flip has equal singular values, never a pointwise warp.
    linear = np.array([[matrix[0], matrix[2]], [matrix[1], matrix[3]]])
    singular = np.linalg.svd(linear)[1]
    assert abs(singular[0]-singular[1]) < 1e-10
    p = result["geometry"]["parameters"]
    s = singular[0]
    screen = np.array([f["screen"]["P"] for f in result["simulation"]["frames"]])
    from sketch2link.normalization import resample_closed
    assert align_curves(resample_closed(screen), resample_closed(raw), fractional=True)[1] < .05
    # Independent location/size checks; do NOT renormalize away a bad placement.
    a, b = resample_closed(screen), resample_closed(raw)
    radius = np.sqrt(np.mean(np.sum((b-b.mean(0))**2, axis=1)))
    assert np.linalg.norm(a.mean(0)-b.mean(0))/radius < .01
    assert abs(np.sqrt(np.mean(np.sum((a-a.mean(0))**2, axis=1)))/radius-1) < .01
    for f in result["simulation"]["frames"]:
        joints = {name: np.array(point) for name, point in f["screen"].items()}
        for name, ends in {"a": ("A", "B"), "b": ("B", "C"), "c": ("C", "D")}.items():
            assert abs(np.linalg.norm(joints[ends[0]]-joints[ends[1]])-p[name]*s) < 1e-9
        assert abs(np.linalg.norm(joints["A"]-joints["D"])-s) < 1e-9
    theta = .537
    query = client.get(f"/api/designs/{result['design_id']}/state?theta={theta}")
    reference = states([p[key] for key in PARAMETER_NAMES], 1, matrix, [theta])[0]
    assert query.json == reference
    export = client.get(f"/api/designs/{result['design_id']}/export")
    assert export.status_code == 200
    assert export.json["cad"]["manufacturing"]["ground_length_mm"] == 100


@pytest.mark.parametrize("vertical", [False, True])
def test_horizontal_vertical_ellipses(client, vertical):
    t = np.arange(256)*2*np.pi/256
    raw = np.c_[85*np.cos(t), 195*np.sin(t)] if vertical else np.c_[195*np.cos(t), 85*np.sin(t)]
    result = client.post("/api/predict", json={"points": (raw+[500, 310]).tolist()}).json
    assert result["prediction"]["status"] == "SUCCESS"
    assert result["prediction"]["fit"]["trajectory_rmse"] <= .05


def test_self_intersection_and_low_quality(client):
    crossing = input_curve((.642, 1.559, 1.667, -.308, -.615))
    result = client.post("/api/predict", json={"points": crossing.tolist()}).json
    assert result["prediction"]["status"] == "SUCCESS"
    assert result["prediction"]["mechanism"]["validation"]["valid"]
    t = np.arange(256)*2*np.pi/256
    r = 120*(1+.35*np.cos(5*t))
    star = np.c_[500+r*np.cos(t), 310+r*np.sin(t)]
    result = client.post("/api/predict", json={"points": star.tolist()}).json
    assert result["prediction"]["status"] == "LOW_CONFIDENCE"
    assert result["prediction"]["fit"]["trajectory_rmse"] > .1
    assert result["geometry"]  # A truthful candidate may still be previewed.


@pytest.mark.parametrize("payload", [
    {"points": [[0, 0], [1, 0]]},
    {"points": [[0, 0], [1, 0], [2, 0]]},
    {"points": [[0, 0], [1, 1], [0, 1]], "closed": False},
    {"points": [[0, 0], [1, 1], [0, 1]], "ground_length_mm": -1},
])
def test_invalid_input_is_handled(client, payload):
    response = client.post("/api/predict", json=payload)
    assert response.status_code in (400, 422)


def test_classic_physics_and_trained_artifacts_unchanged():
    expected = {
        "sketch2link/kinematics.py": "75676bce9f2d3d28a46e9ec9e88ae6e570f7acd4a75a5c45f7f84ee96c1677ba",
        "sketch2link/normalization.py": "3289c5d1f893e9d5d0a13e7ddcc272060eb64475ead97d545929ab8a23fafd84",
        "sketch2link/metrics.py": "b68d3879488280ca533a254a71dcdd4c930c614d00ad4c7f153fe58d81c5a4bb",
        "checkpoints/mlp_v1.pt": "4cc11551e7faa8408861f26e96306cc832636dc3270174281337d34d4d94045b",
        "checkpoints/train_bank.npz": "f7b2df8f6728bb9c187be41ec0ace9c1001093bd020ad3623fd7640e46eea453",
    }
    for name, digest in expected.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
