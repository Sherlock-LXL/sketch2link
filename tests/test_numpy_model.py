"""对照 PyTorch checkpoint 与运动学核验浏览器权重转换。"""

from pathlib import Path
import sys
import numpy as np
import pytest
from sketch2link.numpy_model import NumpyMLP
from sketch2link.inference import Predictor
from sketch2link.dual_drive.inference import DualPredictor
from sketch2link.service import predict_packet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_site import export_model


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    directory = tmp_path_factory.mktemp("browser_models")
    export_model(ROOT / "checkpoints/mlp_v1.pt", directory / "classic.npz", "classic")
    export_model(
        ROOT / "checkpoints/dual_drive/mlp_v2.pt", directory / "dual_drive.npz", "dual_drive"
    )
    return directory


def test_weight_conversion_matches_torch(models):
    import torch
    from sketch2link.model import InverseMLP
    from sketch2link.dual_drive.model import GeometryMLP

    samples = np.random.default_rng(731).normal(size=(64, 128)).astype(np.float32)
    for name, source, constructor in [
        ("classic", "mlp_v1.pt", InverseMLP),
        ("dual_drive", "dual_drive/mlp_v2.pt", GeometryMLP),
    ]:
        model = constructor()
        model.load_state_dict(
            torch.load(ROOT / "checkpoints" / source, weights_only=True)["state_dict"]
        )
        with torch.no_grad():
            expected = model(torch.from_numpy(samples)).numpy()
        np.testing.assert_allclose(
            NumpyMLP(models / f"{name}.npz")(samples), expected, atol=3e-6, rtol=3e-6
        )


@pytest.mark.parametrize("mode", ["classic", "dual_drive"])
def test_numpy_runtime_real_end_to_end(models, mode):
    classic = Predictor(models / "classic.npz", ROOT / "checkpoints/train_bank.npz")
    dual = DualPredictor(models / "dual_drive.npz")
    theta = np.arange(180) * 2 * np.pi / 180
    if mode == "classic":
        points = np.c_[500 + 195 * np.cos(theta), 450 + 83 * np.sin(theta)]
    else:
        radius = 145 * (1 + 0.3 * np.cos(5 * theta))
        points = np.c_[500 + radius * np.cos(theta), 450 + radius * np.sin(theta)]
    packet = predict_packet({"mode": mode, "points": points.tolist()}, classic, dual)
    assert packet["prediction"]["status"] == "SUCCESS"
    assert packet["prediction"]["mechanism"]["validation"]["valid"]
    np.testing.assert_array_equal(packet["input"]["points_screen"], points)
    assert len(packet["simulation"]["frames"]) == 721
