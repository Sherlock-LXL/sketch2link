"""真实运动学候选在预算耗尽后仍返回；可见性不会触发重选。"""

from pathlib import Path
import numpy as np
import pytest
from sketch2link.budget import SearchBudget
from sketch2link.inference import Predictor, path_from_parameters, refine_parameters
from sketch2link.kinematics import validate
from sketch2link.service import predict_packet
from sketch2link.web_geometry import choose_visible_solution
from sketch2link.dual_drive.design import optimize_geometry, LOWER
from sketch2link.dual_drive.inference import DualPredictor

ROOT = Path(__file__).resolve().parents[1]


def ellipse():
    t = np.arange(256) * 2 * np.pi / 256
    return np.c_[500 + 195 * np.cos(t), 450 + 83 * np.sin(t)]


@pytest.fixture(scope="module")
def models():
    return Predictor(ROOT / "checkpoints/mlp_v1.pt", ROOT / "checkpoints/train_bank.npz"), DualPredictor()


def test_interrupted_refinement_preserves_valid_initial():
    initial = [0.34, 1.3, 1.08, 0.8, 0.24]
    target = path_from_parameters([0.3, 1.2, 1.1, 0.7, 0.3])
    p, error, info = refine_parameters(initial, target, max_calls=1)
    assert validate(p).valid and error <= info["initial_rmse"]
    assert info["residual_calls"] == 1
    assert info["termination_reason"] == "residual_call_budget"


@pytest.mark.parametrize("mode", ["classic", "dual_drive"])
def test_expired_search_returns_independently_verified_packet(models, mode):
    packet = predict_packet(
        {"mode": mode, "points": ellipse().tolist()}, *models, budget=SearchBudget(0)
    )
    prediction = packet["prediction"]
    assert packet["geometry"] and prediction["mechanism"]["validation"]["valid"]
    assert prediction["status"] == "SUCCESS"
    assert prediction["fit"]["trajectory_rmse"] <= prediction["fit"]["acceptance_threshold"]
    assert len(packet["simulation"]["frames"]) == 721
    assert packet["performance"]["search_budget_exhausted"]
    if mode == "classic":
        assert prediction["fit"]["optimization_attempts"] == []
    else:
        assert prediction["optimization"]["optimizer_nfev"] == 0
        assert packet["performance"]["final_validation_samples"] >= 4097


def test_fallback_keeps_same_expired_budget():
    curve = ellipse() - [500, 450]
    curve /= np.sqrt(np.mean(np.sum(curve**2, axis=1)))
    result = optimize_geometry(curve, initial=LOWER, use_ml=True, budget=SearchBudget(0))
    assert result["validation"]["valid"]
    assert result["used_fallback"] and result["search_budget_exhausted"]
    assert result["optimizer_nfev"] == 0


def test_visibility_keeps_best_valid_fit(models):
    packet = predict_packet({"points": ellipse().tolist()}, *models)
    original = packet["prediction"]
    original_error = original["fit"]["trajectory_rmse"]
    result, selection = choose_visible_solution(None, original)
    assert result is original and result["fit"]["trajectory_rmse"] == original_error
    assert selection["extra_candidates"] == 0
    assert selection["overflow_svg_units"] > 0  # 通过现有镜头适配。
