import json
from pathlib import Path
import numpy as np
import pytest
import jsonschema
from sketch2link.inference import Predictor
from sketch2link.normalization import rotation
from sketch2link.kinematics import simulate, physical_transform
from sketch2link.metrics import align_curves
from sketch2link.export_cad import export_cad
from sketch2link.predict import load_input

ROOT = Path(__file__).resolve().parents[1]


def schema():
    return json.loads((ROOT/"docs/prediction.schema.json").read_text())


@pytest.fixture(scope="module")
def predictor():
    if not (ROOT/"checkpoints/mlp_v1.pt").exists():
        pytest.skip("run training first to test delivered checkpoint")
    return Predictor(str(ROOT/"checkpoints/mlp_v1.pt"), str(ROOT/"checkpoints/train_bank.npz"))


def test_schema_failure_and_success_cases(predictor, tmp_path):
    for points in (None, [[0, 0], [1, 0], [2, 0]]):
        result = predictor.predict(points)
        assert result["status"] == "INVALID_INPUT"
        jsonschema.validate(result, schema())
    p = [.3, 1.2, 1.1, .7, .3]
    raw = simulate(p) @ rotation(.72).T * 75+[160, 100]
    result = predictor.predict(raw, "mm", max_nfev=80)
    assert result["status"] == "SUCCESS"
    jsonschema.validate(result, schema())
    assert result["mechanism"]["manufacturing"]["scale_policy"] == "fit_input_units"
    placement = result["placement"]
    params = list(result["mechanism"]["parameters"].values())
    fitted = physical_transform(simulate(params), placement["input_units_per_ground"],
                                placement["angle_rad"], placement["origin_input"])
    # Verify the actual positioned mechanism, without renormalizing away placement errors.
    from sketch2link.normalization import resample_closed
    a, b = resample_closed(fitted), resample_closed(raw)
    # Independent arclength origins require a cyclic phase permutation.
    unit_target = (b-b.mean(axis=0))/np.sqrt(np.mean(np.sum((b-b.mean(axis=0))**2, axis=1)))
    unit_fitted = (a-b.mean(axis=0))/np.sqrt(np.mean(np.sum((b-b.mean(axis=0))**2, axis=1)))
    centre_error = np.linalg.norm(unit_fitted.mean(axis=0))
    radius_error = abs(np.sqrt(np.mean(np.sum(unit_fitted**2, axis=1)))-1)
    assert centre_error < .006
    assert radius_error < .006
    assert align_curves(a, b, fractional=True)[1] < .01
    file = tmp_path/"prediction.json"; file.write_text(json.dumps(result))
    cad = export_cad(file, tmp_path/"cad")
    joints = cad["joints_at_theta0_mm"]
    for key, endpoints in {"AB": ("A", "B"), "BC": ("B", "C"), "CD": ("C", "D"), "AD": ("A", "D")}.items():
        length = np.linalg.norm(np.array(joints[endpoints[0]])-joints[endpoints[1]])
        assert abs(length-cad["manufacturing"]["links_mm"][key]) < 1e-8


def test_export_rejects_failure(tmp_path):
    path = tmp_path/"failed.json"; path.write_text('{"status":"LOW_CONFIDENCE"}')
    with pytest.raises(ValueError, match="SUCCESS"):
        export_cad(path, tmp_path/"cad")


def test_input_schema_requires_closed_ordered_coordinates(tmp_path):
    path = tmp_path/"input.json"; path.write_text('{"points":[[0,0],[1,0],[0,1]],"closed":false}')
    with pytest.raises(jsonschema.ValidationError):
        load_input(path)
