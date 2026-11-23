import numpy as np
from sketch2link.inference import refine_parameters, path_from_parameters
from sketch2link.metrics import periodic_shift, align_curves, invariant_descriptor
from sketch2link.normalization import rotation
from sketch2link.kinematics import validate


def test_continuous_phase_metric_and_reflection():
    q = path_from_parameters([0.3, 1.2, 1.1, 0.7, 0.3])
    r = periodic_shift(q, 7.37) @ rotation(0.69).T
    assert align_curves(q, r, fractional=True)[1] < 1e-6
    np.testing.assert_allclose(invariant_descriptor(q), invariant_descriptor(r), atol=1e-10)


def test_true_forward_optimization_recovers_shape():
    target = path_from_parameters([0.3, 1.2, 1.1, 0.7, 0.3])
    initial = [0.34, 1.3, 1.08, 0.8, 0.24]
    before = align_curves(path_from_parameters(initial), target, fractional=True)[1]
    p, error, info = refine_parameters(initial, target, max_nfev=100)
    assert validate(p).valid
    assert error < 0.003
    assert error < before / 5
    assert info["nfev"] > 1
