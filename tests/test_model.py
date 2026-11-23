import numpy as np
import torch
from sketch2link.model import InverseMLP, encode_numpy, decode_numpy
from sketch2link.kinematics import sample_parameters, validate


def test_constraint_parameterization_and_roundtrip():
    p = sample_parameters(np.random.default_rng(33), 200)
    np.testing.assert_allclose(decode_numpy(encode_numpy(p)), p, atol=1e-12)
    torch.manual_seed(33)
    model = InverseMLP()
    for scale in (1, 100):
        with torch.no_grad():
            pred = model(torch.randn(32, 128) * scale).numpy()
        assert np.isfinite(pred).all()
        for row in pred:
            # 饱和 logits 可能到达闭边界，仍需保持整周可转。
            assert validate(row).valid
