import numpy as np
from sketch2link.dual_drive.data import random_shape, teacher_batch, FAMILIES
from sketch2link.dual_drive.design import local_target, lengths_normalized
from sketch2link.dual_drive.kinematics import validate_path
from sketch2link.normalization import normalize_curve
from sketch2link.data import shape_split
from sketch2link.metrics import invariant_descriptor


def test_teacher_candidates_are_physically_valid():
    rng = np.random.default_rng(99)
    curves = [
        normalize_curve(random_shape(rng, family))[0] for family in FAMILIES for _ in range(3)
    ]
    geometry, mask = teacher_batch(curves)
    assert mask.mean() > 0.8
    for q, g, valid in zip(curves, geometry, mask):
        if valid:
            local = local_target(g, q)
            dense = np.stack(
                [local * (1 - t) + np.roll(local, -1, axis=0) * t for t in np.arange(8) / 8], axis=1
            ).reshape(-1, 2)
            result = validate_path(lengths_normalized(g), np.r_[dense, dense[:1]])
            assert result["valid"], result
