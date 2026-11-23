import numpy as np
from sketch2link.data import generate, shape_split
from sketch2link.metrics import invariant_descriptor, shape_error
from sketch2link.normalization import normalize_curve, Normalization


def test_small_reproducible_dataset(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    stats = generate(120, a, seed=567)
    generate(120, b, seed=567)
    da, db = np.load(a), np.load(b)
    for key in da.files:
        np.testing.assert_array_equal(da[key], db[key])
    assert all(x > 10 for x in stats["splits"].values())
    assert min(stats["cross_split_rmse_lower_bounds"].values()) >= 0.01 - 1e-6
    assert da["valid"].all()
    assert len(np.unique(da["group_id"])) == 120
    for i in range(5):
        q, _ = normalize_curve(da["raw_curves"][i].astype(float))
        assert shape_error(q, da["curves"][i]) < 1e-6


def test_descriptor_is_lower_bound():
    from sketch2link.kinematics import sample_parameters, simulate

    params = sample_parameters(np.random.default_rng(8), 30)
    curves = [normalize_curve(simulate(p))[0] for p in params]
    for a, b in zip(curves, curves[1:]):
        bound = np.linalg.norm(invariant_descriptor(a) - invariant_descriptor(b))
        assert bound <= shape_error(a, b) + 1e-8


def test_guard_rejects_cross_set_boundaries():
    assert shape_split(np.r_[0.69 + 0.025 * 4 + 0.001, np.zeros(23)]) == -1
