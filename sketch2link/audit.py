"""独立数值验证：等变性、密集正向校验与来源记录。"""

import json
from pathlib import Path
import numpy as np
import torch
from .normalization import normalize_curve, rotation, resample_closed
from .metrics import align_curves, unit_curve, shape_error
from .kinematics import simulate, validate


def audit(root=Path(".")):
    root = Path(root)
    t = np.arange(512) * 2 * np.pi / 512
    shapes = {
        "ellipse": np.c_[2 * np.cos(t), 0.7 * np.sin(t)],
        "circle": np.c_[np.cos(t), np.sin(t)],
        "near_circle": np.c_[1.002 * np.cos(t), np.sin(t)],
        "asymmetric": np.c_[
            np.cos(t) + 0.28 * np.cos(2 * t) + 0.08 * np.sin(3 * t),
            0.65 * np.sin(t) + 0.15 * np.sin(2 * t),
        ],
    }
    normalization = {}
    for name, points in shapes.items():
        q, meta = normalize_curve(points)
        results = []
        for angle, scale, shift, start, reverse in [
            (0.73, 3.7, [10, -4], 0, False),
            (0, 0.2, [-7, 12], 117, False),
            (1.92, 5, [3, 8], 253, True),
        ]:
            raw = np.roll(points, start, axis=0)
            if reverse:
                raw = raw[::-1]
            raw = raw @ rotation(angle).T * scale + shift
            normalized, metadata = normalize_curve(raw)
            error = shape_error(normalized, q)
            roundtrip = float(np.max(np.abs(metadata.restore(metadata.normalize(raw)) - raw)))
            tolerance = 0.004 if name in ("circle", "near_circle") else 2e-8
            assert error < tolerance and roundtrip < 1e-10
            results.append(
                {
                    "rotation_rad": angle,
                    "scale_factor": scale,
                    "roll": start,
                    "reverse": reverse,
                    "shape_rmse": error,
                    "tolerance": tolerance,
                    "spatial_roundtrip_max_abs": roundtrip,
                    "array_max_difference": float(np.max(np.abs(normalized - q))),
                }
            )
        normalization[name] = {"rotation_ambiguity": meta.rotation_ambiguity, "cases": results}
    p1, p2 = [0.2, 1.1, 1.2, 0, 0], [0.6, 1.4, 1.4, 0, 0]
    assert validate(p1).valid and validate(p2).valid
    degeneracy_example = {
        "parameters_1": p1,
        "parameters_2": p2,
        "parameter_l2": float(np.linalg.norm(np.array(p1) - p2)),
        "shape_rmse": shape_error(
            normalize_curve(simulate(p1))[0], normalize_curve(simulate(p2))[0], fractional=True
        ),
        "reason": "u=v=0 traces B, so coupler/output link parameters cannot be identified from a normalized circle",
    }
    with np.load(root / "results/test_predictions.npz") as d:
        ids = d["refined_test_ids"]
        predictions = d["refined_parameters"]
        target_parameters = d["true_parameters"][np.searchsorted(d["test_ids"], ids)]
    dense_errors, validity = [], []
    for truth, pred in zip(target_parameters, predictions):
        truth_dense = unit_curve(resample_closed(simulate(truth, n=2048, checked=False), 256))
        pred_dense = unit_curve(resample_closed(simulate(pred, n=2048, checked=False), 256))
        dense_errors.append(align_curves(pred_dense, truth_dense, fractional=True)[1])
        validity.append(validate(pred, samples=4001))
    dense = np.asarray(dense_errors)
    assert all(v.valid for v in validity)
    checkpoint = torch.load(root / "checkpoints/mlp_v1.pt", map_location="cpu", weights_only=True)
    from .train import file_sha256

    assert checkpoint["config"]["dataset_sha256"] == file_sha256(root / "data/fourbar_50000.npz")
    bank = np.load(root / "checkpoints/train_bank.npz")
    dataset = np.load(root / "data/fourbar_50000.npz")
    assert np.all(dataset["split"][bank["source_ids"]] == 0)
    assert not np.intersect1d(ids, bank["source_ids"]).size
    result = {
        "normalization": normalization,
        "nonunique_inverse_example": degeneracy_example,
        "dense_simulation_audit": {
            "n": len(ids),
            "theta_samples_per_cycle": 2048,
            "arc_samples_for_metric": 256,
            "validation_theta_samples": 4001,
            "physical_valid_rate": 1.0,
            "trajectory_rmse_mean": float(dense.mean()),
            "trajectory_rmse_median": float(np.median(dense)),
            "trajectory_rmse_p95": float(np.quantile(dense, 0.95)),
            "trajectory_rmse_max": float(dense.max()),
            "success_at_0.05": float(np.mean(dense <= 0.05)),
            "minimum_closure_margin": float(min(v.min_closure_margin for v in validity)),
            "minimum_transmission_sine": float(min(v.min_transmission_sine for v in validity)),
            "maximum_link_residual": float(max(v.max_link_residual for v in validity)),
            "test_ids": ids.tolist(),
        },
        "provenance": {
            "checkpoint_epoch": checkpoint["epoch"],
            "checkpoint_sha256": file_sha256(root / "checkpoints/mlp_v1.pt"),
            "dataset_sha256": checkpoint["config"]["dataset_sha256"],
            "bank_is_train_only": True,
            "test_ids_in_bank": 0,
        },
    }
    (root / "results/numerical_audit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "normalization"}, indent=2))
    return result


if __name__ == "__main__":
    audit()
