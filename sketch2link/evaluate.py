"""完整基线测试与固定种子的配对优化审计，包含分布外失败。"""

import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from .data import SEED
from .inference import Predictor, path_from_parameters
from .kinematics import simulate, validate, PARAMETER_NAMES
from .normalization import normalize_curve
from .metrics import align_curves
from .visualize import comparison_panel, mechanism_animation


def summarize(errors, valid, predicted, truth):
    finite = np.asarray(errors)[np.asarray(valid, dtype=bool)]
    difference = np.asarray(predicted) - truth
    n = len(errors)
    success = int(np.sum((np.asarray(errors) <= 0.05) & valid))
    fraction = success / n
    z = 1.96
    denom = 1 + z * z / n
    center = (fraction + z * z / (2 * n)) / denom
    half = z * np.sqrt(fraction * (1 - fraction) / n + z * z / (4 * n * n)) / denom
    return {
        "n": n,
        "trajectory_rmse_mean": float(finite.mean()),
        "trajectory_rmse_median": float(np.median(finite)),
        "trajectory_rmse_p90": float(np.quantile(finite, 0.9)),
        "trajectory_rmse_p95": float(np.quantile(finite, 0.95)),
        "physical_valid_rate": float(np.mean(valid)),
        "success_at_0.05": fraction,
        "success_at_0.05_wilson95": [center - half, center + half],
        "success_at_0.02": float(np.mean((np.asarray(errors) <= 0.02) & valid)),
        "success_at_0.10": float(np.mean((np.asarray(errors) <= 0.10) & valid)),
        "parameter_mse": float(np.mean(difference**2)),
        "parameter_mae": dict(zip(PARAMETER_NAMES, np.mean(np.abs(difference), axis=0).tolist())),
        "parameter_rmse": dict(
            zip(PARAMETER_NAMES, np.sqrt(np.mean(difference**2, axis=0)).tolist())
        ),
    }


def evaluate(dataset, checkpoint, bank, output, refinement_count=256, seed=SEED, max_nfev=80):
    start = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with np.load(dataset) as d:
        ids = np.flatnonzero(d["split"] == 2)
        targets, truth = d["curves"][ids], d["parameters"][ids]
        test_raw = d["raw_curves"][ids]
        train_ids = np.flatnonzero(d["split"] == 0)
        group_id = d["group_id"]
    predictor = Predictor(checkpoint, bank)
    assert np.array_equal(predictor.bank["source_ids"], train_ids)
    assert not np.intersect1d(group_id[ids], predictor.bank["group_ids"]).size
    with torch.no_grad():
        predictions = predictor.model(torch.tensor(targets.reshape(-1, 128))).numpy()
    errors, valid, simulation_ms = [], [], []
    for i, (p, target) in enumerate(zip(predictions, targets)):
        tick = time.perf_counter()
        v = validate(p).valid
        error = (
            align_curves(path_from_parameters(p), target, fractional=True)[1] if v else float("inf")
        )
        errors.append(error)
        valid.append(v)
        simulation_ms.append(1000 * (time.perf_counter() - tick))
        if (i + 1) % 1000 == 0:
            print(
                json.dumps({"stage": "baseline", "completed": i + 1, "total": len(ids)}), flush=True
            )
    errors, valid = np.asarray(errors), np.asarray(valid)
    baseline = summarize(errors, valid, predictions, truth)
    # 测量模型预热后的单轨迹延迟，不含批处理与启动。
    for _ in range(10):
        predictor.baseline(targets[0])
    times = []
    for i in range(200):
        tick = time.perf_counter()
        predictor.baseline(targets[i % len(targets)])
        times.append(1000 * (time.perf_counter() - tick))
    baseline["mlp_only_latency_ms_p50"] = float(np.median(times))
    baseline["mlp_only_latency_ms_p95"] = float(np.quantile(times, 0.95))
    baseline["forward_validation_and_alignment_ms_p50"] = float(np.median(simulation_ms))
    rng = np.random.default_rng(seed)
    subset = np.sort(rng.choice(len(ids), min(refinement_count, len(ids)), replace=False))
    refined_parameters, refined_errors, refined_valid, refined_ms, candidate_errors, attempts = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for k, index in enumerate(subset):
        result = predictor.fit_normalized(targets[index], max_nfev=max_nfev)
        refined_parameters.append(result["parameters"])
        refined_errors.append(result["error"])
        refined_valid.append(validate(result["parameters"]).valid)
        refined_ms.append(result["elapsed_ms"])
        candidate_errors.append(result["best_candidate_before_optimization"])
        attempts.append(
            {
                "test_id": int(ids[index]),
                "selected_source": result["selected_source"],
                "baseline_rmse": result["baseline_error"],
                "final_rmse": result["error"],
                "attempts": result["optimization_attempts"],
            }
        )
        if (k + 1) % 32 == 0:
            print(
                json.dumps(
                    {
                        "stage": "refinement",
                        "completed": k + 1,
                        "total": len(subset),
                        "mean_error_so_far": float(np.mean(refined_errors)),
                        "elapsed_s": time.perf_counter() - start,
                    }
                ),
                flush=True,
            )
    refined_parameters, refined_errors = np.asarray(refined_parameters), np.asarray(refined_errors)
    refined_valid = np.asarray(refined_valid)
    refined = summarize(refined_errors, refined_valid, refined_parameters, truth[subset])
    refined["latency_ms_p50"] = float(np.median(refined_ms))
    refined["latency_ms_p95"] = float(np.quantile(refined_ms, 0.95))
    paired = summarize(errors[subset], valid[subset], predictions[subset], truth[subset])
    # 保存测试基线与固定种子的优化结果，供独立核验。
    np.savez_compressed(
        output / "test_predictions.npz",
        test_ids=ids,
        target_curves=targets,
        true_parameters=truth,
        baseline_parameters=predictions,
        baseline_errors=errors,
        baseline_valid=valid,
        refined_test_ids=ids[subset],
        refined_parameters=refined_parameters,
        refined_errors=refined_errors,
        refined_valid=refined_valid,
    )
    (output / "optimization_audit.json").write_text(
        json.dumps(attempts, indent=2), encoding="utf-8"
    )
    percentile_ids = [
        int(np.argmin(np.abs(refined_errors - np.quantile(refined_errors, q))))
        for q in (0.05, 0.35, 0.65, 0.85, 1)
    ]
    selected = list(dict.fromkeys(percentile_ids))
    comparison_panel(
        targets[subset[selected]],
        [path_from_parameters(p) for p in refined_parameters[selected]],
        refined_parameters[selected],
        refined_errors[selected],
        output / "trajectory_comparisons.png",
        titles=[f"Held-out shape {ids[subset[j]]}" for j in selected],
    )
    worst = np.argsort(errors)[-4:][::-1]
    comparison_panel(
        targets[worst],
        [path_from_parameters(p) for p in predictions[worst]],
        predictions[worst],
        errors[worst],
        output / "baseline_failures.png",
        titles=[f"MLP failure {ids[j]}" for j in worst],
    )
    mechanism_animation(refined_parameters[selected[0]], output / "predicted_mechanism.gif")
    # 使用真实留出笔画，以毫米平移旋转后导出 CAD。
    from .normalization import rotation

    example_points = test_raw[subset[selected[0]]] @ rotation(0.6).T * 80 + [160, 100]
    example_input = {
        "schema_version": "1.0",
        "unit": "mm",
        "closed": True,
        "points": example_points.tolist(),
    }
    examples = Path("examples")
    examples.mkdir(exist_ok=True)
    (examples / "target_trajectory.json").write_text(
        json.dumps(example_input, indent=2), encoding="utf-8"
    )
    handoff = predictor.predict(example_points, "mm", max_nfev=max_nfev)
    (output / "prediction_example.json").write_text(
        json.dumps(handoff, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    t = np.arange(512) * 2 * np.pi / 512
    ood_curves = {
        "five_lobe_star": np.c_[
            (1 + 0.35 * np.cos(5 * t)) * np.cos(t), (1 + 0.35 * np.cos(5 * t)) * np.sin(t)
        ],
        "square": np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float),
        "triangle": np.array([[1, 0], [-0.5, 0.866], [-0.5, -0.866]], dtype=float),
        "degenerate_line": np.c_[np.linspace(-1, 1, 64), np.zeros(64)],
    }
    ood_results, ood_targets, ood_sims, ood_params, ood_errors, ood_names = {}, [], [], [], [], []
    for name, curve in ood_curves.items():
        result = predictor.predict(curve, max_nfev=max_nfev)
        ood_results[name] = result
        if result["fit"]:
            ood_targets.append(np.asarray(result["fit"]["normalized_target"]))
            ood_sims.append(np.asarray(result["fit"]["normalized_simulation_aligned"]))
            ood_params.append(list(result["mechanism"]["parameters"].values()))
            ood_errors.append(result["fit"]["trajectory_rmse"])
            ood_names.append(f"{name}: {result['status']}")
    (output / "out_of_family_results.json").write_text(
        json.dumps(ood_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comparison_panel(
        ood_targets, ood_sims, ood_params, ood_errors, output / "out_of_family.png", ood_names
    )
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axs[0].hist(errors, bins=50, alpha=0.65, label=f"MLP all {len(ids)}")
    axs[0].hist(refined_errors, bins=30, alpha=0.65, label=f"Refined {len(subset)}")
    axs[0].axvline(0.05, color="r", ls="--", label="Success threshold")
    axs[0].set(xlabel="Trajectory RMS error", ylabel="Count")
    axs[0].legend(fontsize=8)
    axs[1].scatter(errors[subset], refined_errors, s=10, alpha=0.5)
    axs[1].plot([0, 0.4], [0, 0.4], "k--")
    axs[1].set(
        xlabel="Paired MLP error",
        ylabel="Refined error",
        ylim=(0, max(0.01, refined_errors.max() * 1.1)),
    )
    fig.savefig(output / "error_distribution.png", dpi=160)
    plt.close(fig)
    metrics = {
        "seed": seed,
        "test_split": "guarded unseen shape bands",
        "metric": "64-point RMS Euclidean error relative to target RMS radius; SO(2), Fourier phase, reversal; no reflection",
        "threshold": 0.05,
        "baseline_full_test": baseline,
        "baseline_paired_subset": paired,
        "refined_seeded_test_subset": refined,
        "candidate_before_optimization_rmse_mean_discrete": float(np.mean(candidate_errors)),
        "refinement_sample_test_ids": ids[subset].tolist(),
        "refinement_scope": "MLP + top3 training candidates, 32 descriptor neighbors, max_nfev=80 each",
        "ood": {
            name: {
                "status": r["status"],
                "trajectory_rmse": r["fit"]["trajectory_rmse"] if r["fit"] else None,
            }
            for name, r in ood_results.items()
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": str(torch.__version__),
            "device": "cpu",
            "threads": torch.get_num_threads(),
        },
        "elapsed_s": time.perf_counter() - start,
        "limitations": [
            "Refinement evaluated on seeded subset, not every test trajectory.",
            "Fit score is not a calibrated probability.",
            "Kinematic validity does not certify collisions, force, strength or fabrication feasibility.",
            "Training branch is +1 only; smooth branch -1 is supported by simulator.",
        ],
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fourbar_50000.npz")
    parser.add_argument("--checkpoint", default="checkpoints/mlp_v1.pt")
    parser.add_argument("--bank", default="checkpoints/train_bank.npz")
    parser.add_argument("--output", default="results")
    parser.add_argument("--refinement-count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-nfev", type=int, default=80)
    args = parser.parse_args()
    evaluate(
        args.data,
        args.checkpoint,
        args.bank,
        args.output,
        args.refinement_count,
        args.seed,
        args.max_nfev,
    )
