"""物理、ML 与 Classic 的配对留出实验，包含真实手绘与 CAD 文件。"""

import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.spatial import cKDTree
from ..normalization import normalize_curve, rotation
from ..metrics import invariant_descriptor
from ..inference import Predictor
from ..web_geometry import choose_visible_solution
from ..service import screen_matrix, states
from ..kinematics import PARAMETER_NAMES
from .inference import DualPredictor
from .control import contour_metrics, evaluate_control
from .design import local_target, lengths_normalized, geometry_loss, LOWER, UPPER
from .kinematics import validate_path, forward, workspace
from .data import FAMILIES, SEED
from ..train import file_sha256


def dump(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def summary(rows):
    good = [r for r in rows if r.get("valid")]
    error = [r["trajectory_rmse"] for r in good]
    elapsed = [r["elapsed_ms"] for r in rows]
    return {
        "count": len(rows),
        "kinematic_validity_rate": len(good) / len(rows),
        "mean_rms": float(np.mean(error)) if error else None,
        "mean_max_deviation": float(np.mean([r["max_local_deviation"] for r in good]))
        if good
        else None,
        "success_rms_001_max_003": sum(
            r.get("trajectory_rmse", 9) <= 0.01 and r.get("max_local_deviation", 9) <= 0.03
            for r in rows
        )
        / len(rows),
        "success_rms_005": sum(r.get("trajectory_rmse", 9) <= 0.05 for r in rows) / len(rows),
        "mean_elapsed_ms": float(np.mean(elapsed)),
        "p95_elapsed_ms": float(np.percentile(elapsed, 95)),
        "mean_optimizer_nfev": float(np.mean([r.get("optimizer_nfev", 0) for r in rows])),
        "fourier_fraction": sum(r.get("representation") == "fourier" for r in rows) / len(rows),
        "fallback_fraction": sum(r.get("used_fallback", False) for r in rows) / len(rows),
    }


def classic_predict(model, raw):
    start = time.perf_counter()
    result = model.predict(raw * [1.0, -1.0])
    if result["mechanism"] is None:
        return {"valid": False, "elapsed_ms": 1000 * (time.perf_counter() - start)}, None
    result, _ = choose_visible_solution(model, result)
    m = result["mechanism"]
    p = [m["parameters"][key] for key in PARAMETER_NAMES]
    frames = states(
        p, m["assembly_branch"], screen_matrix(result["placement"]), np.linspace(0, 2 * np.pi, 2049)
    )
    actual = np.array([f["screen"]["P"] for f in frames])
    _, meta = normalize_curve(raw * [1.0, -1.0])
    metrics = contour_metrics(
        meta.normalize(actual * [1.0, -1.0]), meta.normalize(raw * [1.0, -1.0])
    )
    return {
        **metrics,
        "valid": m["validation"]["valid"],
        "v1_ordered_rms": result["fit"]["trajectory_rmse"],
        "elapsed_ms": 1000 * (time.perf_counter() - start),
        "optimizer_nfev": sum(r["nfev"] for r in result["fit"]["optimization_attempts"]),
    }, actual


def dual_metrics(packet):
    pred = packet["prediction"]
    if pred["mechanism"] is None:
        return {
            "valid": False,
            "elapsed_ms": packet.get("web_elapsed_ms", 0),
            "failure": pred["message"],
        }
    return {
        **pred["fit"],
        "valid": pred["mechanism"]["validation"]["valid"],
        "elapsed_ms": packet["web_elapsed_ms"],
        **pred["optimization"],
        "representation": packet["control"]["representation"],
        "order": packet["control"].get("order"),
        "duration_s": packet["control"]["duration_s"],
        "compact_experiments": packet["compact_experiments"],
    }


def export_mechanical(packet, directory):
    directory.mkdir(parents=True, exist_ok=True)
    dump(directory / "prediction.json", packet)
    dump(directory / "cad_handoff.json", packet["cad"])
    m = packet["motor_data"]
    with (directory / "motor_control.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time_s",
                "theta1_rad",
                "theta2_rad",
                "omega1_rad_s",
                "omega2_rad_s",
                "alpha1_rad_s2",
                "alpha2_rad_s2",
            ]
        )
        for row in zip(m["time_s"], m["theta_rad"], m["omega_rad_s"], m["alpha_rad_s2"]):
            writer.writerow([row[0], *row[1], *row[2], *row[3]])
    return directory


def run(count=128, output="results/dual_drive"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = np.load("data/dual_drive/train_100000.npz")
    curves, geometry, parts = data["curves"], data["geometry"], data["split"]
    raw_curves, descriptors, families = data["raw_curves"], data["descriptors"], data["family"]
    dual, classic = DualPredictor(), Predictor()
    assert file_sha256("data/dual_drive/train_100000.npz") == dual.config["dataset_sha256"]
    test = np.flatnonzero(parts == 2)
    with torch.no_grad():
        pred = torch.cat([dual.model(x) for x in torch.tensor(curves[test]).split(2048)]).numpy()
    width = UPPER - LOWER
    baseline_valid, losses = [], []
    for q, g in zip(curves[test], pred):
        local = local_target(g, q)
        baseline_valid.append(
            validate_path(lengths_normalized(g), np.r_[local, local[:1]])["valid"]
        )
        losses.append(geometry_loss(g, q))
    full = {
        "count": len(test),
        "scaled_geometry_mse": float(np.mean(((pred - geometry[test]) / width) ** 2)),
        "geometry_mse": float(np.mean((pred - geometry[test]) ** 2)),
        "raw_mlp_64point_kinematic_validity_rate": float(np.mean(baseline_valid)),
        "mean_geometry_objective": float(np.mean(losses)),
        "interpretation": "geometry only; no motor learning or optimizer success credited to the MLP",
    }
    dump(output / "mlp_full_test.json", full)
    tree = cKDTree(descriptors[parts == 0])
    classic_tree = classic.tree
    candidate = json.loads(Path("examples/quickdraw_candidates.json").read_text())
    human = []
    for category in ("star", "flower", "butterfly", "circle"):
        selected = 0
        for record in candidate["records"]:
            if record["category"] != category or selected == 4:
                continue
            points = np.array(record["points_screen"])
            desc = invariant_descriptor(normalize_curve(points * [1, -1])[0])
            gap = float(tree.query(desc)[0])
            v1_gap = float(classic_tree.query(desc)[0])
            if min(gap, v1_gap) <= 0.01:
                continue
            human.append(
                {
                    **record,
                    "dual_train_shape_rms_lower_bound": gap,
                    "classic_bank_shape_rms_lower_bound": v1_gap,
                }
            )
            selected += 1
    assert len(human) >= 12
    dump(
        "examples/hand_drawn_test.json",
        {
            **{k: v for k, v in candidate.items() if k != "records"},
            "records": human,
            "exclusion": "nearest invariant-spectrum distance > .01 to both training banks",
        },
    )
    rng = np.random.default_rng(SEED)
    ids = rng.choice(test, min(count, len(test)), replace=False)
    items = []
    for index in ids:
        raw = raw_curves[index]
        radius = np.sqrt(np.mean(np.sum((raw - raw.mean(0)) ** 2, axis=1)))
        items.append(
            {
                "id": int(index),
                "kind": "held_out_synthetic",
                "family": FAMILIES[families[index]],
                "raw": (raw - raw.mean(0)) / radius * 100 + [500, 450],
            }
        )
    for record in human:
        raw = np.array(record["points_screen"])
        radius = np.sqrt(np.mean(np.sum((raw - raw.mean(0)) ** 2, axis=1)))
        items.append(
            {
                "id": record["key_id"],
                "kind": "actual_human",
                "family": record["category"],
                "raw": (raw - raw.mean(0)) / radius * 100 + [500, 450],
            }
        )
    records, plots = [], []
    for i, item in enumerate(items):
        raw = item["raw"]
        start = time.perf_counter()
        v1, v1_actual = classic_predict(classic, raw)
        no_ml = dual.predict(raw, use_ml=False, frame_count=65)
        ml = dual.predict(raw, use_ml=True, frame_count=65)
        spline = dual.predict(raw, use_ml=True, force_spline=True, frame_count=65)
        record = {k: v for k, v in item.items() if k != "raw"}
        record.update(
            classic=v1,
            dual_kinematics=dual_metrics(no_ml),
            dual_ml_compact=dual_metrics(ml),
            dual_ml_spline=dual_metrics(spline),
        )
        records.append(record)
        if (
            item["kind"] == "actual_human"
            and item["family"] in ("star", "flower", "butterfly")
            and sum(p["family"] == item["family"] for p in plots) < 2
        ):
            dense = dual.predict(raw, frame_count=721)
            export_mechanical(dense, output / "cad" / str(item["id"]))
            plots.append(
                {
                    "raw": raw,
                    "classic": v1_actual,
                    "dual": np.array([f["screen"]["P"] for f in dense["simulation"]["frames"]]),
                    "family": item["family"],
                    "id": item["id"],
                }
            )
        dump(output / "paired_records.json", records)
        print(
            json.dumps(
                {
                    "completed": i + 1,
                    "total": len(items),
                    "kind": item["kind"],
                    "time_s": time.perf_counter() - start,
                    "ml_rms": record["dual_ml_compact"].get("trajectory_rmse"),
                    "no_ml_ms": record["dual_kinematics"]["elapsed_ms"],
                    "ml_ms": record["dual_ml_compact"]["elapsed_ms"],
                }
            ),
            flush=True,
        )
    result = {
        "seed": SEED,
        "cpu_threads": 4,
        "full_mlp": full,
        "dataset_sha256": dual.config["dataset_sha256"],
        "metric": "same actual-placement symmetric point-to-polyline RMS/max divided by target RMS radius",
        "no_post_fit_alignment": True,
        "human_count": len(human),
        "human_source": candidate["source"],
        "human_license": candidate["license"],
        "dense_control_validation_samples": "4097 + all path knots",
        "all": {},
        "held_out_synthetic": {},
        "actual_human": {},
    }
    for key in ("classic", "dual_kinematics", "dual_ml_compact", "dual_ml_spline"):
        for subset in ("all", "held_out_synthetic", "actual_human"):
            result[subset][key] = summary(
                [r[key] for r in records if subset == "all" or r["kind"] == subset]
            )
    dump(output / "metrics.json", result)
    draw_plots(plots, output, dual)
    return result


def draw_plots(plots, output, dual):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(plots) // 2, 2, figsize=(12, 4 * len(plots) // 2), constrained_layout=True
    )
    for ax, sample in zip(np.atleast_1d(axes).ravel(), plots):
        for key, color, label in [
            ("raw", "#3978ec", "Human target"),
            ("classic", "#97a7bd", "Classic"),
            ("dual", "#ed8a37", "DualDrive actual FK"),
        ]:
            p = sample[key]
            if p is not None:
                p = np.r_[p, p[:1]]
                ax.plot(p[:, 0], p[:, 1], color=color, label=label, lw=1.5)
        ax.set_title(sample["family"] + " / " + str(sample["id"]))
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.savefig(output / "human_trajectory_comparisons.png", dpi=160)
    plt.close(fig)
    packet = json.loads(next((output / "cad").glob("*/prediction.json")).read_text())
    lengths = [
        packet["geometry"]["parameters"][name]
        for name in ("left_proximal", "left_distal", "right_proximal", "right_distal")
    ]
    state = forward(
        lengths,
        evaluate_control(packet["control"], np.linspace(0, 1, 2049)),
        packet["geometry"]["assembly_branch"],
    )
    lo, hi = state["P"].min(0) - 0.5, state["P"].max(0) + 0.5
    ws = workspace(
        lengths,
        xlim=(min(-1.0, lo[0]), max(2.0, hi[0])),
        ylim=(min(-0.5, lo[1]), hi[1] + 0.5),
        resolution=180,
    )
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    ax.pcolormesh(
        ws["x"],
        ws["y"],
        ws["reachable"].astype(int) + ws["non_singular"].astype(int),
        shading="auto",
        cmap="Blues",
        alpha=0.55,
    )
    ax.plot(state["P"][:, 0], state["P"][:, 1], color="#ed8a37")
    first = [state[k][0] for k in ("A", "B", "P", "C", "D", "A")]
    ax.plot(np.array(first)[:, 0], np.array(first)[:, 1], "o-", color="#41516a")
    ax.set_aspect("equal")
    ax.set(
        title="Five-bar kinematic workspace and initial assembly", xlabel="x / AD", ylabel="y / AD"
    )
    fig.savefig(output / "workspace.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--output", default="results/dual_drive")
    args = parser.parse_args()
    print(json.dumps(run(args.count, args.output), indent=2), flush=True)
