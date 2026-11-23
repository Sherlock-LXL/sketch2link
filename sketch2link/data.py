"""可复现仿真数据集，留出集在形状空间保持间隔。"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .kinematics import sample_parameters, forward, validate
from .normalization import normalize_curve, TrajectoryError
from .metrics import invariant_descriptor, shape_error

SEED = 20261123
SPLIT_BASE, SPLIT_WIDTH, SPLIT_GUARD = 0.69, 0.025, 0.005


def shape_split(descriptor):
    """谱系数对对齐后的 RMS 曲线距离满足 1-Lipschitz。

    不同集合在此标量上间隔至少 .010；同集合相邻频带无需间隔。
    富含圆形的端部频带归入训练集。
    """
    x = float(descriptor[0])
    band = int(np.floor((x - SPLIT_BASE) / SPLIT_WIDTH))
    assignment = lambda k: 1 if k % 5 == 3 else 2 if k % 5 == 4 else 0
    part = assignment(band)
    left, right = SPLIT_BASE + band * SPLIT_WIDTH, SPLIT_BASE + (band + 1) * SPLIT_WIDTH
    if assignment(band - 1) != part and x - left < SPLIT_GUARD:
        return -1
    if assignment(band + 1) != part and right - x < SPLIT_GUARD:
        return -1
    return part


def generate(count, output, seed=SEED, raw_points=256):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    rows, curves, raw, transforms, ambiguity, partitions, descriptors = [], [], [], [], [], [], []
    group_ids, seen, collisions = [], {}, []
    stats = {
        "seed": seed,
        "requested": count,
        "attempted": 0,
        "physics_valid": 0,
        "shape_guard_discarded": 0,
        "similarity_discarded": 0,
        "failure_reasons": {},
    }
    while len(rows) < count and stats["attempted"] < count * 12:
        batch = sample_parameters(rng, min(2000, count * 12 - stats["attempted"]))
        paths = forward(batch, np.arange(raw_points) * 2 * np.pi / raw_points)["P"]
        for p, path in zip(batch, paths):
            stats["attempted"] += 1
            validity = validate(p)
            if not validity.valid:
                code = validity.code
                stats["failure_reasons"][code] = stats["failure_reasons"].get(code, 0) + 1
                continue
            stats["physics_valid"] += 1
            try:
                canonical, meta = normalize_curve(path)
            except TrajectoryError:
                stats["failure_reasons"]["NORMALIZATION"] = (
                    stats["failure_reasons"].get("NORMALIZATION", 0) + 1
                )
                continue
            desc = invariant_descriptor(canonical)
            partition = shape_split(desc)
            if partition < 0:
                stats["shape_guard_discarded"] += 1
                continue
            # 同一细谱单元按保守规则去重，包含手性不同的样本。
            key = tuple(np.round(desc / 0.001).astype(int))
            if key in seen:
                stats["similarity_discarded"] += 1
                if len(collisions) < 100:
                    idx = seen[key]
                    collisions.append(
                        {
                            "parameter_l2": float(np.linalg.norm(p - rows[idx])),
                            "trajectory_rmse": shape_error(canonical, curves[idx]),
                        }
                    )
                continue
            seen[key] = len(rows)
            rows.append(p)
            curves.append(canonical)
            raw.append(path)
            transforms.append(
                [
                    *meta.center,
                    meta.scale,
                    meta.angle,
                    meta.start_vertex,
                    int(meta.reversed),
                    meta.pca_anisotropy,
                ]
            )
            ambiguity.append({"none": 0, "twofold": 1, "continuous": 2}[meta.rotation_ambiguity])
            partitions.append(partition)
            descriptors.append(desc)
            group_ids.append(len(rows) - 1)
            if len(rows) >= count:
                break
        print(
            json.dumps(
                {
                    "accepted": len(rows),
                    "attempted": stats["attempted"],
                    "elapsed_s": round(time.perf_counter() - start, 2),
                }
            ),
            flush=True,
        )
    if len(rows) < count:
        raise RuntimeError("candidate budget exhausted; request fewer samples or examine coverage")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    params = np.asarray(rows, dtype=np.float32)
    splits = np.asarray(partitions, dtype=np.uint8)
    desc = np.asarray(descriptors, dtype=np.float32)
    np.savez_compressed(
        output,
        parameters=params,
        curves=np.asarray(curves, dtype=np.float32),
        raw_curves=np.asarray(raw, dtype=np.float32),
        normalization=np.asarray(transforms, dtype=np.float64),
        rotation_ambiguity=np.asarray(ambiguity, dtype=np.uint8),
        branch=np.ones(count, dtype=np.int8),
        valid=np.ones(count, dtype=bool),
        split=splits,
        descriptors=desc,
        group_id=np.asarray(group_ids, dtype=np.int64),
        seed=np.array(seed),
        schema_version=np.array("1.0"),
    )
    counts = {
        name: int(np.sum(splits == i)) for i, name in enumerate(("train", "validation", "test"))
    }
    if min(counts.values()) < 10:
        raise RuntimeError("split has too few samples")
    # 跨数据划分轨迹距离的精确标量下界。
    gaps = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        tree = cKDTree(desc[splits == i, :1])
        nearest = tree.query(desc[splits == j, :1])[0]
        gaps[f"{i}-{j}"] = float(nearest.min())
        assert nearest.min() >= 2 * SPLIT_GUARD - 1e-6
    nearest = cKDTree(desc).query(desc, k=2)[0][:, 1]
    stats.update(
        accepted=count,
        splits=counts,
        elapsed_s=time.perf_counter() - start,
        physics_valid_rate=stats["physics_valid"] / stats["attempted"],
        retained_rate=count / stats["attempted"],
        parameter_names=["a", "b", "c", "u", "v"],
        parameter_min=params.min(axis=0).tolist(),
        parameter_max=params.max(axis=0).tolist(),
        parameter_mean=params.mean(axis=0).tolist(),
        parameter_std=params.std(axis=0).tolist(),
        descriptor_nn_quantiles=np.quantile(nearest, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        descriptor_scalar_range=[float(desc[:, 0].min()), float(desc[:, 0].max())],
        cross_split_rmse_lower_bounds=gaps,
        collision_examples=collisions,
        normalization_columns=[
            "center_x",
            "center_y",
            "rms_scale",
            "angle_rad",
            "start_vertex",
            "reversed",
            "pca_anisotropy",
        ],
        branch_policy="fixed +1; -1 supported by simulator but not trained",
        raw_curve_samples=raw_points,
        dedup_cell_width=0.001,
        split_method={
            "base": SPLIT_BASE,
            "band_width": SPLIT_WIDTH,
            "boundary_guard": SPLIT_GUARD,
            "band_mod_5": "0,1,2 train; 3 validation; 4 test",
        },
        note="Shape holdout, not random parameter split; gap lower bound applies to ordered discrete RMS metric.",
    )
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def plot_coverage(dataset, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(dataset)
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for i, name in enumerate(("a", "b", "c", "u", "v")):
        axs.flat[i].hist(d["parameters"][:, i], bins=40, color="#2563eb")
        axs.flat[i].set_title(name)
    for i, name in enumerate(("train", "validation", "test")):
        axs.flat[5].hist(d["descriptors"][d["split"] == i, 0], bins=70, alpha=0.6, label=name)
    axs.flat[5].set_title("Shape coefficient and guarded splits")
    axs.flat[5].legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=50000)
    parser.add_argument("--output", default="data/fourbar_50000.npz")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(generate(args.count, args.output, args.seed), indent=2), flush=True)
