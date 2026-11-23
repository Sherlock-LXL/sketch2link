"""可复现复杂形状与基于真实 IK 的数值候选监督。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from ..normalization import normalize_curve, TrajectoryError
from ..metrics import invariant_descriptor
from ..data import shape_split
from .design import LOWER, UPPER, local_target, lengths_normalized
from .kinematics import validate_path, inverse

SEED = 20261124
FAMILIES = ("ellipse", "petal", "butterfly", "asymmetric", "complex", "sketch_style")


def random_shape(rng, family, n=256):
    t = np.arange(n) * 2 * np.pi / n
    if family == "ellipse":
        p = np.c_[rng.uniform(0.7, 1.7) * np.cos(t), rng.uniform(0.25, 1.4) * np.sin(t)]
    elif family == "petal":
        k = int(rng.integers(3, 8))
        r = 1 + rng.uniform(0.12, 0.43) * np.cos(k * t + rng.uniform(-np.pi, np.pi))
        p = np.c_[r * np.cos(t), r * np.sin(t) * rng.uniform(0.65, 1.25)]
    elif family == "butterfly":
        p = np.c_[
            np.sin(2 * t) + rng.uniform(-0.25, 0.25) * np.cos(3 * t),
            np.sin(t) * rng.uniform(0.6, 1.4) + rng.uniform(-0.2, 0.2) * np.sin(3 * t),
        ]
    else:
        p = np.c_[np.cos(t), np.sin(t) * rng.uniform(0.4, 1.2)]
        max_k = 4 if family == "asymmetric" else 9
        for k in range(2, max_k):
            coefficients = rng.normal(0, 0.32 / k, (2, 2))
            p += np.c_[np.cos(k * t), np.sin(k * t)] @ coefficients
        if family == "sketch_style":
            for k in range(10, 24):
                p += np.c_[np.cos(k * t), np.sin(k * t)] @ rng.normal(0, 0.08 / k, (2, 2))
    return p


def teacher_batch(curves):
    """向量化数值搜索，每个评分使用实际双臂 IK。"""
    p = np.asarray(curves, float)
    n, count, _ = p.shape
    seeds = [
        (clearance, span, ratio, shift)
        for clearance in (0.8, 1.3, 1.9)
        for span in (0.7, 1.05)
        for ratio in (0.47, 0.53)
        for shift in (-0.12, 0.0, 0.12)
    ]
    g = np.empty((n, len(seeds), 8))
    for j, (clearance, factor, ratio, shift) in enumerate(seeds):
        span = np.clip(np.ptp(p[:, :, 0], axis=1) * factor, 0.6, 3.8)
        cx = np.ptp(p[:, :, 0], axis=1) * shift
        cy = np.maximum(-5.3, p[:, :, 1].min(axis=1) - clearance)
        A, D = np.c_[cx - span / 2, cy], np.c_[cx + span / 2, cy]
        left = np.linalg.norm(p - A[:, None], axis=2).max(1) * 1.18 + 0.15
        right = np.linalg.norm(p - D[:, None], axis=2).max(1) * 1.18 + 0.15
        g[:, j] = np.c_[
            left * ratio,
            left * (1 - ratio),
            right * ratio,
            right * (1 - ratio),
            span,
            cx,
            cy,
            np.zeros(n),
        ]
    g = np.clip(g, LOWER, UPPER)
    P = p[:, None]
    A = np.stack([g[:, :, 5] - g[:, :, 4] / 2, g[:, :, 6]], axis=-1)[:, :, None]
    D = np.stack([g[:, :, 5] + g[:, :, 4] / 2, g[:, :, 6]], axis=-1)[:, :, None]
    joints, serial, reachable, margins, angles = [], [], [], [], []
    for origin, proximal, distal, sign in [
        (A, g[:, :, 0, None], g[:, :, 1, None], 1),
        (D, g[:, :, 2, None], g[:, :, 3, None], -1),
    ]:
        vec = P - origin
        radius = np.linalg.norm(vec, axis=3)
        cosine = (proximal**2 + radius**2 - distal**2) / (2 * proximal * np.maximum(radius, 1e-15))
        theta = np.arctan2(vec[:, :, :, 1], vec[:, :, :, 0]) + sign * np.arccos(
            np.clip(cosine, -1, 1)
        )
        elbow = origin + proximal[..., None] * np.stack([np.cos(theta), np.sin(theta)], axis=-1)
        first, second = (elbow - origin) / proximal[..., None], (P - elbow) / distal[..., None]
        serial.append(np.abs(first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]))
        reachable.append(np.abs(cosine) <= 1)
        margins.append(np.minimum(proximal + distal - radius, radius - np.abs(proximal - distal)))
        joints.append(elbow)
        angles.append(theta)
    left, right = (P - joints[0]) / g[:, :, 1, None, None], (P - joints[1]) / g[:, :, 3, None, None]
    parallel = np.abs(left[..., 0] * right[..., 1] - left[..., 1] * right[..., 0])
    v, w = joints[1] - joints[0], P - joints[0]
    assembly = v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]
    valid = (
        (reachable[0] & reachable[1]).all(2)
        & (np.minimum(*serial).min(2) > 0.18)
        & (parallel.min(2) > 0.18)
        & (np.sign(assembly) == np.sign(assembly[:, :, :1])).all(2)
    )
    theta = np.stack(angles, axis=-1)
    velocity = np.diff(theta, axis=2) * count
    acceleration = np.diff(velocity, axis=2) * count
    score = (
        0.025 * np.sum(g[:, :, :4] ** 2, axis=2)
        + 0.015 * g[:, :, 4] ** 2
        + 0.004 * np.sum(g[:, :, 5:7] ** 2, axis=2)
        + 0.001 * np.mean(velocity**2, axis=(2, 3))
        + 0.0000005 * np.mean(acceleration**2, axis=(2, 3))
    )
    score[~valid] = np.inf
    best = np.argmin(score, axis=1)
    return g[np.arange(n), best], np.isfinite(score[np.arange(n), best])


def generate(count=100000, output="data/dual_drive/train_100000.npz", seed=SEED):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    rows, raw_rows, parameters, transforms, splits, families, ids, descriptors = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    seen = set()
    attempted = 0
    discarded = Counter()
    while len(rows) < count and attempted < count * 8:
        candidates = []
        for _ in range(512):
            family = FAMILIES[int(rng.integers(len(FAMILIES)))]
            raw = random_shape(rng, family)
            attempted += 1
            try:
                q, meta = normalize_curve(raw)
            except TrajectoryError:
                discarded["normalization"] += 1
                continue
            desc = invariant_descriptor(q)
            part = shape_split(desc)
            if part < 0:
                discarded["split_guard"] += 1
                continue
            group = tuple(np.round(desc / 0.001).astype(int))
            if group in seen:
                discarded["near_duplicate"] += 1
                continue
            seen.add(group)
            candidates.append((q, raw, meta, family, part))
        if not candidates:
            continue
        labels, valid = teacher_batch([c[0] for c in candidates])
        for candidate, g, accepted in zip(candidates, labels, valid):
            if not accepted:
                discarded["teacher_invalid"] += 1
                continue
            q, raw, meta, family, part = candidate
            raw_canonical = meta.normalize(raw)
            validity = validate_path(
                lengths_normalized(g),
                np.r_[local_target(g, raw_canonical), local_target(g, raw_canonical[:1])],
            )
            if not validity["valid"]:
                discarded[validity["code"]] += 1
                continue
            rows.append(q)
            raw_rows.append(raw)
            parameters.append(g)
            descriptors.append(invariant_descriptor(q))
            transforms.append([*meta.center, meta.scale, meta.angle])
            splits.append(part)
            families.append(FAMILIES.index(family))
            ids.append(len(rows) - 1)
            if len(rows) == count:
                break
        if len(rows) % 5000 < 512 or len(rows) == count:
            print(
                json.dumps(
                    {
                        "accepted": len(rows),
                        "attempted": attempted,
                        "elapsed_s": time.perf_counter() - start,
                    }
                ),
                flush=True,
            )
    if len(rows) < count:
        raise RuntimeError("insufficient unique valid examples")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits = np.asarray(splits, np.uint8)
    np.savez_compressed(
        path,
        curves=np.asarray(rows, np.float32),
        raw_curves=np.asarray(raw_rows, np.float32),
        geometry=np.asarray(parameters, np.float32),
        normalization=np.asarray(transforms),
        descriptors=np.asarray(descriptors, np.float32),
        split=splits,
        family=np.asarray(families, np.uint8),
        group_id=np.asarray(ids),
        valid=np.ones(count, bool),
        seed=np.array(seed),
    )
    stats = {
        "seed": seed,
        "accepted": count,
        "attempted": attempted,
        "retention_rate": count / attempted,
        "discarded": dict(discarded),
        "elapsed_s": time.perf_counter() - start,
        "unused_final_batch": attempted - count - sum(discarded.values()),
        "splits": {
            name: int(np.sum(splits == i)) for i, name in enumerate(("train", "validation", "test"))
        },
        "families": dict(Counter(FAMILIES[i] for i in families)),
        "geometry_mean": np.mean(parameters, axis=0).tolist(),
        "geometry_std": np.std(parameters, axis=0).tolist(),
        "teacher": "36 actual-IK geometry candidates, reach+serial+parallel margins, motion and size objective",
        "dedup": "rotation/phase/reversal invariant Fourier cell width .001",
        "cross_split_rms_lower_bound": 0.01,
        "human_data_in_training": False,
    }
    from scipy.spatial import cKDTree

    desc = np.asarray(descriptors)
    gaps = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        distance = cKDTree(desc[splits == i, :1]).query(desc[splits == j, :1])[0]
        gaps[f"{i}-{j}"] = float(distance.min())
        assert distance.min() >= 0.01 - 1e-8
    stats["verified_cross_split_rms_lower_bounds"] = gaps
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--output", default="data/dual_drive/train_100000.npz")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(generate(args.count, args.output, args.seed), indent=2), flush=True)
