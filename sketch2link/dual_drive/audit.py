"""独立核验浏览器与 Python 控制、密集电机分支及机械文件。"""

import json
from pathlib import Path
import subprocess
import numpy as np
from .inference import transformed_states
from .control import evaluate_control, build_control
from .kinematics import LENGTH_NAMES, forward, cross, inverse
from ..train import file_sha256


def run():
    directory = Path("results/dual_drive")
    cases, metrics = [], []
    files = list((directory / "cad").glob("*/prediction.json"))
    assert files
    for file in files:
        packet = json.loads(file.read_text())
        g = packet["geometry"]
        lengths = [g["parameters"][k] for k in LENGTH_NAMES]
        u = np.linspace(0, 1, 8193)
        theta = evaluate_control(g["control"], u)
        state = forward(lengths, theta, g["assembly_branch"])
        assert state["feasible"].all()
        l1, l2, r1, r2 = lengths
        left, right = (state["P"] - state["B"]) / l2, (state["P"] - state["C"]) / r2
        serial = np.minimum(
            np.abs(cross(state["B"] / l1, left)),
            np.abs(cross((state["C"] - [1.0, 0.0]) / r1, right)),
        )
        parallel = np.abs(cross(left, right))
        assert min(serial.min(), parallel.min()) >= 0.1
        recovered = inverse(lengths, state["P"])
        delta = theta - recovered["angles"]
        delta -= np.rint(delta / (2 * np.pi)) * 2 * np.pi
        assert np.max(np.abs(delta)) < 1e-8  # 同时检查实际肘部分支与端点可达性。
        samples = np.r_[np.linspace(0, 1, 257), -0.13, 1.2, 2.0]
        cases.append(
            {
                "geometry": g,
                "reference": transformed_states(
                    lengths, g["control"], g["local_to_screen_matrix"], samples
                ),
            }
        )
        mm = packet["cad"]["manufacturing"]["ground_length_mm"]
        initial = packet["cad"]["joints_at_t0_mm"]
        for name, length in zip(("AB", "BP", "DC", "CP"), lengths):
            a, b = name
            assert abs(np.linalg.norm(np.array(initial[a]) - initial[b]) - length * mm) < 1e-8
        metrics.append(
            {
                "case": file.parent.name,
                "dense_samples": len(u),
                "representation": g["control"]["representation"],
                "min_actual_serial_margin": float(serial.min()),
                "min_actual_parallel_margin": float(parallel.min()),
                "max_actual_elbow_angle_error": float(np.max(np.abs(delta))),
            }
        )
    # 整周样条样例覆盖绕转、周期边界与两电机。
    t = np.linspace(0, 2 * np.pi, 513)
    geometry = np.array([2.0, 2.0, 2.0, 2.0, 1.0, 0.5, 0.0, 0.0])
    plan = build_control(geometry, np.c_[0.5 + 3 * np.cos(t), 3 * np.sin(t)], force_spline=True)
    g = {
        "mode": "dual_drive",
        "parameters": dict(zip(LENGTH_NAMES, [2.0] * 4)),
        "assembly_branch": plan["control"]["assembly_branch"],
        "control": plan["control"],
        "local_to_screen_matrix": [100.0, 0.0, 0.0, -100.0, 500.0, 450.0],
    }
    cases.append(
        {
            "geometry": g,
            "reference": transformed_states(
                [2.0] * 4,
                g["control"],
                g["local_to_screen_matrix"],
                np.r_[np.linspace(0, 1, 513), -1.0, 1.0, 2.25],
            ),
        }
    )
    fourier = build_control(geometry, np.c_[0.5 + 3 * np.cos(t), 3 * np.sin(t)])
    assert fourier["control"]["representation"] == "fourier"
    fourier_geometry = {**g, "control": fourier["control"]}
    cases.append(
        {
            "geometry": fourier_geometry,
            "reference": transformed_states(
                [2.0] * 4,
                fourier["control"],
                g["local_to_screen_matrix"],
                np.r_[np.linspace(0, 1, 513), -1.0, 1.0, 2.25],
            ),
        }
    )
    process = subprocess.run(
        ["node", "web/audit_dual.mjs"],
        input=json.dumps({"cases": cases}),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    (directory / "js_interop.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    process.check_returncode()
    interop = json.loads(process.stdout)
    report = {
        "success": True,
        "mechanical_cases": metrics,
        "browser_physics": interop,
        "full_turn_winding_verified": plan["control"]["winding"],
        "checkpoint_sha256": file_sha256("checkpoints/dual_drive/mlp_v2.pt"),
        "dataset_sha256": file_sha256("data/dual_drive/train_100000.npz"),
    }
    (directory / "physics_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
