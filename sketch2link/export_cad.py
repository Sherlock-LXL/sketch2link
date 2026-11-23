"""从预测 JSON 导出销轴中心几何与毫米杆长。"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .kinematics import forward, PARAMETER_NAMES, validate


def export_cad(prediction, output):
    result = json.loads(Path(prediction).read_text(encoding="utf-8"))
    if result["status"] != "SUCCESS":
        raise ValueError("only SUCCESS designs may be exported as an accepted CAD handoff")
    mechanism = result["mechanism"]
    parameters = np.array([mechanism["parameters"][key] for key in PARAMETER_NAMES])
    if not validate(parameters, mechanism["assembly_branch"]).valid:
        raise ValueError("mechanism failed independent validation")
    length = mechanism["manufacturing"]["ground_length_mm"]
    theta0 = mechanism["drive"]["theta0_rad"]
    state = forward(parameters, [theta0], mechanism["assembly_branch"])
    joints = {
        "A": [0.0, 0.0],
        "B": state["B"][0].tolist(),
        "C": state["C"][0].tolist(),
        "D": [1.0, 0.0],
        "P": state["P"][0].tolist(),
    }
    joints_mm = {key: (np.array(value) * length).tolist() for key, value in joints.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    handoff = {
        "schema_version": "1.0",
        "status": result["status"],
        "unit": "mm",
        "topology": [["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]],
        "fixed_joints": ["A", "D"],
        "revolute_joints": ["A", "B", "C", "D"],
        "pen_attached_to": "BC",
        "assembly_branch": mechanism["assembly_branch"],
        "theta0_rad": theta0,
        "parameters_normalized": mechanism["parameters"],
        "manufacturing": mechanism["manufacturing"],
        "joints_at_theta0_mm": joints_mm,
        "joints_at_theta0_normalized": joints,
        "trajectory_rmse": result["fit"]["trajectory_rmse"],
        "sketch_placement": result["placement"],
        "note": "Coordinates are pin centres in the local CAD XY plane; P is rigidly attached to BC.",
    }
    (output / "cad_handoff.json").write_text(
        json.dumps(handoff, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "cad_pin_centres_mm.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["joint", "x_mm", "y_mm"])
        for key, value in joints_mm.items():
            writer.writerow([key, *value])
    with (output / "cad_link_lengths_mm.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["link", "pin_distance_mm"])
        writer.writerows(mechanism["manufacturing"]["links_mm"].items())
    return handoff


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction")
    parser.add_argument("--output", default="results/cad")
    args = parser.parse_args()
    export_cad(args.prediction, args.output)
