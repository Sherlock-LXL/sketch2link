"""为静态浏览器共用的预测服务提供 Flask 接口。"""

import argparse
import csv
from collections import OrderedDict
import json
import io
import math
from pathlib import Path
from threading import Lock
import time
import uuid
from flask import Flask, jsonify, request, send_from_directory, Response
from .inference import Predictor
from .kinematics import PARAMETER_NAMES
from .service import predict_packet, states, screen_matrix
from .dual_drive.inference import DualPredictor, transformed_states
from .dual_drive.kinematics import LENGTH_NAMES

ROOT = Path(__file__).resolve().parents[1]


def create_app(predictor=None, dual_predictor=None):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    model = predictor or Predictor(
        str(ROOT / "checkpoints/mlp_v1.pt"), str(ROOT / "checkpoints/train_bank.npz")
    )
    dual_model = dual_predictor or DualPredictor()
    model_lock, store_lock = Lock(), Lock()
    designs = OrderedDict()

    def remember(packet):
        design_id = uuid.uuid4().hex
        packet["design_id"] = design_id
        with store_lock:
            designs[design_id] = (time.monotonic(), packet)
            while len(designs) > 32:
                designs.popitem(last=False)

    def get_design(design_id):
        with store_lock:
            value = designs.get(design_id)
            if value and time.monotonic() - value[0] < 3600:
                return value[1]
            designs.pop(design_id, None)
            return None

    @app.get("/")
    def index():
        return send_from_directory(ROOT / "web", "index.html")

    @app.get("/assets/<path:name>")
    def asset(name):
        return send_from_directory(ROOT / "web", name)

    @app.get("/api/health")
    def health():
        return jsonify(
            ready=True,
            api_version="2.0",
            modes=["classic", "dual_drive"],
            model_versions={"classic": "1.0", "dual_drive": "2.0"},
            inference="trained_mlp+actual_kinematics_optimization",
        )

    @app.post("/api/predict")
    def predict():
        try:
            with model_lock:
                packet = predict_packet(request.get_json(silent=True), model, dual_model)
        except (ValueError, TypeError) as exc:
            return jsonify(status="INVALID_INPUT", message=str(exc)), 400
        if packet["prediction"]["mechanism"] is None:
            return jsonify(packet), 422
        remember(packet)
        return jsonify(packet)

    @app.get("/api/designs/<design_id>/state")
    def state(design_id):
        design = get_design(design_id)
        if design is None:
            return jsonify(message="结果已过期，请重新生成。"), 404
        g = design["geometry"]
        if design["mode"] == "dual_drive":
            try:
                t = float(request.args.get("t", 0))
                if not math.isfinite(t) or abs(t) > 1e6:
                    raise ValueError()
            except ValueError:
                return jsonify(message="t 必须为有限时间（s）。"), 400
            lengths = [g["parameters"][key] for key in LENGTH_NAMES]
            return jsonify(
                transformed_states(
                    lengths,
                    g["control"],
                    g["local_to_screen_matrix"],
                    [t / g["control"]["duration_s"]],
                )[0]
            )
        try:
            theta = float(request.args.get("theta", 0))
            if not math.isfinite(theta) or abs(theta) > 1e6:
                raise ValueError()
        except ValueError:
            return jsonify(message="theta 必须为有限角度（rad）。"), 400
        p = [g["parameters"][key] for key in PARAMETER_NAMES]
        return jsonify(states(p, g["assembly_branch"], g["local_to_screen_matrix"], [theta])[0])

    @app.get("/api/designs/<design_id>/export")
    def export(design_id):
        design = get_design(design_id)
        if design is None:
            return jsonify(message="结果已过期，请重新生成。"), 404
        if request.args.get("format") == "csv":
            if design["mode"] != "dual_drive":
                return jsonify(message="双电机 CSV 仅用于复杂模式。"), 400
            data = design["motor_data"]
            buffer = io.StringIO()
            writer = csv.writer(buffer)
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
            for row in zip(
                data["time_s"], data["theta_rad"], data["omega_rad_s"], data["alpha_rad_s2"]
            ):
                writer.writerow([row[0], *row[1], *row[2], *row[3]])
            return Response(
                buffer.getvalue(),
                mimetype="text/csv",
                headers={"Content-Disposition": 'attachment; filename="Sketch2Link-motors.csv"'},
            )
        return Response(
            json.dumps(design, ensure_ascii=False, indent=2, allow_nan=False),
            mimetype="application/json",
            headers={"Content-Disposition": 'attachment; filename="Sketch2Link-mechanism.json"'},
        )

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(status="INVALID_INPUT", message="轨迹文件过大，请减少点数。"), 413

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Sketch2Link dual-mode web product")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    create_app().run(host=args.host, port=args.port, threaded=True, use_reloader=False)
