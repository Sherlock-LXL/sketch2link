"""Pyodide 入口：加载 NumPy 权重并调用共用物理服务。"""

import json
from pathlib import Path
from .inference import Predictor
from .dual_drive.inference import DualPredictor
from .service import predict_packet

ROOT = Path(__file__).resolve().parents[1]
models = {}


def load_model(mode):
    if mode in models:
        return 0.0
    if mode == "classic" and mode not in models:
        models[mode] = Predictor(
            ROOT / "checkpoints/classic.npz", ROOT / "checkpoints/train_bank.npz"
        )
    elif mode == "dual_drive" and mode not in models:
        models[mode] = DualPredictor(ROOT / "checkpoints/dual_drive.npz")
    else:
        raise ValueError("unsupported mode")
    return models[mode].load_ms


def predict_json(payload_json):
    payload = json.loads(payload_json)
    load_model(payload.get("mode", "classic"))
    packet = predict_packet(payload, models.get("classic"), models.get("dual_drive"))
    return json.dumps(packet, ensure_ascii=False, allow_nan=False)
