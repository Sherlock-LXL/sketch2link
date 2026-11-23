"""Pyodide entry: load trained NumPy weights and call the shared physics service."""
import json
from pathlib import Path
from .inference import Predictor
from .dual_drive.inference import DualPredictor
from .service import predict_packet

ROOT = Path(__file__).resolve().parents[1]
models = {}


def predict_json(payload_json):
    payload = json.loads(payload_json)
    mode = payload.get("mode", "classic")
    if mode == "classic" and mode not in models:
        models[mode] = Predictor(ROOT/"checkpoints/classic.npz", ROOT/"checkpoints/train_bank.npz")
    elif mode == "dual_drive" and mode not in models:
        models[mode] = DualPredictor(ROOT/"checkpoints/dual_drive.npz")
    packet = predict_packet(payload, models.get("classic"), models.get("dual_drive"))
    return json.dumps(packet, ensure_ascii=False, allow_nan=False)
