"""Exact trained MLP forward pass without a PyTorch runtime."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from .parameterization import decode_numpy


class NumpyMLP:
    def __init__(self, checkpoint):
        path = Path(checkpoint)
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.mode, self.config = manifest["mode"], manifest["config"]
        with np.load(path) as arrays:
            self.weights = {name: arrays[name] for name in arrays.files}

    def __call__(self, curve):
        z = np.asarray(curve, dtype=np.float32).reshape(-1, 128)
        for i in range(4):
            z = z @ self.weights[f"weight_{i}"].T+self.weights[f"bias_{i}"]
            if i < 3:
                z = z*expit(z)
        if self.mode == "classic":
            x = expit(z)
            x[:, 2] = np.tanh(z[:, 2])
            return decode_numpy(x)
        return self.weights["lower"]+self.weights["width"]*expit(z)
