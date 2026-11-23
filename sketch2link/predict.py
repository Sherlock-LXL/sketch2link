import argparse
import json
from pathlib import Path
import jsonschema
from .inference import Predictor


def load_input(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/input.schema.json").read_text()
    )
    jsonschema.validate(payload, schema)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict real four-bar mechanism from ordered closed sketch"
    )
    parser.add_argument("input", help="JSON containing points: Nx2 and optional unit")
    parser.add_argument("--output", default="results/prediction.json")
    parser.add_argument("--checkpoint", default="checkpoints/mlp_v1.pt")
    parser.add_argument("--bank", default="checkpoints/train_bank.npz")
    parser.add_argument("--ground-mm", type=float)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--max-nfev", type=int, default=80)
    parser.add_argument("--no-optimize", action="store_true")
    args = parser.parse_args()
    payload = load_input(args.input)
    result = Predictor(args.checkpoint, args.bank).predict(
        payload["points"],
        payload.get("unit", "arbitrary"),
        args.ground_mm,
        not args.no_optimize,
        args.threshold,
        args.max_nfev,
    )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "trajectory_rmse": result["fit"]["trajectory_rmse"] if result["fit"] else None,
                "elapsed_ms": result["elapsed_ms"],
                "output": str(path),
            }
        )
    )
