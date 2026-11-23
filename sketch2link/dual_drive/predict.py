"""DualDrive JSON 推理与机械电机 CSV 导出。"""

import argparse
import json
from pathlib import Path
from .inference import DualPredictor
from .evaluate import export_mechanical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="JSON object with points in screen_y_down coordinates")
    parser.add_argument("--output", default="results/dual_drive/my_prediction.json")
    parser.add_argument("--ground-mm", type=float, default=100.0)
    parser.add_argument("--no-ml", action="store_true")
    parser.add_argument("--spline", action="store_true")
    parser.add_argument("--cad-dir")
    args = parser.parse_args()
    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    packet = DualPredictor().predict(
        source["points"],
        ground_length_mm=args.ground_mm,
        use_ml=not args.no_ml,
        force_spline=args.spline,
    )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(packet, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    if args.cad_dir and packet["prediction"]["mechanism"] is not None:
        export_mechanical(packet, Path(args.cad_dir))
    print(
        json.dumps(
            {
                "output": str(path),
                "mode": packet["mode"],
                "status": packet["prediction"]["status"],
                "fit": packet["prediction"]["fit"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
