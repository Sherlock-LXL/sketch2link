"""从 Google Quick, Draw! 获取限定数量的真实手绘笔画。"""

import argparse
import json
from pathlib import Path
import urllib.parse
import urllib.request
import numpy as np

SOURCE = "https://github.com/googlecreativelab/quickdraw-dataset"


def fetch(output="examples/quickdraw_candidates.json", per_category=12):
    records, stats = [], {}
    for category in ("star", "flower", "butterfly", "circle"):
        url = (
            "https://storage.googleapis.com/quickdraw_dataset/full/raw/"
            + urllib.parse.quote(category)
            + ".ndjson"
        )
        request = urllib.request.Request(url, headers={"Range": "bytes=0-8388607"})
        scanned, accepted = 0, 0
        with urllib.request.urlopen(request, timeout=45) as response:
            for line in response:
                scanned += 1
                if scanned > 3000:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                drawing = row.get("drawing")
                if not row.get("recognized") or not isinstance(drawing, list) or len(drawing) != 1:
                    continue
                stroke = drawing[0]
                if (
                    not isinstance(stroke, list)
                    or len(stroke) < 2
                    or len(stroke[0]) != len(stroke[1])
                ):
                    continue
                points = np.c_[stroke[0], stroke[1]].astype(float)
                if len(points) < 16 or len(points) > 10000 or not np.isfinite(points).all():
                    continue
                extent = np.linalg.norm(np.ptp(points, axis=0))
                if extent <= 0 or np.linalg.norm(points[0] - points[-1]) > extent * 0.18:
                    continue
                records.append(
                    {
                        "category": category,
                        "key_id": str(row["key_id"]),
                        "points_screen": points.tolist(),
                        "source_url": url,
                        "source_time_ms": stroke[2] if len(stroke) >= 3 else None,
                        "closure": "last point connects to first, matching the product",
                        "origin": "anonymous actual human player; not synthetically generated",
                    }
                )
                accepted += 1
                if accepted == per_category:
                    break
        stats[category] = {"scanned": scanned, "accepted": accepted}
        print(category, stats[category], flush=True)
    if len(records) < 12:
        raise RuntimeError("insufficient genuine closed human samples")
    result = {
        "source": SOURCE,
        "license": "CC BY 4.0",
        "attribution": "Google, Inc. and Quick, Draw! contributors",
        "data_type": "raw timestamped vector strokes",
        "selection": stats,
        "records": records,
    }
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="examples/quickdraw_candidates.json")
    parser.add_argument("--per-category", type=int, default=12)
    args = parser.parse_args()
    fetch(args.output, args.per_category)
