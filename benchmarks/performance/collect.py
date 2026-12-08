"""汇集本轮真实验收记录，不重新运行实验。"""

import argparse
import csv
import json
from pathlib import Path
import platform


def clean_event(event):
    return {"stage": event["msg"].removeprefix("[DEBUG] "), "data": event["data"]}


def collect(source, output, final_source=None):
    output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for name in (
        "pre-chrome-ellipse", "pre-chrome-matrix", "pre-chrome-cpu6",
        "post-chrome-matrix", "post-chrome-cpu6", "post-firefox-matrix",
        "post-webkit-matrix", "post-webkit-mobile",
    ):
        report = json.loads((source / name / "summary.json").read_text())
        for case in report["cases"]:
            case["stages"] = [
                clean_event(event) for event in case.pop("events", []) if "data" in event
            ]
        reports[name] = report
    native = {}
    for name in ("pre-native-ellipse", "pre-native-matrix", "post-native-matrix"):
        report = json.loads((source / f"{name}.json").read_text())
        for case in report["records"]:
            case["stages"] = [clean_event(event) for event in case["stages"]]
        report["model_load"] = [clean_event(event) for event in report["model_load"]]
        native[name] = report
    recovery = {
        name: json.loads((source / name / "summary.json").read_text())
        for name in ("pre-recovery", "post-recovery", "post-clean-recovery")
    }
    motion = json.loads((source / "post-motion/verification.json").read_text())
    if final_source:
        for name in ("final-chrome", "final-cpu6", "final-firefox",
                     "final-webkit", "final-webkit-mobile"):
            reports[name] = json.loads((final_source / name / "summary.json").read_text())
        recovery["final-recovery"] = json.loads(
            (final_source / "final-recovery/summary.json").read_text()
        )
    result = {
        "date": "2026-12-08",
        "baseline_commit": "408a902c391b25cb71b77ffec1a96fe1744c68e5",
        "host": {"os": platform.system(), "release": platform.release(),
                 "machine": platform.machine(), "hardware": "Apple M4 Pro"},
        "protocol": {
            "physical_devices": 1,
            "mobile_devices": "WebKit viewport and touch emulation on this Mac",
            "firefox": "Playwright Firefox with independent temporary persistent profile",
            "low_cpu": "Chromium owned renderer SIGSTOP/SIGCONT duty cycle; measured Worker calibration",
            "cpu_baseline_30s_cutoff": "audit deadline; baseline static UI timeout was 300s",
            "cold": "new browser context and uninitialized Worker; same-origin local HTTP assets",
            "hot": "same initialized Worker and cached model; includes UI click and delivery overhead",
            "acceptance": {"classic_rmse": 0.05, "dual_rmse": 0.01,
                           "dual_max_deviation": 0.03},
            "low_confidence": "valid preview result, not an accepted mechanism",
            "measurements": "point measurements; no claim of population mean or confidence interval",
        },
        "browser": reports, "native": native, "recovery": recovery, "motion": motion,
    }
    if final_source:
        result["continuous_transfer"] = json.loads(
            (final_source / "continuous-transfer/summary.json").read_text()
        )
        result["first_published_live"] = json.loads(
            (final_source / "live-performance/summary.json").read_text()
        )
        result["protocol"]["final_matrix"] = (
            "Final loading-activity patch: all modes/presets rechecked. "
            "Primary before/after timings remain frozen; final matrices are verification repeats."
        )
    (output / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    fields = [
        "run", "engine", "mode", "preset", "repeat", "cold_request", "elapsed_ms",
        "returned", "prediction_status", "kinematic_valid", "rmse", "web_elapsed_ms",
        "environment_initialization_ms", "numeric_packages_load_ms", "source_import_ms",
        "model_download_ms", "model_load_ms", "mlp_inference_ms", "candidate_retrieval_ms",
        "numerical_optimization_ms", "visibility_reselection_ms", "control_generation_ms",
        "final_kinematics_validation_ms", "worker_total_ms",
    ]
    with (output / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name, report in reports.items():
            for case in report["cases"]:
                writer.writerow({"run": name, "engine": report["engine"], **case,
                                 **(case.get("performance") or {})})
    for name, report in reports.items():
        cases = report["cases"]
        returned = sum(c.get("returned", False) for c in cases)
        accepted = sum(c.get("prediction_status") == "SUCCESS" for c in cases)
        print(f"{name}: {returned}/{len(cases)} returned; {accepted} accepted")
    print(f"Saved {sum(len(r['cases']) for r in reports.values())} browser measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    parser.add_argument("--final-input", type=Path)
    args = parser.parse_args()
    collect(args.input, args.output, args.final_input)
