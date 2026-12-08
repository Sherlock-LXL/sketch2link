"""从已训练 checkpoint 构建自托管 GitHub Pages 资源。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.28.3"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"


def download(url, destination, sha256=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                temporary.open("wb") as output,
            ):
                shutil.copyfileobj(response, output)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256 and hashlib.sha256(destination.read_bytes()).hexdigest() != sha256:
        destination.unlink()
        raise ValueError(f"SHA256 mismatch: {destination.name}")
    return destination


def export_model(source, destination, mode):
    import torch

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    prefix = "network" if mode == "classic" else "layers"
    arrays = {}
    for i, layer in enumerate((0, 2, 4, 6)):
        for name in ("weight", "bias"):
            arrays[f"{name}_{i}"] = state[f"{prefix}.{layer}.{name}"].numpy()
    if mode == "dual_drive":
        arrays.update(lower=state["lower"].numpy(), width=state["width"].numpy())
    import numpy as np

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    destination.with_suffix(".json").write_text(
        json.dumps(
            {
                "mode": mode,
                "source_checkpoint_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                "config": checkpoint["config"],
                "dtype": "float32",
                "activation": "SiLU",
                "conversion": "trained state_dict weights; no retraining",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def build(output, cache):
    output, cache = Path(output), Path(cache)
    if output.resolve() in (ROOT, ROOT.parent):
        raise ValueError("build output must be a separate directory")
    output.mkdir(parents=True, exist_ok=True)
    assets, runtime, models = output / "assets", output / "runtime", output / "models"
    for directory in (assets, runtime, models):
        directory.mkdir(exist_ok=True)
    for name in ("app.js", "engine.js", "worker.js", "kinematics.js", "camera.js", "styles.css"):
        shutil.copy2(ROOT / "web" / name, assets / name)
    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    html = html.replace("<head>", '<head>\n  <meta name="sketch2link-engine" content="browser">')
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / ".nojekyll").touch()
    with zipfile.ZipFile(output / "python.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        modules = (
            "__init__",
            "browser",
            "budget",
            "service",
            "numpy_model",
            "parameterization",
            "inference",
            "kinematics",
            "normalization",
            "metrics",
            "web_geometry",
        )
        dual = ("__init__", "inference", "kinematics", "design", "control")
        for path in [ROOT / f"sketch2link/{name}.py" for name in modules] + [
            ROOT / f"sketch2link/dual_drive/{name}.py" for name in dual
        ]:
            archive.write(path, path.relative_to(ROOT))
    export_model(ROOT / "checkpoints/mlp_v1.pt", models / "classic.npz", "classic")
    export_model(ROOT / "checkpoints/dual_drive/mlp_v2.pt", models / "dual_drive.npz", "dual_drive")
    for name in ("train_bank.npz", "train_bank.json"):
        shutil.copy2(ROOT / "checkpoints" / name, models / name)
    package = download(
        f"https://registry.npmjs.org/pyodide/-/pyodide-{VERSION}.tgz",
        cache / f"pyodide-{VERSION}.tgz",
    )
    with tarfile.open(package) as archive:
        for name in (
            "pyodide.js",
            "pyodide.asm.js",
            "pyodide.asm.wasm",
            "python_stdlib.zip",
            "pyodide-lock.json",
        ):
            member = archive.extractfile(f"package/{name}")
            with (runtime / name).open("wb") as output_file:
                shutil.copyfileobj(member, output_file)
    license_file = download(
        f"https://raw.githubusercontent.com/pyodide/pyodide/{VERSION}/LICENSE",
        cache / "pyodide-LICENSE",
    )
    shutil.copy2(license_file, runtime / "LICENSE")
    shutil.copy2(ROOT / "THIRD_PARTY.md", output / "THIRD_PARTY.md")
    lock = json.loads((runtime / "pyodide-lock.json").read_text())
    installed = set()

    def install(name):
        if name in installed:
            return
        package = lock["packages"][name]
        for dependency in package["depends"]:
            install(dependency)
        filename = package["file_name"]
        source = download(CDN + filename, cache / filename, package["sha256"])
        shutil.copy2(source, runtime / filename)
        installed.add(name)

    install("numpy")
    install("scipy")
    manifest = {
        "engine": "Pyodide",
        "pyodide_version": VERSION,
        "packages": sorted(installed),
        "models": ["classic", "dual_drive"],
        "files": {
            str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "build.json"
        },
    }
    (output / "build.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    print(
        f"Built {output.resolve()} ({size / 1024**2:.1f} MiB); trained models + real Python physics"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=".site")
    parser.add_argument("--cache", default=".runtime-cache")
    args = parser.parse_args()
    build(args.output, args.cache)
