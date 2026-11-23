"""监督基线训练、checkpoint 来源、验证与训练曲线。"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from .model import InverseMLP
from .data import SEED
from .kinematics import LOWER, UPPER, simulate, validate
from .normalization import normalize_curve
from .metrics import shape_error


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def train(dataset, output, epochs=100, batch_size=512, seed=SEED, device="cpu"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    dev = torch.device(device)
    start = time.perf_counter()
    data = np.load(dataset)
    train_ids, val_ids = [np.flatnonzero(data["split"] == i) for i in (0, 1)]
    x = torch.tensor(data["curves"][train_ids].reshape(-1, 128), device=dev)
    y = torch.tensor(data["parameters"][train_ids], device=dev)
    vx = torch.tensor(data["curves"][val_ids].reshape(-1, 128), device=dev)
    vy = torch.tensor(data["parameters"][val_ids], device=dev)
    scale = torch.tensor(UPPER - LOWER, dtype=torch.float32, device=dev)
    model = InverseMLP().to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=5e-5)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "seed": seed,
        "dataset": str(dataset),
        "dataset_sha256": file_sha256(dataset),
        "train_ids_sha256": hashlib.sha256(train_ids.tobytes()).hexdigest(),
        "architecture": [128, 256, 256, 128, 5],
        "torch_version": str(torch.__version__),
        "device": device,
        "threads": 4,
        "branch": 1,
        "train_size": len(train_ids),
        "validation_size": len(val_ids),
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "loss": "MSE of physical parameters scaled by each design range",
        "split": "guarded shape coefficient bands",
    }
    history, best_loss = [], float("inf")
    rng = np.random.default_rng(seed)
    check_ids = rng.choice(len(val_ids), min(128, len(val_ids)), replace=False)
    for epoch in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(len(x), device=dev)
        sumloss = 0.0
        for ids in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[ids])
            loss = torch.mean(((prediction - y[ids]) / scale) ** 2)
            loss.backward()
            optimizer.step()
            sumloss += float(loss.detach().cpu()) * len(ids)
        model.eval()
        with torch.no_grad():
            vp = torch.cat([model(b) for b in vx.split(2048)])
            valloss = float(torch.mean(((vp - vy) / scale) ** 2).cpu())
        record = {
            "epoch": epoch,
            "train_loss": sumloss / len(x),
            "validation_loss": valloss,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_s": time.perf_counter() - start,
        }
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            errors = []
            preds = vp[check_ids].cpu().numpy()
            for p, target in zip(preds, data["curves"][val_ids[check_ids]]):
                if validate(p).valid:
                    errors.append(shape_error(normalize_curve(simulate(p))[0], target))
            record["validation_shape_rmse_mean_128"] = float(np.mean(errors)) if errors else None
            record["validation_physical_valid_rate_128"] = len(errors) / len(preds)
        history.append(record)
        if valloss < best_loss:
            best_loss = valloss
            # 保存 CPU 权重以便携推理，避免自定义 pickle 对象。
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_loss": valloss,
                    "config": provenance,
                },
                output,
            )
        scheduler.step()
        print(json.dumps(record), flush=True)
    history_path = output.parent / "training_history.json"
    history_path.write_text(
        json.dumps(
            {
                "config": provenance,
                "history": history,
                "best_validation_loss": best_loss,
                "elapsed_s": time.perf_counter() - start,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="Train")
    ax.plot(
        [r["epoch"] for r in history], [r["validation_loss"] for r in history], label="Validation"
    )
    ax.set(xlabel="Epoch", ylabel="Range-scaled parameter MSE", yscale="log")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(output.parent / "training_curve.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fourbar_50000.npz")
    parser.add_argument("--output", default="checkpoints/mlp_v1.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    train(args.data, args.output, args.epochs, args.batch_size, args.seed, args.device)
