import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from .model import GeometryMLP
from .data import SEED
from .design import LOWER, UPPER
from ..train import file_sha256


def train(dataset, output, epochs=100, seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = np.load(dataset)
    train_ids, val_ids = [np.flatnonzero(data["split"] == i) for i in (0, 1)]
    x, y = torch.tensor(data["curves"][train_ids]), torch.tensor(data["geometry"][train_ids])
    vx, vy = torch.tensor(data["curves"][val_ids]), torch.tensor(data["geometry"][val_ids])
    model = GeometryMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=5e-5)
    width = torch.tensor(UPPER - LOWER, dtype=torch.float32)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "seed": seed,
        "architecture": [128, 256, 256, 128, 8],
        "epochs": epochs,
        "dataset_sha256": file_sha256(dataset),
        "train_size": len(train_ids),
        "validation_size": len(val_ids),
        "device": "cpu",
        "threads": 4,
        "torch_version": str(torch.__version__),
        "role": "geometry/base initializer only; motor physics remains analytical",
    }
    history, best = [], float("inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids in torch.randperm(len(x)).split(512):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean(((model(x[ids]) - y[ids]) / width) ** 2)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(b) for b in vx.split(2048)])
            val = float(torch.mean(((pred - vy) / width) ** 2))
        record = {
            "epoch": epoch,
            "train_loss": total / len(x),
            "validation_loss": val,
            "elapsed_s": time.perf_counter() - start,
        }
        history.append(record)
        if val < best:
            best = val
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": val,
                    "config": config,
                },
                output,
            )
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps(record), flush=True)
    (output.parent / "training_history.json").write_text(
        json.dumps(
            {
                "config": config,
                "history": history,
                "best_validation_loss": best,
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
    ax.set(xlabel="Epoch", ylabel="Scaled geometry MSE", yscale="log")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(output.parent / "training_curve.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dual_drive/train_100000.npz")
    parser.add_argument("--output", default="checkpoints/dual_drive/mlp_v2.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.data, args.output, args.epochs, args.seed)
