import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18

from data import get_labeled_loaders, supervised_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)          # same number of epochs as SimCLR
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    out_dir = os.path.join(args.out, "supervised")
    os.makedirs(out_dir, exist_ok=True)

    # same ResNet-18, trained end-to-end WITH labels on the 5,000 labeled images only
    train_loader, test_loader = get_labeled_loaders(supervised_transform(), args.batch_size, args.workers)
    model = resnet18(weights=None, num_classes=10).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"device": device}, f, indent=2)
    print(f"supervised ResNet-18 | {len(train_loader.dataset):,} labeled images | device {device} | AMP {use_amp}")

    start = time.time()
    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "train_acc", "test_acc", "time_s"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            total_loss, correct, n = 0.0, 0, 0
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    scores = model(x)
                    loss = F.cross_entropy(scores, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(y)
                correct += (scores.argmax(1) == y).sum().item()
                n += len(y)
            scheduler.step()

            model.eval()
            right, m = 0, 0
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        right += (model(x).argmax(1) == y).sum().item()
                    m += len(y)
            test_acc, dt = right / m, time.time() - t0
            writer.writerow([epoch, f"{lr:.6f}", f"{total_loss / n:.4f}", f"{correct / n:.4f}", f"{test_acc:.4f}", f"{dt:.1f}"])
            f.flush()
            print(f"epoch {epoch:3d}/{args.epochs} | lr {lr:.4f} | train acc {100 * correct / n:5.2f}% | "
                  f"test acc {100 * test_acc:5.2f}% | {dt:.0f}s")

    print(f"Done in {(time.time() - start) / 60:.1f} min. Final test accuracy: {100 * test_acc:.2f}%  -> {out_dir}/")


if __name__ == "__main__":
    main()
