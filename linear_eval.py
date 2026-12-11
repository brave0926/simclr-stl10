import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from data import get_labeled_loaders, plain_transform


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract(encoder, loader, device, use_amp):
    """Run the frozen encoder once over a dataset -> features [n, 512] and labels [n]."""
    feats, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            h = encoder(x.to(device, non_blocking=True))
        feats.append(h.float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=str, default="runs/simclr/encoder.pt",
                        help="path to pre-trained encoder weights, or 'random' for an untrained encoder")
    parser.add_argument("--name", type=str, default="linear_simclr", help="output folder name")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    out_dir = os.path.join(args.out, args.name)
    os.makedirs(out_dir, exist_ok=True)

    # 1. the encoder: ResNet-18 without classifier, FROZEN (no training here)
    encoder = resnet18(weights=None)
    encoder.fc = nn.Identity()
    if args.encoder != "random":
        encoder.load_state_dict(torch.load(args.encoder, map_location="cpu"))
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # 2. features of the 5,000 labeled train and 8,000 test images (no augmentation)
    train_loader, test_loader = get_labeled_loaders(plain_transform(), batch_size=256, num_workers=args.workers)
    x_tr, y_tr = extract(encoder, train_loader, device, use_amp)
    x_te, y_te = extract(encoder, test_loader, device, use_amp)
    x_tr, y_tr, x_te, y_te = x_tr.to(device), y_tr.to(device), x_te.to(device), y_te.to(device)
    print(f"{args.name} | encoder: {args.encoder} | features train {tuple(x_tr.shape)} test {tuple(x_te.shape)}")

    # 3. linear classifier: the ONLY thing that is trained
    clf = nn.Linear(512, 10).to(device)
    optimizer = torch.optim.Adam(clf.parameters(), lr=args.lr)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"device": device}, f, indent=2)

    start = time.time()
    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "test_acc"])
        for epoch in range(1, args.epochs + 1):
            clf.train()
            perm = torch.randperm(len(x_tr), device=device)
            total_loss, correct = 0.0, 0
            for i in range(0, len(x_tr), 256):                 # mini-batches of features
                idx = perm[i:i + 256]
                scores = clf(x_tr[idx])
                loss = F.cross_entropy(scores, y_tr[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(idx)
                correct += (scores.argmax(1) == y_tr[idx]).sum().item()
            clf.eval()
            with torch.no_grad():
                test_acc = (clf(x_te).argmax(1) == y_te).float().mean().item()
            train_acc = correct / len(x_tr)
            writer.writerow([epoch, f"{total_loss / len(x_tr):.4f}", f"{train_acc:.4f}", f"{test_acc:.4f}"])
            if epoch % 10 == 0 or epoch == 1:
                print(f"epoch {epoch:3d}/{args.epochs} | train acc {100 * train_acc:5.2f}% | test acc {100 * test_acc:5.2f}%")

    print(f"Done in {(time.time() - start) / 60:.1f} min. Final test accuracy: {100 * test_acc:.2f}%  -> {out_dir}/")


if __name__ == "__main__":
    main()
