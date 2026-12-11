import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch

from data import get_pretrain_loader
from model import SimCLR
from nt_xent import nt_xent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0, help="quick check: stop each epoch after N batches")
    parser.add_argument("--out", type=str, default="runs")
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    out_dir = os.path.join(args.out, "simclr")
    os.makedirs(out_dir, exist_ok=True)

    loader = get_pretrain_loader(args.batch_size, args.workers)
    model = SimCLR().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    params = sum(p.numel() for p in model.encoder.parameters())

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"device": device, "encoder_params": params}, f, indent=2)
    print(f"SimCLR pre-training | encoder params {params:,} | device {device} | AMP {use_amp} | "
          f"{len(loader.dataset):,} unlabeled images | batch {args.batch_size}")

    start = time.time()
    with open(os.path.join(out_dir, "log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "loss", "pos_acc", "time_s"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            t0 = time.time()
            lr = optimizer.param_groups[0]["lr"]
            total_loss, correct, n = 0.0, 0, 0

            for b, ((v1, v2), _) in enumerate(loader):        # labels are ignored: self-supervised
                if args.max_batches and b >= args.max_batches:
                    break
                v1 = v1.to(device, non_blocking=True)
                v2 = v2.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    _, z1 = model(v1)                         # view 1 -> z1
                    _, z2 = model(v2)                         # view 2 -> z2
                loss = nt_xent(z1.float(), z2.float(), args.temperature)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                # monitoring: how often is the partner the most similar view? (1.0 = always)
                with torch.no_grad():
                    z = torch.nn.functional.normalize(torch.cat([z1, z2]).float(), dim=1)
                    sim = z @ z.T
                    sim.fill_diagonal_(-2)
                    N = z1.shape[0]
                    target = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(device)
                    correct += (sim.argmax(dim=1) == target).sum().item()
                total_loss += loss.item() * 2 * N
                n += 2 * N

            scheduler.step()
            dt = time.time() - t0
            writer.writerow([epoch, f"{lr:.6f}", f"{total_loss / n:.4f}", f"{correct / n:.4f}", f"{dt:.1f}"])
            f.flush()
            print(f"epoch {epoch:3d}/{args.epochs} | lr {lr:.6f} | loss {total_loss / n:.4f} | "
                  f"partner found {100 * correct / n:5.1f}% | {dt:.0f}s")

    torch.save(model.encoder.state_dict(), os.path.join(out_dir, "encoder.pt"))
    print(f"Done in {(time.time() - start) / 60:.1f} min -> {out_dir}/encoder.pt")


if __name__ == "__main__":
    main()
