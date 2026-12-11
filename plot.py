import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows or None


def col(rows, name):
    return [float(r[name]) for r in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    args = parser.parse_args()
    R = lambda name: read(os.path.join(args.runs, name, "log.csv"))
    pre, lin, rnd, sup = R("simclr"), R("linear_simclr"), R("linear_random"), R("supervised")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    if pre:
        ep = col(pre, "epoch")
        a1.plot(ep, col(pre, "loss"), color="tab:purple", label="NT-Xent loss")
        a1b = a1.twinx()
        a1b.plot(ep, [100 * v for v in col(pre, "pos_acc")], color="tab:green", label="partner found (%)")
        a1b.set_ylabel("partner found (%)")
        a1b.set_ylim(0, 100)
        a1.legend(loc="upper left"); a1b.legend(loc="upper right")
    a1.set_title("SimCLR pre-training (100k unlabeled images)")
    a1.set_xlabel("epoch"); a1.set_ylabel("loss"); a1.grid(True, alpha=0.3)

    if sup:
        ep = col(sup, "epoch")
        a2.plot(ep, [100 * v for v in col(sup, "train_acc")], "--", color="tab:red", label="supervised: train")
        a2.plot(ep, [100 * v for v in col(sup, "test_acc")], color="tab:red", label="supervised: test")
    for rows, color, label in ((lin, "tab:blue", "SimCLR + linear: test"), (rnd, "tab:gray", "random encoder + linear: test")):
        if rows:
            a2.plot(col(rows, "epoch"), [100 * v for v in col(rows, "test_acc")], color=color, label=label)
    a2.set_title("Test accuracy on STL-10 (8,000 images)")
    a2.set_xlabel("epoch (linear eval: classifier epochs)"); a2.set_ylabel("accuracy (%)")
    a2.set_ylim(0, 100); a2.grid(True, alpha=0.3); a2.legend()
    plt.tight_layout()
    png = os.path.join(args.runs, "curves.png")
    plt.savefig(png, dpi=150)

    table = ["| Method | Labels used | Training | Final test acc (%) |",
             "|--------|-------------|----------|--------------------|"]
    if lin:
        table.append(f"| SimCLR + linear eval | 5,000 (classifier only) | {len(pre or [])} ep. pre-training on 100k unlabeled + "
                     f"{len(lin)} ep. linear | **{100 * col(lin, 'test_acc')[-1]:.2f}** |")
    if sup:
        table.append(f"| Supervised (end-to-end) | 5,000 | {len(sup)} epochs | {100 * col(sup, 'test_acc')[-1]:.2f} |")
    if rnd:
        table.append(f"| Random encoder + linear eval (reference) | 5,000 (classifier only) | no pre-training + "
                     f"{len(rnd)} ep. linear | {100 * col(rnd, 'test_acc')[-1]:.2f} |")
    text = "\n".join(table) + "\n"
    with open(os.path.join(args.runs, "results.md"), "w") as f:
        f.write(text)
    print(text)
    print(f"Saved {png} and {args.runs}/results.md")


if __name__ == "__main__":
    main()
