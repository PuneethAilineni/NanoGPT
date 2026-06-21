"""
plot_results.py

Reads log.txt (written by train.py during training, and appended to by
eval_hellaswag.py after the full HellaSwag run) and produces three PNGs:

  loss_curves.png         - train loss & val loss vs training step
  hellaswag_progress.png  - in-training HellaSwag acc_norm vs step, with
                             GPT-2 (124M), GPT-2-XL and random-chance
                             reference lines
  hellaswag_comparison.png- bar chart: your final full-eval score vs the
                             published GPT-2 baselines

Usage:
    python plot_results.py
    python plot_results.py --log_file log.txt --out_dir plots
"""

import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import hellaswagUtils as hs


def parse_log(path):
    train_steps, train_vals = [], []
    val_steps, val_vals = [], []
    hella_steps, hella_vals = [], []
    final = {}

    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "final":
                # "final hella_acc 0.2700"
                final[parts[1]] = float(parts[2])
                continue
            step, kind, value = int(parts[0]), parts[1], float(parts[2])
            if kind == "train":
                train_steps.append(step); train_vals.append(value)
            elif kind == "val":
                val_steps.append(step); val_vals.append(value)
            elif kind == "hella":
                hella_steps.append(step); hella_vals.append(value)

    return {
        "train": (train_steps, train_vals),
        "val": (val_steps, val_vals),
        "hella": (hella_steps, hella_vals),
        "final": final,
    }


def plot_loss(data, out_dir):
    train_steps, train_vals = data["train"]
    val_steps, val_vals = data["val"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_steps, train_vals, label="train loss", color="#4C72B0", linewidth=1.2, alpha=0.85)
    ax.plot(val_steps, val_vals, label="val loss", color="#DD8452", linewidth=2.2, marker="o", markersize=3)
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Training vs Validation Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "loss_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def plot_hella_progress(data, out_dir):
    hella_steps, hella_vals = data["hella"]
    if not hella_steps:
        print("No 'hella' entries in log.txt yet - skipping hellaswag_progress.png")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hella_steps, hella_vals, label="your model (acc_norm, in-training subsample)",
             color="#55A868", linewidth=2, marker="o", markersize=4)

    gpt2 = hs.GPT2_BASELINES["gpt2"]["acc_norm"]
    gpt2xl = hs.GPT2_BASELINES["gpt2-xl"]["acc_norm"]
    ax.axhline(gpt2, color="#C44E52", linestyle="--", linewidth=1.3, label=f"GPT-2 124M baseline ({gpt2:.3f})")
    ax.axhline(gpt2xl, color="#8172B2", linestyle="--", linewidth=1.3, label=f"GPT-2 XL baseline ({gpt2xl:.3f})")
    ax.axhline(hs.RANDOM_BASELINE, color="gray", linestyle=":", linewidth=1.3, label=f"random chance ({hs.RANDOM_BASELINE:.2f})")

    ax.set_xlabel("training step")
    ax.set_ylabel("HellaSwag accuracy (acc_norm)")
    ax.set_title("HellaSwag Accuracy During Training")
    ax.set_ylim(0.0, max(0.55, gpt2xl + 0.05))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "hellaswag_progress.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def plot_comparison(data, out_dir):
    final = data["final"]
    your_acc_norm = final.get("hella_acc_norm")
    if your_acc_norm is None:
        print("No 'final hella_acc_norm' entry in log.txt yet - run eval_hellaswag.py first. Skipping hellaswag_comparison.png")
        return

    names = ["random\nchance", "your\nmodel", "GPT-2\n124M", "GPT-2\nXL (1558M)"]
    values = [hs.RANDOM_BASELINE, your_acc_norm,
              hs.GPT2_BASELINES["gpt2"]["acc_norm"], hs.GPT2_BASELINES["gpt2-xl"]["acc_norm"]]
    colors = ["gray", "#55A868", "#C44E52", "#8172B2"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(names, values, color=colors)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylabel("HellaSwag accuracy (acc_norm)")
    ax.set_title("HellaSwag: Your Model vs GPT-2 (full 10,042-example val set)")
    ax.set_ylim(0, max(values) + 0.08)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "hellaswag_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_file", type=str, default="log.txt")
    parser.add_argument("--out_dir", type=str, default=".")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = parse_log(args.log_file)
    plot_loss(data, args.out_dir)
    plot_hella_progress(data, args.out_dir)
    plot_comparison(data, args.out_dir)


if __name__ == "__main__":
    main()