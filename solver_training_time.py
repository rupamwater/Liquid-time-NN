"""
AMATH 649 project: training time per epoch of the four LTC ODE solvers on every task.

Same method as training_time.py (so the fused-LTC numbers are directly comparable):
32 hidden units, 6 unfolds, seed 0, Adam; each value is the mean wall-clock time of
3 epochs after one warm-up epoch, on the CPU with PyTorch's default threading.

Solvers: LTC (fused semi-implicit Euler), LTC-Heun, LTC-RK4, LTC-Exp (exponential Euler).

Usage
-----
    python solver_training_time.py    # writes solver_training_time.csv and
                                      # results_solver_training_time.png
"""
import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import project_code1 as pc

SOLVERS = ["LTC", "LTC-Heun", "LTC-RK4", "LTC-Exp"]
TASKS = [("occupancy", 16), ("ozone", 16), ("lorenz", 16), ("traffic", 64), ("power", 64)]


def epoch_time(kind, data, bs, epochs=3):
    torch.manual_seed(0)
    model = pc.SequenceModel(kind, data["input_size"], 32, data["output_size"])
    opt = torch.optim.Adam(model.parameters(), lr=pc.LEARNING_RATES[kind])
    X, Y = (torch.from_numpy(a) for a in data["train"])
    if data["classification"]:
        lf = lambda o, y: nn.functional.cross_entropy(o.flatten(0, 1), y.flatten())
    else:
        lf = nn.functional.mse_loss
    times = []
    for e in range(epochs + 1):  # first epoch = warm-up, not counted
        t = time.perf_counter()
        perm = torch.randperm(X.shape[0])
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            lf(model(X[idx]), Y[idx]).backward()
            opt.step()
        if e:
            times.append(time.perf_counter() - t)
    return float(np.mean(times)), float(np.std(times)), sum(p.numel() for p in model.parameters())


def plot(rows, out_path):
    tasks = [t for t, _ in TASKS]
    sec = {(r[0], r[4]): float(r[5]) for r in rows}
    fig, (ax_s, ax_r) = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax in (ax_s, ax_r):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
    w = 0.8 / len(SOLVERS)
    x = np.arange(len(tasks))
    for j, kind in enumerate(SOLVERS):
        s = np.array([sec[(t, kind)] for t in tasks])
        r = s / np.array([sec[(t, "LTC")] for t in tasks])
        off = (j - (len(SOLVERS) - 1) / 2) * w
        ax_s.bar(x + off, s, w, color=pc.COLORS[kind], label=kind)
        ax_r.bar(x + off, r, w, color=pc.COLORS[kind], label=kind)
        for xi, ri in zip(x + off, r):
            ax_r.text(xi, ri, f"{ri:.1f}", ha="center", va="bottom", fontsize=7.5)
    labels = [f"{t}\n(batch {b})" for t, b in TASKS]
    ax_s.set_xticks(x, labels)
    ax_r.set_xticks(x, labels)
    ax_s.set_ylabel("Seconds per epoch")
    ax_s.set_title("Training time per epoch", loc="left", fontsize=10)
    ax_r.axhline(1, color="#6b6b6b", linewidth=0.8)
    ax_r.set_ylabel("Time relative to fused solver (LTC)")
    ax_r.set_title("Relative cost (fused = 1)", loc="left", fontsize=10)
    ax_s.legend(frameon=False)
    fig.suptitle("LTC ODE solvers: training time per epoch (32 units, 6 unfolds, CPU)", x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    rows = []
    for task, bs in TASKS:
        data = pc.TASKS[task]()
        res = {k: epoch_time(k, data, bs) for k in SOLVERS}
        print(task, f"bs={bs}", f"n_train={len(data['train'][0])}",
              f"seq_len={data['train'][0].shape[1]}",
              " | ".join(f"{k} {m:.2f}±{s:.2f}s" for k, (m, s, _) in res.items()), flush=True)
        rows += [[task, bs, len(data["train"][0]), data["train"][0].shape[1], k, f"{m:.2f}",
                  f"{s:.2f}", f"{m / res['LTC'][0]:.2f}", p] for k, (m, s, p) in res.items()]

    with open(pc.HERE / "solver_training_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "batch_size", "n_train_sequences", "seq_len", "solver",
                    "seconds_per_epoch", "std", "relative_to_fused", "parameters"])
        w.writerows(rows)
    out = pc.HERE / "results_solver_training_time.png"
    plot(rows, out)
    print(f"Saved {pc.HERE / 'solver_training_time.csv'} and {out}")


if __name__ == "__main__":
    main()
