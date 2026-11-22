"""
AMATH 649 project: LTC vs. RNN, LSTM and GRU on noisy inputs.

Gaussian noise of standard deviation SIGMA is added to the (standardised) inputs;
the targets stay clean, so a model has to see through the noise. Two settings:

    A  noisy data : train, validation and test inputs are all noisy (fixed noise,
                    drawn once per noise level). How well does a model learn from
                    noisy measurements?
    B  robustness : train and validate on clean inputs, test on noisy inputs. How
                    gracefully does a model trained on clean data degrade?

Every model has 32 hidden units and the paper's learning rate (LTC 0.01, others
0.001); the test score is taken at the epoch with the best validation score, and
results are mean +/- std over seeds, as in project_code1.py.

Usage
-----
    python noise_robustness.py                         # lorenz and occupancy
    python noise_robustness.py --tasks lorenz --seeds 3 --epochs 50
    python noise_robustness.py --plot-only             # redraw from noise_robustness.csv
"""

import argparse
import copy
import csv
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from project_code1 import COLORS, HERE, LEARNING_RATES, TASKS, SequenceModel, evaluate, metric_of

MODELS = ["LTC", "RNN", "LSTM", "GRU"]
SIGMAS = [0.0, 0.25, 0.5, 1.0]
CSV_PATH = HERE / "noise_robustness.csv"


def add_noise(x, sigma, seed):
    """Inputs plus fixed Gaussian noise (the same noise for every model and seed)."""
    if sigma == 0:
        return x
    rng = np.random.default_rng(seed)
    return (x + sigma * rng.standard_normal(x.shape)).astype(np.float32)


def train_and_test(task, kind, seed, setting, sigma, epochs, batch_size):
    """Returns {test sigma: test metric} for one trained model."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = TASKS[task]()
    classification, metric = data["classification"], metric_of(data)

    # Setting A: everything noisy at `sigma`. Setting B: clean training, every sigma at test.
    train_sigma = sigma if setting == "A" else 0.0
    to_t = lambda a: torch.from_numpy(a)
    train_x = to_t(add_noise(data["train"][0], train_sigma, 1))
    valid_x = to_t(add_noise(data["valid"][0], train_sigma, 2))
    train_y, valid_y = to_t(data["train"][1]), to_t(data["valid"][1])
    test_y = to_t(data["test"][1])
    test_sigmas = [sigma] if setting == "A" else SIGMAS
    test_x = {s: to_t(add_noise(data["test"][0], s, 3)) for s in test_sigmas}

    model = SequenceModel(kind, data["input_size"], 32, data["output_size"])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATES[kind])
    if classification:
        loss_fn = lambda out, y: nn.functional.cross_entropy(out.flatten(0, 1), y.flatten())
    else:
        loss_fn = nn.functional.mse_loss
    better = (lambda a, b: a > b) if classification else (lambda a, b: a < b)

    best_valid, best_state = None, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(train_x.shape[0])
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss_fn(model(train_x[idx]), train_y[idx]).backward()
            optimizer.step()
        v = evaluate(model, valid_x, valid_y, classification, metric)
        if best_valid is None or better(v, best_valid):
            best_valid, best_state = v, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)  # the epoch with the best validation score
    return {s: evaluate(model, x, test_y, classification, metric) for s, x in test_x.items()}


def run_job(job):
    task, kind, seed, setting, sigma, epochs, batch_size = job
    start = time.time()
    scores = train_and_test(task, kind, seed, setting, sigma, epochs, batch_size)
    rows = [{"task": task, "setting": setting, "model": kind, "seed": seed,
             "train_sigma": sigma if setting == "A" else 0.0, "test_sigma": s, "score": v}
            for s, v in scores.items()]
    print(f"  {task:9s} {setting} {kind:4s} sigma={sigma:<4g} seed {seed}: "
          + ", ".join(f"{s:g}->{v:.4g}" for s, v in scores.items())
          + f" ({time.time() - start:.0f}s)", flush=True)
    return rows


def summarise(rows, tasks):
    print()
    for task in tasks:
        metric = "accuracy" if task == "occupancy" else "MSE"
        for setting, title in (("A", "A: noisy train + test"), ("B", "B: clean train, noisy test")):
            print(f"{task} — {title} — test {metric}, mean ± std over seeds")
            print(f"{'sigma':>6s} " + " ".join(f"{m:>20s}" for m in MODELS))
            for s in SIGMAS:
                cells = []
                for m in MODELS:
                    v = np.array([r["score"] for r in rows if r["task"] == task
                                  and r["setting"] == setting and r["model"] == m
                                  and r["test_sigma"] == s])
                    cells.append(f"{v.mean():.4g} ± {v.std():.2g}" if v.size else "-")
                print(f"{s:6g} " + " ".join(f"{c:>20s}" for c in cells))
            print()


def plot(rows, tasks, out_path):
    fig, axes = plt.subplots(len(tasks), 2, figsize=(11, 4 * len(tasks)), squeeze=False)
    for row, task in enumerate(tasks):
        classification = task == "occupancy"
        metric = "accuracy" if classification else "MSE"
        for col, (setting, title) in enumerate((("A", "A: noisy training and test data"),
                                                ("B", "B: trained clean, tested noisy"))):
            ax = axes[row, col]
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
            ax.set_axisbelow(True)
            for j, m in enumerate(MODELS):
                means, stds = [], []
                for s in SIGMAS:
                    v = np.array([r["score"] for r in rows if r["task"] == task
                                  and r["setting"] == setting and r["model"] == m
                                  and r["test_sigma"] == s])
                    means.append(v.mean())
                    stds.append(v.std())
                xs = np.array(SIGMAS) + (j - 1.5) * 0.012  # small offset so bars don't overlap
                ax.errorbar(xs, means, yerr=stds, color=COLORS[m], marker="o", markersize=5,
                            linewidth=2, capsize=3, label=m)
            ax.set_xticks(SIGMAS)
            ax.set_xlabel("Input noise σ (in units of the input's standard deviation)")
            ax.set_ylabel(f"Test {metric}" + (" (higher is better)" if classification
                                              else " (lower is better)"))
            if not classification:
                ax.set_yscale("log")
            ax.set_title(f"{task} — {title}", loc="left", fontsize=10)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("LTC vs. RNN, LSTM, GRU under input noise (mean ± std over seeds)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", nargs="+", default=["lorenz", "occupancy"],
                        choices=["lorenz", "occupancy"])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        with open(CSV_PATH) as fh:
            rows = [{**r, "seed": int(r["seed"]), "train_sigma": float(r["train_sigma"]),
                     "test_sigma": float(r["test_sigma"]), "score": float(r["score"])}
                    for r in csv.DictReader(fh)]
    else:
        jobs = []
        for task in args.tasks:
            for kind in MODELS:
                for seed in range(args.seeds):
                    jobs.append((task, kind, seed, "B", 0.0, args.epochs, args.batch_size))
                    for sigma in SIGMAS[1:]:  # setting A at sigma = 0 is setting B's clean test
                        jobs.append((task, kind, seed, "A", sigma, args.epochs, args.batch_size))
        jobs.sort(key=lambda j: j[1] != "LTC")  # start the slow LTC jobs first
        print(f"{len(jobs)} training runs on {args.workers} workers")
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for rs in pool.map(run_job, jobs) for r in rs]
        # setting A at sigma = 0 (clean train and test) is the same as setting B at sigma = 0
        rows += [{**r, "setting": "A"} for r in rows
                 if r["setting"] == "B" and r["test_sigma"] == 0.0]
        with open(CSV_PATH, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Results saved to {CSV_PATH}")

    summarise(rows, args.tasks)
    out = HERE / "results_noise_robustness.png"
    plot(rows, args.tasks, out)
    print(f"Figure saved to {out}")


if __name__ == "__main__":
    main()
