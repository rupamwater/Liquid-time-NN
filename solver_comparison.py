"""
AMATH 649 project: accuracy and training time per epoch of the four LTC ODE solvers.

Solvers (all with the sigmoid gate of project_code1.LTCCell, 32 hidden units, 6 unfolds):
    LTC       fused semi-implicit Euler (Eq. 3 of the paper)
    LTC-Heun  Heun / explicit trapezoidal rule (2nd order)
    LTC-RK4   classical 4th-order Runge-Kutta
    LTC-Exp   exponential Euler

Accuracy: the same protocol as `project_code1.py --models LTC LTC-Heun LTC-RK4 LTC-Exp`
(test score at the best validation epoch, mean +/- std over seeds). The seeds are trained
in parallel, one CPU thread each.

Time per epoch: measured separately, one solver at a time, in a single process with one
CPU thread and nothing else running, so the solvers are timed under identical conditions.
Each value is the mean (+/- std) of the training pass of TIME_EPOCHS epochs after one
warm-up epoch; validation and test evaluation are not included.

Usage
-----
    python solver_comparison.py                     # occupancy, 100 epochs, 5 seeds
    python solver_comparison.py --task lorenz --epochs 50 --seeds 3
Writes results_<task>_solvers_time.png and solver_comparison_<task>.csv.
"""

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import project_code1 as pc

SOLVERS = ["LTC", "LTC-Heun", "LTC-RK4", "LTC-Exp"]
TIME_EPOCHS = 10


def _accuracy_job(job):
    kind, task, seed, args = job
    torch.set_num_threads(1)
    data = pc.TASKS[task]()
    start = time.time()
    test, curve, n_params = pc.train_one(kind, data, seed, args.epochs, args.batch_size,
                                         args.hidden_size, args.unfolds)
    print(f"  {kind:8s} seed {seed}: test {pc.metric_of(data)} = {test:.4f} "
          f"({time.time() - start:.0f}s)", flush=True)
    return kind, seed, test, curve, n_params


def time_solver(kind, data, args):
    """Seconds per training epoch, measured with one thread after one warm-up epoch."""
    times = []
    pc.train_one(kind, data, 0, TIME_EPOCHS + 1, args.batch_size, args.hidden_size,
                 args.unfolds, epoch_times=times)
    return np.array(times[1:])


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)


def plot(results, task, metric, out_path):
    fig, (ax_curve, ax_test, ax_time) = plt.subplots(
        1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [2, 1, 1]})
    for ax in (ax_curve, ax_test, ax_time):
        style(ax)
    pct = metric == "accuracy"
    scale = 100.0 if pct else 1.0

    for kind in SOLVERS:
        curves = np.array(results[kind]["curves"]) * scale
        ep = np.arange(1, curves.shape[1] + 1)
        mean, std = curves.mean(0), curves.std(0)
        ax_curve.plot(ep, mean, color=pc.COLORS[kind], linewidth=2, label=kind)
        ax_curve.fill_between(ep, mean - std, mean + std, color=pc.COLORS[kind], alpha=0.15,
                              linewidth=0)
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel(f"Validation {metric}" + (" (%)" if pct else ""))
    ax_curve.set_title("Validation curve (mean ± std over seeds)", loc="left", fontsize=10)
    ax_curve.legend(frameon=False)
    if metric == "MSE":
        ax_curve.set_yscale("log")
        ax_test.set_yscale("log")

    for i, kind in enumerate(SOLVERS):
        s = np.array(results[kind]["test"]) * scale
        ax_test.errorbar(i, s.mean(), yerr=s.std(), fmt="o", markersize=8, color=pc.COLORS[kind],
                         capsize=4, linewidth=2)
        ax_test.annotate(f"{s.mean():.2f}" if pct else f"{s.mean():.2e}", (i, s.mean()),
                         xytext=(9, 0), textcoords="offset points", va="center", fontsize=8.5,
                         color=pc.COLORS[kind])
    ax_test.set_xticks(range(len(SOLVERS)), SOLVERS)
    ax_test.set_xlim(-0.6, len(SOLVERS) - 0.2)
    ax_test.set_ylabel(f"Test {metric}" + (" (%)" if pct else ""))
    ax_test.set_title("Test score at best validation epoch", loc="left", fontsize=10)

    base = results["LTC"]["time"].mean()
    for i, kind in enumerate(SOLVERS):
        t = results[kind]["time"]
        ax_time.bar(i, t.mean(), yerr=t.std(), color=pc.COLORS[kind], width=0.6, capsize=4,
                    error_kw={"linewidth": 1.2})
        ax_time.text(i, t.mean() + t.std(), f"{t.mean():.2f}s\n×{t.mean() / base:.1f}",
                     ha="center", va="bottom", fontsize=8.5)
    ax_time.set_xticks(range(len(SOLVERS)), SOLVERS)
    ax_time.set_ylabel("Seconds per epoch")
    ax_time.set_ylim(0, max(results[k]["time"].mean() for k in SOLVERS) * 1.3)
    ax_time.set_title("Training time per epoch (1 CPU thread)", loc="left", fontsize=10)

    fig.suptitle(f"LTC ODE solvers on '{task}': accuracy and training time", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", choices=sorted(pc.TASKS), default="occupancy")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--unfolds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    args = parser.parse_args()

    data = pc.TASKS[args.task]()
    metric = pc.metric_of(data)
    print(f"Task: {args.task} | {args.epochs} epochs, {args.seeds} seeds, "
          f"batch {args.batch_size}, {args.hidden_size} hidden units, {args.unfolds} unfolds")

    # 1) Time per epoch: one solver at a time, one thread, nothing else running.
    torch.set_num_threads(1)
    results = {k: {"test": [], "curves": []} for k in SOLVERS}
    print("\nTiming (1 thread, serial):")
    for kind in SOLVERS:
        results[kind]["time"] = time_solver(kind, data, args)
        print(f"  {kind:8s} {results[kind]['time'].mean():.3f} ± "
              f"{results[kind]['time'].std():.3f} s/epoch", flush=True)

    # 2) Accuracy: all seeds of all solvers, in parallel. Seeds are interleaved across solvers.
    print(f"\nTraining ({args.workers} parallel workers):")
    jobs = [(k, args.task, s, args) for s in range(args.seeds) for k in SOLVERS]
    with ProcessPoolExecutor(args.workers) as pool:
        for kind, seed, test, curve, n_params in pool.map(_accuracy_job, jobs):
            results[kind]["test"].append(test)
            results[kind]["curves"].append(curve)
            results[kind]["params"] = n_params

    direction = "higher is better" if data["classification"] else "lower is better"
    base = results["LTC"]["time"].mean()
    print(f"\nTest {metric} ({direction}), mean ± std over {args.seeds} seeds")
    print(f"{'Solver':9s} {'Params':>6s} {'Test ' + metric:>18s} {'s/epoch':>15s} {'vs fused':>9s}")
    rows = []
    for kind in SOLVERS:
        s, t = np.array(results[kind]["test"]), results[kind]["time"]
        score = (f"{100 * s.mean():.2f}% ± {100 * s.std():.2f}" if metric == "accuracy"
                 else f"{s.mean():.3g} ± {s.std():.2g}")
        print(f"{kind:9s} {results[kind]['params']:6d} {score:>18s} "
              f"{t.mean():8.3f} ± {t.std():.3f} {t.mean() / base:8.2f}x")
        rows.append([kind, results[kind]["params"], f"{s.mean():.5f}", f"{s.std():.5f}",
                     " ".join(f"{v:.5f}" for v in s), f"{t.mean():.4f}", f"{t.std():.4f}",
                     f"{t.mean() / base:.3f}"])

    csv_path = pc.HERE / f"solver_comparison_{args.task}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["solver", "parameters", f"test_{metric}_mean", f"test_{metric}_std",
                    "test_per_seed", "seconds_per_epoch_mean", "seconds_per_epoch_std",
                    "time_vs_fused"])
        w.writerows(rows)
    out = pc.HERE / f"results_{args.task}_solvers_time.png"
    plot(results, args.task, metric, out)
    print(f"\nSaved {csv_path}\nFigure saved to {out}")


if __name__ == "__main__":
    main()
