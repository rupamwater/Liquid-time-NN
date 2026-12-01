"""
AMATH 649 project: does gradient-norm clipping help the LTC?

The fused-solver LTC is trained on one task with and without clipping of the global
gradient norm (torch.nn.utils.clip_grad_norm_), with everything else as in
project_code1.py (32 hidden units, Adam at lr 0.01, test score at the best validation
epoch, mean +/- std over seeds). The pre-clipping gradient norms are recorded so the
report shows how often each threshold actually triggered.

Thresholds are given in units of the gradient norm. On Lorenz the unclipped LTC has
gradient norms of ~0.15 in the first epochs and ~0.013 (median) after epoch 20, so the
conventional threshold of 1.0 never triggers; the defaults below are chosen to bite.

Usage
-----
    python clip_comparison.py                              # lorenz, clip 0.05 and 0.02
    python clip_comparison.py --task traffic --batch-size 64 --epochs 30 --clips 0.1
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import project_code1 as pc

CLIP_COLORS = ["#c0392b", "#d4a017", "#9b59b6"]


def run(args_tuple):
    task, clip, seed, epochs, batch_size = args_tuple
    torch.set_num_threads(1)
    data = pc.TASKS[task]()
    norms = []
    start = time.time()
    test, curve, _ = pc.train_one("LTC", data, seed, epochs, batch_size, 32, clip=clip, grad_norms=norms)
    norms = np.array(norms)
    clipped = float((norms > clip).mean()) if clip is not None else 0.0
    return clip, seed, test, curve, clipped, time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", choices=sorted(pc.TASKS), default="lorenz")
    parser.add_argument("--clips", type=float, nargs="+", default=[0.05, 0.02])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    settings = [None] + args.clips
    label = {c: "LTC" if c is None else f"LTC clip={c:g}" for c in settings}
    for c, color in zip(args.clips, CLIP_COLORS):
        pc.COLORS[label[c]] = color

    jobs = [(args.task, c, s, args.epochs, args.batch_size) for c in settings for s in range(args.seeds)]
    results = {label[c]: {"test": [], "curves": [], "clipped": []} for c in settings}
    with ProcessPoolExecutor(args.workers) as pool:
        for clip, seed, test, curve, clipped, secs in pool.map(run, jobs):
            r = results[label[clip]]
            r["test"].append(test)
            r["curves"].append(curve)
            r["clipped"].append(clipped)
            print(f"  {label[clip]:15s} seed {seed}: test = {test:.4g}  "
                  f"steps clipped = {100 * clipped:.1f}%  ({secs:.0f}s)", flush=True)

    metric = pc.metric_of(pc.TASKS[args.task]())
    print(f"\n{args.task}: test {metric} at best validation epoch, mean ± std over {args.seeds} seeds")
    print(f"{'Setting':15s} {metric:>22s}   steps clipped")
    for name, r in results.items():
        t = np.array(r["test"])
        print(f"{name:15s} {t.mean():12.3e} ± {t.std():.2e}   {100 * np.mean(r['clipped']):5.1f}%")

    out = pc.HERE / f"results_{args.task}_clip.png"
    pc.plot_results(results, args.task, metric, out)
    print(f"\nFigure saved to {out}")


if __name__ == "__main__":
    main()
