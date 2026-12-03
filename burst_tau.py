"""
AMATH 649 project: how the LTC effective time constant follows calm vs. bursty input.

The input alternates between segments of random length (SEG_MIN..SEG_MAX samples):
    calm   : A * sin(2 pi t / 80 + phase)  + small noise   (slow; A = --calm-amp, default 0.3)
    bursty : 1.0 * sin(2 pi t / P + phase),  P ~ U(4, 8)   (fast, amplitude 1)
With --calm-amp 1 both segment types have the same amplitude and differ only in frequency.
An LTC network (the sigmoid cell of tau_frequency.py) is trained to predict the next
sample. Afterwards the instantaneous effective time constant of every neuron,

    tau_eff(t) = 1 / (1/tau + f(x(t), I(t))),

is recorded along a test sequence (f evaluated at the start of each sample, as in
tau_frequency.effective_tau). The same is done for the untrained network, to separate
what training adds from what the LTC form does on its own.

Usage
-----
    python burst_tau.py
    python burst_tau.py --steps 500 --tau-inits 1 10
    python burst_tau.py --plot-only        # redraw from burst_tau.pkl
    python burst_tau.py --calm-amp 1       # equal amplitudes -> burst_tau_amp1.pkl / results_burst_tau_amp1.png
"""

import argparse
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from project_code1 import COLORS, HERE, LEARNING_RATES, LTCCell, SequenceModel
from tau_frequency import learned_tau

SEG_MIN, SEG_MAX = 100, 200
TAU_COLORS = [COLORS["LTC"], COLORS["RNN"], COLORS["LSTM"]]
BURST_SHADE = "#f3e3d6"
INK, MUTED = "#222222", "#6b6b6b"


def make_signal(n_seq, seq_len, rng, start_bursty=None, calm_amp=0.3):
    """Return input (n, T, 1), next-sample target (n, T, 1) and burst mask (n, T)."""
    total = seq_len + 1
    sig = np.empty((n_seq, total))
    mask = np.zeros((n_seq, total), dtype=bool)
    for i in range(n_seq):
        bursty = rng.random() < 0.5 if start_bursty is None else start_bursty
        t0 = 0
        while t0 < total:
            n = min(int(rng.integers(SEG_MIN, SEG_MAX + 1)), total - t0)
            t = np.arange(n)
            phase = rng.uniform(0, 2 * np.pi)
            if bursty:
                period = rng.uniform(4, 8)
                seg = np.sin(2 * np.pi * t / period + phase) + 0.05 * rng.standard_normal(n)
                mask[i, t0:t0 + n] = True
            else:
                seg = calm_amp * np.sin(2 * np.pi * t / 80 + phase) + 0.02 * rng.standard_normal(n)
            sig[i, t0:t0 + n] = seg
            t0 += n
            bursty = not bursty
    x = torch.from_numpy(sig[:, :-1, None]).float()
    y = torch.from_numpy(sig[:, 1:, None]).float()
    return x, y, mask[:, :-1]


def tau_eff_trace(cell, seq):
    """Instantaneous tau_eff, shape (batch, time, neurons)."""
    tau = learned_tau(cell)
    x = seq.new_zeros(seq.shape[0], cell.hidden_size)
    out = []
    for t in range(seq.shape[1]):
        f = torch.sigmoid(cell.w_rec(x) + cell.w_in(seq[:, t]))
        out.append(1.0 / (1.0 / tau + f))
        x = cell(seq[:, t], x)
    return torch.stack(out, dim=1)


def build(tau_init, args):
    model = SequenceModel("LTC", 1, args.hidden_size, 1, args.unfolds)
    model.rnn = LTCCell(1, args.hidden_size, args.unfolds)
    with torch.no_grad():
        model.rnn.tau_raw.fill_(math.log(math.expm1(tau_init - 1e-3)))
    return model


def analyse(model, x, y, mask, washout):
    """Prediction, tau_eff traces and calm/bursty means per neuron."""
    with torch.no_grad():
        pred = model(x)
        trace = tau_eff_trace(model.rnn, x).numpy()
    m = mask[:, washout:]
    tr = trace[:, washout:]
    return {"pred": pred.numpy(), "trace": trace,
            "mse": nn.functional.mse_loss(pred[:, washout:], y[:, washout:]).item(),
            "calm": tr[~m].mean(0), "burst": tr[m].mean(0),
            "tau": learned_tau(model.rnn).detach().numpy().copy()}


def train_one(tau_init, args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build(tau_init, args)

    test_rng = np.random.default_rng(1234)  # same test data for every run
    x_test, y_test, m_test = make_signal(args.test_seqs, args.test_len, test_rng,
                                         calm_amp=args.calm_amp)
    untrained = analyse(model, x_test, y_test, m_test, args.washout)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATES["LTC"])
    start = time.time()
    for step in range(args.steps):
        x, y, _ = make_signal(args.batch_size, args.seq_len, rng, calm_amp=args.calm_amp)
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(model(x)[:, args.washout:], y[:, args.washout:])
        loss.backward()
        optimizer.step()
        if (step + 1) % 250 == 0:
            print(f"  tau0={tau_init:g} step {step + 1}: loss {loss.item():.2e} "
                  f"({time.time() - start:.0f}s)", flush=True)

    trained = analyse(model, x_test, y_test, m_test, args.washout)
    return {"tau_init": tau_init, "untrained": untrained, "trained": trained,
            "x": x_test.numpy()[..., 0], "y": y_test.numpy()[..., 0], "mask": m_test}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)


def shade_bursts(ax, mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(a, b, color=BURST_SHADE, linewidth=0, zorder=0)


def plot(results, args, out_path):
    n = len(results)
    fig = plt.figure(figsize=(13, 2.6 * (n + 1)))
    gs = fig.add_gridspec(n + 1, 2, width_ratios=[3.2, 1], hspace=0.45, wspace=0.22)
    seq = 0
    mask = results[0]["mask"][seq]
    t = np.arange(mask.size)

    ax0 = fig.add_subplot(gs[0, 0])
    style(ax0)
    shade_bursts(ax0, mask)
    ax0.plot(t, results[0]["y"][seq], color=MUTED, linewidth=1.2, label="target (next sample)")
    ax0.plot(t, results[-1]["trained"]["pred"][seq, :, 0], color=INK, linewidth=0.8,
             linestyle=(0, (3, 2)), label=f"LTC prediction (initial tau = {results[-1]['tau_init']:g})")
    ax0.set_title("Input (bursty segments shaded)", loc="left", fontsize=10)
    ax0.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    ax0.set_xlim(0, t[-1])

    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    lines = ["Mean tau_eff per segment type", "(median over neurons, test set)", ""]
    for r in results:
        for key in ("untrained", "trained"):
            a = r[key]
            lines.append(f"tau0={r['tau_init']:<3g} {key:>9s}:  calm {np.median(a['calm']):5.2f}"
                         f"   bursty {np.median(a['burst']):5.2f}")
    ax.text(0, 0.95, "\n".join(lines), va="top", fontsize=8.5, family="monospace", color=INK)

    for row, (r, color) in enumerate(zip(results, TAU_COLORS), start=1):
        tr = r["trained"]["trace"][seq]  # (time, neurons)
        ax = fig.add_subplot(gs[row, 0], sharex=ax0)
        style(ax)
        shade_bursts(ax, mask)
        # A few individual neurons, chosen as the ones that react most to bursts.
        react = np.abs(r["trained"]["burst"] - r["trained"]["calm"])
        for k in np.argsort(react)[-4:]:
            ax.plot(t, tr[:, k], color=color, linewidth=0.6, alpha=0.3)
        q25, med, q75 = np.percentile(tr, [25, 50, 75], axis=1)
        ax.fill_between(t, q25, q75, color=color, alpha=0.18, linewidth=0)
        ax.plot(t, med, color=color, linewidth=2, label="median")
        ax.axhline(np.median(r["trained"]["tau"]), color=MUTED, linewidth=1,
                   linestyle=(0, (4, 3)), label="learned tau")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=(2.0, 5.0)))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.tick_params(which="both", labelsize=8, colors=MUTED)
        ax.set_ylabel("tau_eff", fontsize=9, color=MUTED)
        ax.plot([], [], color=color, linewidth=0.6, alpha=0.5, label="4 most reactive neurons")
        ax.fill_between([], [], [], color=color, alpha=0.18, linewidth=0, label="25-75% of neurons")
        ax.set_title(f"tau_eff, initial tau = {r['tau_init']:g}", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1, 1), ncol=4, columnspacing=1.2, handlelength=1.6)
        if row == n:
            ax.set_xlabel("Time step")

        ax = fig.add_subplot(gs[row, 1])
        style(ax)
        for key, alpha, label in (("untrained", 0.35, "untrained"), ("trained", 1.0, "trained")):
            c, b = r[key]["calm"], r[key]["burst"]
            ax.scatter(c, b, s=22, color=color, alpha=alpha, linewidths=0, label=label)
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("mean tau_eff, calm", fontsize=9, color=MUTED)
        ax.set_ylabel("mean tau_eff, bursty", fontsize=9, color=MUTED)
        ax.set_title("Per neuron (below line = faster in bursts)", loc="left", fontsize=9)
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle(f"LTC effective time constant on calm vs. bursty input "
                 f"(calm amplitude {args.calm_amp:g}, bursty amplitude 1)", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tau-inits", type=float, nargs="+", default=[1.0, 10.0])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=600)
    parser.add_argument("--washout", type=int, default=50)
    parser.add_argument("--test-len", type=int, default=1200)
    parser.add_argument("--test-seqs", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--unfolds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calm-amp", type=float, default=0.3,
                        help="amplitude of the calm (slow) wave; the bursty wave has amplitude 1")
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw the figure from burst_tau.pkl without training")
    args = parser.parse_args()
    suffix = "" if args.calm_amp == 0.3 else f"_amp{args.calm_amp:g}"
    store = HERE / f"burst_tau{suffix}.pkl"

    if args.plot_only:
        with open(store, "rb") as fh:
            results = pickle.load(fh)
    else:
        with ProcessPoolExecutor(len(args.tau_inits)) as pool:
            results = list(pool.map(train_one, args.tau_inits, [args] * len(args.tau_inits)))
        for r in results:  # keep only the plotted sequence to keep the file small
            for key in ("untrained", "trained"):
                r[key]["trace"] = r[key]["trace"][:1]
                r[key]["pred"] = r[key]["pred"][:1]
            for key in ("x", "y", "mask"):
                r[key] = r[key][:1]
        with open(store, "wb") as fh:
            pickle.dump(results, fh)

    print(f"\n{'tau0':>5s} {'net':>9s} {'mse':>9s} {'tau':>7s} {'calm':>7s} {'bursty':>7s} "
          f"{'ratio':>6s} {'faster':>7s} {'Wilcoxon p':>11s}")
    for r in results:
        for key in ("untrained", "trained"):
            a = r[key]
            ratio = np.median(a["burst"] / a["calm"])
            faster = np.mean(a["burst"] < a["calm"])
            p = stats.wilcoxon(a["calm"], a["burst"]).pvalue
            print(f"{r['tau_init']:5g} {key:>9s} {a['mse']:9.2e} {np.median(a['tau']):7.3f} "
                  f"{np.median(a['calm']):7.3f} {np.median(a['burst']):7.3f} {ratio:6.3f} "
                  f"{faster:7.0%} {p:11.1e}")
    print("calm/bursty = median over neurons of the mean tau_eff in that kind of segment;\n"
          "ratio = median over neurons of bursty/calm; faster = share of neurons whose\n"
          "tau_eff is shorter in bursts; Wilcoxon = paired test over neurons. "
          f"Input variance: calm {args.calm_amp ** 2 / 2 + 0.02 ** 2:.3g}, bursty ~0.5.")

    out = HERE / f"results_burst_tau{suffix}.png"
    plot(results, args, out)
    print(f"\nFigure saved to {out}")


if __name__ == "__main__":
    main()
