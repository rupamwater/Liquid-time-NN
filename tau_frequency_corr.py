"""
AMATH 649 project: correlation between input frequency (Hz) and the LTC time constants.

Reads the .npz written by tau_frequency.py and converts each period P (samples) into a
frequency f = FS / P, with an assumed sampling rate FS (default 1000 Hz, one sample per
millisecond, so P = 100, 50, 20, 10 are 10, 20, 50, 100 Hz).

For each initial tau, the Pearson and Spearman correlations between frequency and the
learned / effective tau are computed over the individual runs (one point per seed and
frequency, each the median over neurons).

Usage
-----
    python tau_frequency.py --periods 10 20 50 100 --out-name tau_frequency_hz
    python tau_frequency_corr.py --data tau_frequency_hz.npz
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from project_code1 import COLORS, HERE

TAU_COLORS = [COLORS["LTC"], COLORS["RNN"], COLORS["LSTM"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="tau_frequency_hz.npz")
    parser.add_argument("--fs", type=float, default=1000.0, help="sampling rate in Hz")
    parser.add_argument("--out", default="results_tau_frequency_corr.png")
    args = parser.parse_args()

    d = np.load(HERE / args.data)
    freq = args.fs / d["period"]
    values = {"Learned tau": np.median(d["tau"], axis=1),
              "Effective tau": np.median(d["tau_eff"], axis=1)}
    tau_inits = np.unique(d["tau_init"])
    freqs = np.unique(freq)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    print(f"Sampling rate {args.fs:g} Hz; n = runs per initial tau\n")
    print(f"{'quantity':14s} {'tau0':>5s} {'n':>3s} {'Pearson r':>10s} {'p':>9s} "
          f"{'Spearman':>9s} {'p':>9s}")
    for ax, (name, v) in zip(axes, values.items()):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        lines = []
        for tau_init, color in zip(tau_inits, TAU_COLORS):
            m = d["tau_init"] == tau_init
            r, p = stats.pearsonr(freq[m], v[m])
            rho, p_s = stats.spearmanr(freq[m], v[m])
            print(f"{name:14s} {tau_init:5g} {m.sum():3d} {r:10.3f} {p:9.2e} "
                  f"{rho:9.3f} {p_s:9.2e}")
            ax.scatter(freq[m], v[m], s=22, color=color, alpha=0.35, linewidths=0)
            means = [v[m & (freq == f)].mean() for f in freqs]
            ax.plot(freqs, means, color=color, linewidth=2, marker="o", markersize=7,
                    label=f"initial tau = {tau_init:g}")
            lines.append(f"tau0={tau_init:g}: r = {r:+.2f} (p={p:.1g}), "
                         f"rho = {rho:+.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(freqs, [f"{f:g}" for f in freqs])
        ax.minorticks_off()
        ax.set_xlabel(f"Input frequency (Hz), sampled at {args.fs:g} Hz")
        ax.set_title(f"{name} (median over neurons)", loc="left", fontsize=10)
        ax.legend(frameon=False, loc="center right")
        ax.text(0.02, 0.5, "\n".join(lines), transform=ax.transAxes, fontsize=8,
                va="center", color="#444")

    fig.suptitle("LTC time constants vs. input frequency", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    out = HERE / args.out
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out}")


if __name__ == "__main__":
    main()
