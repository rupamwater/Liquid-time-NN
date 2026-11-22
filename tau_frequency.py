"""
AMATH 649 project: how do the learned LTC time constants depend on input frequency?

One LTC network is trained per input frequency. The input is sin(2 pi t / P + phase)
with a random phase per sequence, sampled once per unit of time, and the target is
the same sinusoid a quarter period ahead. The horizon scales with P so that the
required phase shift, and hence the difficulty of the task, is the same at every
frequency. With a fixed horizon, slow sinusoids would be trivial to predict.

Every period is trained from more than one initial tau: a dependence on the period
that survives across initial values is due to the frequency, while one that does
not is left over from the initialisation.

The cell uses f = sigmoid(...) instead of the tanh in project_code1.py. The ODE decays
at rate 1/tau + f, and with a tanh f > -1 that rate is negative as soon as tau > 1
and f < -1/tau, so x grows exponentially and the training reaches inf within one
step when tau starts at 10. With f > 0 the rate always exceeds 1/tau.

Two time constants are reported, as the median over neurons:
    learned tau   : tau = softplus(tau_raw) + 1e-3, the trained parameter
    effective tau : 1 / <1/tau + f>, with <> the mean over time and sequences

Usage
-----
    python tau_frequency.py
    python tau_frequency.py --steps 2000 --seeds 3 --tau-inits 1 10
"""

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from project_code1 import COLORS, HERE, LEARNING_RATES, LTCCell, SequenceModel

TAU_COLORS = [COLORS["LTC"], COLORS["RNN"], COLORS["LSTM"]]


class SigmoidLTCCell(LTCCell):
    """LTCCell with f > 0, so that the ODE decay rate 1/tau + f is always positive."""

    def forward(self, inp, x):
        tau = learned_tau(self)
        drive = self.w_in(inp)  # the input is held constant during the unfolding
        for _ in range(self.unfolds):
            f = torch.sigmoid(self.w_rec(x) + drive)
            x = (x + self.dt * f * self.A) / (1.0 + self.dt * (1.0 / tau + f))
        return x


def make_batch(period, n_seq, seq_len, rng):
    t = np.arange(seq_len)[None, :]
    phase = rng.uniform(0.0, 2 * np.pi, size=(n_seq, 1))
    omega = 2 * np.pi / period
    x = np.sin(omega * t + phase)[..., None]
    y = np.sin(omega * (t + period / 4) + phase)[..., None]
    return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def learned_tau(cell):
    return nn.functional.softplus(cell.tau_raw) + 1e-3


def effective_tau(cell, seq, washout):
    """1 / <1/tau + f> per neuron, with f evaluated at the start of each sample."""
    tau = learned_tau(cell)
    x = seq.new_zeros(seq.shape[0], cell.hidden_size)
    rates = []
    for t in range(seq.shape[1]):
        if t >= washout:
            rates.append(1.0 / tau + torch.sigmoid(cell.w_rec(x) + cell.w_in(seq[:, t])))
        x = cell(seq[:, t], x)
    return 1.0 / torch.stack(rates).mean((0, 1))


def train_one(period, tau_init, seed, args):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = SequenceModel("LTC", 1, args.hidden_size, 1, args.unfolds)
    cell = model.rnn = SigmoidLTCCell(1, args.hidden_size, args.unfolds)
    with torch.no_grad():
        cell.tau_raw.fill_(math.log(math.expm1(tau_init - 1e-3)))  # inverse softplus
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATES["LTC"])

    history = np.empty(args.steps)
    for step in range(args.steps):
        x, y = make_batch(period, args.batch_size, args.seq_len, rng)
        optimizer.zero_grad()
        out = model(x)
        nn.functional.mse_loss(out[:, args.washout:], y[:, args.washout:]).backward()
        optimizer.step()
        history[step] = learned_tau(cell).median().item()

    x, y = make_batch(period, 256, args.seq_len, rng)
    with torch.no_grad():
        mse = nn.functional.mse_loss(model(x)[:, args.washout:], y[:, args.washout:]).item()
        tau = learned_tau(cell).numpy().copy()
        tau_eff = effective_tau(cell, x, args.washout).numpy().copy()
    return {"period": period, "tau_init": tau_init, "seed": seed, "mse": mse,
            "tau": tau, "tau_eff": tau_eff, "history": history}


def plot_results(results, periods, tau_inits, steps, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)

    panels = [(axes[0, 0], lambda r: np.median(r["tau"]), "Learned tau (median over neurons)"),
              (axes[0, 1], lambda r: np.median(r["tau_eff"]), "Effective tau (median over neurons)"),
              (axes[1, 0], lambda r: r["mse"], "Test MSE (target variance = 0.5)")]
    for ax, value, title in panels:
        for tau_init, color in zip(tau_inits, TAU_COLORS):
            means = []
            for period in periods:
                values = [value(r) for r in results
                          if r["period"] == period and r["tau_init"] == tau_init]
                ax.scatter([period] * len(values), values, s=22, color=color, alpha=0.35,
                           linewidths=0)
                means.append(np.mean(values))
            ax.plot(periods, means, color=color, linewidth=2, marker="o", markersize=7,
                    label=f"initial tau = {tau_init:g}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(periods, [str(p) for p in periods])
        ax.minorticks_off()
        ax.set_xlabel("Input period P (samples)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(frameon=False)

    ax = axes[1, 1]
    blues = plt.cm.Blues(np.linspace(0.35, 1.0, len(periods)))
    for period, color in zip(periods, blues):
        curves = [r["history"] for r in results
                  if r["period"] == period and r["tau_init"] == tau_inits[0]]
        ax.plot(np.arange(1, steps + 1), np.mean(curves, axis=0), color=color, linewidth=2,
                label=f"P = {period}")
    ax.set_xlabel("Training step")
    ax.set_title(f"Learned tau during training, initial tau = {tau_inits[0]:g} (mean over seeds)",
                 loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("LTC time constants vs. input period", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--periods", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128])
    parser.add_argument("--tau-inits", type=float, nargs="+", default=[1.0, 10.0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--washout", type=int, default=64,
                        help="initial samples of each sequence left out of the loss")
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--unfolds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-name", default="tau_frequency",
                        help="saves <name>.npz and results_<name>.png")
    args = parser.parse_args()

    jobs = [(period, tau_init, seed) for period in args.periods
            for tau_init in args.tau_inits for seed in range(args.seeds)]
    results = []
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(train_one, *job, args) for job in jobs]
        for done, future in enumerate(futures, 1):
            r = future.result()
            results.append(r)
            print(f"[{done}/{len(jobs)}] P={r['period']:3d} tau0={r['tau_init']:g} "
                  f"seed {r['seed']}: tau={np.median(r['tau']):.3f} "
                  f"eff={np.median(r['tau_eff']):.3f} mse={r['mse']:.2e} "
                  f"({time.time() - start:.0f}s)", flush=True)

    print(f"\n{'P':>4s} {'tau0':>5s} {'tau':>15s} {'tau_eff':>15s} {'mse':>10s}")
    for period in args.periods:
        for tau_init in args.tau_inits:
            rs = [r for r in results if r["period"] == period and r["tau_init"] == tau_init]
            tau = [np.median(r["tau"]) for r in rs]
            eff = [np.median(r["tau_eff"]) for r in rs]
            print(f"{period:4d} {tau_init:5g} {np.mean(tau):7.3f} ± {np.std(tau):5.3f} "
                  f"{np.mean(eff):7.3f} ± {np.std(eff):5.3f} "
                  f"{np.mean([r['mse'] for r in rs]):10.2e}")

    np.savez(HERE / f"{args.out_name}.npz",
             period=[r["period"] for r in results], tau_init=[r["tau_init"] for r in results],
             seed=[r["seed"] for r in results], mse=[r["mse"] for r in results],
             tau=np.stack([r["tau"] for r in results]),
             tau_eff=np.stack([r["tau_eff"] for r in results]),
             history=np.stack([r["history"] for r in results]))
    out_path = HERE / f"results_{args.out_name}.png"
    plot_results(results, args.periods, args.tau_inits, args.steps, out_path)
    print(f"\nFigure saved to {out_path}")


if __name__ == "__main__":
    main()
