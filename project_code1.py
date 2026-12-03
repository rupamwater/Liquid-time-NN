"""
AMATH 649 project: Liquid Time-constant (LTC) networks vs. vanilla RNN and LSTM.

Reference
---------
R. Hasani, M. Lechner, A. Amini, D. Rus, R. Grosu,
"Liquid Time-constant Networks", AAAI 2021.

The LTC hidden state follows the ODE (Eq. 1 of the paper)

    dx/dt = -[1/tau + f(x, I, t, theta)] * x + f(x, I, t, theta) * A,

and is integrated with the fused (semi-implicit Euler) solver of Eq. 3 / Algorithm 1

    x(t + dt) = (x(t) + dt * f * A) / (1 + dt * (1/tau + f)),

unfolded L = 6 times per input sample and trained with BPTT.

Stability. f = sigmoid(...) lies in (0, 1) and tau > 0, which are the assumptions
behind the paper's guarantees:
  * Theorem 1: the system time constant tau / (1 + tau * f) lies in [tau / (1 + tau), tau].
  * Theorem 2: started from x = 0, every neuron stays in [min(0, A), max(0, A)].
The fused and exponential-Euler solvers keep the Theorem 2 bounds for any dt and tau,
because each step is a convex combination of x, A and 0. Explicit solvers keep them
only while dt * (1/tau + f) <= 1, so the Heun and RK4 cells bound tau below by
dt / (1 - dt) (0.2 for 6 unfolds). Heun is then bound-preserving outright (it is a
strong-stability-preserving method); classical RK4 is not SSP and is additionally
projected back onto the bounds after each step.

Experimental protocol (Section 6 of the paper): every model has 32 hidden units,
is trained with Adam, the test score is taken at the epoch with the best
validation score, and results are reported as mean +/- std over 5 seeds.

Tasks
-----
occupancy : room-occupancy detection from sensor streams (UCI), one of the
            time-series benchmarks in Table 3 of the paper. Per-step binary
            classification, metric = accuracy. Downloaded on first use.
traffic   : hourly traffic volume on Interstate 94 (UCI Metro Interstate Traffic
            Volume), Table 3 of the paper. Per-step regression of the volume from
            weather and calendar features, metric = MSE on the standardised
            volume. Downloaded on first use.
power     : household electric power consumption (UCI), Table 3 of the paper.
            Per-step regression of the global active power from the other six
            measurements, metric = MSE on the standardised power. Downloaded on
            first use (20 MB); only the first POWER_ROWS minutes are used.
power_hard: same data and target as `power`, but the only inputs are the
            reactive power and the voltage (no current, no sub-meterings).
ozone     : ozone-day detection (UCI Ozone Level Detection, eight-hour peak set),
            Table 3 of the paper. Per-day binary classification from 72 weather
            features in overlapping 32-day windows; ~6% of days are ozone days, so
            the loss is class-weighted and the metric is the F1 score of the ozone
            class. Preprocessing follows the authors' ozone.py. Downloaded on first use.
lorenz    : one-step-ahead prediction of the Lorenz-63 system. Synthetic, needs
            no download. Metric = mean squared error. (Not in the paper.)

Usage
-----
    python project_code1.py                       # occupancy, 5 seeds
    python project_code1.py --task traffic --batch-size 64 --epochs 30
    python project_code1.py --task power --batch-size 64 --epochs 30
    python project_code1.py --task ozone --epochs 200
    python project_code1.py --task lorenz
    python project_code1.py --epochs 50 --seeds 3
"""

import argparse
import io
import math
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OCCUPANCY_URL = "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip"
TRAFFIC_URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
OZONE_URL = "https://archive.ics.uci.edu/static/public/172/ozone+level+detection.zip"
POWER_URL = ("https://archive.ics.uci.edu/static/public/235/"
             "individual+household+electric+power+consumption.zip")
# The power dataset has ~2 million one-minute samples; a contiguous subset keeps
# the 5-seed comparison tractable on a CPU. Set to None to use everything.
POWER_ROWS = 300_000

MODELS = ["LTC", "RNN", "LSTM"]
# LTC with other ODE solvers (see LTC_SOLVERS); run them with --models.
SOLVER_MODELS = ["LTC-Heun", "LTC-RK4", "LTC-Exp"]
# Further baselines, not in the paper's comparison; run them with --models.
EXTRA_MODELS = ["GRU"]
# LTC architecture variants (fused solver); run them with --models.
VARIANT_MODELS = ["LTC-LN"]
COLORS = {"LTC": "#2a78d6", "RNN": "#eb6834", "LSTM": "#1baf7a", "GRU": "#7f8c8d",
          "LTC-Heun": "#9b59b6", "LTC-RK4": "#d4a017", "LTC-Exp": "#c0392b",
          "LTC-LN": "#16a085"}
# Learning rates used in the paper's time-series experiments (the paper's LTC rate for all solvers).
LEARNING_RATES = {"LTC": 0.01, "RNN": 0.001, "LSTM": 0.001,
                  "LTC-Heun": 0.01, "LTC-RK4": 0.01, "LTC-Exp": 0.01, "LTC-LN": 0.01,
                  "GRU": 0.001}  # same rate as the paper's other gated baseline (LSTM)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class LTCCell(nn.Module):
    """One LTC layer advanced by the fused ODE solver (Algorithm 1)."""

    def __init__(self, input_size, hidden_size, unfolds=6, elapsed=1.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.unfolds = unfolds
        self.dt = elapsed / unfolds

        self.w_in = nn.Linear(input_size, hidden_size)              # gamma, mu
        self.w_rec = nn.Linear(hidden_size, hidden_size, bias=False)  # gamma_r
        # tau = softplus(tau_raw) > 0; initialised so that tau = 1.
        self.tau_raw = nn.Parameter(torch.full((hidden_size,), 0.5413))
        self.A = nn.Parameter(torch.empty(hidden_size).uniform_(-1.0, 1.0))

    def tau(self):
        return nn.functional.softplus(self.tau_raw) + 1e-3

    def gate(self, x, drive):
        """f(x, I) of Eq. 1. A sigmoid, so 0 < f < 1 and the decay rate 1/tau + f > 0."""
        return torch.sigmoid(self.w_rec(x) + drive)

    def bounds(self):
        """The Theorem 2 interval [min(0, A), max(0, A)] that every neuron stays in."""
        return torch.clamp(self.A, max=0.0), torch.clamp(self.A, min=0.0)

    def rhs(self, x, drive, tau):
        """dx/dt of Eq. 1."""
        f = self.gate(x, drive)
        return -(1.0 / tau + f) * x + f * self.A

    def step(self, x, drive, tau):
        """One fused (semi-implicit Euler) step, Eq. 3."""
        f = self.gate(x, drive)
        return (x + self.dt * f * self.A) / (1.0 + self.dt * (1.0 / tau + f))

    def forward(self, inp, x):
        tau = self.tau()
        drive = self.w_in(inp)  # the input is held constant during the unfolding
        for _ in range(self.unfolds):
            x = self.step(x, drive, tau)
        return x


class ExplicitLTCCell(LTCCell):
    """Base for explicit solvers: tau >= dt / (1 - dt), so that dt * (1/tau + f) < 1.

    An explicit Euler step is x + dt * rhs = (1 - dt*(1/tau + f)) * x + dt*f * A + dt/tau * 0,
    a convex combination of x, A and 0 exactly when dt * (1/tau + f) <= 1. Since f < 1,
    that holds for every state once 1/tau <= 1/dt - 1.
    """

    def __init__(self, input_size, hidden_size, unfolds=6, elapsed=1.0):
        super().__init__(input_size, hidden_size, unfolds, elapsed)
        if self.dt >= 1.0:
            raise ValueError("explicit LTC solvers need dt < 1 (more than one unfold per unit time)")
        self.tau_min = self.dt / (1.0 - self.dt)
        with torch.no_grad():  # start at tau = 1 like the other cells (or at the floor if that is higher)
            self.tau_raw.fill_(math.log(math.expm1(max(1.0 - self.tau_min, 1e-3))))

    def tau(self):
        return nn.functional.softplus(self.tau_raw) + self.tau_min


class LTCCellHeun(ExplicitLTCCell):
    """LTC advanced by Heun's method (explicit trapezoidal rule, 2nd order, 2 f-evaluations).

    Heun = average of x and two chained explicit Euler steps, so with the tau floor it keeps
    the Theorem 2 bounds (it is strong-stability-preserving with coefficient 1).
    """

    def step(self, x, drive, tau):
        k1 = self.rhs(x, drive, tau)
        k2 = self.rhs(x + self.dt * k1, drive, tau)
        return x + 0.5 * self.dt * (k1 + k2)


class LTCCellRK4(ExplicitLTCCell):
    """LTC advanced by the classical 4th-order Runge-Kutta method (4 f-evaluations).

    With the tau floor, dt * rate <= 1 lies well inside RK4's stability region, but classical
    RK4 is not strong-stability-preserving: because f changes between stages it can still
    overshoot slightly. The result is therefore projected onto the Theorem 2 bounds.
    """

    def step(self, x, drive, tau):
        dt = self.dt
        k1 = self.rhs(x, drive, tau)
        k2 = self.rhs(x + 0.5 * dt * k1, drive, tau)
        k3 = self.rhs(x + 0.5 * dt * k2, drive, tau)
        k4 = self.rhs(x + dt * k3, drive, tau)
        lo, hi = self.bounds()
        return torch.clamp(x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), lo, hi)


class LTCCellExp(LTCCell):
    """LTC advanced by the exponential Euler method.

    With f frozen over one step, Eq. 1 is linear in x and solved exactly:
        x(t + dt) = x_inf + (x(t) - x_inf) * exp(-dt * (1/tau + f)),
        x_inf     = f * A / (1/tau + f).
    Like the fused solver it never overshoots x_inf, so it stays stable for small tau,
    but it decays at the exact exponential rate instead of the rate 1/(1 + dt * rate).
    Since f > 0, rate > 1/tau > 0 and x_inf = A * f / (f + 1/tau) lies between 0 and A,
    so the Theorem 2 bounds hold for any dt and tau.
    """

    def step(self, x, drive, tau):
        f = self.gate(x, drive)
        rate = 1.0 / tau + f  # > 1/tau > 0 because f > 0
        x_inf = f * self.A / rate
        return x_inf + (x - x_inf) * torch.exp(-self.dt * rate)


class LTCCellLN(LTCCell):
    """Fused-solver LTC with LayerNorm on the gate's pre-activation:

        f = sigmoid(LayerNorm(W_rec x + W_in I + b)).

    LayerNorm normalises over the hidden units of each sequence separately, so it does not
    depend on the batch and acts the same in training and evaluation. f stays in (0, 1),
    so every stability guarantee of the plain cell still holds.
    """

    def __init__(self, input_size, hidden_size, unfolds=6, elapsed=1.0):
        super().__init__(input_size, hidden_size, unfolds, elapsed)
        self.norm = nn.LayerNorm(hidden_size)

    def gate(self, x, drive):
        return torch.sigmoid(self.norm(self.w_rec(x) + drive))


# Name of each LTC variant -> the class that implements it.
LTC_SOLVERS = {"LTC": LTCCell, "LTC-Heun": LTCCellHeun, "LTC-RK4": LTCCellRK4,
               "LTC-Exp": LTCCellExp, "LTC-LN": LTCCellLN}


class SequenceModel(nn.Module):
    """Recurrent layer (LTC / RNN / LSTM) followed by a linear readout at each step."""

    def __init__(self, kind, input_size, hidden_size, output_size, unfolds=6):
        super().__init__()
        self.kind = kind
        self.is_ltc = kind in LTC_SOLVERS
        if self.is_ltc:
            self.rnn = LTC_SOLVERS[kind](input_size, hidden_size, unfolds)
        elif kind == "RNN":
            self.rnn = nn.RNN(input_size, hidden_size, nonlinearity="tanh", batch_first=True)
        elif kind == "LSTM":
            self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        elif kind == "GRU":
            self.rnn = nn.GRU(input_size, hidden_size, batch_first=True)
        else:
            raise ValueError(f"unknown model kind: {kind}")
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(self, seq):  # seq: (batch, time, features)
        if self.is_ltc:
            x = seq.new_zeros(seq.shape[0], self.rnn.hidden_size)
            states = []
            for t in range(seq.shape[1]):
                x = self.rnn(seq[:, t], x)
                states.append(x)
            states = torch.stack(states, dim=1)
        else:
            states, _ = self.rnn(seq)
        return self.readout(states)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def cut_in_sequences(x, y, seq_len, stride):
    starts = range(0, x.shape[0] - seq_len + 1, stride)
    return (np.stack([x[s:s + seq_len] for s in starts]),
            np.stack([y[s:s + seq_len] for s in starts]))


def split_train_valid(x, y, rng, valid_frac=0.1):
    perm = rng.permutation(x.shape[0])
    n_valid = int(valid_frac * x.shape[0])
    return (x[perm[n_valid:]], y[perm[n_valid:]]), (x[perm[:n_valid]], y[perm[:n_valid]])


def download(url, folder, filename):
    """Fetch and unzip a UCI archive into `folder` unless `filename` is already there."""
    if not (folder / filename).exists():
        print(f"Downloading {folder.name} dataset to {folder} ...")
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(folder)
    return folder / filename


def standardise(a):
    return (a - a.mean(0)) / a.std(0)


def split_regression(x, y, rng):
    """Random 75/10/15 train/valid/test split of the sequences."""
    perm = rng.permutation(x.shape[0])
    n_valid, n_test = int(0.10 * len(perm)), int(0.15 * len(perm))
    parts = perm[n_valid + n_test:], perm[:n_valid], perm[n_valid:n_valid + n_test]
    return [(x[idx], y[idx]) for idx in parts]


def load_occupancy(seq_len=16, stride=8):
    folder = DATA_DIR / "occupancy"
    download(OCCUPANCY_URL, folder, "datatraining.txt")

    def read(name):
        # columns: row id, date, Temperature, Humidity, Light, CO2, HumidityRatio, Occupancy
        raw = np.genfromtxt(folder / name, delimiter=",", skip_header=1, usecols=range(2, 8))
        return raw[:, :5].astype(np.float32), raw[:, 5].astype(np.int64)

    train_x, train_y = read("datatraining.txt")
    mean, std = train_x.mean(0), train_x.std(0)
    train_x, train_y = cut_in_sequences((train_x - mean) / std, train_y, seq_len, stride)

    test_x, test_y = [], []
    for name in ("datatest.txt", "datatest2.txt"):
        x, y = read(name)
        x, y = cut_in_sequences((x - mean) / std, y, seq_len, stride)
        test_x.append(x)
        test_y.append(y)
    test = (np.concatenate(test_x), np.concatenate(test_y))

    train, valid = split_train_valid(train_x, train_y, np.random.default_rng(0))
    return {"train": train, "valid": valid, "test": test,
            "input_size": 5, "output_size": 2, "classification": True}


def load_traffic(seq_len=32, stride=4):
    path = download(TRAFFIC_URL, DATA_DIR / "traffic", "Metro_Interstate_Traffic_Volume.csv.gz")
    df = pd.read_csv(path, keep_default_na=False)  # keep the holiday value "None" as a string
    when = pd.to_datetime(df["date_time"])
    hour_angle = 2 * np.pi * when.dt.hour.to_numpy() / 24
    features = np.stack([
        (df["holiday"] != "None").to_numpy(dtype=np.float32),
        standardise(df["temp"].to_numpy(dtype=np.float32)),
        standardise(df["rain_1h"].to_numpy(dtype=np.float32)),
        standardise(df["snow_1h"].to_numpy(dtype=np.float32)),
        standardise(df["clouds_all"].to_numpy(dtype=np.float32)),
        when.dt.weekday.to_numpy(dtype=np.float32) / 6.0,
        np.sin(hour_angle),
        np.cos(hour_angle),
    ], axis=-1).astype(np.float32)
    volume = standardise(df["traffic_volume"].to_numpy(dtype=np.float32))[:, None]

    x, y = cut_in_sequences(features, volume, seq_len, stride)
    train, valid, test = split_regression(x, y, np.random.default_rng(0))
    return {"train": train, "valid": valid, "test": test,
            "input_size": features.shape[1], "output_size": 1, "classification": False}


def load_power(seq_len=32, inputs=None):
    path = download(POWER_URL, DATA_DIR / "power", "household_power_consumption.txt")
    df = pd.read_csv(path, sep=";", na_values="?", usecols=range(2, 9), nrows=POWER_ROWS)
    df = df.dropna()
    if inputs is None:  # all six measurements other than the target
        inputs = [c for c in df.columns if c != "Global_active_power"]
    features = standardise(df[inputs].to_numpy(dtype=np.float32))
    target = standardise(df[["Global_active_power"]].to_numpy(dtype=np.float32))

    x, y = cut_in_sequences(features, target, seq_len, seq_len)
    train, valid, test = split_regression(x, y, np.random.default_rng(0))
    return {"train": train, "valid": valid, "test": test,
            "input_size": len(inputs), "output_size": 1, "classification": False}


def load_ozone(seq_len=32, stride=4):
    """Same preprocessing as the authors' experiments_with_ltcs/ozone.py."""
    path = download(OZONE_URL, DATA_DIR / "ozone", "eighthr.data")
    # columns: date, 72 features, label (0/1); "?" marks a missing feature
    df = pd.read_csv(path, header=None, na_values="?")
    x = df.iloc[:, 1:-1].to_numpy(dtype=np.float32)
    y = df.iloc[:, -1].to_numpy(dtype=np.int64)
    # The paper sets missing features to zero (before normalising) and normalises
    # with ONE scalar mean/std over all features, not per feature.
    x = np.nan_to_num(x, nan=0.0)
    x = (x - x.mean()) / x.std()

    seqs_x, seqs_y = cut_in_sequences(x, y, seq_len, stride)
    train, valid, test = split_regression(seqs_x, seqs_y, np.random.default_rng(0))
    return {"train": train, "valid": valid, "test": test,
            "input_size": x.shape[1], "output_size": 2, "classification": True,
            "metric": "F1",
            # cross-entropy weight per label: ozone days count 16x a normal day
            "class_weights": (0.1, 1.6)}


def load_power_hard(seq_len=32):
    # Without the current and the three sub-meterings, the load is no longer
    # (almost) directly measured by the inputs and has to be inferred.
    return load_power(seq_len, inputs=["Global_reactive_power", "Voltage"])


def load_lorenz(seq_len=32, n_steps=12000, dt=0.01):
    def rhs(s, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
        return np.array([sigma * (s[1] - s[0]), s[0] * (rho - s[2]), s[0] * s[1] - beta * s[2]])

    s = np.array([1.0, 1.0, 1.0])
    traj = np.empty((n_steps, 3))
    for i in range(n_steps):  # RK4
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dt * k1)
        k3 = rhs(s + 0.5 * dt * k2)
        k4 = rhs(s + dt * k3)
        s = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        traj[i] = s
    traj = traj[1000:].astype(np.float32)  # drop the transient

    # Chronological 70/10/20 split so that the test set is unseen future data.
    n = traj.shape[0]
    bounds = [0, int(0.7 * n), int(0.8 * n), n]
    mean, std = traj[:bounds[1]].mean(0), traj[:bounds[1]].std(0)
    traj = (traj - mean) / std
    splits = [cut_in_sequences(traj[a:b - 1], traj[a + 1:b], seq_len, seq_len // 2)
              for a, b in zip(bounds[:-1], bounds[1:])]
    return {"train": splits[0], "valid": splits[1], "test": splits[2],
            "input_size": 3, "output_size": 3, "classification": False}


TASKS = {"occupancy": load_occupancy, "traffic": load_traffic, "power": load_power,
         "ozone": load_ozone,
         "power_hard": load_power_hard, "lorenz": load_lorenz}


# ----------------------------------------------------------------------------
# Training / evaluation
# ----------------------------------------------------------------------------
def f1_score(pred, y):
    """F1 of the positive class over all time steps (as in the paper's ozone.py)."""
    tp = ((pred == 1) & (y == 1)).sum().item()
    fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item()
    return 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0


def metric_of(data):
    return data.get("metric", "accuracy" if data["classification"] else "MSE")


def evaluate(model, x, y, classification, metric="accuracy"):
    """Accuracy or F1 for classification tasks, MSE for regression tasks."""
    model.eval()
    with torch.no_grad():
        out = model(x)
        if classification:
            if metric == "F1":
                return f1_score(out.argmax(-1), y)
            return (out.argmax(-1) == y).float().mean().item()
        return nn.functional.mse_loss(out, y).item()


def train_one(kind, data, seed, epochs, batch_size, hidden_size, unfolds=6, clip=None,
              grad_norms=None, epoch_times=None):
    """Train one model and return (test score at best validation epoch, validation curve, #params).

    clip        : if set, rescale the gradient so its global L2 norm is at most `clip`.
    grad_norms  : optional list; the pre-clipping gradient norm of every step is appended to it.
    epoch_times : optional list; the wall-clock seconds of each epoch's training pass
                  (excluding validation/test evaluation) are appended to it.
    """
    torch.manual_seed(seed)
    classification = data["classification"]
    metric = metric_of(data)
    train_x, train_y = (torch.from_numpy(a) for a in data["train"])
    valid_x, valid_y = (torch.from_numpy(a) for a in data["valid"])
    test_x, test_y = (torch.from_numpy(a) for a in data["test"])

    model = SequenceModel(kind, data["input_size"], hidden_size, data["output_size"], unfolds)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATES[kind])
    if classification and "class_weights" in data:
        # per-step weight looked up from the label and averaged over all steps,
        # matching tf.losses.sparse_softmax_cross_entropy(weights=...) in the paper
        w = torch.tensor(data["class_weights"])
        loss_fn = lambda out, y: (w[y.flatten()] * nn.functional.cross_entropy(
            out.flatten(0, 1), y.flatten(), reduction="none")).mean()
    elif classification:
        loss_fn = lambda out, y: nn.functional.cross_entropy(out.flatten(0, 1), y.flatten())
    else:
        loss_fn = nn.functional.mse_loss
    better = (lambda a, b: a > b) if classification else (lambda a, b: a < b)

    best_valid, test_at_best, valid_curve = None, None, []
    for _ in range(epochs):
        model.train()
        epoch_start = time.perf_counter()
        perm = torch.randperm(train_x.shape[0])
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(train_x[idx]), train_y[idx])
            loss.backward()
            if clip is not None or grad_norms is not None:
                # returns the norm before clipping; max_norm=inf only measures it
                norm = nn.utils.clip_grad_norm_(model.parameters(),
                                                clip if clip is not None else float("inf"))
                if grad_norms is not None:
                    grad_norms.append(norm.item())
            optimizer.step()
        if epoch_times is not None:
            epoch_times.append(time.perf_counter() - epoch_start)

        valid_metric = evaluate(model, valid_x, valid_y, classification, metric)
        valid_curve.append(valid_metric)
        if best_valid is None or better(valid_metric, best_valid):
            best_valid = valid_metric
            test_at_best = evaluate(model, test_x, test_y, classification, metric)

    n_params = sum(p.numel() for p in model.parameters())
    return test_at_best, valid_curve, n_params


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def plot_results(results, task, metric_name, out_path):
    fig, (ax_curve, ax_test) = plt.subplots(1, 2, figsize=(11, 4.2),
                                            gridspec_kw={"width_ratios": [2, 1]})
    for ax in (ax_curve, ax_test):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)

    models = list(results)
    for kind in models:
        curves = np.array(results[kind]["curves"])
        epochs = np.arange(1, curves.shape[1] + 1)
        mean, std = curves.mean(0), curves.std(0)
        ax_curve.plot(epochs, mean, color=COLORS[kind], linewidth=2, label=kind)
        # keep the band positive so it survives the log axis used for MSE
        ax_curve.fill_between(epochs, np.maximum(mean - std, curves.min(0)), mean + std, color=COLORS[kind],
                              alpha=0.15, linewidth=0)
    ax_curve.set_xlabel("Epoch")
    ax_curve.set_ylabel(f"Validation {metric_name}")
    ax_curve.set_title("Validation curve (mean ± std over seeds)", loc="left", fontsize=10)
    ax_curve.legend(frameon=False)
    if metric_name == "MSE":
        ax_curve.set_yscale("log")
        ax_test.set_yscale("log")

    for i, kind in enumerate(models):
        scores = np.array(results[kind]["test"])
        ax_test.errorbar(i, scores.mean(), yerr=scores.std(), fmt="o", markersize=8,
                         color=COLORS[kind], capsize=4, linewidth=2)
    ax_test.set_xticks(range(len(models)), models)
    ax_test.set_xlim(-0.6, len(models) - 0.4)
    ax_test.set_ylabel(f"Test {metric_name}")
    ax_test.set_title("Test score at best validation epoch", loc="left", fontsize=10)

    fig.suptitle(f"{' vs. '.join(models)} on '{task}'", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", choices=sorted(TASKS), default="occupancy")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--unfolds", type=int, default=6,
                        help="ODE solver steps per input sample (LTC models only)")
    parser.add_argument("--models", nargs="+", choices=MODELS + EXTRA_MODELS + SOLVER_MODELS + VARIANT_MODELS,
                        default=MODELS,
                        help="e.g. --models LTC LTC-Heun LTC-RK4 LTC-Exp to compare ODE solvers")
    parser.add_argument("--clip", type=float, default=None,
                        help="clip the global gradient norm to this value (default: no clipping)")
    args = parser.parse_args()

    data = TASKS[args.task]()
    metric_name = metric_of(data)
    print(f"Task: {args.task} | train/valid/test sequences: "
          f"{len(data['train'][0])}/{len(data['valid'][0])}/{len(data['test'][0])} "
          f"| sequence length: {data['train'][0].shape[1]}")

    results = {}
    for kind in args.models:
        results[kind] = {"test": [], "curves": []}
        for seed in range(args.seeds):
            start = time.time()
            test_metric, curve, n_params = train_one(
                kind, data, seed, args.epochs, args.batch_size, args.hidden_size, args.unfolds,
                clip=args.clip)
            results[kind]["test"].append(test_metric)
            results[kind]["curves"].append(curve)
            results[kind]["params"] = n_params
            print(f"  {kind:7s} seed {seed}: test {metric_name} = {test_metric:.4f} "
                  f"({time.time() - start:.0f}s)")

    direction = "higher is better" if data["classification"] else "lower is better"
    print(f"\nTest {metric_name} ({direction}), mean ± std over {args.seeds} seeds, "
          f"{args.hidden_size} hidden units, {args.epochs} epochs")
    print(f"{'Model':8s} {'Params':>7s}   {metric_name}")
    for kind in args.models:
        scores = np.array(results[kind]["test"])
        if metric_name == "F1":
            summary = f"{scores.mean():.3f} ± {scores.std():.3f}"
        elif data["classification"]:
            summary = f"{100 * scores.mean():.2f}% ± {100 * scores.std():.2f}"
        else:
            summary = f"{scores.mean():.2e} ± {scores.std():.2e}"
        print(f"{kind:8s} {results[kind]['params']:7d}   {summary}")

    # non-default solver settings get their own figure instead of overwriting the baseline one
    suffix = "" if args.unfolds == 6 else f"_unfolds{args.unfolds}"
    if any(m in SOLVER_MODELS for m in args.models):
        suffix += "_solvers"
    if any(m in EXTRA_MODELS for m in args.models):
        suffix += "_gru"
    if "LTC-LN" in args.models:
        suffix += "_ln"
    if args.clip is not None:
        suffix += f"_clip{args.clip:g}"
    out_path = HERE / f"results_{args.task}{suffix}.png"
    plot_results(results, args.task, metric_name, out_path)
    print(f"\nFigure saved to {out_path}")


if __name__ == "__main__":
    main()
