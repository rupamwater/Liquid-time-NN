"""
AMATH 649 project: training time per epoch of LTC vs. RNN, LSTM and GRU.

Every model has 32 hidden units (LTC: fused solver, 6 unfolds). Each value is the
mean wall-clock time of 3 epochs after one warm-up epoch, on the CPU, seed 0.
RNN-loop is nn.RNNCell stepped in a Python loop like the LTC, to separate the
cost of the Python loop from the cost of the ODE solver.

Usage
-----
    python training_time.py          # writes training_time.csv
"""
import csv, time, torch, torch.nn as nn
import project_code1 as pc

class LoopRNN(nn.Module):
    """nn.RNNCell stepped in a Python loop, like the LTC, to separate implementation cost."""
    def __init__(self, i, h): super().__init__(); self.cell = nn.RNNCell(i, h); self.hidden_size = h
    def forward(self, seq):
        x = seq.new_zeros(seq.shape[0], self.hidden_size); out = []
        for t in range(seq.shape[1]): x = self.cell(seq[:, t], x); out.append(x)
        return torch.stack(out, 1), None

def epoch_time(kind, data, bs, epochs=3):
    torch.manual_seed(0)
    k = "RNN" if kind == "RNN-loop" else kind
    model = pc.SequenceModel(k, data["input_size"], 32, data["output_size"])
    if kind == "RNN-loop": model.rnn = LoopRNN(data["input_size"], 32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, Y = (torch.from_numpy(a) for a in data["train"])
    if data["classification"]:
        lf = lambda o, y: nn.functional.cross_entropy(o.flatten(0, 1), y.flatten())
    else: lf = nn.functional.mse_loss
    times = []
    for e in range(epochs + 1):  # first epoch = warm-up, not counted
        t = time.perf_counter(); perm = torch.randperm(X.shape[0])
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]; opt.zero_grad(); lf(model(X[idx]), Y[idx]).backward(); opt.step()
        if e: times.append(time.perf_counter() - t)
    return sum(times) / len(times), sum(p.numel() for p in model.parameters())

kinds = ["LTC", "RNN", "LSTM", "GRU", "RNN-loop"]
rows = []
for task, bs in [("occupancy", 16), ("ozone", 16), ("lorenz", 16), ("traffic", 64), ("power", 64)]:
    data = pc.TASKS[task]()
    res = {k: epoch_time(k, data, bs) for k in kinds}
    print(task, f"bs={bs}", f"n_train={len(data['train'][0])}", f"seq_len={data['train'][0].shape[1]}",
          " | ".join(f"{k} {t:.2f}s ({p}p)" for k, (t, p) in res.items()), flush=True)
    rows += [[task, bs, len(data["train"][0]), data["train"][0].shape[1], k, f"{t:.2f}", p]
             for k, (t, p) in res.items()]

with open(pc.HERE / "training_time.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["task", "batch_size", "n_train_sequences", "seq_len", "model",
                     "seconds_per_epoch", "parameters"])
    writer.writerows(rows)
print(f"Saved {pc.HERE / 'training_time.csv'}")
