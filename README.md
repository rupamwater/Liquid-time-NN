# Liquid Time-Constant (LTC) Networks: AMATH 649 Project

A PyTorch reimplementation of the LTC network from Hasani et al., *Liquid Time-constant Networks* (AAAI 2021), compared with RNN and LSTM networks on the paper's time-series benchmarks, plus further experiments on the LTC's properties.

## Generative AI Usage Declaration

We used generative AI tools such as Claude Code between September and December 2025 to build a modified LTC model that could replicate the results from the paper. Our code is a modified version of the original code, and we used Claude for suggestions on the modifications. We also used Claude Code to design the 3 additional solvers for the LTC neurons and to run a comparison of the solvers on the data. We also used Claude to understand aspects of the paper and to replicate  other experiments of our own with the model we built, such as the gradient clipping, noise robustness and layer normalization experiments. We have reviewed all output from generative AI critically and take responsibility for the results of our code and presentation.

## Code Structure

All core code is in `project_code1.py`. It needs `torch`, `numpy`, `pandas`, `scipy` and `matplotlib`; the UCI datasets are downloaded into `data/` on first use.

### LTC neuron (`LTCCell`)

Each of the 32 hidden neurons has a state `x` that follows Eq. 1 of the paper:

```
dx/dt = -(1/tau + f) * x + f * A,      f = sigmoid(w_rec(x) + w_in(I))
```

| Parameter | Meaning |
|---|---|
| `w_in` (input size → 32, with bias) | how each neuron's gate responds to the input features `I` |
| `w_rec` (32 → 32, no bias) | how each neuron's gate responds to the other neurons |
| `tau` (one per neuron) | the neuron's base time constant |
| `A` (one per neuron) | the value the neuron is pulled towards |

All of these are learned. The gate `f` (between 0 and 1) sets how fast a neuron forgets and how strongly it is pulled towards `A`, so each neuron has an input-dependent **effective time constant** `tau_eff = 1 / (1/tau + f)`. The sigmoid keeps the dynamics stable, as required by the paper's Theorems 1 and 2.

Each input sample is one unit of time, which the cell solves in 6 steps ("unfolds"). `w_in(I)` is computed once per sample, and `w_rec(x)` on every step.

### ODE solvers

The cell can be advanced with four solvers, selected with `--models`:

| Model | Solver | Cost per step |
|---|---|---|
| `LTC` | Fused semi-implicit Euler (the paper's solver) | 1 gate evaluation |
| `LTC-Heun` | Heun's method (2nd order) | 2 |
| `LTC-RK4` | 4th-order Runge–Kutta | 4 |
| `LTC-Exp` | Exponential Euler | 1 |

`LTC-LN` is the fused LTC with layer normalization applied before the gate's sigmoid.

### Sequential networks and training

- **`SequenceModel`** wraps an LTC, RNN or LSTM layer (GRU is available as an extra baseline) with a linear readout that predicts at every time step.
- **Data loaders** (`TASKS`) cut the occupancy, traffic, power, ozone and Lorenz datasets into standardised sequences.
- **`train_one`** trains with Adam and reports the test score at the epoch with the best validation score.

Every model has 32 hidden units, and results are the mean ± std over 5 seeds. The comparison of LTC, RNN and LSTM is run with, for example:

```
python project_code1.py                                  # occupancy
python project_code1.py --task traffic --batch-size 64 --epochs 30
```

and is saved as `results_<dataset>.png`.

## Experiments

We ran the following experiments to test properties of LTC networks.

### 1. Neuron time constants during calm and bursty periods

**Question:** does an LTC neuron react faster (lower `tau_effective`) when the input changes quickly?

**Setup:** the input signal alternates between calm and bursty segments of random length (100–200 samples each):

- **calm:** a slow sine wave (period 80 samples), amplitude 0.3, with a little noise
- **bursty:** a fast sine wave (period 4–8 samples), amplitude 1, with a little noise

An LTC network (32 neurons, 6 unfolds) is trained to predict the next sample of the signal. We trained it twice, starting from `tau = 1` and from `tau = 10`, to check that the result doesn't depend on the initial value. After training, we ran the network over a set of test signals and recorded every neuron's `tau_effective = 1 / (1/tau + f)` at every time step. We then averaged it separately over the calm and the bursty segments. We did the same for the untrained network, to separate what training adds from what the LTC equation does on its own, and used a paired Wilcoxon test over the neurons to check whether calm and bursty values differ.

**Finding:** each neuron's average `tau_effective` barely changes between calm and bursty periods, so the neurons lie close to the diagonal of the calm-vs-bursty scatter plot. Highly reactive neurons (low `tau_effective`) stay highly reactive in both phases, and slower neurons stay slow. Within a burst, `tau_effective` oscillates quickly with the input, but its average over the burst stays about the same.

Because the bursty wave is also larger than the calm one, we reran the experiment with both waves at amplitude 1 (`--calm-amp 1`), so that the two phases differ only in frequency. The conclusion is the same.

- **Code:** `burst_tau.py` (`python burst_tau.py`, `python burst_tau.py --calm-amp 1`)
- **Results:** `results_burst_tau.png`, `results_burst_tau_amp1.png`. Each figure shows the signal and the network's prediction, `tau_effective` over time for each initial `tau`, and a calm-vs-bursty scatter plot with one point per neuron.

### 2. Noise robustness

**Question:** how well do the LTC, RNN, LSTM and GRU networks cope with noisy inputs?

**Setup:** we added Gaussian noise with standard deviation 0.25, 0.5 and 1.0 to the standardised inputs of the Lorenz oscillator (one-step-ahead prediction) and occupancy (room-occupancy classification) datasets. The targets stay clean, so a model has to see through the noise. We used two settings:

- **A, noisy data:** the training, validation and test inputs are all noisy. This tests how well each model learns from noisy measurements.
- **B, robustness:** the model is trained and validated on clean inputs and tested on noisy inputs. This tests how gracefully a model trained on clean data degrades when its inputs become noisy.

All models have 32 hidden units and are trained for 100 epochs with 5 seeds, using the paper's learning rates (0.01 for the LTC, 0.001 for the others). The test score is MSE for Lorenz and accuracy for occupancy.

- **Code:** `noise_robustness.py`
- **Results:** `results_noise_robustness.png` (test score against noise level for each model, task and setting); the scores for every seed are in `noise_robustness.csv`

### 3. Layer normalization

**Question:** does normalizing the input to the LTC's gate make training easier or improve accuracy?

**Setup:** the `LTC-LN` model applies layer normalization to the gate's input before the sigmoid:

```
f = sigmoid(LayerNorm(w_rec(x) + w_in(I)))
```

Layer normalization rescales the 32 values for each sequence to zero mean and unit variance, with a learned scale and shift. It works on each sequence separately, so it behaves the same during training and testing and doesn't depend on the batch size. Because `f` still passes through a sigmoid and stays between 0 and 1, the stability guarantees of the plain LTC still hold.

We trained `LTC` and `LTC-LN` on the ozone, power, occupancy and traffic datasets with the same settings as the main comparison, and compared their validation curves and test scores.

- **Code:** `python project_code1.py --task <dataset> --models LTC LTC-LN`
- **Results:** `results_<dataset>_ln.png`

### 4. Solver comparison

**Question:** does a more accurate ODE solver give a more accurate LTC network, and what does it cost?

**Setup:** the LTC's hidden state is found by solving its ODE numerically, in 6 steps per input sample. We compared four solvers:

- **Fused** (the paper's solver): a semi-implicit Euler step, `x ← (x + dt·f·A) / (1 + dt·(1/tau + f))`. It is stable for any step size.
- **Heun:** a 2nd-order method that averages two Euler steps.
- **RK4:** the classical 4th-order Runge–Kutta method.
- **Exponential Euler:** solves the ODE exactly over each step, with `f` held fixed during the step. It is also stable for any step size.

Heun and RK4 are explicit methods, which become unstable when a neuron's time constant is much smaller than the step size. To keep them stable, their `tau` is kept above 0.2, and the RK4 result is clipped to the range the paper proves the state stays in.

We trained each solver on the occupancy, ozone, Lorenz and traffic datasets with the same settings as the main comparison (32 neurons, 5 seeds, test score at the best validation epoch). We also measured each solver's training time per epoch on all five datasets.

**Finding:** all four solvers reach similar accuracy. Heun takes about 2× and RK4 about 4× as long per epoch as the fused solver, in line with the number of gate evaluations per step, so the fused solver gives the best trade-off between accuracy and cost.

- **Code:** `python project_code1.py --task <dataset> --models LTC LTC-Heun LTC-RK4 LTC-Exp`; `solver_comparison.py` (accuracy and time per epoch on occupancy) and `solver_training_time.py` (time per epoch on all datasets)
- **Results:** `results_<dataset>_solvers.png`, `results_occupancy_solvers_time.png`, `results_solver_training_time.png`

## Other scripts

| File | Purpose |
|---|---|
| `clip_comparison.py` | LTC with and without gradient clipping (`results_lorenz_clip.png`) |
| `tau_frequency.py`, `tau_frequency_corr.py` | How the learned time constants depend on input frequency |
| `training_time.py` | Training time per epoch of LTC vs. RNN, LSTM and GRU (`training_time.csv`) |
