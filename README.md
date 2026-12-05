# Liquid Time-Constant (LTC) Networks: AMATH 649 Project by Rupam Ghosh and Erik Cederfjord

A PyTorch reimplementation of the LTC network from Hasani et al., *Liquid Time-constant Networks* (AAAI 2021), compared with RNN and LSTM networks on the paper's time-series benchmarks, plus further experiments on the LTC's properties.

## Generative AI Usage Declaration

We used generative AI tools such as Claude Code between September and December 2026 to build a modified LTC model that could replicate the results from the paper. Our code is a modified version of the original code, and we used Claude for suggestions on the modifications. We also used Claude Code to design the 3 additional solvers for the LTC neurons and to run a comparison of the solvers on the data. We also used Claude to understand aspects of the paper and to replicate other experiments of our own with the model we built, such as the gradient clipping, noise robustness and layer normalization experiments. We have reviewed all output from generative AI critically and take responsibility for the results of our code and presentation. Our usage of Generative AI aligns with the course GenAI policy.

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

- `**SequenceModel**` wraps an LTC, RNN or LSTM layer (GRU is available as an extra baseline) with a linear readout that predicts at every time step.
- **Data loaders** (`TASKS`) cut the occupancy, traffic, power, ozone and Lorenz datasets into standardised sequences.
- `**train_one**` trains with Adam and reports the test score at the epoch with the best validation score.

Every model has 32 hidden units, and results are the mean ± std over 5 seeds. The comparison of LTC, RNN and LSTM is run with, for example:

```
python project_code1.py                                  # occupancy
python project_code1.py --task traffic --batch-size 64 --epochs 30
```

and is saved as `results_<dataset>.png`.

## Datasets Used

We used 4 of the 6 datasets that the original paper uses, namely the power, ozone, occupancy and traffic datasets. In addition, we generated a dataset for the Lorenz oscillator. The descriptions of the datasets and prediction tasks are as follows:

- **Power:** We predict the total real power consumption at each instant based on other parameters like reactive power, voltage, current intensity, and three sub-meters (kitchen, laundry room, water heater/AC).
- **Ozone:** We predict whether a day will be a ozone day based on parameters such as weather measurements such as temperature and wind speed at different hours and altitudes, humidity, and solar radiation.
- **Occupancy:** We predict whether a room is occupied at each instant of time based on various measurements taken in a room such as temperature, humidity, light, CO₂, and humidity ratio.
- **Traffic:** We predict the traffic volume per day based on parameters such as holiday flag, temperature, rain, snow, cloud cover, day of the week, and the hour of day.
- **Lorenz oscillator system:** The Lorenz‑63 system is a simple model of atmospheric convection. It has three variables (x, y, z) that evolve according to

  ```
  dx/dt = σ(y − x)
  dy/dt = x(ρ − z) − y
  dz/dt = xy − βz
  ```

  With the classic parameters σ = 10, ρ = 28 and β = 8/3, the system is chaotic. Its trajectory never repeats and loops around two lobes (the "butterfly" attractor), switching between them irregularly, and two nearby starting points quickly drift apart. This makes it a standard test for models of continuous-time dynamics, which is what LTC neurons are designed to capture. It is not one of the paper's benchmarks; we added it for that reason.

  - **Generation:** Starting from (1, 1, 1), we integrate the equations for 12,000 steps of dt = 0.01 with 4th-order Runge–Kutta (`load_lorenz` in `project_code1.py`). The first 1,000 steps are discarded so that the trajectory has settled onto the attractor, leaving 11,000 samples (110 time units).
  - **Task:** One-step-ahead prediction. Given the state (x, y, z) at time t, the model predicts the state at t + dt (3 inputs, 3 outputs, regression), at every step of the sequence.
  - **Preprocessing:** Each variable is standardised using the mean and standard deviation of the training portion only, and the series is cut into windows of 32 steps that overlap by half (stride 16).
  - **Split:** Chronological 70/10/20 train/validation/test split, so the model is tested on a later stretch of the trajectory that it has never seen, rather than on windows mixed in from the training period.
  - **Metric:** Mean squared error on the standardised values.

> **Note:** For the occupancy, traffic and ozone tasks, we trained on the whole dataset. The power dataset was too large so we only trained on 14 percent of it.

## Experiments

We ran five experiments to test properties of LTC networks.

### 1. Neuron time constants during calm and bursty periods

**Main point: each neuron keeps roughly the same reaction speed whether the input is calm or bursty.**

We trained an LTC network to predict the next sample of a signal that alternates between calm periods (a slow sine wave) and bursts (a fast sine wave), starting from `tau = 1` and `tau = 10`. For each neuron, we compared its average `tau_effective` during the calm and bursty periods. The two averages are almost equal: highly reactive neurons (low `tau_effective`) stay reactive in both phases, and slow neurons stay slow. `tau_effective` does oscillate quickly during a burst, but its average barely moves. The result is the same when the calm and bursty waves have equal amplitude (`--calm-amp 1`), so it is not caused by the bursts being larger.

- **Code:** `burst_tau.py`
- **Results:** `results_burst_tau.png`, `results_burst_tau_amp1.png`

### 2. Noise robustness

**Main point: compares how well LTC, RNN, LSTM and GRU networks handle noisy inputs.**

We added Gaussian noise (standard deviation 0.25, 0.5 and 1.0) to the inputs of the Lorenz and occupancy datasets, keeping the targets clean. In setting A, the models are trained and tested on noisy data, which tests how well they learn from noisy measurements. In setting B, they are trained on clean data and tested on noisy data, which tests how gracefully they degrade.

- **Code:** `noise_robustness.py`
- **Results:** `results_noise_robustness.png`

### 3. Layer normalization

**Main point: tests whether normalizing the input to the LTC's gate improves training.**

The `LTC-LN` model applies layer normalization before the gate's sigmoid, `f = sigmoid(LayerNorm(w_rec(x) + w_in(I)))`. Since `f` still lies between 0 and 1, the LTC's stability guarantees still hold. We trained `LTC` and `LTC-LN` on the ozone, power, occupancy and traffic datasets and compared their validation curves and test scores.

- **Code:** `python project_code1.py --task <dataset> --models LTC LTC-LN`
- **Results:** `results_<dataset>_ln.png`

### 4. Solver comparison

**Main point: higher-order solvers cost more without improving accuracy, so the paper's fused solver is the best choice.**

We trained the LTC with four ODE solvers (fused, Heun, RK4 and exponential Euler) on the occupancy, ozone, Lorenz and traffic datasets, and measured their training time per epoch. All four reach similar accuracy, but Heun takes about 2× and RK4 about 4× as long per epoch as the fused solver, because they evaluate the gate 2 and 4 times per step.

- **Code:** `python project_code1.py --task <dataset> --models LTC LTC-Heun LTC-RK4 LTC-Exp`, `solver_comparison.py`, `solver_training_time.py`
- **Results:** `results_<dataset>_solvers.png`, `results_occupancy_solvers_time.png`, `results_solver_training_time.png`

### 5. Gradient clipping

**Main point: moderate gradient clipping helped the LTC on Lorenz, but too tight a threshold made results inconsistent.**

Gradient clipping rescales the gradient whenever its size exceeds a threshold, preventing single large updates. We trained the fused LTC on the Lorenz task without clipping and with thresholds of 0.05 and 0.02. These are much smaller than the usual 1.0 because the LTC's gradients on Lorenz are small (about 0.15 early in training and 0.01 later), so a threshold of 1.0 would never apply. Clipping at 0.05 sped up the first few epochs and gave the lowest test MSE (about 4 × 10⁻⁵, against 6 × 10⁻⁵ without clipping). Clipping at 0.02 varied much more between seeds and was not reliably better than no clipping.

- **Code:** `clip_comparison.py`
- **Results:** `results_lorenz_clip.png`

## Other scripts

| File | Purpose |
|---|---|
| `tau_frequency.py`, `tau_frequency_corr.py` | How the learned time constants depend on input frequency |
| `training_time.py` | Training time per epoch of LTC vs. RNN, LSTM and GRU (`training_time.csv`) |
