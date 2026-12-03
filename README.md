## Generative AI Usage Declaration

We have used generative AI tools like claude code for building an LTC model that could replicate the results from the paper. We also used Claude code for implementing the 3 additional solvers for the LTC neurons. We also used Claude for understanding aspects of the paper and replicating the experiments in the paper using the model we have built.

## Code Structure

All core code for the LTC (Liquid Time-Constant) model is in `project_code1.py`. This file contains:

- **LTC neuron**: the implementation of the LTC neuron and its core functionality.
- **ODE solvers**: the four numerical solvers used to integrate the LTC dynamics.
- **Sequential networks**: implementations of LTC, RNN, LSTM, and GRU networks.
- **Training pipeline**: data loaders and the training loop.

## Experiments

We ran the following experiments to test properties of LTC networks.

### 1. Neuron time constants during calm and bursty periods

We trained an LTC network on a signal made of low-frequency periods followed by bursts of high frequencies, and recorded the average values of `tau` and `tau_effective` for each neuron during the calm and bursty periods.

We found an almost linear correlation between the calm-period and bursty-period values of `tau` and `tau_effective`, and these values barely change between calm and highly volatile periods. In other words, highly reactive neurons (those with lower `tau` and `tau_effective`) stay highly reactive in both the calm and bursty phases of the signal, while less reactive neurons stay less reactive.

- **Code:** `burst_tau.py`
- **Results:** `results_burst_tau.py`

### 2. Noise robustness on the Lorenz oscillator

We added noise to the Lorenz oscillator dataset, trained on the noisy data, and measured how accurately the network predicts the next time step from the previous ones.

- **Code:** `noise_robustness.py`
- **Results:** `results_noise_robustness.png`

### 3. Layer normalization

We added layer normalization to the architecture and trained the LTC network on the ozone, power, occupancy, and traffic datasets.

- **Results:** files ending in `_ln.png`

### 4. Solver comparison

We compared four solvers for modelling the hidden state of each neuron — **Runge–Kutta 4**, **Heun**, **Exponential**, and **LTC-fused** — on the occupancy, ozone, power, and traffic datasets, and compared the prediction accuracy of each.

- **Results:** files ending in `_solvers.png`

### 5. Noise resistance across sequential networks

We also ran an experiment to test the resistance to noise of the different sequential networks (LTC, RNN, LSTM, and GRU).
