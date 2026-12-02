
Generative AI usage declaration
We have used generative AI tools like claude code for building an LTC model that could replicate the results from the paper. We also used Claude code for implementing the 3 additional solvers for the LTC neurons. We also used Claude for understanding aspects of the paper and replicating the 
experiments in the paper using the model we have built.

Our code

The main code for our LTC model is in the project_code1.py file. This includes the implementation of our LTC neuron and its functionalities and the 4 different solvers we have used. This file also includes the implementation of the sequential networks for LTC, RNN, LSTM and GRU networks. The data loaders for training a networks and training loop for the network is also included in this file. The results and plots from these experiments are in separate files.

We ran 3 experiments to test properties of LTC networks. For the first experiment, we trained an LTC network on a signal of periods of lower frequencies followed by bursts of high frequencies and we recorded the average value of tau and tau_effective for each neuron during calm and bursty periods. We found that there is almost linear correlation between the value of tau and tau_effective between calm and bursty periods and these values barely vary between calm and highly volatile periods. So the highly reactive neurons(with lower tau and tau_effective) stay highly reactive in both calm and bursty phases of the signal and the less reactive neurons stay less reactive. The code is in the burst_tau.py file and the results are in the results_burst_tau.py file. 

We also added some noise to the Lorenz oscillator dataset and trained on this noisy dataset and measured the accuracy of the prediction of the next time step based on the previous ones. The code is in noise_robustness.py and results are in results_noise_robustness.png file.

We also used layer normalization in our architecture training for the training of the LTC network on the ozone, power occupancy and traffic datasets. The results are in the *_ln.png file.

We compared 4 different solvers (Runge Kutta 4, Heun, Exponential and LTC-fused) for each neuron for occupancy, ozone, power and traffic datasets to model the hidden state and compared the accuracy of the predictions for these solvers. The results of the different solvers for each dataset are in the file with suffix *_solvers.png


We also ran an experiement to test the resistance to noise for the different sequential networks
