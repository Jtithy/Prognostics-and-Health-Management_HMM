# Prognostics and Health Management - Hidden Markov Model

A Python-based project for **Prognostics and Health Management (PHM)** using Hidden Markov Models (HMMs). The project focuses on probabilistic state estimation, HMM parameter learning, simulation, observation-sequence analysis, and degradation-stage estimation.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Understanding the Hidden Markov Model](#understanding-the-hidden-markov-model)
- [Core Modules](#core-modules)
- [Dataset and Data Processing](#dataset-and-data-processing)
- [Viterbi Testing](#viterbi-testing)
- [Expected Outputs](#expected-outputs)
- [Applications](#applications)
- [Future Improvements](#future-improvements)
- [Author](#author)

## Project Overview

Prognostics and Health Management (PHM) focuses on monitoring system conditions, identifying hidden operating or degradation states, and supporting maintenance decisions.

This project applies a **Hidden Markov Model (HMM)** to analyze sequences of discrete observations and estimate the underlying hidden states of a system.

An HMM is a statistical model in which the actual system state is not directly observable. Instead, the system produces observations associated with its hidden state.

The project implements the forward algorithm, backward algorithm, Baum–Welch parameter learning, state-sequence simulation, and Viterbi decoding. It also includes data-processing scripts for continuous and discrete observations and utilities for estimating degradation percentages from state probabilities.

## Objectives

The main objectives of this project are:

1. Implement the forward algorithm to estimate hidden-state probabilities from observation sequences.
2. Implement the backward algorithm to calculate backward probabilities.
3. Learn HMM parameters from multiple observation sequences using the Baum–Welch algorithm.
4. Simulate hidden states and observations using initial-state, transition, and emission probabilities.
5. Decode the most likely hidden-state sequence using the Viterbi algorithm.
6. Calculate state posterior probabilities for hidden-state estimation.
7. Estimate degradation percentages from the probability distribution over ordered health states.
8. Process and visualize continuous and discrete data for further analysis.

## Key Features

- **Forward Algorithm:** Computes normalized forward probabilities using scaling factors to reduce numerical underflow.
- **Backward Algorithm:** Calculates backward probabilities using scaled backward recursion.
- **Baum–Welch Parameter Learning:** Estimates HMM parameters from multiple observation sequences.
- **HMM Simulation:** Generates synthetic observation sequences and corresponding hidden-state sequences.
- **Viterbi Decoding:** Finds the most likely hidden-state path in the log-probability domain.
- **State Posterior Estimation:** Calculates filtering probabilities using observations available up to each time step, or smoothed probabilities using the complete observation sequence.
- **Degradation-Stage Estimation:** Converts state posterior probabilities into an estimated degradation percentage when states are ordered from healthy to failed.
- **Data Visualization:** Generates graphs for continuous temperature data and discrete observation data.
- **Algorithm Validation:** Includes a brute-force comparison test for Viterbi decoding and state-estimation tests using simulated sequences.

## Technologies Used

| Technology                 | Purpose                                           |
| -------------------------- | ------------------------------------------------- |
| Python                     | Main programming language                         |
| NumPy                      | Numerical calculations and probability matrices   |
| Matplotlib                 | Data visualization                                |
| Regular Expressions (`re`) | Extracting numerical observations from text files |
| `ast`                      | Parsing array representations from text data      |
| `itertools`                | Exhaustive hidden-state path enumeration in tests |
| Git and GitHub             | Version control and project hosting               |

## Project Structure

```text
Prognostics-and-Health-Management_HMM/
│
├── Data/
│   ├── Continuous_Data_Graph.py
│   ├── T2_data.md
│   ├── T2_temperature_graph.png
│   │
│   └── Discrete_Data/
│       ├── 25_Discrete_Graph.py
│       ├── 25_Discrete_Values.txt
│       ├── 50_Discrete_Graph.py
│       ├── 50_Discrete_Values.txt
│       ├── 75_Discrete_Graph.py
│       ├── 75_Discrete_Values.txt
│       ├── 100_Discrete_Graph.py
│       ├── 100_Discrete_Values.txt
│       ├── 125_Discrete_Graph.py
│       ├── 125_Discrete_Values.txt
│       ├── 150_Discrete_Graph.py
│       ├── 150_Discrete_Values.txt
│       ├── random_25_t2_arrays.py
│       ├── random_50_t2_arrays.py
│       ├── random_75_t2_arrays.py
│       ├── random_100_t2_arrays.py
│       ├── random_125_t2_arrays.py
│       └── random_150_t2_arrays.py
│
├── forward_pass.py
├── backward_pass.py
├── em_param_learning.py
├── Learning_Params_Multi-Observ.py
├── simulation.py
├── print_states.py
├── viterbi.py
├── test_viterbi.py
│
├── .gitignore
└── README.md
```

_Note: The structure above documents the main project files. Keep filenames and directories consistent with the actual repository._

## Understanding the Hidden Markov Model

The HMM implementation uses three main probability parameters.

### 1. Initial-State Probability (`pinit`)

The initial-state probability vector defines the probability that the system starts in each hidden state.

Example:

```python
pinit = np.array([1.0, 0.0, 0.0])
```

This configuration starts the simulated system in State 1 with probability 1.

### 2. State-Transition Matrix (`A`)

The transition matrix describes the probability of moving from one hidden state to another.

Example:

```python
A = np.array([
    [0.95, 0.04, 0.01],
    [0.00, 0.90, 0.10],
    [0.00, 0.00, 1.00]
])
```

Each row represents the current state, and each column represents the next state.

This example models a left-to-right progression in which State 3 is absorbing: once the system enters State 3, it remains there.

### 3. Emission Probability Matrix (`B`)

The emission matrix describes the probability of observing a particular symbol while the system occupies a given hidden state.

Example:

```python
B = np.array([
    [0.70, 0.10, 0.10, 0.10],
    [0.10, 0.60, 0.15, 0.15],
    [0.05, 0.10, 0.30, 0.55]
])
```

Each row corresponds to a hidden state, and each column corresponds to an observation symbol.

In this example, the model has three hidden states and four possible observation symbols.

**Note:** These matrices are illustrative parameters used in the simulation and Viterbi tests. They are not necessarily the final parameters learned from the project's data.

## Core Modules

### `forward_pass.py`

Implements the forward algorithm to calculate normalized forward probabilities for an observation sequence. It can also return scaling factors for likelihood calculations and backward-pass computations.

### `backward_pass.py`

Implements the backward algorithm to calculate backward probabilities for an observation sequence. It supports scaled backward recursion when forward-pass scaling factors are provided.

### `em_param_learning.py`

Implements Baum–Welch parameter learning using the Expectation-Maximization (EM) algorithm.

The implementation supports multiple observation sequences and pools expected transition and emission counts across sequences during parameter updates.

The learned parameters include:

- `pinit`: Initial-state probabilities.
- `A`: State-transition probabilities.
- `B`: Observation-emission probabilities.
- `history`: Log-likelihood history recorded during parameter-learning iterations.

### `Learning_Params_Multi-Observ.py`

Performs HMM parameter learning using discrete observations stored in the project's data directory.

The script includes data loading, observation-sequence preparation, initialization of HMM parameters, Baum–Welch training, and evaluation of initial and learned log-likelihoods.

It also displays the learned initial-state, transition, and emission probabilities.

### `simulation.py`

Generates simulated hidden states and corresponding observations using the HMM probability parameters.

The simulation produces:

- `Y`: Simulated observation sequence.
- `X`: Corresponding hidden-state sequence.

The known hidden states make it possible to evaluate state-estimation algorithms using simulated data.

### `viterbi.py`

Implements the Viterbi algorithm to find the most likely hidden-state sequence for a given observation sequence.

The function returns:

- `path`: Most likely hidden-state sequence, using 1-based state labels.
- `log_prob`: Log-probability of the most likely joint observation and state sequence.

The implementation operates in the log domain to reduce numerical underflow and handles zero probabilities.

The module also includes two supporting functions.

**`state_posteriors()`**

Calculates the posterior probability of each hidden state at each time step. It supports filtering based on observations available up to the current time and smoothing using the complete observation sequence.

**`stage_percent()`**

Converts state posterior probabilities into an estimated degradation percentage, assuming states are ordered from healthy (State 1) to failed (State N).

For a three-state model, the assumed normalized interpretation is:

- State 1: 0% degradation.
- State 2: 50% degradation.
- State 3: 100% degradation.

These percentages represent a normalized state-based indicator, not a direct measurement of physical damage.

### `test_viterbi.py`

Provides sanity checks for Viterbi decoding and posterior-based state estimation.

The test script:

1. Generates a short simulated observation sequence.
2. Enumerates possible hidden-state sequences for the short sequence.
3. Compares the Viterbi result with the highest-probability path found by exhaustive enumeration.
4. Generates a longer simulated sequence.
5. Compares Viterbi and posterior-argmax estimates against the known simulated hidden states.
6. Reports state-estimation accuracy and true versus estimated degradation percentages at selected time steps.

### `print_states.py`

Provides a utility for printing hidden-state labels in a compact format.

### Data Visualization Scripts

The `Data/` directory contains data-processing and visualization resources.

- `Continuous_Data_Graph.py`: Processes temperature observations and plots temperature against cycle number.
- `Discrete_Data/`: Contains scripts and text files associated with discrete observation data for different dataset sizes.
- `T2_temperature_graph.png`: A saved temperature graph.
- `random_*_t2_arrays.py`: Python files containing T2-related arrays.

The data-processing and visualization scripts support exploratory analysis of continuous and discrete observations.

## Dataset and Data Processing

The project contains continuous and discrete data resources.

### Continuous Data

The `T2_data.md` file stores arrays of temperature observations. The continuous-data visualization script extracts these arrays and plots their values against cycle numbers.

The graph uses temperature in degrees Rankine (°R), as indicated by the script's axis labels.

### Discrete Data

The `Discrete_Data/` directory contains observation-value text files and related visualization scripts for multiple dataset sizes.

The parameter-learning script uses discrete observations to estimate HMM parameters.

The HMM algorithms use **1-based discrete observation symbols**. For example, a model with four possible observation symbols labels them 1, 2, 3, and 4.

The source, preprocessing, and physical interpretation of the data should be considered when evaluating the model's results.

## Viterbi Testing

The Viterbi tests use a simulated HMM with three hidden states and four observation symbols.

### Test 1: Exhaustive Path Comparison

For a short sequence, the test enumerates every possible hidden-state path and calculates its joint probability with the observations.

The highest-probability path is compared with the path returned by the Viterbi algorithm.

The expected result is a matching path, with a log-probability difference of zero or very close to zero, subject to floating-point precision.

### Test 2: Simulated State Estimation

A longer observation sequence is generated together with its true hidden states.

The test evaluates:

- Viterbi path accuracy.
- Posterior-argmax state accuracy.
- True simulated degradation percentages.
- Estimated degradation percentages.

The accuracy values depend on the simulated sequence and selected HMM parameters. They are not fixed benchmark results.

## Expected Outputs

The project produces several types of analytical results:

- Learned initial-state probabilities.
- Learned state-transition matrices.
- Learned observation-emission matrices.
- Log-likelihood values during parameter learning.
- Viterbi-decoded hidden-state sequences.
- Posterior state probabilities.
- State-estimation accuracy measurements.
- True and estimated degradation percentages.
- Continuous temperature graphs.
- Discrete observation graphs.

## Applications

The techniques implemented in this project can support research and experimentation in:

- Hidden-state estimation.
- Sequential observation analysis.
- Condition-monitoring research.
- Degradation-state modeling.
- Simulated health-state tracking.
- Probabilistic state-transition analysis.
- Exploratory prognostics and maintenance research.

The project is an analytical implementation and does not, by itself, establish validated real-world failure predictions or remaining useful life (RUL) estimates.

## Future Improvements

Potential extensions include:

- [ ] Visualize Viterbi-decoded states over time.
- [ ] Plot true and estimated degradation stages on the same graph.
- [ ] Compare filtering, smoothing, and Viterbi state estimates.
- [ ] Evaluate parameter learning on multiple independent datasets.
- [ ] Add automated tests for forward and backward algorithms.
- [ ] Improve data loading and observation-sequence configuration.
- [ ] Add model evaluation metrics and reproducible experiment reports.
- [ ] Investigate remaining useful life estimation using an appropriate validated methodology.
- [ ] Document the source, preprocessing, and physical interpretation of each dataset.

## Author

**Jeb-Un-Nesa Tithy**

Software Engineering Student

Dhaka, Bangladesh

GitHub: [@Jtithy](https://github.com/Jtithy)

## License

No license has been specified for this project. A `LICENSE` file can be added if the project is to be distributed under a particular open-source license.
