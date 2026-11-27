# Prognostics and Health Management — Hidden Markov Model

A Python-based research project applying **Hidden Markov Models (HMMs)** to state estimation, parameter learning, sequential observation analysis, and degradation-stage estimation in Prognostics and Health Management (PHM).

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Key Features](#key-features)
- [Technologies](#technologies)
- [Project Architecture](#project-architecture)
- [Datasets and Data Processing](#datasets-and-data-processing)
- [Hidden Markov Model](#hidden-markov-model)
- [Implementation Modules](#implementation-modules)
- [Validation and Testing](#validation-and-testing)
- [Expected Results](#expected-results)
- [Potential Applications](#potential-applications)
- [Future Development](#future-development)
- [Author](#author)

## Overview

Prognostics and Health Management focuses on monitoring system conditions, identifying degradation patterns, and supporting decisions about equipment health and maintenance.

This project explores the use of Hidden Markov Models to represent systems whose internal states cannot be observed directly. Instead, the system's condition is inferred from observable data collected over time.

The implementation covers the principal HMM algorithms for probabilistic state estimation and parameter learning, together with simulation, discrete observation processing, Viterbi decoding, and degradation-stage estimation.

The repository also contains continuous temperature data, discrete observation datasets, visualization scripts, and PHM08 Prognostics Data Challenge files for research and further experimentation.

## Research Objectives

- Implement the forward and backward algorithms for hidden-state probability estimation.
- Estimate HMM parameters using the Baum–Welch Expectation-Maximization algorithm.
- Support learning from multiple observation sequences.
- Simulate hidden-state transitions and corresponding observations.
- Recover the most likely hidden-state sequence using Viterbi decoding.
- Calculate filtered and smoothed state posterior probabilities.
- Estimate a normalized degradation-stage percentage from state probabilities.
- Explore continuous and discrete data representations for condition-monitoring research.

## Key Features

- **Probabilistic State Estimation:** Forward and backward algorithms for sequential observations.
- **Parameter Learning:** Baum–Welch learning across multiple observation sequences.
- **State Simulation:** Generation of synthetic hidden states and observations.
- **Viterbi Decoding:** Most likely hidden-state sequence estimation using log probabilities.
- **Posterior Analysis:** Filtering and smoothing of hidden-state probabilities.
- **Degradation Estimation:** A normalized state-based degradation indicator.
- **Data Processing:** Continuous temperature data and discrete observation preparation.
- **Visualization:** Temperature-versus-cycle and discrete-data clustering graphs.
- **Algorithm Validation:** Exhaustive path comparison and simulated state-estimation tests.

## Technologies

| Technology          | Purpose                                         |
| ------------------- | ----------------------------------------------- |
| Python              | Algorithm implementation and data processing    |
| NumPy               | Numerical computations and probability matrices |
| Matplotlib          | Data visualization                              |
| scikit-learn        | K-Means clustering in discrete-data processing  |
| Regular Expressions | Extracting numerical data from text files       |
| `ast`               | Parsing array representations                   |
| `itertools`         | Exhaustive state-path enumeration               |
| Git and GitHub      | Version control and project hosting             |

## Project Architecture

The repository is organized into three main areas: the HMM algorithm modules, the data-processing resources, and the validation scripts.

```text
Prognostics-and-Health-Management_HMM/
│
├── Data/
│   │
│   ├── Challenge_Data/
│   │   ├── Challenge Data Description 2016.pdf
│   │   ├── final_test.txt
│   │   ├── readme.txt
│   │   ├── test.txt
│   │   └── train.txt
│   │
│   ├── Discrete_Data/
│   │   ├── 25_Discrete_Graph.py
│   │   ├── 25_Discrete_Values.txt
│   │   ├── 50_Discrete_Graph.py
│   │   ├── 50_Discrete_Values.txt
│   │   ├── 75_Discrete_Graph.py
│   │   ├── 75_Discrete_Values.txt
│   │   ├── 100_Discrete_Graph.py
│   │   ├── 100_Discrete_Values.txt
│   │   ├── 125_Discrete_Graph.py
│   │   ├── 125_Discrete_Values.txt
│   │   ├── 150_Discrete_Graph.py
│   │   ├── 150_Discrete_Values.txt
│   │   ├── random_25_t2_arrays.py
│   │   ├── random_50_t2_arrays.py
│   │   ├── random_75_t2_arrays.py
│   │   ├── random_100_t2_arrays.py
│   │   ├── random_125_t2_arrays.py
│   │   └── random_150_t2_arrays.py
│   │
│   ├── Continuous_Data_Graph.py
│   ├── T2_data.md
│   ├── T2_temperature_graph.png
│   └── Training Data.docx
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

_The structure above summarizes the tracked project files. Generated cache files and other environment-specific files are omitted._

## Datasets and Data Processing

### 1. PHM08 Prognostics Data Challenge

The `Data/Challenge_Data/` directory contains the PHM08 Prognostics Data Challenge resources:

- `train.txt` — Training data.
- `test.txt` — Test data.
- `final_test.txt` — Final test data.
- `readme.txt` — Dataset description and experimental background.
- `Challenge Data Description 2016.pdf` — Additional data documentation.

The challenge dataset contains multivariate time-series observations from multiple engines. It includes operational settings and sensor measurements, with variation in initial wear and sensor noise.

These data provide a resource for prognostics research, including the investigation of equipment condition and remaining useful life. The current repository does not establish that these files are already integrated into the HMM parameter-learning pipeline.

### 2. Continuous Temperature Data

The continuous-data resources include:

- `T2_data.md` — Temperature arrays associated with multiple serials.
- `Continuous_Data_Graph.py` — Extracts arrays and visualizes temperature against cycle number.
- `T2_temperature_graph.png` — Saved temperature visualization.
- `Training Data.docx` — Additional training-data documentation.

The visualization script plots temperature in degrees Rankine (°R) against cycle number for the available serials.

### 3. Discrete Observation Data

The `Data/Discrete_Data/` directory contains discrete observation values and associated processing scripts for dataset sizes of 25, 50, 75, 100, 125, and 150.

The directory includes:

- Discrete observation text files.
- K-Means-based data-processing and visualization scripts.
- Python files containing T2-related arrays used to prepare the discrete data.

These resources support the conversion and exploration of observation sequences for discrete-state HMM analysis.

## Hidden Markov Model

A Hidden Markov Model represents a system using hidden states, observable symbols, and probabilistic transitions.

The implementation uses three principal parameters.

### Initial-State Probabilities — `pinit`

Defines the probability distribution over the system's initial hidden state.

### State-Transition Matrix — `A`

Represents the probability of transitioning from one hidden state to another.

### Emission Probability Matrix — `B`

Represents the probability of observing a particular discrete symbol given a hidden state.

The project uses 1-based labels for discrete observation symbols and decoded hidden states.

For illustrative degradation models, hidden states may be ordered from healthy to degraded or failed. Such an interpretation requires the state ordering to be justified by the model and data.

## Implementation Modules

### Forward and Backward Algorithms

**`forward_pass.py`**

Calculates normalized forward probabilities for an observation sequence. It supports scaling factors for numerically stable calculations and likelihood estimation.

**`backward_pass.py`**

Calculates backward probabilities and supports scaled backward recursion using forward-pass scaling factors.

Together, these algorithms support hidden-state posterior calculations and HMM parameter learning.

### Parameter Learning

**`em_param_learning.py`**

Implements the Baum–Welch Expectation-Maximization algorithm for learning HMM parameters from multiple observation sequences.

The implementation pools expected transition and emission counts across the sequences during parameter updates.

It estimates:

- Initial-state probabilities.
- State-transition probabilities.
- Observation-emission probabilities.
- Log-likelihood history across learning iterations.

**`Learning_Params_Multi-Observ.py`**

Prepares discrete observation sequences and applies the parameter-learning implementation to the project's discrete data.

It initializes the model parameters, evaluates log-likelihoods, and reports the learned probability distributions.

### Simulation

**`simulation.py`**

Generates synthetic hidden-state and observation sequences using the HMM parameters.

The resulting observation sequence (`Y`) and corresponding hidden-state sequence (`X`) can be used to investigate algorithm behavior when the true simulated states are known.

### Viterbi Decoding and State Estimation

**`viterbi.py`**

Implements Viterbi decoding to recover the most likely hidden-state sequence from discrete observations.

The algorithm operates in the log domain to reduce numerical underflow and handles zero-probability transitions and emissions.

The module also provides:

- **`state_posteriors()`** — Calculates filtering or smoothed hidden-state posterior probabilities.
- **`stage_percent()`** — Estimates a normalized degradation percentage from state posterior probabilities when states are ordered from healthy to failed.

For a three-state model, the assumed normalized scale assigns 0% to State 1, 50% to State 2, and 100% to State 3. This is a state-based indicator, not a direct physical measurement of damage.

### State Display

**`print_states.py`**

Provides a utility for printing hidden-state labels in a compact format.

## Validation and Testing

**`test_viterbi.py`** validates the Viterbi implementation and evaluates state estimation using simulated data.

The test includes two main checks.

### Exhaustive Path Comparison

A short observation sequence is generated, and every possible hidden-state path is evaluated. The highest-probability path is compared with the path returned by Viterbi decoding.

This verifies the implementation against an exhaustive reference for the selected short sequence.

### Simulated State Estimation

A longer sequence is generated with known hidden states. The test compares the true states with:

- Viterbi-decoded states.
- Posterior-argmax state estimates.

It also reports true and estimated degradation percentages at selected time steps.

Results depend on the model parameters and generated sequence. Simulation-based accuracy does not, by itself, establish real-world prognostic performance.

## Expected Results

The project supports the following outputs:

- Forward and backward probability matrices.
- Learned initial-state, transition, and emission probabilities.
- Log-likelihood values from parameter learning.
- Simulated observation and hidden-state sequences.
- Most likely hidden-state paths.
- Filtering and smoothing posterior probabilities.
- State-estimation accuracy on simulated data.
- Normalized degradation-stage estimates.
- Continuous temperature and discrete observation visualizations.

## Potential Applications

The implemented methods may support research and experimentation in:

- Sequential data analysis.
- Hidden-state estimation.
- Condition-monitoring research.
- Degradation-state modeling.
- Probabilistic transition analysis.
- Simulation-based algorithm evaluation.
- Exploratory prognostics and maintenance research.

The current implementation should be considered an analytical research project rather than a validated real-world failure prediction or remaining useful life (RUL) system.

## Future Development

Potential improvements include:

- [ ] Integrate the PHM08 challenge data into a documented HMM analysis pipeline.
- [ ] Visualize Viterbi-decoded states over time.
- [ ] Compare true and estimated degradation-stage trajectories.
- [ ] Compare filtering, smoothing, and Viterbi estimates.
- [ ] Expand automated tests for the forward, backward, and parameter-learning algorithms.
- [ ] Evaluate the model on independent datasets.
- [ ] Document data provenance, preprocessing, and state interpretation.
- [ ] Investigate remaining useful life estimation using an appropriate evaluation methodology.
- [ ] Produce reproducible experiment reports and model evaluation metrics.

## Author

**Jeb-Un-Nesa Tithy**

Software Engineering Student  
Dhaka, Bangladesh

GitHub: [@Jtithy](https://github.com/Jtithy)

## License

No license has been specified for this repository. A `LICENSE` file should be added if the project is to be distributed under a particular open-source license.
