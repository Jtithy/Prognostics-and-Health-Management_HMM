Prognostics and Health Management – Hidden Markov Model

A pure-NumPy toolkit for discrete-observation Hidden Markov Models (HMMs) applied to machine health prognostics. It simulates sequences, learns the model parameters from run-to-failure data with Baum-Welch (EM), and estimates the hidden health stage of a machine with Viterbi decoding.

The sensor data used here are T2 temperature readings from 218 degradation sequences. They are discretised with K-Means into symbols 1–4, and the HMM models how the machine moves through hidden degradation stages (healthy → degraded → failed).

Model
Symbol Meaning Shape
pinit Initial state distribution (N,)
A Transition matrix, A[i, j] = P(next = j | now = i) (N, N)
B Emission matrix, B[i, k] = P(symbol = k+1 | state = i) (N, M)

N is the number of hidden states and M is the number of observation symbols. The default setup uses N = 3 states and M = 4 symbols with a left-to-right structure (a machine never recovers, and state 3 is absorbing). Entries initialised to zero stay zero during EM, which enforces this structure.

Convention: states and symbols are 1-based everywhere (symbols 1..M, states 1..N). Matrices are indexed 0-based internally, so symbol k is column k-1 of B.

All rows of A and B must sum to 1 (simulation.py checks this with np.allclose, so rounded values such as 0.9999 will be rejected). If you type matrices by hand, renormalise them:

python
A = A / A.sum(axis=1, keepdims=True)
B = B / B.sum(axis=1, keepdims=True)
Project structure
.
├── simulation.py # Generate state (X) and observation (Y) sequences
├── forward*pass.py # Scaled forward algorithm
├── backward_pass.py # Scaled backward algorithm
├── em_param_learning.py # Baum-Welch EM, pooled over many sequences
├── viterbi.py # Viterbi decoding, state posteriors, stage percentage
├── print_states.py # Print a state sequence as a compact string
├── Learning_Params_Multi-Observ.py # Learn parameters from the real 150-sequence data
├── test_viterbi.py # Sanity checks for Viterbi on simulated data
└── Data/
├── T2_data.md # Raw T2 arrays (arr1 … arr218)
├── T2_temperature_graph.png # Plot of the raw data
├── Continuous_Data_Graph.py # Plot the continuous T2 data
└── Discrete_Data/
├── random*{25,50,75,100,125,150}\_t2_arrays.py # Random subsets of the 218 arrays
├── {25,50,75,100,125,150}\_Discrete_Graph.py # K-Means discretisation + plot
└── {25,50,75,100,125,150}\_Discrete_Values.txt # Discretised symbols (1..4)
Installation

Requires Python 3.9+.

bash
python -m venv .venv

# Windows PowerShell: .venv\Scripts\Activate.ps1

# Linux / macOS: source .venv/bin/activate

pip install numpy matplotlib scikit-learn

NumPy is all the HMM code needs. matplotlib and scikit-learn are used only by the scripts in Data/.

Modules
simulation.py
python
Y, X = simulation(pinit, A, B, U)

Simulates len(U) + 1 time steps and returns observations Y and hidden states X (both 1-based). U is only used for its length (for example np.ones(299) gives 300 steps).

forward_pass.py
python
Pf, scales = forward_pass(Y, U, pinit, A, B, return_scales=True)

Returns the scaled forward probabilities Pf with shape (N, L). Each column is the filtered state distribution given the observations so far. scales holds the per-step normalisers, and the sequence log-likelihood is np.log(scales).sum().

backward_pass.py
python
Pb = backward_pass(Y, U, A, B, scales)

Scaled backward probabilities, using the scales from the forward pass. Smoothed state posteriors are Pf \* Pb, renormalised per column.

em_param_learning.py
python
pinit, A, B, history = em_param_learning(
Y_list, pinit_init, A_init, B_init,
nr_iter=100, tol=1e-6, verbose=False)

Baum-Welch over a list of sequences. Expected counts are summed across all sequences before each update, which is the maximum-likelihood update for the whole data set. This replaces the earlier approach of fitting each sequence separately and averaging the parameters. history is the total log-likelihood per iteration, and EM stops early when the improvement drops below tol.

viterbi.py
python
path, log_prob = viterbi(Y, pinit, A, B)
gamma = state_posteriors(Y, pinit, A, B, smoothed=True)
stage = stage_percent(gamma)
Function Output
viterbi Most likely state path (1-based) and its log-probability. It works in the log domain, so long sequences do not underflow and zero probabilities are handled.
state_posteriors P(state_t = i | data) with shape (N, L). smoothed=True uses the whole sequence (offline). smoothed=False uses only observations up to time t (real-time monitoring).
stage_percent Degradation percentage per time step, from 0 % (certainly state 1) to 100 % (certainly state N). It assumes states are ordered healthy → failed.
print_states.py
python
print_states(path) # e.g. 1112223333
Typical workflow
python
import re
import numpy as np
from em_param_learning import em_param_learning
from viterbi import viterbi, state_posteriors, stage_percent

# 1. Load discretised data and split it into sequences

data = np.array(re.findall(r"\d+", open("Data/Discrete_Data/150_Discrete_Values.txt").read()), dtype=int)
lengths = [...] # sequence lengths (see Learning_Params_Multi-Observ.py)
Y_sequences = np.split(data, np.cumsum(lengths)[:-1])

# 2. Initial guess (left-to-right)

pinit_init = np.array([1., 0., 0.])
A_init = np.array([[.7, .2, .1], [0., .6, .4], [0., 0., 1.]])
B_init = np.array([[.70, .10, .10, .10],
                   [.10, .60, .15, .15],
                   [.10, .15, .35, .40]])

# 3. Learn parameters from all sequences

pinit, A, B, hist = em_param_learning(Y_sequences, pinit_init, A_init, B_init, nr_iter=500)

# 4. Decode the health stage of one sequence

Y = Y_sequences[3]
path, logp = viterbi(Y, pinit, A, B)
stage = stage_percent(state_posteriors(Y, pinit, A, B))

Run the learning script on the real data:

bash
python Learning_Params_Multi-Observ.py
Preparing the data
Data/T2_data.md holds the raw T2 arrays arr1 … arr218.
random_N_t2_arrays.py contains a random subset of N arrays (N = 25 … 150).
N_Discrete_Graph.py clusters the readings with K-Means and plots the result.
N_Discrete_Values.txt contains the resulting symbols 1..4 used by the HMM.

Run the data scripts from inside Data/ or Data/Discrete_Data/, because they use relative paths.

Testing
bash
python test_viterbi.py

The script checks that Viterbi matches a brute-force search over all N^L paths on a short sequence. It then decodes a long simulated sequence and compares the result with the true hidden states.

The core algorithms were also verified as follows:

The scaled forward log-likelihood and the forward-backward posteriors match brute-force enumeration.
The EM log-likelihood increases at every iteration.
Known limitations
Weak model on the real data. With the 3-state model, the pooled EM log-likelihood on the 150-sequence set (about −28,046) is only slightly better than an i.i.d. symbol baseline (about −28,052). States 1 and 3 end up with very similar emission distributions, so Viterbi tends to jump to the absorbing failed state almost immediately. Treat the stage percentages from this model as indicative only until the model is improved (different number of states, better initialisation, or constrained emissions).
Slow convergence. EM may use all of nr_iter without reaching tol.
Offline decoding. Viterbi and the smoothed posteriors need the full sequence. For real-time use, call state_posteriors(..., smoothed=False).
Equal-length assumption in U. U is only a length placeholder; there are no input-dependent transitions.
Stage ordering. stage_percent is meaningful only if state 1 is the healthy state and state N is the failed state.
