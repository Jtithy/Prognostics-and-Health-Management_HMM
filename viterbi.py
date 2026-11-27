# Viterbi decoding and stage estimation for a discrete-observation HMM.
# Conventions match the rest of the project: states and symbols are 1-based.

import numpy as np

from backward_pass import backward_pass
from forward_pass import forward_pass


def viterbi(Y, pinit, A, B):
    """
    Most likely state sequence for observations Y (1-based symbols).

    Returns
    -------
    path     : (L,) int array of 1-based states (compatible with print_states)
    log_prob : log P(Y, best path)
    Works in the log domain, so long sequences do not underflow and
    zero entries in pinit/A/B are handled (log 0 = -inf).
    """
    Y = np.asarray(Y, dtype=int).ravel()
    pinit = np.asarray(pinit, dtype=float).ravel()
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    N, M = B.shape
    L = len(Y)
    if L == 0 or A.shape != (N, N) or pinit.size != N:
        raise ValueError("Shape error!")
    if np.any(Y < 1) or np.any(Y > M):
        raise ValueError("Observation out of range.")

    with np.errstate(divide="ignore"):
        logpi, logA, logB = np.log(pinit), np.log(A), np.log(B)

    delta = np.full((N, L), -np.inf)       # best log-prob of any path ending in state j at time t
    psi = np.zeros((N, L), dtype=int)      # best predecessor of state j at time t
    delta[:, 0] = logpi + logB[:, Y[0] - 1]

    for t in range(1, L):
        scores = delta[:, t - 1, None] + logA          # scores[i, j]: come from i, go to j
        psi[:, t] = scores.argmax(axis=0)
        delta[:, t] = scores.max(axis=0) + logB[:, Y[t] - 1]

    last = int(delta[:, -1].argmax())
    log_prob = float(delta[last, -1])
    if not np.isfinite(log_prob):
        raise ValueError("Sequence has zero probability under this model.")

    path = np.zeros(L, dtype=int)
    path[-1] = last
    for t in range(L - 1, 0, -1):                       # backtrack
        path[t - 1] = psi[path[t], t]
    return path + 1, log_prob


def state_posteriors(Y, pinit, A, B, smoothed=True):
    """
    (N, L) matrix of P(state_t = i | observations).
    smoothed=True : uses the whole sequence (offline analysis).
    smoothed=False: uses only Y[0..t] (what you would know in real time).
    """
    Y = np.asarray(Y, dtype=int).ravel()
    U = np.ones(len(Y) - 1, dtype=int)
    Pf, scales = forward_pass(Y, U, pinit, A, B, return_scales=True)
    if not smoothed:
        return Pf
    G = Pf * backward_pass(Y, U, A, B, scales)
    return G / G.sum(axis=0, keepdims=True)


def stage_percent(gamma):
    """
    Degradation percentage per time step from state posteriors, assuming the
    states are ordered healthy (state 1) -> failed (state N):
        0 % = certainly in state 1, 100 % = certainly in state N.
    """
    N = gamma.shape[0]
    expected_state = (np.arange(1, N + 1)[:, None] * gamma).sum(axis=0)
    return (expected_state - 1) / (N - 1) * 100.0
