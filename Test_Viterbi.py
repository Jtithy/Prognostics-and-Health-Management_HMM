# Sanity checks for viterbi.py on simulated data where the true states are known.

import itertools
import numpy as np
from viterbi import viterbi, state_posteriors, stage_percent
from simulation import simulation
np.set_printoptions(suppress=True, precision=3)

pinit = np.array([1., 0., 0.])
A = np.array([[.95, .04, .01], [0., .90, .10], [0., 0., 1.]])
B = np.array([[.70, .10, .10, .10], [.10, .60, .15, .15], [.05, .10, .30, .55]])

# 1. Brute force: Viterbi must equal the best of all N^L paths (short sequence)
np.random.seed(0)
Ys, _ = simulation(pinit, A, B, np.ones(7))
best, best_p = None, -1.0
for s in itertools.product(range(3), repeat=len(Ys)):
    p = pinit[s[0]] * B[s[0], Ys[0] - 1]
    for t in range(1, len(Ys)):
        p *= A[s[t - 1], s[t]] * B[s[t], Ys[t] - 1]
    if p > best_p:
        best, best_p = np.array(s) + 1, p
path, lp = viterbi(Ys, pinit, A, B)
print("Brute force match:", np.array_equal(path, best), "| log-prob diff:", abs(lp - np.log(best_p)))

# 2. Long simulated sequence: compare against the true hidden states
Y, X = simulation(pinit, A, B, np.ones(299))
path, _ = viterbi(Y, pinit, A, B)
post = state_posteriors(Y, pinit, A, B)
print("Viterbi accuracy      :", np.mean(path == X))
print("Posterior-argmax acc. :", np.mean(post.argmax(0) + 1 == X))
print("True stage %  (every 50 steps):", ((X - 1) / 2 * 100)[::50])
print("Est. stage %  (every 50 steps):", stage_percent(post)[::50])
