# HMM parameter learning on real discrete data: pooled EM over all sequences

import re
import numpy as np
from em_param_learning import em_param_learning
from forward_pass import forward_pass
np.set_printoptions(suppress=True, precision=4)

DATA_PATH = "Data/Discrete_Data/150_Discrete_Values.txt"

def load_sequence(path):
    with open(path, "r") as f:
        return np.array(re.findall(r"\d+", f.read()), dtype=int)

data = load_sequence(DATA_PATH)
print("Total length:", len(data), "| symbols found:", np.unique(data))

lengths = [157, 116, 74, 218, 151, 287, 167, 177, 224, 248, 93, 138, 95, 135, 145, 145, 215, 144, 79, 149, 117, 156, 364, 60, 181, 165, 89, 128, 136, 117, 179, 91, 130, 152, 164, 58, 80, 148, 163, 181, 258, 55, 183, 150, 132, 123, 188, 203, 88, 73, 150, 124, 108, 194, 87, 45, 122, 189, 72, 110, 125, 25, 209, 187, 132, 140, 127, 234, 178, 89, 275, 136, 159, 102, 221, 191, 148, 190, 82, 195, 75, 169, 133, 115, 187, 26, 163, 280, 134, 159, 185, 48, 107, 169, 44, 197, 238, 204, 49, 117, 104, 116, 115, 103, 123, 200, 125, 194, 220, 133, 28, 217, 73, 168, 119, 152, 167, 49, 198, 133, 102, 185, 236, 191, 85, 38, 139, 38, 260, 35, 142, 155, 130, 154, 166, 120, 202, 129, 224, 91, 189, 176, 188, 134, 109, 216, 147, 175, 92, 90]
assert sum(lengths) == len(data), "Lengths do not match the data length"
Y_sequences = np.split(data, np.cumsum(lengths)[:-1])

# Initial guess (left-to-right degradation; zeros stay zero in EM)
A_init = np.array([[.7, .2, .1], [0., .6, .4], [0., 0., 1.]])
B_init = np.array([[.70, .10, .10, .10],
                   [.10, .60, .15, .15],
                   [.10, .15, .35, .40]])
pinit_init = np.array([1., 0., 0.])   # start in the healthy state


def total_ll(p, A, B):
    return sum(np.log(forward_pass(Y, np.ones(len(Y) - 1), p, A, B,
                                   return_scales=True)[1]).sum()
               for Y in Y_sequences)

pinit, A, B, hist = em_param_learning(
    Y_sequences, pinit_init, A_init, B_init, nr_iter=500, tol=1e-6, verbose=False)

print(f"\nEM stopped after {len(hist)} iterations")
print("Initial-guess total log-likelihood:", total_ll(pinit_init, A_init, B_init))
print("Learned total log-likelihood:      ", total_ll(pinit, A, B))
f = np.bincount(data, minlength=5)[1:] / len(data)
print("i.i.d. symbol baseline log-lik:    ", np.log(f[data - 1]).sum())
print("\npinit:\n", pinit)
print("A:\n", A)
print("B:\n", B)