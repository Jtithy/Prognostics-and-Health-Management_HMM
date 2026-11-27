# Hidden Markov Model parameter learning (Baum-Welch) over MULTIPLE observation sequences.
# Expected counts are summed across all sequences before each M-step (pooled EM),
# which is the maximum-likelihood update for the whole data set.

import numpy as np

from backward_pass import backward_pass
from forward_pass import forward_pass

EPS = np.finfo(float).eps


def em_param_learning(Y_list, pinit_init, A_init, B_init,
                            nr_iter=100, tol=1e-6, verbose=False):
    """
    Y_list : list of 1-based observation sequences (symbols 1..M)
    Returns: pinit, A, B, loglik_history (total log-likelihood before each update)
    Stops early when the total log-likelihood improves by less than `tol`.
    """
    Y_list = [np.asarray(Y, dtype=int).ravel() for Y in Y_list]
    pinit = np.asarray(pinit_init, dtype=float).ravel().copy()
    A = np.asarray(A_init, dtype=float).copy()
    B = np.asarray(B_init, dtype=float).copy()

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D matrices.")
    N, M = B.shape
    if len(Y_list) == 0 or pinit.size != N or A.shape != (N, N):
        raise ValueError("Shape error!")
    for Y in Y_list:
        if Y.size == 0 or np.any(Y < 1) or np.any(Y > M):
            raise ValueError("Observation out of range or empty sequence.")

    history = []

    for it in range(1, nr_iter + 1):
        pinit_num = np.zeros(N)
        xi_sum = np.zeros((N, N))
        gamma_trans = np.zeros(N)   # sum of gamma over t = 0..L-2
        gamma_all = np.zeros(N)     # sum of gamma over all t
        B_num = np.zeros((N, M))
        total_ll = 0.0

        for Y in Y_list:
            L = len(Y)
            U = np.ones(L - 1, dtype=int)
            Pf, scales = forward_pass(Y, U, pinit, A, B, return_scales=True)
            Pb = backward_pass(Y, U, A, B, scales)
            total_ll += np.log(scales).sum()

            G = Pf * Pb
            G /= G.sum(axis=0, keepdims=True)

            if L > 1:
                W = B[:, Y[1:] - 1] * Pb[:, 1:]                       # (N, L-1)
                c = np.einsum("it,ij,jt->t", Pf[:, :-1], A, W)        # per-t normaliser
                xi_sum += A * ((Pf[:, :-1] / c) @ W.T)

            pinit_num += G[:, 0]
            gamma_trans += G[:, :-1].sum(axis=1)
            gamma_all += G.sum(axis=1)
            B_num += G @ np.eye(M)[Y - 1]                              # (N, M) emission counts

        history.append(total_ll)
        if verbose:
            print(f"Iteration {it}: total log-likelihood = {total_ll:.6f}")
        if it > 1 and abs(history[-1] - history[-2]) < tol:
            break

        # M-step (rows with no expected visits keep their previous values)
        pinit = pinit_num / pinit_num.sum()

        ok = gamma_trans > EPS
        A[ok] = xi_sum[ok] / gamma_trans[ok, None]
        A /= A.sum(axis=1, keepdims=True)

        ok = gamma_all > EPS
        B[ok] = B_num[ok] / gamma_all[ok, None]
        B /= B.sum(axis=1, keepdims=True)

    return pinit, A, B, history