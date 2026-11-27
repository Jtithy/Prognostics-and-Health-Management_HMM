# Hidden Markov Model forward pass

import numpy as np


def forward_pass(Y, U, pinit, A, B, return_scales=False):
    Y = np.asarray(Y, dtype=int).ravel()
    U = np.asarray(U).ravel()
    pinit = np.asarray(pinit, dtype=float).ravel()
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D matrices.")

    N = A.shape[0]
    M = B.shape[1]
    L = len(Y)

    if (
        L == 0
        or A.shape[1] != N
        or B.shape[0] != N
        or len(pinit) != N
        or len(U) != L - 1
        or np.any(Y < 1)
        or np.any(Y > M)
    ):
        raise ValueError("Dimension or observation error.")

    if (
        np.any(pinit < 0)
        or np.any(A < 0)
        or np.any(B < 0)
        or not np.all(np.isfinite(pinit))
        or not np.all(np.isfinite(A))
        or not np.all(np.isfinite(B))
        or not np.isclose(pinit.sum(), 1.0)
        or not np.allclose(A.sum(axis=1), 1.0)
        or not np.allclose(B.sum(axis=1), 1.0)
    ):
        raise ValueError("Invalid probability parameters.")

    Pf = np.zeros((N, L))
    scales = np.zeros(L)

    # Initialization
    Pf[:, 0] = pinit * B[:, Y[0] - 1]
    scales[0] = Pf[:, 0].sum()

    if scales[0] <= 0:
        raise ValueError("Observation sequence has zero probability.")

    Pf[:, 0] /= scales[0]

    # Forward recursion
    for t in range(1, L):
        Pf[:, t] = (
            Pf[:, t - 1] @ A
        ) * B[:, Y[t] - 1]

        scales[t] = Pf[:, t].sum()

        if scales[t] <= 0:
            raise ValueError(
                "Observation sequence has zero probability."
            )

        Pf[:, t] /= scales[t]

    if return_scales:
        return Pf, scales

    return Pf