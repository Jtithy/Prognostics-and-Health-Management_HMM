# Hidden Markov Model backward pass

import numpy as np

def backward_pass(Y, U, A, B, scales=None):
    Y = np.asarray(Y, dtype=int).ravel()
    U = np.asarray(U).ravel()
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
        or len(U) != L - 1
        or np.any(Y < 1)
        or np.any(Y > M)
    ):
        raise ValueError("Dimension error.")

    Pb = np.zeros((N, L))
    Pb[:, -1] = 1.0

    if scales is not None:
        scales = np.asarray(scales, dtype=float).ravel()

        if len(scales) != L or np.any(scales <= 0):
            raise ValueError("Invalid scaling factors.")

        for t in range(L - 2, -1, -1):
            Pb[:, t] = (
                A @ (B[:, Y[t + 1] - 1] * Pb[:, t + 1])
            ) / scales[t + 1]

    else:
        # Normalized backward recursion
        for t in range(L - 2, -1, -1):
            Pb[:, t] = (
                A @ (B[:, Y[t + 1] - 1] * Pb[:, t + 1])
            )

            c = Pb[:, t].sum()

            if c > np.finfo(float).eps:
                Pb[:, t] /= c

    return Pb