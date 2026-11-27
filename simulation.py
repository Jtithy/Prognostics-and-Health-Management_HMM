# Hidden Markov Model simulation
import numpy as np

def simulation(pinit, A, B, U):
    pinit = np.asarray(pinit, dtype=float).ravel()
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    U = np.asarray(U).ravel()

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D matrices.")

    N = A.shape[0]

    if (
        A.shape[1] != N
        or B.shape[0] != N
        or len(pinit) != N
        or B.shape[1] == 0
        or len(U) < 0
    ):
        raise ValueError("Dimension error.")

    for name, p in [("pinit", pinit)]:
        if np.any(p < 0) or not np.isclose(p.sum(), 1):
            raise ValueError(f"Invalid {name} probabilities.")

    for name, matrix in [("A", A), ("B", B)]:
        if (
            not np.all(np.isfinite(matrix))
            or np.any(matrix < 0)
            or not np.allclose(matrix.sum(axis=1), 1)
        ):
            raise ValueError(f"Invalid probability matrix: {name}")

    L = len(U) + 1
    X = np.zeros(L, dtype=int)
    Y = np.zeros(L, dtype=int)

    X[0] = state_sampler(pinit)
    Y[0] = state_sampler(B[X[0] - 1, :])

    for i in range(1, L):
        X[i] = state_sampler(A[X[i - 1] - 1, :])
        Y[i] = state_sampler(B[X[i] - 1, :])

    return Y, X


# sampler function
def state_sampler(xprob):
    xprob = np.asarray(xprob, dtype=float).ravel()

    if xprob.size == 0:
        raise ValueError("Probability vector cannot be empty.")

    if not np.all(np.isfinite(xprob)):
        raise ValueError("Probabilities must be finite.")

    if np.any(xprob < 0) or np.any(xprob > 1):
        raise ValueError("Probabilities must be between 0 and 1.")

    if not np.isclose(np.sum(xprob), 1.0, atol=1e-6):
        raise ValueError("Sum of probabilities must be 1.")

    # Returns a 1-based state or observation label
    return int(np.random.choice(
        np.arange(1, len(xprob) + 1),
        p=xprob / np.sum(xprob)
    ))

