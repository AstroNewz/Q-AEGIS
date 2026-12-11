"""Dimension-matched determinant controls for a fixed spin sector."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh

from .hamiltonians import ground_energy


def pt2_order(hamiltonian: NDArray, size: int) -> NDArray[np.int64]:
    """Grow a variational space by absolute Epstein–Nesbet contributions."""
    if not 1 <= size <= len(hamiltonian):
        raise ValueError("PT2 dimension is outside the sector")
    diagonal = hamiltonian.diagonal()
    selected = [int(np.argmin(diagonal))]
    remaining = np.ones(len(diagonal), dtype=bool)
    remaining[selected] = False

    while len(selected) < size:
        energies, states = eigh(hamiltonian[np.ix_(selected, selected)], subset_by_index=(0, 0))
        candidates = np.flatnonzero(remaining)
        residual = hamiltonian[np.ix_(candidates, selected)] @ states[:, 0]
        denominator = np.maximum(np.abs(diagonal[candidates] - energies[0]), 1e-12)
        scores = np.round(residual**2 / denominator, 13)
        winner = int(candidates[np.argmax(scores)])
        selected.append(winner)
        remaining[winner] = False

    return np.asarray(selected)


def uniform_energies(hamiltonian: NDArray, size: int, trials: int, seed: int) -> NDArray:
    if not 1 <= size <= len(hamiltonian) or trials < 1:
        raise ValueError("uniform control requires a valid dimension and positive trial count")
    rng = np.random.default_rng(seed)
    return np.asarray(
        [ground_energy(hamiltonian, rng.choice(len(hamiltonian), size, replace=False)) for _ in range(trials)]
    )
