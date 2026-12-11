"""Spin-1/2 exchange models in the computational basis, with qubit 0 first."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh


@dataclass(frozen=True)
class SpinProblem:
    model: str
    qubits: int
    couplings: tuple[tuple[int, int, float], ...]
    hamiltonian: NDArray[np.float64]
    spin_squared: NDArray[np.float64]
    sector: NDArray[np.int64]

    @property
    def twice_magnetization(self) -> int:
        return self.qubits % 2


def _exchange(qubits: int, couplings: tuple[tuple[int, int, float], ...]) -> NDArray:
    basis = np.arange(1 << qubits)
    matrix = np.zeros((basis.size, basis.size))
    for left, right, strength in couplings:
        flip = (1 << (qubits - 1 - left)) | (1 << (qubits - 1 - right))
        opposite = ((basis >> (qubits - 1 - left)) ^ (basis >> (qubits - 1 - right))) & 1
        matrix[basis, basis] += (1 - 2 * opposite) * (strength / 4)
        active = basis[opposite == 1]
        matrix[active, active ^ flip] += strength / 2
    return matrix


def make_problem(model: str, qubits: int) -> SpinProblem:
    if type(qubits) is not int or not 4 <= qubits <= 8:
        raise ValueError("qubits must be an integer between 4 and 8")

    if model == "frustrated":
        couplings = tuple((q, q + 1, 1.0 if q % 2 == 0 else 0.16) for q in range(qubits - 1))
        couplings += tuple((q, q + 2, 0.22) for q in range(qubits - 2))
    elif model == "fe2s2":
        # Core sites are Fe(0), S(1), Fe(2), S(3). The tail is an effective bath.
        couplings = ((0, 1, 0.85), (1, 2, 0.55), (2, 3, 0.85), (0, 3, 0.55))
        couplings += ((0, 2, 1.20), (1, 3, -0.15))
        couplings += tuple((q, q + 1, 0.35) for q in range(3, qubits - 1))
    else:
        raise ValueError(f"unknown spin model {model!r}")

    all_pairs = tuple((i, j, 2.0) for i in range(qubits) for j in range(i + 1, qubits))
    spin_squared = _exchange(qubits, all_pairs) + (3 * qubits / 4) * np.eye(1 << qubits)
    sector = np.asarray([i for i in range(1 << qubits) if i.bit_count() == qubits // 2])
    return SpinProblem(model, qubits, couplings, _exchange(qubits, couplings), spin_squared, sector)


def exact_diagonalization(
    hamiltonian: NDArray, basis: NDArray | None = None
) -> tuple[NDArray, NDArray]:
    matrix = hamiltonian if basis is None else hamiltonian[np.ix_(basis, basis)]
    return eigh(matrix)


def ground_energy(hamiltonian: NDArray, basis: NDArray | None = None) -> float:
    matrix = hamiltonian if basis is None else hamiltonian[np.ix_(basis, basis)]
    return float(eigh(matrix, subset_by_index=(0, 0), eigvals_only=True)[0])
