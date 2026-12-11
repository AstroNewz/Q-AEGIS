from itertools import product
from math import comb

import numpy as np
import pytest

from q_aegis.hamiltonians import exact_diagonalization, ground_energy, make_problem


def test_frustrated_spectrum_matches_pauli_construction():
    problem = make_problem("frustrated", 4)
    paulis = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    reference = np.zeros((16, 16), dtype=complex)
    for (left, right, strength), pauli in product(problem.couplings, paulis):
        term = np.ones((1, 1))
        for qubit in range(problem.qubits):
            term = np.kron(term, pauli if qubit in (left, right) else np.eye(2))
        reference += strength * term / 4

    values, vectors = exact_diagonalization(problem.hamiltonian)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(reference), atol=1e-12)
    np.testing.assert_allclose(reference @ vectors, vectors * values, atol=1e-12)


@pytest.mark.parametrize("model, qubits", [("frustrated", 8), ("fe2s2", 5)])
def test_total_spin_and_registered_sector(model, qubits):
    problem = make_problem(model, qubits)
    hamiltonian, spin = problem.hamiltonian, problem.spin_squared
    np.testing.assert_allclose(hamiltonian @ spin, spin @ hamiltonian, atol=1e-12)
    assert spin[0, 0] == qubits * (qubits + 2) / 4
    assert hamiltonian[0, 0] == pytest.approx(sum(j for _, _, j in problem.couplings) / 4)
    assert len(problem.sector) == comb(qubits, qubits // 2)
    assert all(
        qubits - 2 * int(word).bit_count() == problem.twice_magnetization for word in problem.sector
    )
    assert ground_energy(hamiltonian, problem.sector) == pytest.approx(ground_energy(hamiltonian))
