from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import xlogy

from .hamiltonians import SpinProblem


@dataclass(frozen=True)
class ExchangeCircuit:
    qubits: int
    basis: NDArray[np.int64]
    reference: int
    edges: tuple[tuple[int, int], ...]
    pairs: tuple[tuple[NDArray, NDArray], ...]


@dataclass(frozen=True)
class SamplerFit:
    angles: NDArray[np.float64]
    state: NDArray[np.float64]
    converged: bool
    iterations: int


def exchange_circuit(problem: SpinProblem, layers: int) -> ExchangeCircuit:
    if layers < 1:
        raise ValueError("layers must be positive")
    qubits, basis = problem.qubits, problem.sector
    reference = sum(1 << (qubits - 1 - q) for q in range(1, qubits, 2))
    sweep = tuple((q, q + 1) for start in (0, 1) for q in range(start, qubits - 1, 2))
    edges = tuple(
        edge for layer in range(layers) for edge in (sweep if layer % 2 == 0 else sweep[::-1])
    )
    indices = {}
    for left, right in sweep:
        high, low = 1 << (qubits - 1 - left), 1 << (qubits - 1 - right)
        first = np.flatnonzero(((basis & high) == 0) & ((basis & low) != 0))
        second = np.searchsorted(basis, basis[first] ^ high ^ low)
        indices[left, right] = first, second
    return ExchangeCircuit(qubits, basis, reference, edges, tuple(indices[edge] for edge in edges))


def _rotate(state: NDArray, left: NDArray, right: NDArray, cosine: float, sine: float) -> NDArray:
    rotated = state.copy()
    rotated[left] = cosine * state[left] - sine * state[right]
    rotated[right] = sine * state[left] + cosine * state[right]
    return rotated


def _forward(circuit: ExchangeCircuit, cosines: NDArray, sines: NDArray) -> list[NDArray]:
    initial = np.zeros(circuit.basis.size)
    initial[np.searchsorted(circuit.basis, circuit.reference)] = 1
    states = [initial]
    for (left, right), cosine, sine in zip(circuit.pairs, cosines, sines, strict=True):
        states.append(_rotate(states[-1], left, right, cosine, sine))
    return states


def shannon_entropy(probabilities: NDArray) -> float:
    return float(-xlogy(probabilities, probabilities).sum())


def train_sampler(
    problem: SpinProblem,
    circuit: ExchangeCircuit,
    entropy_weight: float,
    spin_weight: float,
    seed: int,
    maxiter: int,
) -> SamplerFit:
    region = np.ix_(circuit.basis, circuit.basis)
    operator = problem.hamiltonian[region] + spin_weight * problem.spin_squared[region]
    initial = np.random.default_rng(seed).normal(0, 0.3, len(circuit.edges))

    def objective(angles: NDArray) -> tuple[float, NDArray]:
        cosines, sines = np.cos(angles), np.sin(angles)
        states = _forward(circuit, cosines, sines)
        state = states[-1]
        probabilities = state**2
        action = operator @ state
        loss = float(state @ action) - entropy_weight * shannon_entropy(probabilities)
        logp = np.log(np.maximum(probabilities, np.finfo(float).tiny))
        adjoint = 2 * (action + entropy_weight * state * (logp + 1))
        gradient = np.empty_like(angles)
        for gate in reversed(range(len(circuit.edges))):
            left, right = circuit.pairs[gate]
            output = states[gate + 1]
            gradient[gate] = adjoint[right] @ output[left] - adjoint[left] @ output[right]
            adjoint = _rotate(adjoint, left, right, cosines[gate], -sines[gate])
        return loss, gradient

    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7},
    )
    state = np.zeros(1 << circuit.qubits)
    state[circuit.basis] = _forward(circuit, np.cos(result.x), np.sin(result.x))[-1]
    return SamplerFit(result.x, state, bool(result.success), int(result.nit))


def draw_shots(probabilities: NDArray, shots: int, qubits: int, seed: int) -> list[str]:
    draws = np.random.default_rng(seed).choice(len(probabilities), size=shots, p=probabilities)
    return [format(draw, f"0{qubits}b") for draw in draws]


def exchange_gates(
    left: int, right: int, angle: float
) -> tuple[tuple[tuple[int, ...], float | None], ...]:
    # conjugate the controlled ry(2θ) onto |01>, |10>
    return (
        ((left, right), None),
        ((left,), angle),
        ((right, left), None),
        ((left,), -angle),
        ((right, left), None),
        ((left, right), None),
    )


def openqasm(circuit: ExchangeCircuit, angles: NDArray, rotvec: NDArray, idle_us: float) -> str:
    count = circuit.qubits
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{count}] q;", f"bit[{count}] c;"]
    for q in range(count):
        if circuit.reference & (1 << (count - 1 - q)):
            lines.append(f"x q[{q}];")
    for (left, right), angle in zip(circuit.edges, angles, strict=True):
        for qubits, radians in exchange_gates(left, right, angle):
            if radians is None:
                lines.append(f"cx q[{qubits[0]}], q[{qubits[1]}];")
            else:
                lines.append(f"ry({radians:.17g}) q[{qubits[0]}];")

    frame_gates = []
    for q, vector in enumerate(rotvec):
        angle = np.linalg.norm(vector)
        if angle == 0:
            continue
        azimuth = np.arctan2(vector[1], vector[0])
        polar = np.arctan2(np.hypot(vector[0], vector[1]), vector[2])
        rotations = (
            ("rz", -azimuth),
            ("ry", -polar),
            ("rz", angle),
            ("ry", polar),
            ("rz", azimuth),
        )
        frame_gates.extend((axis, radians, q) for axis, radians in rotations)

    lines.extend(f"{axis}({radians:.17g}) q[{q}];" for axis, radians, q in frame_gates)
    lines.append("barrier q;")
    if idle_us > 0:
        lines.append(f"delay[{np.format_float_positional(idle_us, trim='-')}us] q;")
    lines.append("barrier q;")
    lines.extend(f"{axis}({-radians:.17g}) q[{q}];" for axis, radians, q in reversed(frame_gates))
    lines.extend(f"c[{q}] = measure q[{q}];" for q in range(count))
    return "\n".join(lines) + "\n"
