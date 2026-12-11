from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class QubitCalibration:
    t1_us: float
    t2_us: float
    p1_given_0: float
    p0_given_1: float


@dataclass(frozen=True)
class ZZCoupling:
    left: int
    right: int
    rad_per_us: float


@dataclass(frozen=True)
class Calibration:
    backend: str
    calibration_id: str
    idle_us: float
    qubits: tuple[QubitCalibration, ...]
    zz: tuple[ZZCoupling, ...]

    def __post_init__(self) -> None:
        for label in (self.backend, self.calibration_id):
            if not isinstance(label, str) or not label.strip():
                raise ValueError("backend and calibration_id must be nonempty strings")
        if not _finite(self.idle_us) or self.idle_us < 0:
            raise ValueError("idle_us must be finite and nonnegative")
        if not 4 <= len(self.qubits) <= 8:
            raise ValueError("calibration must cover 4 to 8 qubits")

        for qubit in self.qubits:
            t1, t2 = qubit.t1_us, qubit.t2_us
            if not (_finite(t1) and _finite(t2) and 0 < t2 <= 2 * t1):
                raise ValueError("relaxation times must satisfy 0 < T2 <= 2 T1")
            for prob in (qubit.p1_given_0, qubit.p0_given_1):
                if not _finite(prob) or not 0 <= prob <= 1:
                    raise ValueError("readout probabilities must be in [0, 1]")

        pairs = set()
        for coupling in self.zz:
            left, right = coupling.left, coupling.right
            if type(left) is not int or type(right) is not int:
                raise ValueError("ZZ couplings require integer qubit indices")
            if not 0 <= left < right < len(self.qubits) or (left, right) in pairs:
                raise ValueError("ZZ qubit pairs must be unique, ordered and in range")
            if not _finite(coupling.rad_per_us):
                raise ValueError("ZZ coupling rates must be finite")
            pairs.add((left, right))

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        fields = dict(data)
        fields["qubits"] = tuple(QubitCalibration(**qubit) for qubit in fields["qubits"])
        fields["zz"] = tuple(ZZCoupling(**coupling) for coupling in fields["zz"])
        return cls(**fields)


def _finite(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value)


def synthetic_calibration(qubits: int) -> Calibration:
    return Calibration(
        backend="density-matrix",
        calibration_id="synthetic-v1",
        idle_us=12.0,
        qubits=tuple(
            QubitCalibration(
                t1_us=82.0 + 7 * q,
                t2_us=37.0 + 4 * q,
                p1_given_0=(8 + 2 * q) / 1000,
                p0_given_1=(26 + 3 * q) / 1000,
            )
            for q in range(qubits)
        ),
        zz=tuple(ZZCoupling(q, q + 1, (-1) ** q * (17 + q) / 1000) for q in range(qubits - 1)),
    )


def local_contractions(calibration: Calibration) -> NDArray[np.float64]:
    """Pauli contractions with maximally mixed spectators."""
    t1 = np.asarray([q.t1_us for q in calibration.qubits])
    t2 = np.asarray([q.t2_us for q in calibration.qubits])
    transverse = np.exp(-calibration.idle_us / t2)
    for pair in calibration.zz:
        contraction = np.cos(calibration.idle_us * pair.rad_per_us)
        transverse[[pair.left, pair.right]] *= contraction
    longitudinal = np.exp(-calibration.idle_us / t1)
    return np.column_stack((transverse, transverse, longitudinal))


def _apply_axis(tensor: NDArray, matrix: NDArray, axis: int) -> NDArray:
    result = np.tensordot(matrix, tensor, axes=(1, axis))
    return np.moveaxis(result, 0, axis)


def apply_local_unitary(rho: NDArray, gate: NDArray, axis: int) -> NDArray:
    ket = _apply_axis(rho, gate, axis)
    return _apply_axis(ket, gate.conj(), axis + rho.ndim // 2)


def relax_qubit(rho: NDArray, axis: int, population: float, coherence: float) -> None:
    blocks = np.moveaxis(rho, (axis, axis + rho.ndim // 2), (0, 1))
    blocks[0, 0] += (1 - population) * blocks[1, 1]
    blocks[1, 1] *= population
    blocks[0, 1] *= coherence
    blocks[1, 0] *= coherence


def readout_probabilities(rho: NDArray, calibration: Calibration) -> NDArray:
    shape = (2,) * len(calibration.qubits)
    size = 1 << len(calibration.qubits)
    probabilities = np.diag(rho.reshape(size, size)).real.reshape(shape)
    for axis, qubit in enumerate(calibration.qubits):
        p10, p01 = qubit.p1_given_0, qubit.p0_given_1
        confusion = np.asarray([[1 - p10, p01], [p10, 1 - p01]])
        probabilities = _apply_axis(probabilities, confusion, axis)
    probabilities = np.maximum(probabilities.ravel(), 0)
    return probabilities / probabilities.sum()


def noisy_probabilities(state: NDArray, frames: NDArray, calibration: Calibration) -> NDArray:
    count = len(calibration.qubits)
    shape = (2,) * count
    if state.shape != (1 << count,) or frames.shape != (count, 2, 2):
        raise ValueError("state, frames and calibration must have the same qubit count")

    encoded = state.reshape(shape)
    for axis, gate in enumerate(frames):
        encoded = _apply_axis(encoded, gate, axis)

    basis = np.arange(1 << count)
    phases = np.zeros(basis.size)
    for pair in calibration.zz:
        parity = ((basis >> (count - 1 - pair.left)) ^ (basis >> (count - 1 - pair.right))) & 1
        phases += pair.rad_per_us * (1 - 2 * parity)
    evolved = encoded.ravel() * np.exp(-0.5j * calibration.idle_us * phases)
    rho = np.outer(evolved, evolved.conj()).reshape(shape + shape)

    for axis, qubit in enumerate(calibration.qubits):
        population = np.exp(-calibration.idle_us / qubit.t1_us)
        coherence = np.exp(-calibration.idle_us / qubit.t2_us)
        relax_qubit(rho, axis, population, coherence)

    for axis, gate in enumerate(frames):
        rho = apply_local_unitary(rho, gate.conj().T, axis)

    return readout_probabilities(rho, calibration)
