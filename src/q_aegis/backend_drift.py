from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from math import exp, isfinite
from statistics import median

import numpy as np
from numpy.typing import NDArray

from .entropy_sampler import (
    ExchangeCircuit,
    exchange_circuit,
    exchange_gates,
    train_sampler,
)
from .hamiltonians import make_problem
from .noise_models import (
    Calibration,
    QubitCalibration,
    apply_local_unitary,
    readout_probabilities,
    relax_qubit,
)
from .subspace_finder import frame_unitaries, optimize_frames

PROCESSORS = {
    "FakeSherbrooke": ("Eagle r3", 127, "ecr"),
    "FakeTorino": ("Heron r1", 133, "cz"),
    "FakeMarrakesh": ("Heron r2", 156, "cz"),
}
CIRCUITS = (("unrotated", 1), ("folded", 3), ("q_aegis", 1))
METHODS = {
    "unrotated": "Unrotated VQC",
    "zne": "Linear ZNE",
    "q_aegis": "Q-AEGIS",
    "pt2": "Classical PT2",
}
CONDITIONS = ("nominal", "drifted")
BATCHES = ("before", "nominal_after", "drifted_after")
PROTOCOL = "cross_backend_v1"
FALLBACK_VERSION = "0.52.1"
_FALLBACK_MEDIANS = {
    "FakeSherbrooke": (
        "2025-02-26T14:43:10-05:00",
        278.419720845441,
        170.012742424418,
        0.007788096248,
        0.533333333333,
        0.019775390625,
        0.0205078125,
        0.013671875,
    ),
    "FakeTorino": (
        "2025-02-26T15:26:08-05:00",
        184.987426020393,
        140.938949034492,
        0.00419016031,
        0.068,
        0.02294921875,
        0.02001953125,
        0.02294921875,
    ),
    "FakeMarrakesh": (
        "2025-02-26T14:52:45-05:00",
        197.358376038228,
        118.426259808987,
        0.003294753646,
        0.068,
        0.009521484375,
        0.00537109375,
        0.013427734375,
    ),
}
_COHERENCE_LOSS = 0.25
_READOUT_SHIFT = 0.015
_IDLE_US = 12.0
_LAYERS = 8
_MAXITER = 2000
_ENTROPY_WEIGHT = 0.65
_SPIN_WEIGHT = 0.1
_EXCHANGE_HARTREE = 1.0


@dataclass(frozen=True)
class BackendProfile:
    name: str
    processor: str
    physical_qubits: int
    native_gate: str
    source: str
    runtime_version: str
    snapshot: str
    t1_us: float
    t2_us: float
    gate_error: float
    gate_duration_us: float
    assignment_error: float
    p1_given_0: float
    p0_given_1: float

    def __post_init__(self) -> None:
        if PROCESSORS.get(self.name) != (self.processor, self.physical_qubits, self.native_gate):
            raise ValueError(f"invalid processor metadata for {self.name}")
        if self.source not in ("fake_provider", "analytical"):
            raise ValueError("invalid calibration profile source")
        if (
            not 0 <= self.gate_error <= 0.75
            or not isfinite(self.gate_duration_us)
            or self.gate_duration_us < 0
        ):
            raise ValueError("invalid two-qubit gate calibration")
        if not 0 <= self.assignment_error <= 1:
            raise ValueError("invalid readout assignment error")
        self.calibration(6, _IDLE_US)

    def calibration(self, qubits: int, idle_us: float) -> Calibration:
        local = QubitCalibration(self.t1_us, self.t2_us, self.p1_given_0, self.p0_given_1)
        return Calibration(self.name, self.snapshot, idle_us, (local,) * qubits, ())


@dataclass(frozen=True)
class CrossBackendSpec:
    qubits: int = 6
    shots: int = 20_000
    seed: int = 42
    dimension: int = 10

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in asdict(self).values()):
            raise ValueError("qubits, shots, seed, and dimension must be integers")
        if self.qubits != 6 or not 1 <= self.dimension <= 20:
            raise ValueError("the six-qubit sector has dimension 20")
        if self.shots < max(2, self.dimension) or self.seed < 0:
            raise ValueError("need two shot batches, at least d shots, and a nonnegative seed")

    @property
    def drift_start_shot(self) -> int:
        return self.shots // 2


def _provider_profile(backend, name: str, runtime_version: str) -> BackendProfile:
    processor, physical_qubits, gate = PROCESSORS[name]
    if backend.num_qubits != physical_qubits:
        raise ValueError(f"{name} qubit count disagrees with its processor")
    properties = backend.properties()
    qubits = [backend.qubit_properties(q) for q in range(physical_qubits)]
    gates = [item for item in backend.target[gate].values() if item is not None]

    def readout_median(field: str) -> float:
        return median(properties.qubit_property(q, field)[0] for q in range(physical_qubits))

    values = (
        median(qubit.t1 for qubit in qubits) * 1e6,
        median(qubit.t2 for qubit in qubits) * 1e6,
        median(item.error for item in gates if item.error is not None),
        median(item.duration for item in gates if item.duration is not None) * 1e6,
        readout_median("readout_error"),
        readout_median("prob_meas1_prep0"),
        readout_median("prob_meas0_prep1"),
    )
    return BackendProfile(
        name,
        processor,
        physical_qubits,
        gate,
        "fake_provider",
        runtime_version,
        properties.last_update_date.isoformat(),
        *(round(value, 12) for value in values),
    )


def load_backend_profiles(source: str = "auto") -> tuple[BackendProfile, ...]:
    if source not in ("auto", "fake", "analytical"):
        raise ValueError(f"unknown backend profile source {source}")
    if source != "analytical":
        try:
            from qiskit_ibm_runtime import fake_provider
        except ModuleNotFoundError as error:
            if error.name != "qiskit_ibm_runtime":
                raise
            if source == "fake":
                raise ValueError("install q-aegis[ibm] for IBM fake-provider profiles") from error
        else:
            runtime_version = version("qiskit-ibm-runtime")
            return tuple(
                _provider_profile(getattr(fake_provider, name)(), name, runtime_version)
                for name in PROCESSORS
            )
    return tuple(
        BackendProfile(
            name,
            *PROCESSORS[name],
            "analytical",
            FALLBACK_VERSION,
            *_FALLBACK_MEDIANS[name],
        )
        for name in PROCESSORS
    )


def inject_drift(profile: BackendProfile) -> BackendProfile:
    return replace(
        profile,
        t1_us=(1 - _COHERENCE_LOSS) * profile.t1_us,
        t2_us=(1 - _COHERENCE_LOSS) * profile.t2_us,
        p0_given_1=min(1.0, profile.p0_given_1 + _READOUT_SHIFT),
    )


def cross_backend_ledger(spec: CrossBackendSpec, profiles: tuple[BackendProfile, ...]) -> dict:
    if tuple(profile.name for profile in profiles) != tuple(PROCESSORS):
        raise ValueError("the ledger needs all three processor profiles in registry order")
    problem = make_problem("frustrated", spec.qubits)
    return {
        "protocol": PROTOCOL,
        "config": asdict(spec),
        "experiment": {
            "model": problem.model,
            "couplings": [list(coupling) for coupling in problem.couplings],
            "twice_magnetization": problem.twice_magnetization,
            "exchange_unit_hartree": _EXCHANGE_HARTREE,
            "layers": _LAYERS,
            "maxiter": _MAXITER,
            "entropy_weight": _ENTROPY_WEIGHT,
            "spin_weight": _SPIN_WEIGHT,
            "idle_us": _IDLE_US,
            "noise_scales": [1, 3],
            "drift_start_shot": spec.drift_start_shot,
            "coherence_loss": _COHERENCE_LOSS,
            "p0_given_1_offset": _READOUT_SHIFT,
        },
        "profiles": [asdict(profile) for profile in profiles],
    }


def linear_zne(scale_one: NDArray, scale_three: NDArray) -> NDArray:
    total_one, total_three = scale_one.sum(), scale_three.sum()
    if scale_one.shape != scale_three.shape or not (total_one > 0 and total_three > 0):
        raise ValueError("ZNE needs two nonempty distributions over the same outcomes")
    if total_one == total_three:
        intercept = 3.0 * scale_one - scale_three
    else:
        intercept = 3 * (scale_one / total_one) - scale_three / total_three
    probabilities = np.maximum(intercept, 0)
    return probabilities / probabilities.sum()


def _decay(profile: BackendProfile, duration: float) -> tuple[float, float]:
    return exp(-duration / profile.t1_us), exp(-duration / profile.t2_us)


def residual_depolarization(profile: BackendProfile) -> float:
    population, coherence = _decay(profile, profile.gate_duration_us)
    # two active qubits, F_avg = (4 F_e^2 + 1) / 5
    entanglement_fidelity = (1 + population + 2 * coherence) / 4
    thermal_fidelity = (4 * entanglement_fidelity**2 + 1) / 5
    excess = thermal_fidelity - (1 - profile.gate_error)
    return excess / (thermal_fidelity - 0.25) if excess > 0 else 0.0


def _depolarize_pair(rho: NDArray, pair: tuple[int, int], weight: float) -> NDArray:
    qubits = rho.ndim // 2
    axes = (*pair, *(axis + qubits for axis in pair))
    shifted = np.moveaxis(rho, axes, (0, 1, 2, 3))
    rest = 1 << (qubits - 2)
    blocks = shifted.reshape(4, 4, rest, rest)
    reduced = np.einsum("aaij->ij", blocks)
    mixed = (1 - weight) * blocks + weight * np.einsum("ab,ij->abij", np.eye(4) / 4, reduced)
    return np.moveaxis(mixed.reshape(shifted.shape), (0, 1, 2, 3), axes)


def simulate_probabilities(
    circuit: ExchangeCircuit,
    angles: NDArray,
    profile: BackendProfile,
    scale: int,
    residual_error: float,
    frames: NDArray | None = None,
    idle_us: float = _IDLE_US,
) -> NDArray:
    if scale not in (1, 3):
        raise ValueError("the registered CX folds use scales 1 and 3")
    count = circuit.qubits
    size = 1 << count
    shape = (2,) * (2 * count)
    basis = np.arange(size)
    rho = np.zeros((size, size), dtype=complex)
    rho[circuit.reference, circuit.reference] = 1
    rho = rho.reshape(shape)
    gate_decay = _decay(profile, profile.gate_duration_us)

    for (left, right), angle in zip(circuit.edges, angles, strict=True):
        for targets, radians in exchange_gates(left, right, angle):
            if radians is not None:
                cosine, sine = np.cos(radians / 2), np.sin(radians / 2)
                ry = np.asarray([[cosine, -sine], [sine, cosine]])
                rho = apply_local_unitary(rho, ry, targets[0])
                continue

            control, target = targets
            flip = ((basis >> (count - 1 - control)) & 1) << (count - 1 - target)
            permutation = np.ix_(basis ^ flip, basis ^ flip)
            # cx is self-inverse, so a three-fold gate is cx cx† cx
            for _ in range(scale):
                rho = rho.reshape(size, size)[permutation].reshape(shape)
                for axis in targets:
                    relax_qubit(rho, axis, *gate_decay)
                if residual_error:
                    rho = _depolarize_pair(rho, targets, residual_error)

    if frames is not None:
        for axis, gate in enumerate(frames):
            rho = apply_local_unitary(rho, gate, axis)
    idle_decay = _decay(profile, idle_us)
    for axis in range(count):
        relax_qubit(rho, axis, *idle_decay)
    if frames is not None:
        for axis, gate in enumerate(frames):
            rho = apply_local_unitary(rho, gate.conj().T, axis)
    return readout_probabilities(rho, profile.calibration(count, idle_us))


def _histogram(probabilities: NDArray, uniforms: NDArray) -> list[int]:
    cdf = np.cumsum(probabilities)
    cdf[-1] = 1.0
    draws = np.searchsorted(cdf, uniforms, side="right")
    return np.bincount(draws, minlength=len(cdf)).tolist()


def collect_counts(
    spec: CrossBackendSpec, profiles: tuple[BackendProfile, ...], ledger_sha: str
) -> dict:
    problem = make_problem("frustrated", spec.qubits)
    circuit = exchange_circuit(problem, _LAYERS)
    base, regularized = (
        train_sampler(problem, circuit, weight, _SPIN_WEIGHT, spec.seed, _MAXITER).angles
        for weight in (0.0, _ENTROPY_WEIGHT)
    )
    rng = np.random.default_rng(spec.seed)
    results = {}

    for profile in profiles:
        nominal = profile.calibration(spec.qubits, _IDLE_US)
        frames = frame_unitaries(optimize_frames(nominal).rotvec)
        drifted = inject_drift(profile)
        residual = residual_depolarization(profile)
        batches = {}
        for name, scale in CIRCUITS:
            angles, frame = (regularized, frames) if name == "q_aegis" else (base, None)
            before = simulate_probabilities(circuit, angles, profile, scale, residual, frame)
            after = simulate_probabilities(circuit, angles, drifted, scale, residual, frame)
            uniforms = rng.random(spec.shots)
            start = spec.drift_start_shot
            batches[name] = {
                "before": _histogram(before, uniforms[:start]),
                "nominal_after": _histogram(before, uniforms[start:]),
                "drifted_after": _histogram(after, uniforms[start:]),
            }
        results[profile.name] = batches
    return {"ledger_sha256": ledger_sha, "counts": results}
