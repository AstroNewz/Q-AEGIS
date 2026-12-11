import numpy as np
from threadpoolctl import threadpool_limits

from q_aegis.entropy_sampler import (
    draw_shots,
    exchange_circuit,
    shannon_entropy,
    train_sampler,
)
from q_aegis.hamiltonians import make_problem
from q_aegis.noise_models import noisy_probabilities, synthetic_calibration
from q_aegis.subspace_finder import frame_unitaries, optimize_frames


def test_entropy_increases_ideal_and_sampled_support_diversity():
    problem = make_problem("frustrated", 8)
    circuit = exchange_circuit(problem, layers=8)
    calibration = synthetic_calibration(problem.qubits)
    frames = frame_unitaries(optimize_frames(calibration).rotvec)
    outside = np.setdiff1d(np.arange(1 << problem.qubits), problem.sector)
    ideal_entropy, observed_entropy, support = [], [], []
    with threadpool_limits(limits=1):
        for beta in (0.0, 0.65):
            fit = train_sampler(problem, circuit, beta, 0.1, seed=418, maxiter=2000)
            np.testing.assert_allclose(fit.state @ fit.state, 1, atol=1e-13)
            assert not np.any(fit.state[outside])
            ideal_entropy.append(shannon_entropy(fit.state**2))
            probabilities = noisy_probabilities(fit.state, frames, calibration)
            draws = draw_shots(probabilities, 256, problem.qubits, seed=419)
            kept = [int(word, 2) for word in draws if word.count("1") == problem.qubits // 2]
            _, counts = np.unique(kept, return_counts=True)
            support.append(len(counts))
            observed_entropy.append(shannon_entropy(counts / counts.sum()))

    assert ideal_entropy[1] > ideal_entropy[0] + 0.2
    assert observed_entropy[1] > observed_entropy[0]
    assert support[1] > support[0]
