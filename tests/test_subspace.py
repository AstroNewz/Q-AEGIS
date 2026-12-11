from dataclasses import replace

import numpy as np

from q_aegis.noise_models import (
    local_contractions,
    noisy_probabilities,
    synthetic_calibration,
)
from q_aegis.subspace_finder import frame_unitaries, optimize_frames, plane_survival


def test_frame_is_special_unitary_and_reaches_optimal_plane():
    calibration = synthetic_calibration(6)
    frame = optimize_frames(calibration)
    unitary = frame_unitaries(frame.rotvec)
    np.testing.assert_allclose(
        unitary @ unitary.conj().transpose(0, 2, 1),
        np.broadcast_to(np.eye(2), unitary.shape),
        atol=1e-13,
    )
    np.testing.assert_allclose(np.linalg.det(unitary), 1, atol=1e-13)
    contractions = local_contractions(calibration)
    initial = plane_survival(np.zeros_like(frame.rotvec), contractions)
    final = plane_survival(frame.rotvec, contractions)
    assert np.all(final > initial)
    np.testing.assert_allclose(final, np.sort(contractions)[:, -2:].mean(axis=1), atol=1e-9)


def test_idle_channel_matches_transverse_probe_with_mixed_spectators():
    base = synthetic_calibration(4)
    calibration = replace(
        base, qubits=tuple(replace(q, p1_given_0=0, p0_given_1=0) for q in base.qubits)
    )
    rotvec = np.zeros((4, 3))
    rotvec[0, 1] = np.pi / 2
    frames = frame_unitaries(rotvec)
    basis = np.eye(16)
    marginal = [noisy_probabilities(state, frames, calibration)[8:].sum() for state in basis]
    contrast = np.mean(marginal[8:]) - np.mean(marginal[:8])
    np.testing.assert_allclose(contrast, local_contractions(calibration)[0, 0], atol=1e-13)


def test_inverse_frame_and_directional_readout():
    calibration = replace(synthetic_calibration(4), idle_us=0)
    frames = frame_unitaries(np.random.default_rng(19).normal(size=(4, 3)))
    state = np.eye(16)[8]
    probabilities = noisy_probabilities(state, frames, calibration)
    expected = np.array([1.0])
    for index, qubit in enumerate(calibration.qubits):
        read_one = 1 - qubit.p0_given_1 if index == 0 else qubit.p1_given_0
        expected = np.kron(expected, [1 - read_one, read_one])
    np.testing.assert_allclose(probabilities, expected, atol=1e-13)
