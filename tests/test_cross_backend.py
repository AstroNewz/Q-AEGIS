import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from q_aegis.backend_drift import (
    PROCESSORS,
    inject_drift,
    linear_zne,
    load_backend_profiles,
    residual_depolarization,
    simulate_probabilities,
)
from q_aegis.cross_backend_verifier import COUNTS, LEDGER, RECEIPT, verify_cross_run
from q_aegis.entropy_sampler import exchange_circuit, train_sampler
from q_aegis.hamiltonians import make_problem
from q_aegis.verifier import json_bytes, parse_json, read_sealed, write_sealed

_RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "run_cross_backend_stress.py"


def test_auto_profiles_fall_back_without_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit_ibm_runtime", None)
    profiles = load_backend_profiles()
    assert tuple(profile.name for profile in profiles) == tuple(PROCESSORS)
    assert [profile.physical_qubits for profile in profiles] == [127, 133, 156]
    for profile in profiles:
        assert profile.source == "analytical"
        assert 0 < profile.t2_us <= 2 * profile.t1_us
        assert 0 < profile.assignment_error < 1
        assert 0 < profile.gate_error < 1


def test_fake_provider_matches_analytical_medians():
    pytest.importorskip("qiskit_ibm_runtime")
    actual = load_backend_profiles("fake")
    fallback = load_backend_profiles("analytical")
    assert [replace(profile, source="analytical") for profile in actual] == list(fallback)


def test_linear_zne_intercept_and_negative_mass():
    np.testing.assert_allclose(linear_zne(np.array([70, 30]), np.array([50, 50])), [0.8, 0.2])
    np.testing.assert_allclose(linear_zne(np.array([95, 5]), np.array([70, 30])), [1, 0])
    np.testing.assert_array_equal(linear_zne(np.array([1, 19_999]), np.array([3, 19_997])), [0, 1])


def test_folded_cx_preserves_the_ideal_exchange_state():
    problem = make_problem("frustrated", 6)
    circuit = exchange_circuit(problem, 2)
    fit = train_sampler(problem, circuit, 0.0, 0.1, seed=42, maxiter=25)
    profile = replace(
        load_backend_profiles("analytical")[0],
        gate_error=0,
        gate_duration_us=0,
        p0_given_1=0,
        p1_given_0=0,
    )
    for scale in (1, 3):
        distribution = simulate_probabilities(circuit, fit.angles, profile, scale, 0, idle_us=0)
        np.testing.assert_allclose(distribution, fit.state**2, atol=1e-14)


def test_gate_error_and_drift_degrade_the_active_channel():
    problem = make_problem("frustrated", 6)
    circuit = exchange_circuit(problem, 1)
    profile = load_backend_profiles("analytical")[0]
    drifted = inject_drift(profile)
    assert drifted.t1_us == pytest.approx(0.75 * profile.t1_us)
    assert drifted.t2_us == pytest.approx(0.75 * profile.t2_us)
    assert drifted.p0_given_1 == pytest.approx(profile.p0_given_1 + 0.015)
    unchanged = asdict(drifted)
    for field in ("t1_us", "t2_us", "p0_given_1"):
        unchanged[field] = getattr(profile, field)
    assert unchanged == asdict(profile)

    angles = np.zeros(len(circuit.edges))
    residual = residual_depolarization(profile)
    before = simulate_probabilities(circuit, angles, profile, 1, residual)
    folded = simulate_probabilities(circuit, angles, profile, 3, residual)
    after = simulate_probabilities(circuit, angles, drifted, 1, residual)
    assert folded[circuit.reference] < before[circuit.reference]
    assert after[circuit.reference] < before[circuit.reference]


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory):
    output = tmp_path_factory.mktemp("cross backend")
    subprocess.run(
        [
            sys.executable,
            str(_RUNNER),
            "--output",
            str(output),
            "--profiles",
            "analytical",
            "--seed",
            "42",
            "--shots",
            "1024",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    return output


def test_isolated_cross_backend_receipt(benchmark):
    report, receipt_pin = read_sealed(benchmark / RECEIPT)
    _, ledger_pin = read_sealed(benchmark / LEDGER)
    result = subprocess.run(
        [
            sys.executable,
            str(_RUNNER),
            "--verify",
            "--output",
            str(benchmark),
            "--ledger-sha256",
            ledger_pin,
            "--receipt-sha256",
            receipt_pin,
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout.strip() == f"cross-backend receipt SHA-256 {receipt_pin}"
    assert report["ledger_sha256"] == ledger_pin
    d = report["config"]["dimension"]
    for backend in report["results"].values():
        for condition in backend.values():
            assert set(condition) == {"unrotated", "zne", "q_aegis", "pt2"}
            for row in condition.values():
                assert row["dimension"] == len(set(row["selected_determinants"])) == d
                assert row["support"] >= d
                assert row["error_mha"] >= 0


def test_tampered_counts_fail_sha256(benchmark, tmp_path):
    output = copytree(benchmark, tmp_path / "run")
    path = output / COUNTS
    raw = parse_json(path.read_bytes())
    raw["counts"]["FakeSherbrooke"]["folded"]["drifted_after"][0] += 1
    path.write_bytes(json_bytes(raw))
    with pytest.raises(ValueError, match="count record SHA-256"):
        verify_cross_run(output)


def test_resealed_metric_fails_recomputation(benchmark, tmp_path):
    output = copytree(benchmark, tmp_path / "run")
    path = output / RECEIPT
    report, _ = read_sealed(path)
    report["results"]["FakeTorino"]["nominal"]["zne"]["error_mha"] += 1
    path.unlink()
    write_sealed(path, report)
    with pytest.raises(ValueError, match="independent recomputation"):
        verify_cross_run(output)
