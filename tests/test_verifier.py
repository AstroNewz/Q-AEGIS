from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

import pytest

from q_aegis.noise_models import synthetic_calibration
from q_aegis.verifier import (
    finalize_run,
    json_bytes,
    parse_json,
    read_sealed,
    sha256_bytes,
    verify_run,
    write_sealed,
)


_RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"


def _run(*args) -> str:
    result = subprocess.run(
        [sys.executable, str(_RUNNER), *map(str, args)], check=True, text=True, capture_output=True,
    )
    return result.stdout


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory):
    target = tmp_path_factory.mktemp("verified shots")
    _run("run", "--output", target, "--qubits", 4, "--shots", 24,
         "--maxiter", 50, "--layers", 3, "--random-trials", 5)
    return target


def test_isolated_verifier_accepts_real_run(benchmark):
    receipt, digest = read_sealed(benchmark / "postflight_receipt.json")
    assert f"receipt SHA-256 {digest}" in _run(
        "verify", "--output", benchmark, "--ledger-sha256", receipt["ledger_sha256"],
        "--workload-sha256", receipt["workload_sha256"], "--receipt-sha256", digest,
    )
    for result in receipt["arms"].values():
        assert 0 < result["support"] <= result["accepted"] <= receipt["config"]["shots"]
        assert result["selected_ci_energy"] >= receipt["exact_energy"] - 1e-12
        assert result["pt2_energy"] >= receipt["exact_energy"] - 1e-12


@pytest.mark.parametrize("refresh_sidecar", [False, True])
def test_modified_shot_bytes_fail_verification(benchmark, tmp_path, refresh_sidecar):
    for path in benchmark.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())

    raw_path = tmp_path / "raw_shots.json"
    raw = parse_json(raw_path.read_bytes())
    first = raw["arms"]["entropy"]["bitstrings"][0]
    raw["arms"]["entropy"]["bitstrings"][0] = first.translate(str.maketrans("01", "10"))
    changed = json_bytes(raw)
    raw_path.write_bytes(changed)
    if refresh_sidecar:
        (tmp_path / "raw_shots.sha256").write_bytes(
            f"{sha256_bytes(changed)}  raw_shots.json\n".encode("ascii")
        )

    with pytest.raises(ValueError, match="SHA-256|raw_shots.sha256"):
        verify_run(tmp_path)


def test_rehashed_receipt_fails_independent_recomputation(benchmark, tmp_path):
    for path in benchmark.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())

    path = tmp_path / "postflight_receipt.json"
    receipt, _ = read_sealed(path)
    receipt["arms"]["entropy"]["support"] += 1
    path.unlink()
    write_sealed(path, receipt)
    with pytest.raises(ValueError, match="independent recomputation"):
        verify_run(tmp_path)


def test_changed_circuit_fails_verification(benchmark, tmp_path):
    for path in benchmark.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())

    path = tmp_path / "entropy.qasm"
    path.write_bytes(path.read_bytes() + b"// changed\n")
    with pytest.raises(ValueError, match="entropy.qasm SHA-256"):
        verify_run(tmp_path)


def test_hardware_import_checks_budget_and_preserves_shot_bytes(benchmark, tmp_path):
    calibration = tmp_path / "calibration.json"
    fixture = asdict(synthetic_calibration(4))
    fixture.update(backend="test-device", calibration_id="test-calibration")
    calibration.write_bytes(json_bytes(fixture))
    target = tmp_path / "device run"
    _run("prepare", "--output", target, "--calibration", calibration, "--qubits", 4,
         "--shots", 24, "--layers", 3, "--maxiter", 50, "--random-trials", 5)

    _, ledger_pin = read_sealed(target / "preflight_ledger.json")
    _, workload_pin = read_sealed(target / "workload.json")
    raw = parse_json((benchmark / "raw_shots.json").read_bytes())
    raw.update(ledger_sha256=ledger_pin, workload_sha256=workload_pin)
    for name, arm in raw["arms"].items():
        arm["job_id"] = f"test-job-{name}"
    exported = tmp_path / "exported shots.json"
    exported.write_bytes(json_bytes(raw))
    full_shots = raw["arms"]["entropy"]["bitstrings"]
    raw["arms"]["entropy"]["bitstrings"] = full_shots[:-1]
    short = tmp_path / "truncated shots.json"
    short.write_bytes(json_bytes(raw))
    with pytest.raises(ValueError, match="wrong shot count"):
        finalize_run(target, short, ledger_pin, workload_pin)
    assert not (target / "raw_shots.json").exists()

    complete = ("complete", "--output", target, "--shots-file", exported,
                "--ledger-sha256", ledger_pin, "--workload-sha256", workload_pin)
    finished = _run(*complete)
    assert _run(*complete) == finished
    saved = target / "raw_shots.json"
    assert saved.read_bytes() == exported.read_bytes()
    report, receipt_pin = read_sealed(target / "postflight_receipt.json")
    assert report["config"]["source"] == "hardware"
    assert report["arms"]["entropy"]["job_id"] == "test-job-entropy"
    assert verify_run(target, ledger_pin, workload_pin, receipt_pin) == receipt_pin
