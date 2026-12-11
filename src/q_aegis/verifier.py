import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from .classical_pt2 import pt2_order, uniform_energies
from .hamiltonians import SpinProblem, ground_energy, make_problem
from .noise_models import Calibration, local_contractions
from .subspace_finder import plane_survival

PROTOCOL = 1
ARMS = ("entropy", "unregularized")


@dataclass(frozen=True)
class BlackBoxVerifier:
    run_dir: Path
    module: str = "q_aegis.verifier"

    def run(self, mode: str, **options) -> int:
        command = [sys.executable, "-I", "-m", self.module, mode, str(self.run_dir.resolve())]
        for name, value in options.items():
            if value is not None:
                command.extend((f"--{name.replace('_', '-')}", str(value)))
        with TemporaryDirectory(prefix="q-aegis-verify-") as location:
            return subprocess.run(command, cwd=location, check=False).returncode


@dataclass(frozen=True)
class RunSpec:
    source: str
    model: str
    qubits: int
    shots: int
    seed: int
    layers: int
    maxiter: int
    entropy_weight: float
    spin_weight: float
    random_trials: int
    calibration: Calibration

    def __post_init__(self) -> None:
        if self.source not in ("simulator", "hardware"):
            raise ValueError("source must be simulator or hardware")
        for name in ("qubits", "shots", "layers", "maxiter", "random_trials"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.qubits != len(self.calibration.qubits):
            raise ValueError("qubit count must match calibration")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("entropy_weight", "spin_weight"):
            weight = getattr(self, name)
            if type(weight) not in (int, float) or not isfinite(weight) or weight < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.entropy_weight == 0:
            raise ValueError("entropy_weight must be positive for the regularized arm")

    @classmethod
    def from_dict(cls, data: dict) -> "RunSpec":
        fields = dict(data)
        fields["calibration"] = Calibration.from_dict(fields["calibration"])
        return cls(**fields)


def _canonical(data: dict) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_bytes(data: dict) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def parse_json(data: bytes) -> dict:
    def object_from_pairs(pairs: list) -> dict:
        result = dict(pairs)
        if len(pairs) != len(result):
            raise ValueError("duplicate JSON field")
        return result

    def reject_constant(token: str) -> None:
        raise ValueError(f"invalid JSON constant {token}")

    result = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=object_from_pairs,
        parse_constant=reject_constant,
    )
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


def sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def write_once(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=".q-aegis-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"{path.name} already contains different data")
        finally:
            temp.unlink()


def write_sealed(path: Path, body: dict) -> str:
    digest = sha256_bytes(_canonical(body))
    write_once(path, json_bytes({**body, "sha256": digest}))
    return digest


def read_sealed(path: Path, expected: str | None = None) -> tuple[dict, str]:
    body = parse_json(path.read_bytes())
    claimed = body.pop("sha256", None)
    actual = sha256_bytes(_canonical(body))
    if actual != claimed or (expected is not None and actual != expected):
        raise ValueError(f"{path.name} SHA-256 mismatch")
    return body, actual


def _ledger(spec: RunSpec, problem: SpinProblem) -> dict:
    return {
        "protocol": PROTOCOL,
        "config": asdict(spec),
        "twice_magnetization": problem.twice_magnetization,
        "couplings": problem.couplings,
    }


def preflight(run_dir: Path, spec: RunSpec) -> str:
    body = _ledger(spec, make_problem(spec.model, spec.qubits))
    return write_preflight(run_dir / "preflight_ledger.json", body)


def write_preflight(path: Path, ledger: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_sealed(path, ledger)


def _require_fields(body: dict, fields: set[str], label: str) -> None:
    if not isinstance(body, dict) or set(body) != fields:
        raise ValueError(f"invalid {label} fields")


def _read_workload(
    run_dir: Path, spec: RunSpec, ledger_sha: str, expected: str | None
) -> tuple[dict, str]:
    workload, digest = read_sealed(run_dir / "workload.json", expected)
    _require_fields(workload, {"protocol", "ledger_sha256", "frame", "arms"}, "workload")
    if type(workload["protocol"]) is not int or workload["protocol"] != PROTOCOL:
        raise ValueError("unsupported workload protocol")
    if workload["ledger_sha256"] != ledger_sha:
        raise ValueError("workload ledger SHA-256 mismatch")
    _require_fields(workload["frame"], {"rotvec", "converged"}, "frame")
    frame = workload["frame"]
    vectors = frame["rotvec"]
    if (
        type(frame["converged"]) is not bool
        or not isinstance(vectors, list)
        or len(vectors) != spec.qubits
        or any(
            not isinstance(vector, list)
            or len(vector) != 3
            or any(type(angle) not in (int, float) or not isfinite(angle) for angle in vector)
            for vector in vectors
        )
    ):
        raise ValueError("invalid workload frame")
    _require_fields(workload["arms"], set(ARMS), "workload arms")
    for name, arm in workload["arms"].items():
        _require_fields(arm, {"qasm_sha256", "converged", "iterations"}, "workload arm")
        if type(arm["converged"]) is not bool or type(arm["iterations"]) is not int:
            raise ValueError("invalid sampler optimizer status")
        if not 0 <= arm["iterations"] <= spec.maxiter:
            raise ValueError("sampler iterations exceed preregistered budget")
        circuit = (run_dir / f"{name}.qasm").read_bytes()
        if sha256_bytes(circuit) != arm["qasm_sha256"]:
            raise ValueError(f"{name}.qasm SHA-256 mismatch")
    return workload, digest


def _shot_histograms(raw: dict, spec: RunSpec, ledger_sha: str, workload_sha: str) -> dict:
    _require_fields(raw, {"ledger_sha256", "workload_sha256", "arms"}, "shot record")
    if raw["ledger_sha256"] != ledger_sha or raw["workload_sha256"] != workload_sha:
        raise ValueError("shot record is bound to a different ledger or workload")
    _require_fields(raw["arms"], set(ARMS), "shot arms")
    histograms = {}
    pattern = re.compile(f"[01]{{{spec.qubits}}}")
    for name, arm in raw["arms"].items():
        _require_fields(arm, {"job_id", "bitstrings"}, "shot arm")
        job_id = arm["job_id"]
        if spec.source == "hardware" and (not isinstance(job_id, str) or not job_id.strip()):
            raise ValueError(f"{name} hardware shots require a job_id")
        if spec.source == "simulator" and job_id is not None:
            raise ValueError(f"{name} simulated shots must use a null job_id")
        bits = arm["bitstrings"]
        if not isinstance(bits, list) or len(bits) != spec.shots:
            raise ValueError(f"{name} has the wrong shot count")
        if any(not isinstance(word, str) or not pattern.fullmatch(word) for word in bits):
            raise ValueError(f"{name} contains an invalid bitstring")
        values = [int(word, 2) for word in bits]
        histograms[name] = np.bincount(values, minlength=1 << spec.qubits)
    return histograms


def _metric(value: float) -> float:
    return round(float(value), 12)


def _recompute(
    run_dir: Path, raw_bytes: bytes, ledger_pin: str | None, workload_pin: str | None
) -> dict:
    ledger, ledger_sha = read_sealed(run_dir / "preflight_ledger.json", ledger_pin)
    spec = RunSpec.from_dict(ledger["config"])
    problem = make_problem(spec.model, spec.qubits)
    if _canonical(ledger) != _canonical(_ledger(spec, problem)):
        raise ValueError("ledger does not match the registered protocol and spin model")
    workload, workload_sha = _read_workload(run_dir, spec, ledger_sha, workload_pin)
    raw = parse_json(raw_bytes)
    histograms = _shot_histograms(raw, spec, ledger_sha, workload_sha)

    sector = problem.sector
    matrix = problem.hamiltonian[np.ix_(sector, sector)]
    counts = {name: histogram[sector] for name, histogram in histograms.items()}
    sizes = {name: int(np.count_nonzero(histogram)) for name, histogram in counts.items()}
    largest = max(sizes.values())
    order = pt2_order(matrix, largest) if largest else None

    results = {}
    for name in ARMS:
        histogram = counts[name]
        accepted, size = int(histogram.sum()), sizes[name]
        result = {
            "job_id": raw["arms"][name]["job_id"],
            "accepted": accepted,
            "support": size,
            "entropy_nats": 0.0,
            "selected_ci_energy": None,
            "pt2_energy": None,
            "uniform_mean_energy": None,
            "uniform_05_energy": None,
            "uniform_95_energy": None,
            "converged": workload["arms"][name]["converged"],
            "iterations": workload["arms"][name]["iterations"],
        }
        if size:
            indices = np.flatnonzero(histogram)
            probabilities = histogram[indices] / accepted
            uniform = uniform_energies(matrix, size, spec.random_trials, spec.seed + 2)
            lower, upper = np.quantile(uniform, [0.05, 0.95])
            result.update(
                entropy_nats=_metric(-probabilities @ np.log(probabilities)),
                selected_ci_energy=_metric(ground_energy(matrix, indices)),
                pt2_energy=_metric(ground_energy(matrix, order[:size])),
                uniform_mean_energy=_metric(uniform.mean()),
                uniform_05_energy=_metric(lower),
                uniform_95_energy=_metric(upper),
            )
        results[name] = result

    vectors = np.asarray(workload["frame"]["rotvec"], dtype=float)
    contractions = local_contractions(spec.calibration)
    identity = plane_survival(np.zeros_like(vectors), contractions)
    optimized = plane_survival(vectors, contractions)
    return {
        "protocol": PROTOCOL,
        "ledger_sha256": ledger_sha,
        "workload_sha256": workload_sha,
        "raw_shots_sha256": sha256_bytes(raw_bytes),
        "config": ledger["config"],
        "sector_dimension": int(sector.size),
        "exact_energy": _metric(ground_energy(matrix)),
        "frame_survival": {
            "converged": workload["frame"]["converged"],
            "identity": [_metric(value) for value in identity],
            "optimized": [_metric(value) for value in optimized],
            "identity_mean": _metric(identity.mean()),
            "optimized_mean": _metric(optimized.mean()),
        },
        "arms": results,
    }


def _shot_sidecar(digest: str) -> bytes:
    return f"{digest}  raw_shots.json\n".encode("ascii")


def finalize_run(run_dir: Path, shots_file: Path, ledger_pin: str, workload_pin: str) -> str:
    raw_bytes = shots_file.read_bytes()
    body = _recompute(run_dir, raw_bytes, ledger_pin, workload_pin)
    write_once(run_dir / "raw_shots.json", raw_bytes)
    write_once(run_dir / "raw_shots.sha256", _shot_sidecar(body["raw_shots_sha256"]))
    return write_sealed(run_dir / "postflight_receipt.json", body)


def _match_recorded(recorded, computed) -> bool:
    if type(recorded) is not type(computed):
        return False
    if isinstance(computed, float):
        return isclose(recorded, computed, abs_tol=2e-12, rel_tol=0)
    if isinstance(computed, list):
        return len(recorded) == len(computed) and all(
            _match_recorded(left, right) for left, right in zip(recorded, computed, strict=True)
        )
    if isinstance(computed, dict):
        return recorded.keys() == computed.keys() and all(
            _match_recorded(recorded[key], value) for key, value in computed.items()
        )
    return recorded == computed


def verify_run(
    run_dir: Path,
    ledger_pin: str | None = None,
    workload_pin: str | None = None,
    receipt_pin: str | None = None,
) -> str:
    receipt, receipt_sha = read_sealed(run_dir / "postflight_receipt.json", receipt_pin)
    raw_bytes = (run_dir / "raw_shots.json").read_bytes()
    digest = sha256_bytes(raw_bytes)
    if (run_dir / "raw_shots.sha256").read_bytes() != _shot_sidecar(digest):
        raise ValueError("raw_shots.sha256 does not match the shot record")
    if receipt["raw_shots_sha256"] != digest:
        raise ValueError("shot record SHA-256 does not match receipt")
    recomputed = _recompute(run_dir, raw_bytes, ledger_pin, workload_pin)
    if not _match_recorded(receipt, recomputed):
        raise ValueError("receipt results do not match independent recomputation")
    return receipt_sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify shot records and SHA-256 commitments.")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("finalize", "verify"):
        sub = modes.add_parser(mode)
        sub.add_argument("run_dir", type=Path)
        sub.add_argument("--ledger-sha256", required=mode == "finalize")
        sub.add_argument("--workload-sha256", required=mode == "finalize")
        if mode == "finalize":
            sub.add_argument("--shots-file", type=Path, required=True)
        else:
            sub.add_argument("--receipt-sha256")
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            if args.mode == "finalize":
                digest = finalize_run(
                    args.run_dir, args.shots_file, args.ledger_sha256, args.workload_sha256
                )
            else:
                digest = verify_run(
                    args.run_dir, args.ledger_sha256, args.workload_sha256, args.receipt_sha256
                )
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"verification failed: {error}\n")
    print(f"receipt SHA-256 {digest}")


if __name__ == "__main__":
    main()
