import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from q_aegis.entropy_sampler import (
    draw_shots,
    exchange_circuit,
    openqasm,
    train_sampler,
)
from q_aegis.hamiltonians import make_problem
from q_aegis.noise_models import Calibration, noisy_probabilities, synthetic_calibration
from q_aegis.subspace_finder import frame_unitaries, optimize_frames
from q_aegis.verifier import (
    ARMS,
    PROTOCOL,
    RunSpec,
    json_bytes,
    parse_json,
    preflight,
    sha256_bytes,
    write_once,
    write_sealed,
)


def _isolated_verifier(mode: str, output: Path, **options) -> int:
    command = [sys.executable, "-I", "-m", "q_aegis.verifier", mode, str(output.resolve())]
    for name, value in options.items():
        if value is not None:
            command.extend((f"--{name.replace('_', '-')}", str(value)))
    with TemporaryDirectory(prefix="q-aegis-verify-") as location:
        return subprocess.run(command, cwd=location, check=False).returncode


def _prepare(output: Path, spec: RunSpec) -> tuple[str, str, dict]:
    ledger_sha = preflight(output, spec)
    print(f"ledger SHA-256 {ledger_sha}", flush=True)

    problem = make_problem(spec.model, spec.qubits)
    frame = optimize_frames(spec.calibration)
    circuit = exchange_circuit(problem, spec.layers)
    manifest = {
        "protocol": PROTOCOL,
        "ledger_sha256": ledger_sha,
        "frame": {"rotvec": frame.rotvec.tolist(), "converged": frame.converged},
        "arms": {},
    }
    fits = {}
    for arm in ARMS:
        weight = spec.entropy_weight if arm == "entropy" else 0.0
        fit = train_sampler(problem, circuit, weight, spec.spin_weight, spec.seed, spec.maxiter)
        fits[arm] = fit
        program = openqasm(circuit, fit.angles, frame.rotvec, spec.calibration.idle_us).encode(
            "utf-8"
        )
        write_once(output / f"{arm}.qasm", program)
        manifest["arms"][arm] = {
            "qasm_sha256": sha256_bytes(program),
            "converged": fit.converged,
            "iterations": fit.iterations,
        }

    workload_sha = write_sealed(output / "workload.json", manifest)
    print(f"workload SHA-256 {workload_sha}", flush=True)
    if spec.source == "hardware":
        return ledger_sha, workload_sha, {}

    unitary = frame_unitaries(frame.rotvec)
    shots = {}
    for arm, fit in fits.items():
        probabilities = noisy_probabilities(fit.state, unitary, spec.calibration)
        shots[arm] = {
            "job_id": None,
            "bitstrings": draw_shots(probabilities, spec.shots, spec.qubits, spec.seed + 1),
        }
    return ledger_sha, workload_sha, shots


def _run_or_prepare(args: argparse.Namespace) -> int:
    if not 4 <= args.qubits <= 8:
        raise ValueError("qubits must be between 4 and 8")
    calibration = (
        Calibration.from_dict(parse_json(args.calibration.read_bytes()))
        if args.calibration is not None
        else synthetic_calibration(args.qubits)
    )
    spec = RunSpec(
        source="hardware" if args.mode == "prepare" else "simulator",
        model=args.model,
        qubits=args.qubits,
        shots=args.shots,
        seed=args.seed,
        layers=args.layers,
        maxiter=args.maxiter,
        entropy_weight=args.entropy_weight,
        spin_weight=args.spin_weight,
        random_trials=args.random_trials,
        calibration=calibration,
    )
    with threadpool_limits(limits=1):
        ledger_sha, workload_sha, arms = _prepare(args.output, spec)
    if args.mode == "prepare":
        return 0

    with TemporaryDirectory(prefix="q-aegis-shots-") as location:
        shots_file = Path(location) / "shots.json"
        shots_file.write_bytes(
            json_bytes(
                {
                    "ledger_sha256": ledger_sha,
                    "workload_sha256": workload_sha,
                    "arms": arms,
                }
            )
        )
        return _isolated_verifier(
            "finalize",
            args.output,
            shots_file=shots_file,
            ledger_sha256=ledger_sha,
            workload_sha256=workload_sha,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate, prepare, or verify a benchmark.")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "prepare"):
        sub = modes.add_parser(mode)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--qubits", type=int, default=8)
        sub.add_argument("--model", choices=("frustrated", "fe2s2"), default="frustrated")
        sub.add_argument(
            "--shots", type=int, default=256, help="shots per arm before sector filtering"
        )
        sub.add_argument("--seed", type=int, default=418)
        sub.add_argument("--layers", type=int, default=8)
        sub.add_argument("--maxiter", type=int, default=2000)
        sub.add_argument("--entropy-weight", type=float, default=0.65)
        sub.add_argument("--spin-weight", type=float, default=0.10)
        sub.add_argument("--random-trials", type=int, default=64)
        sub.add_argument("--calibration", type=Path, required=mode == "prepare")
    for mode in ("complete", "verify"):
        sub = modes.add_parser(mode)
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--ledger-sha256", required=mode == "complete")
        sub.add_argument("--workload-sha256", required=mode == "complete")
        if mode == "complete":
            sub.add_argument("--shots-file", type=Path, required=True)
        else:
            sub.add_argument("--receipt-sha256")
    args = parser.parse_args()
    try:
        if args.mode in ("run", "prepare"):
            return _run_or_prepare(args)
        bindings = {"ledger_sha256": args.ledger_sha256, "workload_sha256": args.workload_sha256}
        if args.mode == "complete":
            return _isolated_verifier(
                "finalize", args.output, shots_file=args.shots_file.resolve(), **bindings
            )
        return _isolated_verifier(
            "verify", args.output, receipt_sha256=args.receipt_sha256, **bindings
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"benchmark failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
