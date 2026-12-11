import argparse
from decimal import Decimal
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from .backend_drift import (
    BATCHES,
    CIRCUITS,
    CONDITIONS,
    BackendProfile,
    CrossBackendSpec,
    cross_backend_ledger,
    linear_zne,
)
from .classical_pt2 import pt2_order
from .hamiltonians import ground_energy, make_problem
from .verifier import (
    _match_recorded,
    _metric,
    _require_fields,
    json_bytes,
    parse_json,
    read_sealed,
    sha256_bytes,
    write_once,
    write_sealed,
)

LEDGER = "cross_backend_preflight_ledger.json"
COUNTS = "cross_backend_counts.json"
RECEIPT = "cross_backend_receipt.json"


def _read_counts(data: dict, spec: CrossBackendSpec, profiles: tuple[BackendProfile, ...]) -> dict:
    _require_fields(data, {profile.name for profile in profiles}, "processor counts")
    required_circuits = {name for name, _ in CIRCUITS}
    histograms = {}
    for backend, circuits in data.items():
        _require_fields(circuits, required_circuits, "circuit counts")
        histograms[backend] = {}
        for name, batches in circuits.items():
            _require_fields(batches, set(BATCHES), "temporal batches")
            for batch, counts in batches.items():
                budget = (
                    spec.drift_start_shot
                    if batch == "before"
                    else spec.shots - spec.drift_start_shot
                )
                if (
                    not isinstance(counts, list)
                    or len(counts) != 1 << spec.qubits
                    or any(type(value) is not int or value < 0 for value in counts)
                    or sum(counts) != budget
                ):
                    raise ValueError(f"invalid shot counts for {backend}, {name}, {batch}")
            histograms[backend][name] = {
                batch: np.asarray(counts) for batch, counts in batches.items()
            }
    return histograms


def _projection(
    matrix: NDArray,
    determinants: list[str],
    selected: NDArray,
    support: int,
    exact: float,
    energy_scale: float,
) -> dict:
    energy = _metric(ground_energy(matrix, np.sort(selected)) * energy_scale)
    error_mha = abs(Decimal(str(energy)) - Decimal(str(exact))) * 1000
    return {
        "energy_hartree": energy,
        "error_mha": float(error_mha),
        "dimension": int(selected.size),
        "support": support,
        "selected_determinants": [determinants[index] for index in selected],
    }


def _recompute(run_dir: Path, raw: bytes, ledger_pin: str | None) -> dict:
    ledger, ledger_sha = read_sealed(run_dir / LEDGER, ledger_pin)
    spec = CrossBackendSpec(**ledger["config"])
    profiles = tuple(BackendProfile(**profile) for profile in ledger["profiles"])
    if json_bytes(ledger) != json_bytes(cross_backend_ledger(spec, profiles)):
        raise ValueError("ledger disagrees with the cross-backend protocol")
    payload = parse_json(raw)
    _require_fields(payload, {"ledger_sha256", "counts"}, "count record")
    if payload["ledger_sha256"] != ledger_sha:
        raise ValueError("count record is bound to a different ledger")
    histograms = _read_counts(payload["counts"], spec, profiles)

    problem = make_problem(ledger["experiment"]["model"], spec.qubits)
    sector = problem.sector
    determinants = [format(int(value), f"0{spec.qubits}b") for value in sector]
    matrix = problem.hamiltonian[np.ix_(sector, sector)]
    energy_scale = ledger["experiment"]["exchange_unit_hartree"]
    exact = _metric(ground_energy(matrix) * energy_scale)
    pt2_indices = pt2_order(matrix, spec.dimension)
    pt2 = _projection(matrix, determinants, pt2_indices, spec.dimension, exact, energy_scale)

    results = {}
    drift_total_variation = {}
    for profile in profiles:
        results[profile.name] = {}
        batches = histograms[profile.name]
        drift_total_variation[profile.name] = {
            name: _metric(
                np.abs(arm["nominal_after"] - arm["drifted_after"]).sum() / (2 * spec.shots)
            )
            for name, arm in batches.items()
        }
        for condition in CONDITIONS:
            counts = {
                name: arm["before"] + arm[f"{condition}_after"] for name, arm in batches.items()
            }
            weights = {
                "unrotated": counts["unrotated"],
                "zne": linear_zne(counts["unrotated"], counts["folded"]),
                "q_aegis": counts["q_aegis"],
            }
            arms = {}
            for name, full_weights in weights.items():
                in_sector = full_weights[sector]
                support = int(np.count_nonzero(in_sector))
                if support < spec.dimension:
                    raise ValueError(
                        f"{profile.name} {condition} {name} has {support} determinants for d={spec.dimension}"
                    )
                selected = np.argsort(-in_sector, kind="stable")[: spec.dimension]
                arms[name] = _projection(
                    matrix, determinants, selected, support, exact, energy_scale
                )
            results[profile.name][condition] = {**arms, "pt2": pt2}

    return {
        **ledger,
        "ledger_sha256": ledger_sha,
        "counts_sha256": sha256_bytes(raw),
        "exact_energy_hartree": exact,
        "sector_dimension": int(sector.size),
        "results": results,
        "drift_total_variation": drift_total_variation,
    }


def finalize_cross_run(run_dir: Path, counts_file: Path, ledger_pin: str) -> str:
    raw = counts_file.read_bytes()
    receipt = _recompute(run_dir, raw, ledger_pin)
    write_once(run_dir / COUNTS, raw)
    return write_sealed(run_dir / RECEIPT, receipt)


def verify_cross_run(
    run_dir: Path,
    ledger_pin: str | None = None,
    receipt_pin: str | None = None,
) -> str:
    receipt, digest = read_sealed(run_dir / RECEIPT, receipt_pin)
    raw = (run_dir / COUNTS).read_bytes()
    if sha256_bytes(raw) != receipt["counts_sha256"]:
        raise ValueError("count record SHA-256 mismatch")
    if not _match_recorded(receipt, _recompute(run_dir, raw, ledger_pin)):
        raise ValueError("receipt results do not match independent recomputation")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify cross-backend shot histograms.")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("finalize", "verify"):
        sub = modes.add_parser(mode)
        sub.add_argument("run_dir", type=Path)
        sub.add_argument("--ledger-sha256", required=mode == "finalize")
        if mode == "finalize":
            sub.add_argument("--counts-file", type=Path, required=True)
        else:
            sub.add_argument("--receipt-sha256")
    args = parser.parse_args()
    try:
        with threadpool_limits(limits=1):
            if args.mode == "finalize":
                digest = finalize_cross_run(args.run_dir, args.counts_file, args.ledger_sha256)
            else:
                digest = verify_cross_run(args.run_dir, args.ledger_sha256, args.receipt_sha256)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"cross-backend verification failed: {error}\n")
    print(f"cross-backend receipt SHA-256 {digest}")


if __name__ == "__main__":
    main()
