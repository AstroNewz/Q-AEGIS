import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from q_aegis.backend_drift import (
    CrossBackendSpec,
    collect_counts,
    cross_backend_ledger,
    load_backend_profiles,
)
from q_aegis.cross_backend_verifier import LEDGER
from q_aegis.verifier import BlackBoxVerifier, json_bytes, write_preflight


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run or verify the IBM calibration drift benchmark."
    )
    parser.add_argument("--qubits", type=int, default=6, choices=(6,))
    parser.add_argument("--shots", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--profiles", choices=("auto", "fake", "analytical"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--ledger-sha256")
    parser.add_argument("--receipt-sha256")
    args = parser.parse_args()
    verifier = BlackBoxVerifier(args.output, module="q_aegis.cross_backend_verifier")

    if args.verify:
        return verifier.run(
            "verify",
            ledger_sha256=args.ledger_sha256,
            receipt_sha256=args.receipt_sha256,
        )
    if args.ledger_sha256 is not None or args.receipt_sha256 is not None:
        parser.error("digest pins are for --verify")
    try:
        spec = CrossBackendSpec(args.qubits, args.shots, args.seed, args.dimension)
        profiles = load_backend_profiles(args.profiles)
        ledger = cross_backend_ledger(spec, profiles)
        digest = write_preflight(args.output / LEDGER, ledger)
        print(f"cross-backend ledger SHA-256 {digest}", flush=True)

        with threadpool_limits(limits=1):
            raw = collect_counts(spec, profiles, digest)
        with TemporaryDirectory(prefix="q-aegis-counts-") as location:
            counts_file = Path(location) / "counts.json"
            counts_file.write_bytes(json_bytes(raw))
            return verifier.run("finalize", ledger_sha256=digest, counts_file=counts_file)
    except (AttributeError, OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"cross-backend benchmark failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
