"""Regenerate the figures and optional README results from a sealed receipt."""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from q_aegis.plotting import generate_figures
from q_aegis.verifier import read_sealed


_BEGIN = "<!-- BEGIN REFERENCE RESULTS -->"
_END = "<!-- END REFERENCE RESULTS -->"


def _readme_results(run: dict, readme: Path, figures: Path) -> None:
    original = readme.read_text(encoding="utf-8")
    if original.count(_BEGIN) != 1 or original.count(_END) != 1:
        raise ValueError("README needs one reference results marker pair")
    head, remainder = original.split(_BEGIN)
    if _END not in remainder:
        raise ValueError("README results markers are out of order")
    _, tail = remainder.split(_END)

    config = run["config"]
    frame = run["frame_survival"]
    exact = run["exact_energy"]
    figure_path = Path(os.path.relpath(figures, readme.parent))
    frame_path = (figure_path / "frame_survival.png").as_posix()
    sampling_path = (figure_path / "sampling_benchmark.png").as_posix()

    def gap(value: float | None) -> str:
        return f"{max(0.0, value - exact):.5f}" if value is not None else "—"

    lines = [
        "",
        f"The reference run uses {config['qubits']} qubits, a {run['sector_dimension']}-determinant "
        f"sector, {config['shots']} shots per arm, and seed {config['seed']}. "
        f"Mean modeled Pauli overlap changes from {frame['identity_mean']:.4f} to "
        f"{frame['optimized_mean']:.4f}. The exact sector ground energy is {exact:.5f} "
        "in exchange units.",
        "",
        "| Arm | In-sector shots | Determinants | Entropy (nats) | Sampled CI gap | PT2 gap | Uniform mean gap |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in (("entropy", "Entropy-regularized"), ("unregularized", "Unregularized")):
        arm = run["arms"][name]
        lines.append(
            f"| {label} | {arm['accepted']} | {arm['support']} | {arm['entropy_nats']:.4f} | "
            f"{gap(arm['selected_ci_energy'])} | {gap(arm['pt2_energy'])} | {gap(arm['uniform_mean_energy'])} |"
        )
    lines.extend(
        (
            "",
            f"![Per-qubit Pauli overlap for the identity and optimized frames]({frame_path})",
            "",
            f"![Dimension-matched selected-CI energies and sampling diversity]({sampling_path})",
            "",
            "The energy axis uses a symmetric log scale to display small gaps and zero. "
            f"The uniform control uses {config['random_trials']} draws per dimension. "
            "Its whiskers mark the empirical 5th and 95th percentiles.",
            "",
        )
    )
    readme.write_text(head + _BEGIN + "\n" + "\n".join(lines) + "\n" + _END + tail,
                      encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, default=Path("artifacts/postflight_receipt.json"))
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--output-dir", type=Path, default=Path("assets"))
    parser.add_argument("--readme", type=Path)
    args = parser.parse_args()
    try:
        receipt, _ = read_sealed(args.receipt, args.receipt_sha256)
        generate_figures(receipt, args.output_dir)
        if args.readme is not None:
            _readme_results(receipt, args.readme, args.output_dir)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"figure generation failed: {error}\n")


if __name__ == "__main__":
    main()
