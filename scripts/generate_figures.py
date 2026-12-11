import argparse
import os
from decimal import Decimal
from pathlib import Path

from q_aegis.backend_drift import CONDITIONS, METHODS
from q_aegis.cross_backend_verifier import RECEIPT as CROSS_RECEIPT
from q_aegis.plotting import (
    CROSS_BACKEND_FIGURE,
    generate_cross_backend_figure,
    generate_figures,
)
from q_aegis.verifier import ARMS, read_sealed

_ENERGY_ROWS = (
    ("Sampled CI gap", "selected_ci_energy"),
    ("PT2-ranked CI gap", "pt2_energy"),
    ("Uniform CI mean gap", "uniform_mean_energy"),
)


def _replace_section(markdown: str, name: str, body: str) -> str:
    begin = f"<!-- BEGIN REFERENCE {name} -->"
    end = f"<!-- END REFERENCE {name} -->"
    if name != "RESULTS" and begin not in markdown and end not in markdown:
        return markdown
    if markdown.count(begin) != 1 or markdown.count(end) != 1:
        raise ValueError(f"README needs one {name.lower()} marker pair")
    head, rest = markdown.split(begin)
    if end not in rest:
        raise ValueError(f"README {name.lower()} markers are out of order")
    _, tail = rest.split(end)
    return f"{head}{begin}\n\n{body}\n\n{end}{tail}"


def _gap_cell(energy: float | None, minimum: float | None, exact: Decimal) -> str:
    if energy is None:
        return "n/a"
    gap = Decimal(str(energy)) - exact
    return f"**{gap:.12f}**" if energy == minimum else f"{gap:.12f}"


def _readme_results(run: dict, digest: str, readme: Path, figures: Path, receipt: Path) -> None:
    config = run["config"]
    regularized, control = (run["arms"][name] for name in ARMS)
    frame = run["frame_survival"]
    exact = Decimal(str(run["exact_energy"]))
    figure_dir = Path(os.path.relpath(figures, readme.parent))
    receipt_link = Path(os.path.relpath(receipt, readme.parent)).as_posix()
    frame_path = (figure_dir / "frame_survival.png").as_posix()
    sampling_path = (figure_dir / "sampling_benchmark.png").as_posix()
    source = {"simulator": "simulation", "hardware": "hardware run"}[config["source"]]
    support = regularized["support"], control["support"]
    sampling_finding = (
        f"both arms retained {support[0]} distinct determinants"
        if support[0] == support[1]
        else f"the regularized arm retained {support[0]} distinct determinants and the control {support[1]}"
    )
    abstract = (
        "Q-AEGIS fits local SU(2) frames for calibrated idle noise, trains exchange circuits "
        "in a fixed magnetization sector, and verifies selected-CI benchmarks from hashed shot records. "
        f"In the seeded {config['qubits']}-qubit {source}, {sampling_finding}."
    )

    shots = config["shots"]
    lines = [
        f"The {config['model']} reference uses seed {config['seed']}, "
        f"`{config['calibration']['calibration_id']}` calibration, "
        f"and a {run['sector_dimension']}-determinant spin sector. "
        f"CI gaps are relative to the exact sector ground energy of {exact:.12f} exchange units. "
        f"[Sealed receipt]({receipt_link})",
        "",
        f"| Metric | Entropy ($\\beta={config['entropy_weight']}$) | Control ($\\beta=0$) |",
        "| --- | ---: | ---: |",
        f"| In-sector shots | {regularized['accepted']} / {shots} | {control['accepted']} / {shots} |",
        f"| Distinct determinants | {regularized['support']} | {control['support']} |",
        f"| Shannon entropy (nats) | {regularized['entropy_nats']:.12f} | {control['entropy_nats']:.12f} |",
    ]
    arms = (regularized, control)
    minima = [
        min((arm[key] for _, key in _ENERGY_ROWS if arm[key] is not None), default=None)
        for arm in arms
    ]
    for label, key in _ENERGY_ROWS:
        cells = [_gap_cell(arm[key], minimum, exact) for arm, minimum in zip(arms, minima)]
        lines.append(f"| {label} | {' | '.join(cells)} |")

    pt2_best = all(
        minimum is not None and arm["pt2_energy"] == minimum for arm, minimum in zip(arms, minima)
    )
    finding = (
        "PT2 is closest to exact at both matched dimensions."
        if pt2_best
        else "Classical controls match the retained dimension of each arm."
    )
    lines.extend(
        (
            "",
            f"![Per-qubit Pauli overlap for identity and optimized frames]({frame_path})",
            "",
            f"*Mean modeled Pauli overlap is {frame['optimized_mean']:.12f} after the fit and "
            f"{frame['identity_mean']:.12f} in the identity frame.*",
            "",
            f"![Determinant support, entropy, and dimension-matched CI gaps]({sampling_path})",
            "",
            f"*{finding} Uniform whiskers span the 5th to 95th percentiles across "
            f"{config['random_trials']} draws per dimension.*",
        )
    )

    markdown = readme.read_text(encoding="utf-8")
    for name, body in (
        ("ABSTRACT", abstract),
        ("RESULTS", "\n".join(lines)),
        ("VERIFICATION", f"```text\nreceipt SHA-256 {digest}\n```"),
    ):
        markdown = _replace_section(markdown, name, body)
    readme.write_text(markdown, encoding="utf-8", newline="\n")


def _cross_backend_readme(report: dict, readme: Path, receipt: Path, figure: Path) -> None:
    config, experiment = report["config"], report["experiment"]
    profiles = report["profiles"]
    receipt_link = Path(os.path.relpath(receipt, readme.parent)).as_posix()
    figure_link = Path(os.path.relpath(figure, readme.parent)).as_posix()
    loss = 100 * Decimal(str(experiment["coherence_loss"]))
    bias = 100 * Decimal(str(experiment["p0_given_1_offset"]))
    lines = [
        f"The {config['qubits']}-qubit run uses seed {config['seed']}, "
        f"{config['shots']:,} shots per circuit and condition, and dimension $d={config['dimension']}$. "
        f"After shot {experiment['drift_start_shot']:,}, the drift condition reduces "
        f"$T_1$ and $T_2$ by {loss.normalize():f}% and adds {bias.normalize():f} percentage points "
        f"to $P(0|1)$. [Sealed receipt]({receipt_link})",
        "",
        "Cells give absolute projected energy error in mHa / determinant count. The sampler columns "
        "count positive in-sector support before dimension matching. PT2 reports its selected basis size.",
        "",
        "| IBM profile | Noise | " + " | ".join(METHODS.values()) + " |",
        "| --- | --- |" + " ---: |" * len(METHODS),
    ]
    gaps = set()
    variations = []
    for profile in profiles:
        name = profile["name"]
        variations.append(report["drift_total_variation"][name]["q_aegis"])
        for condition in CONDITIONS:
            cases = report["results"][name][condition]
            cells = []
            for method in METHODS:
                result = cases[method]
                gap = result["error_mha"]
                gaps.add(gap)
                cells.append(f"{Decimal(str(gap)):f} / {result['support']}")
            lines.append(
                f"| {name} ({profile['processor']}) | {condition.capitalize()} | {' | '.join(cells)} |"
            )
    finding = (
        "All methods reach the same projected energy at the registered dimension."
        if len(gaps) == 1
        else "The energy panels compare subspaces of the same dimension."
    )
    lines.extend(
        (
            "",
            f"![Projected energy error and determinant support by IBM profile]({figure_link})",
            "",
            f"*{finding} Q-AEGIS histogram total variation under drift ranges from "
            f"{min(variations)} to {max(variations)} across the profiles.*",
        )
    )
    markdown = _replace_section(
        readme.read_text(encoding="utf-8"), "CROSS BACKEND", "\n".join(lines)
    )
    readme.write_text(markdown, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render figures from a benchmark receipt.")
    parser.add_argument("--receipt", type=Path, default=Path("artifacts/postflight_receipt.json"))
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--cross-backend-receipt", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("assets"))
    parser.add_argument("--readme", type=Path)
    args = parser.parse_args()
    try:
        receipt, digest = read_sealed(args.receipt, args.receipt_sha256)
        generate_figures(receipt, args.output_dir)
        if args.readme is not None:
            _readme_results(receipt, digest, args.readme, args.output_dir, args.receipt)
        cross_path = args.cross_backend_receipt or args.receipt.with_name(CROSS_RECEIPT)
        if args.cross_backend_receipt is not None or cross_path.is_file():
            cross, _ = read_sealed(cross_path)
            figure = args.output_dir / CROSS_BACKEND_FIGURE
            generate_cross_backend_figure(cross, figure)
            if args.readme is not None:
                _cross_backend_readme(cross, args.readme, cross_path, figure)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"figure generation failed: {error}\n")


if __name__ == "__main__":
    main()
