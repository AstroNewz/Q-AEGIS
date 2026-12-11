"""Publication figures generated from a sealed benchmark receipt."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "0.35",
    "axes.linewidth": 0.7,
    "axes.axisbelow": True,
    "grid.color": "0.89",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.facecolor": "white",
}
_ARMS = ("entropy", "unregularized")
_LABELS = ("Regularized", r"$\beta=0$")


def _save(figure, path: Path) -> None:
    figure.savefig(path, dpi=300, metadata={"Software": "Q-AEGIS"})
    plt.close(figure)


def _frame_figure(receipt: dict, path: Path) -> None:
    frame = receipt["frame_survival"]
    identity, optimized = frame["identity"], frame["optimized"]
    qubits = np.arange(len(identity))
    figure, axis = plt.subplots(figsize=(5.8, 3.5), layout="constrained")
    axis.hlines(qubits, identity, optimized, color="0.55", linewidth=1)
    axis.scatter(identity, qubits, facecolor="white", edgecolor="0.15", label="Identity", zorder=3)
    axis.scatter(optimized, qubits, marker="s", color="0.15", label="Optimized", zorder=4, s=18)
    axis.set(xlabel="Mean Pauli overlap", ylabel="Qubit index", yticks=qubits)
    axis.invert_yaxis()
    axis.grid(axis="x")
    figure.legend(loc="outside upper center", ncols=2)
    _save(figure, path)


def _sampling_figure(receipt: dict, path: Path) -> None:
    results = [receipt["arms"][arm] for arm in _ARMS]
    exact = receipt["exact_energy"]
    figure, axes = plt.subplots(
        1, 3, figsize=(9.0, 3.15), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.5]}
    )
    for axis, key, label in zip(
        axes[:2], ("support", "entropy_nats"), ("Distinct determinants", "Shannon entropy (nats)"), strict=True
    ):
        axis.bar([0, 1], [result[key] for result in results], width=0.56, color=("0.18", "0.61"))
        axis.set(ylabel=label)
        axis.grid(axis="y")

    energy = axes[2]
    for offset, key, label, marker, color in (
        (-0.24, "selected_ci_energy", "Sampled CI", "o", "0.15"),
        (0.0, "pt2_energy", "PT2-ranked CI", "s", "0.35"),
        (0.24, "uniform_mean_energy", "Uniform CI", "D", "0.52"),
    ):
        values = [result[key] if result[key] is not None else np.nan for result in results]
        energy.plot(
            np.arange(2) + offset, np.maximum(np.asarray(values) - exact, 0),
            linestyle="none", marker=marker, color=color, markersize=4.6, label=label,
        )
    for index, result in enumerate(results):
        if result["uniform_mean_energy"] is not None:
            energy.vlines(
                index + 0.24, max(0, result["uniform_05_energy"] - exact),
                max(0, result["uniform_95_energy"] - exact), color="0.52", linewidth=1.2,
            )
    energy.set_yscale("symlog", linthresh=1e-4)
    energy.set(ylabel="Energy above exact (exchange units)", ylim=(-2e-5, None))
    energy.grid(axis="y")
    energy.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3,
        fontsize=7, handletextpad=0.2, columnspacing=0.7,
    )

    for axis in axes:
        axis.set(xticks=[0, 1], xticklabels=_LABELS, xlim=(-0.58, 1.58))
    _save(figure, path)


def generate_figures(receipt: dict, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(_STYLE):
        _frame_figure(receipt, target / "frame_survival.png")
        _sampling_figure(receipt, target / "sampling_benchmark.png")
