from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .backend_drift import CONDITIONS, METHODS

CROSS_BACKEND_FIGURE = "cross_backend_drift_benchmark.png"
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 9,
    "axes.labelcolor": "0.15",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "0.48",
    "axes.linewidth": 0.7,
    "axes.axisbelow": True,
    "xtick.color": "0.22",
    "ytick.color": "0.22",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "grid.color": "0.91",
    "grid.linewidth": 0.55,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.facecolor": "white",
}
_ARMS = ("entropy", "unregularized")
_LABELS = ("Regularized", r"$\beta=0$")


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(
        path, dpi=300, bbox_inches="tight", pad_inches=0.06, metadata={"Software": "Q-AEGIS"}
    )


def _frame_figure(receipt: dict, path: Path) -> None:
    frame = receipt["frame_survival"]
    identity, optimized = frame["identity"], frame["optimized"]
    qubits = np.arange(len(identity))
    figure = Figure(figsize=(5.3, 3.1), layout="constrained")
    axis = figure.subplots()
    axis.hlines(qubits, identity, optimized, color="0.68", linewidth=0.9)
    axis.scatter(
        identity,
        qubits,
        s=22,
        facecolor="white",
        edgecolor="0.2",
        linewidth=0.9,
        label="Identity frame",
        zorder=3,
    )
    axis.scatter(
        optimized, qubits, s=20, marker="s", color="0.16", label="Optimized frame", zorder=3
    )
    axis.set(xlabel="Mean Pauli overlap", ylabel="Qubit index", yticks=qubits)
    axis.invert_yaxis()
    axis.grid(axis="x")
    figure.legend(loc="outside upper center", ncols=2)
    _save(figure, path)


def _sampling_figure(receipt: dict, path: Path) -> None:
    results = [receipt["arms"][arm] for arm in _ARMS]
    exact = receipt["exact_energy"]
    figure = Figure(figsize=(8.6, 3.05), layout="constrained")
    axes = figure.subplots(1, 3, width_ratios=(1, 1, 1.45))
    for axis, key, label in zip(
        axes[:2],
        ("support", "entropy_nats"),
        ("Distinct determinants", "Shannon entropy (nats)"),
        strict=True,
    ):
        axis.bar([0, 1], [result[key] for result in results], width=0.52, color=("0.18", "0.56"))
        axis.set_ylabel(label)
        axis.grid(axis="y")
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5))

    energy = axes[2]
    for offset, key, label, marker, color in (
        (-0.24, "selected_ci_energy", "Sampled CI", "o", "0.15"),
        (0.0, "pt2_energy", "PT2-ranked CI", "s", "0.32"),
        (0.24, "uniform_mean_energy", "Uniform CI mean", "D", "0.45"),
    ):
        values = [result[key] if result[key] is not None else np.nan for result in results]
        energy.plot(
            np.arange(2) + offset,
            np.maximum(np.asarray(values) - exact, 0),
            linestyle="none",
            marker=marker,
            color=color,
            markersize=4.6,
            label=label,
        )
    for index, result in enumerate(results):
        if result["uniform_mean_energy"] is not None:
            energy.vlines(
                index + 0.24,
                max(0, result["uniform_05_energy"] - exact),
                max(0, result["uniform_95_energy"] - exact),
                color="0.45",
                linewidth=0.9,
            )
    energy.set_yscale("symlog", linthresh=1e-4)
    energy.set(ylabel="CI gap (exchange units)", ylim=(-2e-5, None))
    energy.grid(axis="y")
    handles, labels = energy.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, handletextpad=0.3)

    for axis in axes:
        axis.set(xticks=[0, 1], xticklabels=_LABELS, xlim=(-0.58, 1.58))
    _save(figure, path)


def generate_figures(receipt: dict, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(_STYLE):
        _frame_figure(receipt, target / "frame_survival.png")
        _sampling_figure(receipt, target / "sampling_benchmark.png")


def generate_cross_backend_figure(receipt: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backends = [profile["name"] for profile in receipt["profiles"]]
    positions = np.arange(len(backends))
    width = 0.18
    with mpl.rc_context(_STYLE):
        figure = Figure(figsize=(8.8, 4.7), layout="constrained")
        axes = figure.subplots(2, 2, sharex=True, sharey="row")
        for column, condition in enumerate(CONDITIONS):
            results = [receipt["results"][backend][condition] for backend in backends]
            for row, metric in enumerate(("error_mha", "support")):
                axis = axes[row, column]
                for index, (method, label) in enumerate(METHODS.items()):
                    offset = (index - (len(METHODS) - 1) / 2) * width
                    axis.bar(
                        positions + offset,
                        [case[method][metric] for case in results],
                        width=width,
                        color=("0.93", "0.67", "0.17", "0.4")[index],
                        edgecolor="0.24",
                        linewidth=0.55,
                        label=label,
                    )
                axis.grid(axis="y")
                axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=row == 1))
            axes[1, column].set_ylim(0, receipt["sector_dimension"] * 1.08)
            axes[0, column].set_title(("Nominal calibration", "Mid-run drift")[column], pad=8)
            axes[1, column].set(xticks=positions, xticklabels=backends)
        axes[0, 0].set_ylabel("Projected energy error (mHa)")
        axes[1, 0].set_ylabel("Distinct determinants")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncols=len(METHODS))
        _save(figure, path)
