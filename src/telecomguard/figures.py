"""Figures of the evaluation report (labels in French, like the README)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

PERCENT = PercentFormatter(1, symbol="\N{NO-BREAK SPACE}%")
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
}  # fmt: skip
TYPE_NAMES = {
    "irsf": "Numéros surtaxés (IRSF)",
    "sms_spam": "Campagne de SMS frauduleux",
    "sim_swap": "SIM swap",
    "stolen_sim": "SIM volée",
    "fraud_ring": "Réseau de comptes complices",
    "mobile_money_fraud": "Fraude mobile money",
}


def _save(figure: plt.Figure, folder: Path, name: str) -> None:
    figure.savefig(folder / name)
    plt.close(figure)


def _pr_axis(ax: plt.Axes, title: str) -> None:
    ax.set(title=title, xlabel="Rappel", ylabel="Précision", xlim=(0, 1.01), ylim=(0, 1.03))
    ax.xaxis.set_major_formatter(PERCENT)
    ax.yaxis.set_major_formatter(PERCENT)


def _pr_line(ax: plt.Axes, y: np.ndarray, scores: np.ndarray, color: str, label: str) -> None:
    precision, recall, _ = precision_recall_curve(y, scores)
    ax.plot(recall[:-1], precision[:-1], color=color, lw=2, label=label)


def _legend_below(ax: plt.Axes) -> None:
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16))


def precision_recall(folder: Path, metrics: dict, streams: dict) -> None:
    """Classifier, anomaly ensemble and simple rules on the test weeks."""
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
    for ax, (title, (y, scores)), key in zip(axes, streams.items(), ("calls", "transactions")):
        ranking = metrics[key]["ranking"]
        for name, color, label in (
            ("classifier", BLUE, "Classifieur supervisé"),
            ("anomaly", ORANGE, "Ensemble d'anomalies"),
        ):
            ap = f"{ranking[name]['average_precision']:.2f}".replace(".", ",")
            _pr_line(ax, y, scores[name], color, f"{label} (AP {ap})")
        rules = metrics[key]["decisions"]["simple rules"]
        ax.scatter(
            rules["recall"], rules["precision"], s=70, color=INK, marker="D", zorder=5,
            edgecolor="white", linewidth=2, label="Règles simples",
        )  # fmt: skip
        _pr_axis(ax, title)
        _legend_below(ax)
    _save(figure, folder, "01_precision_rappel.png")


def incidents(folder: Path, metrics: dict) -> None:
    """Share of attacks that raised at least one alert."""
    rows = []
    for key, suffix in (("transactions", "transferts"), ("calls", "appels")):
        for name, row in metrics[key]["by_type"].items():
            label = TYPE_NAMES[name] + (f" – {suffix}" if name == "fraud_ring" else "")
            rows.append((row["incidents_caught"] / row["incidents"], label, row))
    rows.sort(key=lambda row: row[0])
    figure, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    ax.barh([r[1] for r in rows], [r[0] for r in rows], height=0.55, color=BLUE)
    for i, (share, _, row) in enumerate(rows):
        ax.text(share + 0.012, i, f"{row['incidents_caught']} sur {row['incidents']}", va="center")
    ax.set(title="Attaques détectées au moins une fois (semaines de test)", xlim=(0, 1.13))
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PERCENT)
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.grid(axis="y", visible=False)
    _save(figure, folder, "02_attaques_detectees.png")


def unseen(folder: Path, metrics: dict) -> None:
    """Detection of a fraud type that was removed from the training history."""
    report = sorted(metrics["unseen_fraud"].items(), key=lambda item: item[1]["both"])
    figure, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    position = np.arange(len(report))
    for offset, key, color, label in (
        (0.19, "both", ORANGE, "Classifieur + ensemble d'anomalies"),
        (-0.19, "classifier_only", BLUE, "Classifieur seul"),
    ):
        shares = [row[key] for _, row in report]
        ax.barh(position + offset, shares, height=0.34, color=color, label=label)
        for y, share in zip(position + offset, shares):
            ax.text(share + 0.012, y, f"{share * 100:.0f} %", va="center", fontsize=9)
    ax.set_yticks(position, [f"{TYPE_NAMES[n]} ({r['incidents']} attaques)" for n, r in report])
    ax.set_title("Et si ce type de fraude n'avait jamais été vu ?", pad=30)
    ax.set_xlim(0, 1.13)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PERCENT)
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2)
    _save(figure, folder, "03_fraude_inconnue.png")


def graph(folder: Path, metrics: dict, curves: dict[str, np.ndarray]) -> None:
    """What the relations between accounts add."""
    figure, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    for name, color, label in (
        ("graphsage", BLUE, "GraphSAGE"),
        ("same_network_without_edges", ORANGE, "Même réseau sans les liens"),
    ):
        ap = f"{metrics['accounts'][name]['average_precision']:.2f}".replace(".", ",")
        _pr_line(ax, curves["y"], curves[name], color, f"{label} (AP {ap})")
    _pr_axis(ax, "Comptes frauduleux par semaine")
    _legend_below(ax)
    _save(figure, folder, "04_graphe.png")


def draw_all(folder: Path, metrics: dict, streams: dict, curves: dict[str, np.ndarray]) -> None:
    """Draw every figure of the report."""
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        precision_recall(folder, metrics, streams)
        incidents(folder, metrics)
        unseen(folder, metrics)
        graph(folder, metrics, curves)
