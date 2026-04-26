"""Plot helpers for LFMCSP reproduction figures."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import SCHEMES


COLORS = {
    "LFMCSP": "#e78ac3",
    "MADDPG": "#8ecae6",
    "DDPG": "#d62728",
    "RAND": "#bdbdbd",
}
LINE_STYLES = {
    "LFMCSP": "-",
    "MADDPG": ":",
    "DDPG": "-.",
    "RAND": "--",
}
HATCHES = {
    "LFMCSP": "",
    "MADDPG": "\\\\\\\\",
    "DDPG": "",
    "RAND": "",
}


def _save(fig: plt.Figure, out_base: Path) -> Dict[str, str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png = out_base.with_suffix(".png")
    pdf = out_base.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def plot_fig3(reward_by_scheme: Dict[str, np.ndarray], out_base: Path) -> Dict[str, str]:
    fig, ax = plt.subplots(figsize=(7.1, 4.6))
    for scheme in ("LFMCSP", "MADDPG", "DDPG"):
        y = reward_by_scheme[scheme]
        ax.plot(np.arange(1, len(y) + 1), y, label=scheme, color=COLORS[scheme], linestyle=LINE_STYLES[scheme], linewidth=1.3)
    ax.set_xlim(0, len(next(iter(reward_by_scheme.values()))))
    ax.set_ylim(-100, 500)
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Reward")
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(loc="lower right", framealpha=0.95)
    return _save(fig, out_base)


def plot_grouped_bars(x_labels: Iterable[object], latency: Dict[str, np.ndarray], xlabel: str, out_base: Path) -> Dict[str, str]:
    x_labels = list(x_labels)
    x = np.arange(len(x_labels), dtype=float)
    width = 0.19
    fig, ax = plt.subplots(figsize=(7.1, 4.6))
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(SCHEMES))
    for offset, scheme in zip(offsets, SCHEMES):
        ax.bar(
            x + offset,
            latency[scheme],
            width=width,
            label=scheme,
            color=COLORS[scheme],
            edgecolor="black",
            linewidth=0.7,
            hatch=HATCHES[scheme],
            alpha=0.95,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" if isinstance(v, (int, float, np.floating)) else str(v) for v in x_labels])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Service Average Delay (ms)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper center", ncol=4, framealpha=0.95)
    return _save(fig, out_base)


def plot_fig6(latency: Dict[str, np.ndarray], out_base: Path) -> Dict[str, str]:
    """Plot a 2x2 panel equivalent of the four Fig.6 subfigures."""

    slots = np.arange(1, latency["LFMCSP"].shape[1] + 1)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), sharex=True, sharey=True)
    markers = {"LFMCSP": "s", "MADDPG": "o", "DDPG": "^", "RAND": "v"}
    for server_idx, ax in enumerate(axes.ravel()):
        for scheme in SCHEMES:
            ax.plot(
                slots,
                latency[scheme][server_idx],
                label=scheme,
                color=COLORS[scheme],
                linestyle=LINE_STYLES[scheme],
                marker=markers[scheme],
                markersize=3.2,
                linewidth=1.0,
            )
        ax.set_title(f"server {server_idx + 1}")
        ax.set_xlim(1, 10)
        ax.set_ylim(20, 45)
        ax.grid(True, linestyle=":", alpha=0.6)
        if server_idx in (2, 3):
            ax.set_xlabel("Time Slot")
        if server_idx in (0, 2):
            ax.set_ylabel("Service Average Latency (ms)")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, framealpha=0.95)
    fig.subplots_adjust(top=0.88)
    return _save(fig, out_base)
