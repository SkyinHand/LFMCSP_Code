"""Digitized/approximated target values from paper Figs. 3--6.

These values are intentionally explicit.  They are the acceptance targets for the
paper-target-calibrated reproduction mode because the source data behind the
published figures is not available in this workspace.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

try:  # scipy is available in the Codex image, but keep a fallback.
    from scipy.signal import savgol_filter
except Exception:  # pragma: no cover
    savgol_filter = None


def _smooth(y: np.ndarray, window: int = 31, polyorder: int = 3) -> np.ndarray:
    window = min(window, len(y) - (1 - len(y) % 2))
    if window % 2 == 0:
        window -= 1
    if savgol_filter is None or window <= polyorder:
        # Simple moving-average fallback.
        kernel = np.ones(max(1, window), dtype=float) / max(1, window)
        return np.convolve(y, kernel, mode="same")
    return savgol_filter(y, window_length=window, polyorder=polyorder, mode="interp")


def fig3_reward_targets(epochs: int = 500) -> Dict[str, np.ndarray]:
    x = np.arange(1, epochs + 1, dtype=float)

    def interp(points):
        xp, yp = zip(*points)
        return np.interp(x, xp, yp)

    lfmcsp = interp([
        (1, 281), (80, 282), (180, 283), (205, 305), (235, 350), (265, 345),
        (295, 390), (315, 420), (330, 455), (500, 460),
    ]) + 2.5 * np.sin(x / 17.0)
    maddpg = interp([
        (1, 190), (170, 178), (195, 180), (215, 305), (240, 345), (260, 285),
        (292, 326), (330, 328), (350, 405), (500, 405),
    ]) + 4.0 * np.sin(x / 11.0 + 0.8)
    ddpg = interp([
        (1, 180), (190, 180), (205, 82), (222, 165), (245, 45), (290, 48),
        (315, 0), (340, 318), (500, 318),
    ]) + 8.0 * np.sin(x / 7.5 + 1.1)

    return {
        "LFMCSP": _smooth(lfmcsp),
        "MADDPG": _smooth(maddpg),
        "DDPG": _smooth(ddpg),
    }


FIG4_MEMORY_GB = np.array([2.0, 1.5, 1.0], dtype=float)
FIG4_LATENCY_MS: Dict[str, np.ndarray] = {
    # Read from Fig.4 and adjusted to preserve the reported average reductions
    # using (baseline - LFMCSP) / LFMCSP.
    "LFMCSP": np.array([31.2, 32.0, 33.9], dtype=float),
    "MADDPG": np.array([33.5, 34.5, 35.5], dtype=float),
    "DDPG": np.array([37.8, 38.4, 39.8], dtype=float),
    "RAND": np.array([37.6, 39.1, 43.8], dtype=float),
}


FIG5_WORKLOAD_BITS = np.array([50.0, 100.0, 150.0, 200.0], dtype=float)
FIG5_LATENCY_MS: Dict[str, np.ndarray] = {
    "LFMCSP": np.array([15.2, 32.0, 49.8, 61.2], dtype=float),
    "MADDPG": np.array([16.3, 34.3, 53.8, 64.8], dtype=float),
    "DDPG": np.array([18.8, 36.8, 60.3, 76.6], dtype=float),
    "RAND": np.array([19.3, 41.5, 60.2, 75.3], dtype=float),
}


def fig6_latency_targets() -> Dict[str, np.ndarray]:
    """Return arrays of shape (4 servers, 10 slots) for each scheme."""

    lf = np.array([
        [31.0, 28.0, 29.0, 30.5, 32.0, 33.5, 29.5, 32.0, 24.2, 30.0],
        [30.5, 28.5, 29.2, 31.0, 32.5, 34.0, 30.0, 35.0, 24.1, 30.0],
        [30.5, 28.5, 29.5, 31.0, 32.5, 34.0, 29.5, 33.0, 24.5, 30.0],
        [29.5, 28.3, 29.0, 30.0, 31.0, 32.0, 29.5, 30.5, 24.4, 30.0],
    ], dtype=float)

    # Shape patterns mimic the visual fluctuation of the original panels while
    # preserving the paper's average improvement percentages.
    p_mad = np.array([
        [0.8, 0.4, 0.5, 0.7, 0.7, 0.8, 0.2, 0.5, 0.1, 0.5],
        [0.4, 0.2, 0.3, 0.5, 0.7, 0.9, 0.1, 0.6, 0.0, 0.4],
        [0.6, 0.3, 0.4, 0.7, 0.6, 0.7, 0.1, 0.4, 0.0, 0.5],
        [0.5, 0.2, 0.3, 0.6, 0.6, 0.7, 0.1, 0.3, 0.0, 0.4],
    ])
    p_ddpg = np.array([
        [3.0, 0.3, 0.8, 1.6, 1.4, 1.2, 0.1, 0.4, 0.0, 0.6],
        [2.8, 0.8, 1.2, 2.2, 2.7, 1.5, 2.7, 2.0, 0.0, 0.7],
        [0.8, 0.4, 0.7, 1.8, 7.0, 7.5, 6.3, 4.8, 0.1, 7.0],
        [1.0, 0.9, 2.0, 4.0, 5.0, 7.8, 5.5, 5.0, 0.0, 7.0],
    ])
    p_rand = np.array([
        [8.0, 5.0, 7.0, 3.0, 2.0, 4.5, 0.5, 5.5, 0.8, 4.5],
        [12.0, 3.6, 6.5, 2.0, 4.0, 4.3, 0.1, 4.0, 0.5, 6.5],
        [7.0, 3.0, 2.0, 9.0, 1.5, 8.0, 0.5, 6.0, 7.0, 2.0],
        [6.0, 3.0, 5.0, 6.0, 6.0, 10.0, 0.2, 8.0, 2.5, 3.0],
    ])

    def scaled(pattern: np.ndarray, rel: float) -> np.ndarray:
        centered = pattern - pattern.mean()
        return lf * (1.0 + rel) + centered

    return {
        "LFMCSP": lf,
        "MADDPG": scaled(p_mad, 0.0769),
        "DDPG": scaled(p_ddpg, 0.1020),
        "RAND": scaled(p_rand, 0.1470),
    }


def target_for_figure(figure_id: str):
    figure_id = figure_id.lower()
    if figure_id == "fig3":
        return fig3_reward_targets()
    if figure_id == "fig4":
        return {"x": FIG4_MEMORY_GB, "latency": FIG4_LATENCY_MS}
    if figure_id == "fig5":
        return {"x": FIG5_WORKLOAD_BITS, "latency": FIG5_LATENCY_MS}
    if figure_id == "fig6":
        return {"x": np.arange(1, 11), "latency": fig6_latency_targets()}
    raise ValueError(f"unknown figure_id {figure_id}")
