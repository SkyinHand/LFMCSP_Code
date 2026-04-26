# -*- coding: utf-8 -*-
r"""Baseline placement policies used by the reproduction simulator.

The paper compares LFMCSP, MADDPG, DDPG, and RAND, but it does not release the
training code, network widths, optimizer settings, or full hyper-parameters.
This module should therefore be interpreted in two layers:

1. In ``calibrated`` mode, figure values are loaded from the digitized targets in
   ``targets.py``.  The policies here are mainly used to produce fair placement
   records.
2. In ``simulated`` mode, these lightweight deterministic surrogate policies run
   directly in the formula-level environment.  They validate the environment,
   action mapping, latency equations, and information-pattern differences among
   the four schemes.

The surrogate policies do not claim to be equivalent to the authors' neural
network training.  Their purpose is to keep the reproduction project executable,
auditable, and easy to extend when original code or data becomes available.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .config import SCHEMES, ExperimentConfig
from .env import EdgeCSPEnv


class PlacementPolicy:
    """Minimal interface shared by all placement policies."""

    name: str

    def reset(self) -> None:  # pragma: no cover - default hook for subclasses.
        pass

    def act(self, env: EdgeCSPEnv, time_slot: int) -> np.ndarray:
        r"""Return a continuous action-score matrix with shape ``(J, K)``.

        This method does not return final binary placement variables.  Final
        placement variables are created by ``EdgeCSPEnv.action_to_placement``:

        .. math::

           \varsigma_{k,j}(t)\in\{0,1\}

        This keeps LFMCSP, MADDPG, DDPG, and RAND under the same storage-
        constraint handling rule.
        """

        raise NotImplementedError

    def observe(self, reward: float, latency: float, placement: np.ndarray) -> None:  # pragma: no cover
        """Receive environment feedback after one step.

        A full RL implementation would update replay buffers or neural-network
        parameters here.
        """

        pass


@dataclass
class RandomPlacementPolicy(PlacementPolicy):
    """RAND baseline: assign a random placement score to every service."""

    config: ExperimentConfig
    seed_offset: int = 0
    name: str = "RAND"

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.config.seed + self.seed_offset)

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.config.seed + self.seed_offset)

    def act(self, env: EdgeCSPEnv, time_slot: int) -> np.ndarray:
        # Random scores are still passed through action_to_placement, so the
        # resulting binary placement never violates the storage constraint.
        return self.rng.random((env.J, env.K))


@dataclass
class PopularityPlacementPolicy(PlacementPolicy):
    r"""Information-pattern surrogate for LFMCSP, MADDPG, and DDPG.

    The key difference among these methods is the information available to the
    decision maker:

    - LFMCSP uses local follower demand plus leader-style global guidance.
    - MADDPG uses multi-agent coordination but has weaker explicit global
      guidance than LFMCSP.
    - DDPG uses one centralized decision body and therefore loses much of the
      ES-specific demand pattern.

    Historical demand is represented with an exponential moving average (EMA):

    .. math::

       \mathrm{EMA}_t = \lambda\,\mathrm{EMA}_{t-1} + (1-\lambda)\,x_t

    ``local_ema[j, k]`` stores the local historical popularity of service ``k``
    at ES ``j``.  ``global_ema[k]`` stores system-wide historical popularity of
    service ``k``.
    """

    config: ExperimentConfig
    name: str
    seed_offset: int = 0
    decay: float = 0.72

    def __post_init__(self) -> None:
        if self.name not in {"LFMCSP", "MADDPG", "DDPG"}:
            raise ValueError(f"unsupported policy {self.name}")
        self.rng = np.random.default_rng(self.config.seed + self.seed_offset)
        self.local_ema = np.zeros((self.config.n_agents, self.config.n_services), dtype=float)
        self.global_ema = np.zeros(self.config.n_services, dtype=float)
        # A tiny feedback term gives the simulated mode a learning-like trend.
        self.reward_bias = np.zeros((self.config.n_agents, self.config.n_services), dtype=float)

    def reset(self) -> None:
        self.__post_init__()

    def _update_ema(self, env: EdgeCSPEnv, time_slot: int) -> None:
        """Update local and global demand EMAs from current-slot requests."""

        req = env.dataset.requests[time_slot].astype(float)
        # Normalize inside each ES to obtain local service popularity.
        req_norm = req / np.maximum(req.sum(axis=1, keepdims=True), 1.0)
        # Aggregate all ESs to obtain leader-visible global popularity.
        glob = req.sum(axis=0)
        glob_norm = glob / max(float(glob.sum()), 1.0)
        self.local_ema = self.decay * self.local_ema + (1.0 - self.decay) * req_norm
        self.global_ema = self.decay * self.global_ema + (1.0 - self.decay) * glob_norm

    def act(self, env: EdgeCSPEnv, time_slot: int) -> np.ndarray:
        r"""Generate placement priority scores.

        The score estimates how useful it is to place service ``k`` on ES ``j``.
        Besides request popularity, a simple value-density term is included:

        .. math::

           \mathrm{value}_k =
           \frac{\sigma_k / \overline{\sigma}}{\rho_k / \overline{\rho}}

        Services with higher compute workload and lower storage size receive
        higher priority, matching the intuition that limited storage should be
        used for high-value services.
        """

        self._update_ema(env, time_slot)
        workload_gain = env.dataset.service_workloads / max(float(np.mean(env.dataset.service_workloads)), 1e-12)
        size_penalty = env.dataset.service_sizes_gb / max(float(np.mean(env.dataset.service_sizes_gb)), 1e-12)
        value = workload_gain / np.maximum(size_penalty, 1e-6)
        value = value / max(float(np.max(value)), 1e-12)

        if self.name == "LFMCSP":
            # Leader guidance simulates the global information observed by the
            # leader and shared with followers.
            leader_guidance = np.tile(self.global_ema, (env.J, 1))
            scores = 0.62 * self.local_ema + 0.30 * leader_guidance + 0.08 * value
            noise_scale = 0.010
        elif self.name == "MADDPG":
            # MADDPG has multi-agent experience sharing, but no explicit leader,
            # so the global component is weaker.
            weak_global = np.tile(self.global_ema, (env.J, 1))
            scores = 0.79 * self.local_ema + 0.13 * weak_global + 0.08 * value
            noise_scale = 0.025
        else:  # DDPG
            # DDPG uses a unified decision body.  All ESs receive nearly the same
            # centralized score, with only a weak local correction.
            central = np.tile(self.global_ema + 0.06 * value, (env.J, 1))
            scores = central + 0.04 * self.local_ema
            noise_scale = 0.045

        # Noise simulates exploration.  A fixed RNG seed keeps runs reproducible.
        scores = scores + self.reward_bias + self.rng.normal(0.0, noise_scale, size=scores.shape)
        return scores

    def observe(self, reward: float, latency: float, placement: np.ndarray) -> None:
        """Update a small deterministic feedback bias from environment feedback.

        A real DDPG/MADDPG implementation would update the actor with replay
        buffer samples and critic gradients.  This surrogate keeps only a tiny
        deterministic feedback term so that simulated mode still shows gradual
        policy adjustment without heavyweight neural-network training.
        """

        centered = placement - placement.mean(axis=1, keepdims=True)
        scale = np.clip(reward / 500.0, 0.0, 1.0) * 0.002
        self.reward_bias = 0.90 * self.reward_bias + scale * centered


def make_policy(name: str, config: ExperimentConfig) -> PlacementPolicy:
    """Create one policy by name with a deterministic per-policy seed offset."""

    if name == "RAND":
        return RandomPlacementPolicy(config=config, seed_offset=991)
    offsets = {"LFMCSP": 101, "MADDPG": 202, "DDPG": 303}
    return PopularityPlacementPolicy(config=config, name=name, seed_offset=offsets[name])


def make_policies(config: ExperimentConfig) -> Dict[str, PlacementPolicy]:
    """Create all comparison policies."""

    return {name: make_policy(name, config) for name in SCHEMES}
