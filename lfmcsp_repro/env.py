# -*- coding: utf-8 -*-
r"""Collaborative service placement (CSP) environment.

This module contains the main mathematical model used by the reproduction.  It
follows equations (1)--(18) from the paper as closely as possible given that the
authors did not release their full source code, raw traces, or hyper-parameters.

Notation used in this implementation:

- ``J`` is the number of edge servers (ESs) / agents used in the experiments.
- ``K`` is the number of service types.
- ``placement[j, k]`` is the binary placement variable.  It corresponds to the
  paper variable below:

  .. math::

     \varsigma_{k,j}(t) \in \{0, 1\}

- ``requests[t, j, k]`` is the number of requests for service ``k`` received by
  ES ``j`` at time slot ``t``.  It corresponds to:

  .. math::

     g_{k,j}(t)

The environment is formula-faithful: storage constraints, request upload delay,
result return delay, computation delay, total latency, and reward are computed
from the equations in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import ExperimentConfig
from .data import CSPDataset, generate_dataset


@dataclass
class StepResult:
    r"""Return object of one ``env.step`` call.

    The fields are used both by training code and by the CSV exporters:

    - ``follower_observations``: local observations for follower agents, related
      to Eq. (12).
    - ``leader_observation``: global observation for the leader, related to
      Eq. (13).
    - ``reward``: common reward shared by all agents, related to Eq. (18).
    - ``average_latency_ms``: mean latency over all requests in the current slot.
    - ``placement``: binary service placement matrix :math:`\varsigma`.
    - ``constraint_violation_gb``: storage-constraint violation.  It should be
      zero when ``action_to_placement`` is used.
    """

    follower_observations: List[np.ndarray]
    leader_observation: np.ndarray
    reward: float
    average_latency_ms: float
    total_delay_ms: float
    per_server_latency_ms: np.ndarray
    placement: np.ndarray
    constraint_violation_gb: np.ndarray
    done: bool
    info: Dict[str, object]


class EdgeCSPEnv:
    r"""MDP environment for the CSP problem.

    The paper models service placement as a Markov decision process:

    .. math::

       \langle S, A, P, R, \gamma \rangle

    In this implementation:

    - ``S`` is represented by service-request counts plus the previous placement
      action.
    - ``A`` is a matrix of continuous action scores, later converted into binary
      placement variables.
    - ``P`` is represented by moving to the next fixed time slot in the request
      trace.
    - ``R`` is the common reward computed from Eq. (18).

    The actor/policy outputs continuous scores :math:`a_{j,k}\in\mathbb{R}`.
    The environment converts those scores into binary placement variables by
    greedily selecting high-score services until each ES storage limit is met.
    """

    def __init__(self, config: ExperimentConfig, dataset: CSPDataset | None = None):
        self.config = config
        self.dataset = dataset if dataset is not None else generate_dataset(config)
        self.t = 0
        # Previous binary placement action.  It is part of both follower and
        # leader observations at the next time slot.
        self.previous_action = np.zeros((config.n_agents, config.n_services), dtype=float)
        self.last_placement = np.zeros_like(self.previous_action, dtype=int)

    @property
    def J(self) -> int:
        """Number of edge servers / agents in the experiment."""

        return self.config.n_agents

    @property
    def K(self) -> int:
        """Number of service types."""

        return self.config.n_services

    def reset(self, seed: int | None = None, scenario: Dict[str, float] | None = None) -> Tuple[List[np.ndarray], np.ndarray]:
        """Reset the environment and return initial follower/leader observations.

        ``scenario`` is used by Fig. 4 and Fig. 5 experiments to change one
        experimental factor, such as ES memory or service workload, while keeping
        the rest of the configuration fixed.
        """

        if seed is not None and seed != self.config.seed:
            # Re-create deterministic data when the caller explicitly changes
            # the seed.
            self.config = self.config.with_updates(seed=seed)
            self.dataset = generate_dataset(self.config)
        if scenario:
            self.apply_scenario(scenario)
        self.t = 0
        self.previous_action = np.zeros((self.J, self.K), dtype=float)
        self.last_placement = np.zeros((self.J, self.K), dtype=int)
        return self._observations()

    def apply_scenario(self, scenario: Dict[str, float]) -> None:
        """Apply one experiment scenario.

        - Fig. 4 changes ``storage_capacity_gb``.
        - Fig. 5 changes ``computational_workload_bits``.
        """

        if "storage_capacity_gb" in scenario:
            self.dataset.storage_capacities_gb = np.full(self.J, float(scenario["storage_capacity_gb"]))
        if "computational_workload_bits" in scenario:
            # Keep per-service heterogeneity while changing the nominal average
            # workload.
            base = self.dataset.service_workloads / np.mean(self.dataset.service_workloads)
            self.dataset.service_workloads = float(scenario["computational_workload_bits"]) * base

    def _observations(self) -> Tuple[List[np.ndarray], np.ndarray]:
        r"""Build follower and leader observations, corresponding to Eq. (11)--(13).

        Follower observation for follower :math:`f_j`:

        .. math::

           o_{f_j}(t)=\{r_j(t), a_j(t-1)\}

        Leader observation:

        .. math::

           O_l(t)=\{r_1(t),\ldots,r_J(t),a_1(t-1),\ldots,a_J(t-1)\}

        In code, the request vector and previous action vector are concatenated
        into a one-dimensional NumPy array.
        """

        idx = min(self.t, self.dataset.requests.shape[0] - 1)
        requests_t = self.dataset.requests[idx].astype(float)
        follower_obs = [np.concatenate([requests_t[j], self.previous_action[j]]) for j in range(self.J)]
        leader_obs = np.concatenate([requests_t.reshape(-1), self.previous_action.reshape(-1)])
        return follower_obs, leader_obs

    def action_to_placement(self, actions: np.ndarray) -> np.ndarray:
        r"""Map continuous action scores to binary placement variables.

        Service placement variable, Eq. (1):

        .. math::

           \varsigma_{k,i}(t)\in\{0,1\}

        Per-ES storage constraint, Eq. (2):

        .. math::

           \sum_{k=1}^{K}\rho_k\,\varsigma_{k,i}(t)\le m_i

        The implementation sorts services by score for each ES and selects them
        greedily while the storage budget allows it.  The returned placement
        matrix therefore satisfies Eq. (2) by construction.
        """

        scores = np.asarray(actions, dtype=float)
        if scores.shape != (self.J, self.K):
            raise ValueError(f"actions must have shape {(self.J, self.K)}, got {scores.shape}")
        placement = np.zeros((self.J, self.K), dtype=int)
        sizes = self.dataset.service_sizes_gb
        for j in range(self.J):
            used = 0.0
            # Stable descending sort.  Service id is used as a deterministic
            # tie-breaker, which makes fixed-seed runs reproducible.
            order = np.lexsort((np.arange(self.K), -scores[j]))
            for k in order:
                size = float(sizes[k])
                if used + size <= self.dataset.storage_capacities_gb[j] + 1e-12:
                    placement[j, k] = 1
                    used += size
        return placement

    def constraint_violation(self, placement: np.ndarray) -> np.ndarray:
        r"""Compute storage violation for Eq. (2).

        .. math::

           \max\left(0, \sum_k \rho_k\varsigma_{k,i}(t)-m_i\right)

        When ``action_to_placement`` is used, this value should be all zeros.
        """

        used = placement @ self.dataset.service_sizes_gb
        return np.maximum(0.0, used - self.dataset.storage_capacities_gb)

    def _best_remote_server(self, request_server: int, service_id: int, placement: np.ndarray) -> int | None:
        """Choose the lowest-latency neighboring ES that hosts a requested service.

        The paper states that a request can be redirected to a neighboring ES if
        such an ES hosts the service, but it does not define how to break ties
        when several neighbors host the service.  This implementation chooses
        the neighbor with the smallest estimated upload + return + computation
        delay.  If no neighbor hosts the service, ``None`` is returned and the
        request is handled by the cloud path.
        """

        candidates = [j for j in range(self.J) if j != request_server and placement[j, service_id] == 1]
        if not candidates:
            return None
        eta = self.dataset.request_payload_mb[service_id]
        mu = self.dataset.result_payload_mb[service_id]
        sigma = self.dataset.service_workloads[service_id]
        best_j = None
        best_delay = float("inf")
        for j in candidates:
            delay = (
                eta / self.dataset.uplink_rates[request_server]
                + eta / self.dataset.inter_edge_uplink_rates[request_server, j]
                + mu / self.dataset.downlink_rates[request_server]
                + mu / self.dataset.inter_edge_downlink_rates[request_server, j]
                + sigma / self.dataset.edge_compute_rates[j]
            )
            if delay < best_delay:
                best_delay = delay
                best_j = j
        return best_j

    def latency_components(self, request_server: int, service_id: int, placement: np.ndarray) -> Dict[str, float | int | str | None]:
        r"""Compute upload, return, and computation delays for one request.

        Request upload delay, Eq. (3):

        .. math::

           L_{k,i}^{ru}(t)=
           \begin{cases}
           \eta_k/u_i, & \varsigma_{k,i}(t)=1 \\
           \eta_k/u_i + \eta_k/u_{i,j}, & \varsigma_{k,i}(t)=0,\varsigma_{k,j}(t)=1 \\
           \eta_k/u_i + \eta_k/u_{i,c}, & \sum_i\varsigma_{k,i}(t)=0
           \end{cases}

        Result return delay, Eq. (4):

        .. math::

           L_{k,i}^{rb}(t)=
           \begin{cases}
           \mu_k/d_i, & \varsigma_{k,i}(t)=1 \\
           \mu_k/d_i + \mu_k/d_{i,j}, & \varsigma_{k,i}(t)=0,\varsigma_{k,j}(t)=1 \\
           \mu_k/d_i + \mu_k/d_{i,c}, & \sum_i\varsigma_{k,i}(t)=0
           \end{cases}

        Computation delay, Eq. (5):

        .. math::

           L_{k,i}^{cm}(t)=
           \begin{cases}
           \sigma_k/c_i, & \varsigma_{k,i}(t)=1 \\
           \sigma_k/c_j, & \varsigma_{k,i}(t)=0,\varsigma_{k,j}(t)=1 \\
           \sigma_k/C_0, & \sum_i\varsigma_{k,i}(t)=0
           \end{cases}

        The returned dictionary also records whether the request used the
        ``local``, ``neighbor``, or ``cloud`` path.
        """

        i, k = int(request_server), int(service_id)
        eta = float(self.dataset.request_payload_mb[k])
        mu = float(self.dataset.result_payload_mb[k])
        sigma = float(self.dataset.service_workloads[k])

        if placement[i, k] == 1:
            # Case 1: the requested service is placed on the receiving ES.
            ru = eta / self.dataset.uplink_rates[i]
            rb = mu / self.dataset.downlink_rates[i]
            cm = sigma / self.dataset.edge_compute_rates[i]
            mode = "local"
            exec_server = i
        else:
            j = self._best_remote_server(i, k, placement)
            if j is not None:
                # Case 2: the service is not local, but a neighboring ES hosts it.
                ru = eta / self.dataset.uplink_rates[i] + eta / self.dataset.inter_edge_uplink_rates[i, j]
                rb = mu / self.dataset.downlink_rates[i] + mu / self.dataset.inter_edge_downlink_rates[i, j]
                cm = sigma / self.dataset.edge_compute_rates[j]
                mode = "neighbor"
                exec_server = j
            else:
                # Case 3: no ES hosts the service, so it is executed in the cloud.
                ru = eta / self.dataset.uplink_rates[i] + eta / self.dataset.cloud_uplink_rates[i]
                rb = mu / self.dataset.downlink_rates[i] + mu / self.dataset.cloud_downlink_rates[i]
                cm = sigma / self.config.cloud_compute_rate
                mode = "cloud"
                exec_server = None
        total = float(ru + rb + cm)
        return {
            "mode": mode,
            "exec_server": exec_server,
            "request_upload_ms": float(ru),
            "result_return_ms": float(rb),
            "compute_ms": float(cm),
            "total_ms": total,
        }

    def compute_latency(self, placement: np.ndarray, time_slot: int | None = None) -> Tuple[float, float, np.ndarray]:
        r"""Compute system latency for one time slot, corresponding to Eq. (6)--(8).

        Delay of service type ``k`` requested at ES ``i``, Eq. (6):

        .. math::

           L_{k,i}(t)=\left[L_{k,i}^{ru}(t)+L_{k,i}^{rb}(t)+L_{k,i}^{cm}(t)\right]
           \times g_{k,i}(t)

        Total system delay, Eq. (7):

        .. math::

           L(t)=\sum_{i=1}^{N}\sum_{k=1}^{K}L_{k,i}(t)

        Long-term optimization objective, Eq. (8):

        .. math::

           \min \lim_{T\to\infty}\sum_{t=1}^{T}L(t)

        The paper reports service average latency in Fig. 4--Fig. 6, so this
        function also returns ``total_delay / total_requests``.
        """

        t = self.t if time_slot is None else int(time_slot)
        t = min(t, self.dataset.requests.shape[0] - 1)
        requests_t = self.dataset.requests[t]
        total_delay = 0.0
        total_requests = int(requests_t.sum())
        per_server_delay = np.zeros(self.J, dtype=float)
        per_server_count = requests_t.sum(axis=1).astype(float)

        for i in range(self.J):
            for k in range(self.K):
                count = int(requests_t[i, k])
                if count <= 0:
                    continue
                per_req = self.latency_components(i, k, placement)["total_ms"]
                delay = float(per_req) * count
                total_delay += delay
                per_server_delay[i] += delay
        avg = total_delay / max(total_requests, 1)
        per_server_avg = per_server_delay / np.maximum(per_server_count, 1.0)
        return float(avg), float(total_delay), per_server_avg

    def compute_reward(self, placement: np.ndarray, time_slot: int | None = None) -> float:
        r"""Compute the common reward shared by all agents, Eq. (18).

        .. math::

           r_f(t)=r_{f_j}(t)=\frac{1}{J}\sum_{j=1}^{J}
           \frac{\sum_{k=1}^{K}g_{k,j}(t)\,\varsigma_{k,j}(t)\,\sigma_k}
           {\sum_{k=1}^{K}g_{k,j}(t)\,c_j}

        The numerator measures the workload of requested services that are
        successfully placed on the corresponding ES.  The denominator normalizes
        this value by the ES compute capability and request volume.  The paper's
        reward curve is in the hundreds, so this implementation multiplies the
        dimensionless value by 100 for comparable plotting scale.
        """

        t = self.t if time_slot is None else int(time_slot)
        t = min(t, self.dataset.requests.shape[0] - 1)
        requests_t = self.dataset.requests[t].astype(float)
        reward_terms = []
        for j in range(self.J):
            numerator = float(np.sum(requests_t[j] * placement[j] * self.dataset.service_workloads))
            denominator = float(np.sum(requests_t[j]) * self.dataset.edge_compute_rates[j])
            reward_terms.append(0.0 if denominator <= 0 else numerator / denominator)
        return float(100.0 * np.mean(reward_terms))

    def step(self, actions: np.ndarray) -> StepResult:
        """Execute one time slot: map action, compute metrics, and advance state."""

        placement = self.action_to_placement(actions)
        reward = self.compute_reward(placement, self.t)
        avg_latency, total_delay, per_server = self.compute_latency(placement, self.t)
        violation = self.constraint_violation(placement)

        # The current placement becomes a_j(t-1) in the next observation.
        self.previous_action = placement.astype(float)
        self.last_placement = placement
        self.t += 1
        done = self.t >= self.dataset.requests.shape[0]
        follower_obs, leader_obs = self._observations()
        return StepResult(
            follower_observations=follower_obs,
            leader_observation=leader_obs,
            reward=reward,
            average_latency_ms=avg_latency,
            total_delay_ms=total_delay,
            per_server_latency_ms=per_server,
            placement=placement,
            constraint_violation_gb=violation,
            done=done,
            info={"time_slot": self.t, "total_requests": int(self.dataset.requests[min(self.t - 1, self.dataset.requests.shape[0]-1)].sum())},
        )
