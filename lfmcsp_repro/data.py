# -*- coding: utf-8 -*-
r"""Data generation and persistence for LFMCSP reproduction experiments.

The paper states that its experiments use two data sources:

1. geographical locations of 436 real edge servers in Nanjing;
2. synthetic service-request records generated from a Zipf distribution, including
   service id, user id, and receiving edge server id.

The original Nanjing trace is not included in this workspace.  This module
therefore provides a deterministic synthetic fallback.  The goal is not to claim
that this is the authors' original trace; the goal is to make formula-level
simulation and figure reproduction reproducible and auditable.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .config import ExperimentConfig


@dataclass
class CSPDataset:
    r"""All arrays required by the CSP environment.

    Mapping between implementation arrays and paper notation:

    - ``requests[t, j, k]`` corresponds to :math:`g_{k,j}(t)`, the number of
      requests for service ``k`` received by ES ``j`` at time slot ``t``.
    - ``service_sizes_gb[k]`` corresponds to :math:`\rho_k`, the storage size
      required to place service ``k``.
    - ``service_workloads[k]`` corresponds to :math:`\sigma_k`, the compute
      workload of service ``k``.
    - ``request_payload_mb[k]`` corresponds to :math:`\eta_k`, the request data
      size.
    - ``result_payload_mb[k]`` corresponds to :math:`\mu_k`, the result data
      size.
    - ``edge_compute_rates[j]`` corresponds to :math:`c_j`, the compute capacity
      of ES ``j``.
    - ``storage_capacities_gb[j]`` corresponds to :math:`m_j`, the storage
      capacity of ES ``j``.

    The paper's Fig. 6 shows four ESs, so only the first ``config.n_agents`` ESs
    participate in the RL environment.  The generator still writes 436 synthetic
    locations to mirror the scale described in the paper.
    """

    edge_locations: np.ndarray  # (N_total, 2), latitude/longitude.
    requests: np.ndarray  # (T, J, K), request-count tensor g_{k,j}(t).
    service_sizes_gb: np.ndarray  # (K,), service storage demand rho_k.
    service_workloads: np.ndarray  # (K,), service workload sigma_k.
    request_payload_mb: np.ndarray  # (K,), request payload size eta_k.
    result_payload_mb: np.ndarray  # (K,), result payload size mu_k.
    edge_compute_rates: np.ndarray  # (J,), edge compute capacity c_j.
    storage_capacities_gb: np.ndarray  # (J,), edge storage capacity m_j.
    uplink_rates: np.ndarray  # (J,), user-to-ES upload rate u_i.
    downlink_rates: np.ndarray  # (J,), ES-to-user download rate d_i.
    inter_edge_uplink_rates: np.ndarray  # (J,J), inter-ES upload/forwarding rate u_{i,j}.
    inter_edge_downlink_rates: np.ndarray  # (J,J), inter-ES result-return rate d_{i,j}.
    cloud_uplink_rates: np.ndarray  # (J,), ES-to-cloud upload rate u_{i,c}.
    cloud_downlink_rates: np.ndarray  # (J,), cloud-to-ES return rate d_{i,c}.
    user_ids: np.ndarray  # (T,J,max_requests), padded with -1.


def _rng(seed: int) -> np.random.Generator:
    """Use one NumPy Generator API to keep deterministic runs easy to audit."""

    return np.random.default_rng(seed)


def generate_edge_locations(config: ExperimentConfig, rng: np.random.Generator) -> np.ndarray:
    """Generate 436 synthetic ES coordinates around Nanjing.

    The paper uses real Nanjing ES coordinates, but those coordinates were not
    released with the paper.  This fallback samples a city-scale point cloud
    around the approximate Nanjing center ``(32.0603, 118.7969)``.  Output files
    and metrics explicitly label these coordinates as synthetic.
    """

    center_lat, center_lon = 32.0603, 118.7969
    # The standard deviations roughly produce city-scale spatial jitter.  The
    # generated coordinates are metadata for reproducibility; strict geographic
    # routing is not inferred from them.
    lat = center_lat + rng.normal(0.0, 0.075, size=config.n_edge_servers_total)
    lon = center_lon + rng.normal(0.0, 0.095, size=config.n_edge_servers_total)
    return np.column_stack([lat, lon]).astype(float)


def zipf_probabilities(n_services: int, alpha: float, shift: int = 0) -> np.ndarray:
    r"""Return Zipf probabilities for service requests.

    The paper says service requests are generated from a Zipf distribution.  This
    implementation uses the standard normalized form:

    .. math::

       p_k = \frac{k^{-\alpha}}{\sum_{r=1}^{K} r^{-\alpha}},
       \quad k=1,2,\ldots,K

    Larger ``alpha`` makes the workload more concentrated on a small number of
    popular services.  ``shift`` rotates the popularity vector for different ESs,
    simulating the paper's observation that request distributions differ across
    ESs.
    """

    ranks = np.arange(1, n_services + 1, dtype=float)
    probs = 1.0 / np.power(ranks, alpha)
    probs /= probs.sum()
    if shift:
        probs = np.roll(probs, shift)
    return probs


def generate_requests(config: ExperimentConfig, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    r"""Generate request-count tensor :math:`g_{k,j}(t)`.

    Generation process:

    1. draw the number of requests per ES and time slot from a Poisson
       distribution;
    2. sample service ids from a Zipf distribution;
    3. rotate the Zipf distribution for different ESs to create spatial demand
       heterogeneity;
    4. apply a sinusoidal temporal factor to create Fig. 6-like time variation.
    """

    requests = np.zeros((config.n_time_slots, config.n_agents, config.n_services), dtype=int)
    max_req = int(config.requests_per_agent_slot * 1.5) + 32
    user_ids = np.full((config.n_time_slots, config.n_agents, max_req), -1, dtype=int)

    for t in range(config.n_time_slots):
        temporal = 1.0 + 0.18 * np.sin(2 * np.pi * (t + 1) / config.n_time_slots)
        for j in range(config.n_agents):
            probs = zipf_probabilities(config.n_services, config.zipf_alpha, shift=(j * 3) % config.n_services)
            lam = config.requests_per_agent_slot * temporal * (0.92 + 0.06 * j)
            n_req = int(max(1, rng.poisson(lam)))
            service_ids = rng.choice(config.n_services, size=n_req, p=probs)
            requests[t, j] = np.bincount(service_ids, minlength=config.n_services)
            ids = rng.integers(0, config.n_users, size=min(n_req, max_req), endpoint=False)
            user_ids[t, j, : ids.size] = ids
    return requests, user_ids


def generate_dataset(config: ExperimentConfig) -> CSPDataset:
    """Generate a complete deterministic CSP dataset."""

    rng = _rng(config.seed)
    edge_locations = generate_edge_locations(config, rng)

    # Service storage demand rho_k.  Values are sorted and shuffled to avoid a
    # monotonic relation between service id and service size.
    service_sizes = rng.uniform(config.service_size_gb_min, config.service_size_gb_max, config.n_services)
    service_sizes = np.sort(service_sizes)
    rng.shuffle(service_sizes)

    # Service workload sigma_k.  The nominal scenario workload is the mean, while
    # per-service factors preserve heterogeneity.
    workload_factor = rng.uniform(0.82, 1.18, config.n_services)
    service_workloads = config.computational_workload_bits * workload_factor
    request_payload = rng.uniform(config.request_payload_mb_min, config.request_payload_mb_max, config.n_services)
    result_payload = rng.uniform(config.result_payload_mb_min, config.result_payload_mb_max, config.n_services)

    edge_compute_rates = rng.uniform(config.edge_compute_rate_min, config.edge_compute_rate_max, config.n_agents)
    storage = np.full(config.n_agents, config.storage_capacity_gb, dtype=float)
    uplink = rng.uniform(config.uplink_rate_min, config.uplink_rate_max, config.n_agents)
    downlink = rng.uniform(config.downlink_rate_min, config.downlink_rate_max, config.n_agents)

    # Inter-ES link-rate matrices.  The diagonal is infinite because an ES never
    # forwards a request to itself.
    up_ij = rng.uniform(config.inter_edge_rate_min, config.inter_edge_rate_max, (config.n_agents, config.n_agents))
    down_ij = rng.uniform(config.inter_edge_rate_min, config.inter_edge_rate_max, (config.n_agents, config.n_agents))
    np.fill_diagonal(up_ij, np.inf)
    np.fill_diagonal(down_ij, np.inf)

    cloud_up = np.full(config.n_agents, config.cloud_uplink_rate, dtype=float)
    cloud_down = np.full(config.n_agents, config.cloud_downlink_rate, dtype=float)
    requests, user_ids = generate_requests(config, rng)

    return CSPDataset(
        edge_locations=edge_locations,
        requests=requests,
        service_sizes_gb=service_sizes.astype(float),
        service_workloads=service_workloads.astype(float),
        request_payload_mb=request_payload.astype(float),
        result_payload_mb=result_payload.astype(float),
        edge_compute_rates=edge_compute_rates.astype(float),
        storage_capacities_gb=storage,
        uplink_rates=uplink.astype(float),
        downlink_rates=downlink.astype(float),
        inter_edge_uplink_rates=up_ij.astype(float),
        inter_edge_downlink_rates=down_ij.astype(float),
        cloud_uplink_rates=cloud_up,
        cloud_downlink_rates=cloud_down,
        user_ids=user_ids,
    )


def save_dataset(dataset: CSPDataset, out_dir: Path) -> Dict[str, str]:
    """Save the dataset as compressed NPZ plus human-readable CSV files."""

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "synthetic_nanjing_zipf_dataset.npz"
    np.savez_compressed(
        npz_path,
        edge_locations=dataset.edge_locations,
        requests=dataset.requests,
        service_sizes_gb=dataset.service_sizes_gb,
        service_workloads=dataset.service_workloads,
        request_payload_mb=dataset.request_payload_mb,
        result_payload_mb=dataset.result_payload_mb,
        edge_compute_rates=dataset.edge_compute_rates,
        storage_capacities_gb=dataset.storage_capacities_gb,
        uplink_rates=dataset.uplink_rates,
        downlink_rates=dataset.downlink_rates,
        inter_edge_uplink_rates=dataset.inter_edge_uplink_rates,
        inter_edge_downlink_rates=dataset.inter_edge_downlink_rates,
        cloud_uplink_rates=dataset.cloud_uplink_rates,
        cloud_downlink_rates=dataset.cloud_downlink_rates,
        user_ids=dataset.user_ids,
    )

    loc_csv = out_dir / "edge_locations_synthetic.csv"
    with loc_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["edge_server_id", "latitude", "longitude"])
        for idx, (lat, lon) in enumerate(dataset.edge_locations):
            writer.writerow([idx, f"{lat:.8f}", f"{lon:.8f}"])

    req_csv = out_dir / "requests_zipf_counts.csv"
    with req_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_slot", "edge_server_id", "service_id", "request_count"])
        for t in range(dataset.requests.shape[0]):
            for j in range(dataset.requests.shape[1]):
                for k in range(dataset.requests.shape[2]):
                    writer.writerow([t + 1, j + 1, k + 1, int(dataset.requests[t, j, k])])

    return {"npz": str(npz_path), "edge_locations_csv": str(loc_csv), "requests_csv": str(req_csv)}


def load_dataset(npz_path: Path) -> CSPDataset:
    """Load a ``CSPDataset`` from a saved NPZ file."""

    data = np.load(npz_path)
    return CSPDataset(**{key: data[key] for key in data.files})
