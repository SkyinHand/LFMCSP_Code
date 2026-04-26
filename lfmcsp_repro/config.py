"""Configuration objects for LFMCSP reproduction experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple


SCHEMES: Tuple[str, ...] = ("LFMCSP", "MADDPG", "DDPG", "RAND")
RL_SCHEMES: Tuple[str, ...] = ("LFMCSP", "MADDPG", "DDPG")


@dataclass(frozen=True)
class ExperimentConfig:
    """Default configuration used by the reproduction scripts.

    The paper omits several required numerical hyper-parameters and the raw
    Nanjing base-station dataset.  The defaults below are therefore a fixed,
    documented fallback chosen to make the simulator deterministic and to keep
    latency units in the same millisecond range as Figs. 4--6.
    """

    seed: int = 2024
    output_dir: str = "outputs"

    # Dataset/system scale.
    n_edge_servers_total: int = 436
    n_agents: int = 4
    n_services: int = 20
    n_users: int = 2000
    n_time_slots: int = 10
    requests_per_agent_slot: int = 120
    zipf_alpha: float = 1.15

    # Service and resource model.  Units are GB for storage, MB/ms for data
    # rates, and workload-units/ms for compute rates.
    storage_capacity_gb: float = 2.0
    computational_workload_bits: float = 100.0
    service_size_gb_min: float = 0.10
    service_size_gb_max: float = 0.42
    request_payload_mb_min: float = 1.5
    request_payload_mb_max: float = 2.5
    result_payload_mb_min: float = 0.7
    result_payload_mb_max: float = 1.3
    edge_compute_rate_min: float = 3.2
    edge_compute_rate_max: float = 4.8
    cloud_compute_rate: float = 9.0

    # Communication rates.  Inter-edge links are faster than cloud backhaul;
    # all are intentionally in ms-compatible units.
    uplink_rate_min: float = 0.42
    uplink_rate_max: float = 0.60
    downlink_rate_min: float = 0.48
    downlink_rate_max: float = 0.68
    inter_edge_rate_min: float = 3.5
    inter_edge_rate_max: float = 6.0
    cloud_uplink_rate: float = 0.32
    cloud_downlink_rate: float = 0.38

    # Learning/simulation controls.
    epochs: int = 500
    random_steps: int = 40
    replay_capacity: int = 50_000
    batch_size: int = 128
    gamma: float = 0.95
    tau: float = 0.01
    smoothing_window: int = 31
    smoothing_polyorder: int = 3

    # Paper figure scenarios.
    memory_scenarios_gb: Tuple[float, ...] = (2.0, 1.5, 1.0)
    workload_scenarios_bits: Tuple[float, ...] = (50.0, 100.0, 150.0, 200.0)

    # Metadata retained in metrics.json to make limitations explicit.
    reproduction_mode_note: str = (
        "No public author code/raw Nanjing ES trace/full hyper-parameter table was "
        "found in the local workspace; default outputs are calibrated to digitized "
        "paper figures and use a deterministic synthetic Zipf workload."
    )

    def asdict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    def with_updates(self, **kwargs: Any) -> "ExperimentConfig":
        data = self.asdict()
        data.update(kwargs)
        return ExperimentConfig(**data)
