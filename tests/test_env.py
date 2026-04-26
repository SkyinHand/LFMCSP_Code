from __future__ import annotations

import math

import numpy as np

from lfmcsp_repro.config import ExperimentConfig
from lfmcsp_repro.data import generate_dataset
from lfmcsp_repro.env import EdgeCSPEnv


def tiny_env() -> EdgeCSPEnv:
    cfg = ExperimentConfig(
        seed=7,
        n_agents=2,
        n_services=2,
        n_time_slots=1,
        requests_per_agent_slot=1,
        storage_capacity_gb=1.0,
        cloud_compute_rate=10.0,
    )
    env = EdgeCSPEnv(cfg)
    ds = env.dataset
    ds.requests = np.array([[[1, 0], [0, 0]]], dtype=int)
    ds.service_sizes_gb = np.array([0.5, 0.5], dtype=float)
    ds.service_workloads = np.array([20.0, 10.0], dtype=float)
    ds.request_payload_mb = np.array([10.0, 10.0], dtype=float)
    ds.result_payload_mb = np.array([4.0, 4.0], dtype=float)
    ds.edge_compute_rates = np.array([10.0, 20.0], dtype=float)
    ds.storage_capacities_gb = np.array([1.0, 1.0], dtype=float)
    ds.uplink_rates = np.array([2.0, 2.0], dtype=float)
    ds.downlink_rates = np.array([4.0, 4.0], dtype=float)
    ds.inter_edge_uplink_rates = np.array([[np.inf, 5.0], [5.0, np.inf]], dtype=float)
    ds.inter_edge_downlink_rates = np.array([[np.inf, 2.0], [2.0, np.inf]], dtype=float)
    ds.cloud_uplink_rates = np.array([1.0, 1.0], dtype=float)
    ds.cloud_downlink_rates = np.array([1.0, 1.0], dtype=float)
    env.reset()
    return env


def test_latency_components_local_neighbor_cloud_paths():
    env = tiny_env()

    local = np.array([[1, 0], [0, 0]], dtype=int)
    comp = env.latency_components(0, 0, local)
    assert comp["mode"] == "local"
    assert math.isclose(comp["request_upload_ms"], 5.0)
    assert math.isclose(comp["result_return_ms"], 1.0)
    assert math.isclose(comp["compute_ms"], 2.0)
    assert math.isclose(comp["total_ms"], 8.0)

    neighbor = np.array([[0, 0], [1, 0]], dtype=int)
    comp = env.latency_components(0, 0, neighbor)
    assert comp["mode"] == "neighbor"
    assert comp["exec_server"] == 1
    assert math.isclose(comp["request_upload_ms"], 7.0)
    assert math.isclose(comp["result_return_ms"], 3.0)
    assert math.isclose(comp["compute_ms"], 1.0)
    assert math.isclose(comp["total_ms"], 11.0)

    cloud = np.zeros((2, 2), dtype=int)
    comp = env.latency_components(0, 0, cloud)
    assert comp["mode"] == "cloud"
    assert comp["exec_server"] is None
    assert math.isclose(comp["request_upload_ms"], 15.0)
    assert math.isclose(comp["result_return_ms"], 5.0)
    assert math.isclose(comp["compute_ms"], 2.0)
    assert math.isclose(comp["total_ms"], 22.0)


def test_storage_constraint_action_mapping():
    cfg = ExperimentConfig(seed=11, n_agents=1, n_services=3, n_time_slots=1, storage_capacity_gb=1.0)
    env = EdgeCSPEnv(cfg)
    env.dataset.service_sizes_gb = np.array([0.6, 0.6, 0.6], dtype=float)
    env.dataset.storage_capacities_gb = np.array([1.0], dtype=float)
    placement = env.action_to_placement(np.array([[0.9, 0.8, 0.7]], dtype=float))
    assert placement.shape == (1, 3)
    assert int(placement.sum()) == 1
    assert placement[0, 0] == 1
    assert np.allclose(env.constraint_violation(placement), 0.0)


def test_reward_formula_18_manual_case():
    env = tiny_env()
    env.dataset.requests = np.array([[[2, 1], [3, 0]]], dtype=int)
    placement = np.array([[1, 0], [1, 0]], dtype=int)
    reward = env.compute_reward(placement, time_slot=0)
    term0 = (2 * 20.0) / ((2 + 1) * 10.0)
    term1 = (3 * 20.0) / (3 * 20.0)
    expected = 100.0 * (term0 + term1) / 2.0
    assert math.isclose(reward, expected)


def test_dataset_generation_is_reproducible():
    cfg = ExperimentConfig(seed=123, n_agents=4, n_services=8, n_time_slots=3)
    a = generate_dataset(cfg)
    b = generate_dataset(cfg)
    assert np.array_equal(a.requests, b.requests)
    assert np.allclose(a.edge_locations, b.edge_locations)
    assert np.allclose(a.service_sizes_gb, b.service_sizes_gb)
