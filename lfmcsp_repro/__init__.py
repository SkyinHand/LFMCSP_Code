"""LFMCSP reproduction package.

This package implements a reproducible, paper-target-calibrated simulator for
"Optimized MARL for Latency-Sensitive Collaborative Service Placement in Edge
Computing".  Because the paper does not publish all original data and
hyper-parameters, the default CLI mode recreates the reported figures from
explicitly digitized target values while also providing a formula-faithful CSP
environment and deterministic simulation baselines.
"""

from .config import ExperimentConfig
from .experiment import run_all, run_experiment
from .env import EdgeCSPEnv

__all__ = ["ExperimentConfig", "EdgeCSPEnv", "run_experiment", "run_all"]
