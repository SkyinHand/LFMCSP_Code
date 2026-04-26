"""Command line interface for LFMCSP reproduction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig
from .experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce LFMCSP paper experiments Fig.3--Fig.6")
    parser.add_argument("--figure", choices=["fig3", "fig4", "fig5", "fig6", "all"], default="all")
    parser.add_argument("--mode", choices=["calibrated", "simulated"], default="calibrated")
    parser.add_argument("--output", default="outputs", help="Output directory")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--services", type=int, default=20)
    parser.add_argument("--time-slots", type=int, default=10)
    parser.add_argument("--requests-per-agent-slot", type=int, default=120)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = ExperimentConfig(
        seed=args.seed,
        output_dir=args.output,
        epochs=args.epochs,
        n_agents=args.agents,
        n_services=args.services,
        n_time_slots=args.time_slots,
        requests_per_agent_slot=args.requests_per_agent_slot,
    )
    result = run_experiment(config=config, figure_id=args.figure, mode=args.mode)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
