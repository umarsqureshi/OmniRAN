#!/usr/bin/env python3
"""Train a paper experiment, then compare its completed runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omniran.config import load_config, select_runs, training_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", "--seed", nargs="+", type=int)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--num-threads", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print configurations without training")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    for key in ("processed_dir", "output_root", "device", "num_workers", "num_threads"):
        value = getattr(args, key)
        if value is not None:
            config[key] = str(value) if isinstance(value, Path) else value
    methods, seeds = select_runs(config, args.methods, args.seeds)
    jobs = [training_config(config, method, seed, resume=args.resume)
            for method in methods for seed in seeds]
    if args.dry_run:
        print(json.dumps(jobs, indent=2))
        return

    from omniran.training import train
    from omniran.data import validate_paper_cache

    validate_paper_cache(config["experiment"], config["processed_dir"])

    for job in jobs:
        print(f"{job['experiment']}: {job['method']}, seed {job['seed']}", flush=True)
        result = train(job)
        if result.get("exit_code", 0):
            raise SystemExit(result["exit_code"])
    if not args.no_plots:
        from omniran.reporting import report

        report(config["experiment"], config["processed_dir"],
               Path(config["output_root"]) / config["experiment"],
               seeds=seeds, methods=methods)


if __name__ == "__main__":
    main()
