#!/usr/bin/env python3
"""Build closure plots and particle-level metric tables from completed runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from omniran.config import load_config, select_runs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", "--seed", nargs="+", type=int)
    parser.add_argument("--no-tex", action="store_true", help="Use Matplotlib fonts for a local preview")
    parser.add_argument("--no-compile", action="store_true", help="Write the report TeX without compiling it")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    methods, seeds = select_runs(config, args.methods, args.seeds)

    from omniran.reporting import report

    report(config["experiment"], args.processed_dir or config["processed_dir"],
           Path(args.output_root or config["output_root"]) / config["experiment"],
           seeds=seeds, methods=methods, output_dir=args.output_dir,
           usetex=not args.no_tex, compile_pdf=not (args.no_compile or args.no_tex))


if __name__ == "__main__":
    main()
