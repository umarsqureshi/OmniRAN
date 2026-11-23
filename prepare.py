#!/usr/bin/env python3
"""Prepare the paired particle and detector samples used in the paper."""

from __future__ import annotations

import argparse
from pathlib import Path

from omniran.config import EXPERIMENT_METHODS


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENT_METHODS, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args(argv)

    from omniran.data import prepare

    prepare(args.experiment, args.raw_dir,
            args.processed_dir or Path("data") / args.experiment / "processed",
            reuse_existing=args.reuse_existing)


if __name__ == "__main__":
    main()
