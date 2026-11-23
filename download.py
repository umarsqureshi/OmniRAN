#!/usr/bin/env python3
"""Download the complete public Z+jets samples from Zenodo."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/leading_jet/raw"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    from omniran.data.download import download

    download(args.raw_dir, datasets=("Pythia26", "Herwig"), shards=-1,
             workers=args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
