"""Render the README tables from results/: print them, --write them or --check them."""

import argparse
import sys

from molecule_generation.experiment import ROOT
from molecule_generation.report import blocks_in, load_results, render, splice


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="update README.md")
    group.add_argument("--check", action="store_true", help="compare with README.md")
    args = parser.parse_args()
    blocks = render(load_results())
    readme = ROOT / "README.md"
    text = readme.read_text()
    if args.write:
        readme.write_text(splice(text, blocks))
        print(readme)
        return 0
    if args.check:
        found = blocks_in(text)
        stale = [n for n in blocks if found.get(n) != blocks[n]]
        for name in stale:
            print(f"README block {name!r} differs from the rendering of results/")
        return 1 if stale else 0
    for name, block in blocks.items():
        print(f"## {name}\n{block}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
