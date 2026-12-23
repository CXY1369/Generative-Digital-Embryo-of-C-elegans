#!/usr/bin/env python3
"""Generate the two local development-only outputs for mainline step 1."""

import argparse
from pathlib import Path

from embryo4d.mainline.output import new_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scale", help="describe open-table scales and CShaper centroid offsets")
    commands.add_parser("r1", help="replay and export the fixed Sample05 demonstration")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.command == "scale":
        from embryo4d.mainline import scale

        out = new_output(repo, "scale")
        scale.run(repo / "data/derived", out)
    else:
        from embryo4d.config import load_config
        from embryo4d.mainline import r1

        cfg = load_config()
        if cfg.repo_root != repo or cfg.seg_voxel_um != .25 or cfg.dt_min_group1 != 1.39:
            parser.error("run from the repository root with the expected CShaper voxel size and clock")
        out = new_output(repo, "r1")
        r1.run(cfg, out)
    print(out)


if __name__ == "__main__":
    main()
