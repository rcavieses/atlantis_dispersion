"""Command line: ``atlantis-dispersion {liberaciones,run,conectividad} CONFIG``.

- ``liberaciones``: count the particles each group would release (no tracking).
- ``run``: track every group and year of the configuration (or the ones given
  with ``--group`` / ``--year``); years already done are skipped unless
  ``--force``. ``--jobs N`` runs N group-years in parallel processes.
- ``conectividad``: settlement and connectivity matrices from the runs done.
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from . import __version__
from .config import load_config


def _run_one(config_path: str, group: str, year: int, force: bool) -> str:
    from .simulate import run_group_year

    cfg = load_config(config_path)
    path = run_group_year(cfg, cfg.group(group), year, force=force)
    return f"{group} {year}: {path}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="atlantis-dispersion", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("liberaciones", "run", "conectividad"):
        s = sub.add_parser(name)
        s.add_argument("config")
        s.add_argument("--group", action="append", help="only this group (repeatable)")
        if name != "conectividad":
            s.add_argument("--year", action="append", type=int, help="only this year (repeatable)")
        if name == "run":
            s.add_argument("--force", action="store_true", help="run again even if the output exists")
            s.add_argument("--jobs", type=int, default=1, help="group-years run in parallel")
            s.add_argument("--progress", action="store_true", help="show the Parcels progress bar")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    groups = [cfg.group(g) for g in args.group] if args.group else cfg.groups
    years = getattr(args, "year", None) or cfg.years

    if args.command == "liberaciones":
        from .bgm import read_boxes
        from .release import WaterGrid
        from .simulate import release_summary

        boxes = read_boxes(cfg.bgm, cfg.boundary_boxes)
        grid = WaterGrid.from_croco_grid(cfg.grid_file)
        for g in groups:
            for y in years:
                s = release_summary(cfg, g, y, boxes, grid)
                print(f"{g.name} {y}: {len(s)} release dates, {int(s['particles'].sum())} particles, "
                      f"{int(s['boxes'].max()) if len(s) else 0} source boxes")
        return 0

    if args.command == "run":
        jobs = [(g.name, y) for g in groups for y in years]
        if args.jobs <= 1:
            from .simulate import run_group_year

            for g, y in jobs:
                run_group_year(cfg, cfg.group(g), y, force=args.force, progress=args.progress)
            return 0
        failed = 0
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(_run_one, args.config, g, y, args.force): (g, y) for g, y in jobs}
            for f in as_completed(futs):
                try:
                    logging.info(f.result())
                except Exception:
                    failed += 1
                    logging.exception("%s %d failed", *futs[f])
        return 1 if failed else 0

    if args.command == "conectividad":
        from .connectivity import build

        for g in groups:
            print(build(cfg, g))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
