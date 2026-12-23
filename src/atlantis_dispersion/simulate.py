"""Run the particle tracking of one group and one year of releases.

Output, under ``<output>/``:

- ``liberaciones/<group>/<year>.parquet``: one row per particle (id, release
  time, source box, release position and depth).
- ``trayectorias/<group>/<year>.parquet``: Parcels output (t, x, y, z,
  particle_id, age, temp, degree_days) every ``output_hours``.

Files are written under a temporary name and renamed at the end, so a file
that exists is complete; an existing pair is not run again unless ``force``.
"""

from __future__ import annotations

import glob
import logging
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import behaviour, croco
from .bgm import Boxes, read_boxes
from .config import Config, Group
from .release import WaterGrid, release_table

__all__ = ["monthly_files", "files_for", "particle_class", "run_group_year", "paths"]

log = logging.getLogger(__name__)

_MONTH = re.compile(r"Y(\d{4})M(\d{1,2})")
# particles closer than this to the edge of the model domain (degrees) leave it
DOMAIN_EDGE = 0.05


def paths(cfg: Config, group: str, year: int) -> tuple[Path, Path]:
    """(release table, trajectories) of a group and year."""
    return (
        cfg.output / "liberaciones" / group / f"{year}.parquet",
        cfg.output / "trayectorias" / group / f"{year}.parquet",
    )


def monthly_files(pattern: str) -> dict[tuple[int, int], str]:
    """CROCO files matching a glob, keyed by (year, month) parsed from ``YyyyyMmm``."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = _MONTH.search(Path(f).name)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = f
    if not out:
        raise FileNotFoundError(f"no files named like YyyyyMmm match {pattern!r}")
    return out


def files_for(files: dict[tuple[int, int], str], start: np.datetime64, end: np.datetime64) -> list[str]:
    """Monthly files from the month before ``start`` to the month of ``end``.

    The month before is included because the first record of a month (centre
    of its first averaging window) comes after midnight of day 1.
    """
    first = start.astype("datetime64[M]") - np.timedelta64(1, "M")
    last = end.astype("datetime64[M]")
    months = np.arange(first, last + np.timedelta64(1, "M"))
    keys = [(int(str(m)[:4]), int(str(m)[5:7])) for m in months]
    chosen = [files[k] for k in keys if k in files]
    missing = [k for k in keys[1:] if k not in files]
    if missing:
        raise FileNotFoundError(f"missing hydrodynamic months: {missing}")
    return chosen


def particle_class():
    import parcels

    return parcels.Particle.add_variable(
        [
            parcels.Variable("age", dtype=np.float32, initial=0.0),  # days
            parcels.Variable("temp", dtype=np.float32, initial=np.nan),
            parcels.Variable("degree_days", dtype=np.float32, initial=0.0),
            # diffusive displacement of the current step (degrees), see behaviour.diffuse
            parcels.Variable("kx", dtype=np.float64, initial=0.0, to_write=False),
            parcels.Variable("ky", dtype=np.float64, initial=0.0, to_write=False),
        ]
    )


def _data_span(files: dict[tuple[int, int], str], grid_file, time_origin) -> tuple[np.datetime64, np.datetime64]:
    """First and last record time of the hydrodynamic series."""
    keys = sorted(files)
    t0 = croco.open_croco([files[keys[0]]], grid_file, time_origin, variables=("zeta",))["time"].values[0]
    t1 = croco.open_croco([files[keys[-1]]], grid_file, time_origin, variables=("zeta",))["time"].values[-1]
    return t0, t1


def run_group_year(
    cfg: Config,
    group: Group,
    year: int,
    boxes: Boxes | None = None,
    grid: WaterGrid | None = None,
    force: bool = False,
    progress: bool = False,
) -> Path | None:
    """Release and track one group for one year. Returns the trajectory file."""
    import parcels

    rel_path, traj_path = paths(cfg, group.name, year)
    if traj_path.exists() and rel_path.exists() and not force:
        log.info("%s %d: already done, skipping", group.name, year)
        return traj_path
    boxes = boxes or read_boxes(cfg.bgm, cfg.boundary_boxes)
    grid = grid or WaterGrid.from_croco_grid(cfg.grid_file)

    table = release_table(cfg, group, year, boxes, grid)
    if table.empty:
        log.warning("%s %d: nothing to release", group.name, year)
        return None
    files = monthly_files(cfg.hydro_files)
    t_first, t_last = _data_span(files, cfg.grid_file, cfg.time_origin)
    max_age = np.timedelta64(int(round(group.max_age_days * 86400)), "s")
    rt = table["release_time"].values.astype("datetime64[s]")
    fits = (rt >= t_first) & (rt + max_age <= t_last)
    if not fits.all():
        dropped = np.unique(rt[~fits])
        log.warning("%s %d: %d release dates fall outside the hydrodynamic data and are dropped: %s",
                    group.name, year, dropped.size, dropped)
        table = table[fits].reset_index(drop=True)
        rt = rt[fits]
    if table.empty:
        return None
    end = rt.max() + max_age

    fset, dom, cells = croco.fieldset(files_for(files, rt.min(), end), cfg.grid_file, cfg.time_origin)
    behaviour.add_context(fset, group, cfg.physics, dom, DOMAIN_EDGE, cells)

    pset = parcels.ParticleSet(
        fieldset=fset,
        pclass=particle_class(),
        x=table["lon"].values,
        y=table["lat"].values,
        z=table["z"].values,
        t=rt,
        particle_ids=table["particle_id"].values,
    )
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    rel_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = traj_path.with_name(traj_path.stem + ".tmp.parquet")
    if tmp.exists():
        shutil.rmtree(tmp) if tmp.is_dir() else tmp.unlink()
    out = parcels.ParticleFile(tmp, outputdt=np.timedelta64(int(round(cfg.physics.output_hours * 3600)), "s"))
    out.metadata.update({"group": group.name, "year": str(year)})

    np.random.seed(np.random.SeedSequence([cfg.seed, year, 1, *group.name.encode()]).generate_state(1)[0])
    log.info("%s %d: %d particles, %d release dates, until %s", group.name, year, len(table),
             np.unique(rt).size, end)
    t0 = time.time()
    pset.execute(
        behaviour.kernels(group),
        endtime=end,
        dt=np.timedelta64(int(round(cfg.physics.dt_minutes * 60)), "s"),
        output_file=out,
        verbose_progress=progress,
    )
    log.info("%s %d: done in %.0f s", group.name, year, time.time() - t0)

    tmp_rel = rel_path.with_name(rel_path.stem + ".tmp.parquet")
    table.to_parquet(tmp_rel, index=False)
    tmp_rel.replace(rel_path)
    if traj_path.exists():
        shutil.rmtree(traj_path) if traj_path.is_dir() else traj_path.unlink()
    tmp.replace(traj_path)
    return traj_path


def release_summary(cfg: Config, group: Group, year: int, boxes: Boxes, grid: WaterGrid) -> pd.DataFrame:
    """Particles per release date and number of source boxes (no tracking)."""
    table = release_table(cfg, group, year, boxes, grid)
    return table.groupby("release_time").agg(particles=("particle_id", "size"), boxes=("source_box", "nunique"))
