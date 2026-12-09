"""Settlement and box-to-box connectivity from the trajectories.

Settlement is decided after the tracking, from the trajectory records (every
``output_hours``): a larva settles in the first record where it is competent
(age between ``min_age_days`` and ``max_age_days`` and, if given, at least
``min_degree_days``) and inside a box where its group can settle. Larvae that
never meet both conditions, or leave the model domain first, do not settle.

Mortality is not simulated by removing particles: each settled larva carries
the weight ``exp(-mortality_per_day * age)``, its probability of surviving to
settlement. The connectivity ``C[s, d]`` of a release period is the summed
weight of the larvae released in box ``s`` that settled in box ``d``, divided
by the number released in ``s``: the probability that a larva spawned in ``s``
survives and settles in ``d``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .bgm import Boxes, read_boxes
from .config import Config, Group
from .release import eligible_boxes
from .simulate import paths

__all__ = ["settle", "connectivity", "build", "recruit_distribution", "output_path"]

log = logging.getLogger(__name__)


def output_path(cfg: Config, group: str) -> Path:
    return cfg.output / "conectividad" / f"{group}.nc"


def _read_trajectories(path: Path) -> pd.DataFrame:
    import parcels

    df = parcels.read_particlefile(str(path)).select(["particle_id", "t", "x", "y", "age", "degree_days"])
    return df.to_pandas()


def settle(traj: pd.DataFrame, releases: pd.DataFrame, boxes: Boxes, group: Group) -> pd.DataFrame:
    """One row per released particle with where and when it settled.

    Columns: particle_id, release_time, source_box, settle_box (-1 if it did
    not settle), settle_time, settle_age (days), weight (survival to
    settlement; 0 if it did not settle).
    """
    allowed = eligible_boxes(boxes, group.settlement_boxes, group.settlement_box_depth)
    traj = traj.sort_values(["particle_id", "t"], kind="stable")
    box = boxes.locate(traj["x"].values, traj["y"].values)
    age = traj["age"].values
    tol = 1e-3  # days: ages are float32 sums of time steps
    ok = (age >= group.min_age_days - tol) & (age <= group.max_age_days + tol)
    if group.min_degree_days is not None:
        ok &= traj["degree_days"].values >= group.min_degree_days - tol
    ok &= box >= 0
    ok[ok] = allowed[box[ok]]
    hits = traj.loc[ok, ["particle_id", "t", "age"]].assign(settle_box=box[ok])
    first = hits.drop_duplicates("particle_id", keep="first").set_index("particle_id")

    out = releases[["particle_id", "release_time", "source_box"]].copy()
    out["settle_box"] = out["particle_id"].map(first["settle_box"]).fillna(-1).astype(np.int32)
    out["settle_time"] = out["particle_id"].map(first["t"])
    out["settle_age"] = out["particle_id"].map(first["age"]).astype(float)
    settled = out["settle_box"] >= 0
    out["weight"] = np.where(settled, np.exp(-group.mortality_per_day * out["settle_age"].fillna(0.0)), 0.0)
    return out


def connectivity(settled: pd.DataFrame, nbox: int, period: str = "M") -> xr.Dataset:
    """Connectivity matrices by release period (``M``: calendar month of release).

    Variables, with dims (release, source, dest):

    - ``connectivity``: probability that a larva released in ``source`` survives
      and settles in ``dest`` (NaN where nothing was released).
    - ``settled``: summed survival weight; ``n_settled``: count of settled larvae.

    and ``released`` (release, source).
    """
    s = settled.copy()
    s["release"] = pd.to_datetime(s["release_time"]).dt.to_period(period).dt.to_timestamp()
    periods = np.sort(s["release"].unique())
    ip = np.searchsorted(periods, s["release"].values)
    src = s["source_box"].values.astype(int)
    released = np.zeros((len(periods), nbox))
    np.add.at(released, (ip, src), 1.0)
    weight = np.zeros((len(periods), nbox, nbox))
    count = np.zeros((len(periods), nbox, nbox), dtype=np.int64)
    ok = s["settle_box"].values >= 0
    dst = s["settle_box"].values[ok].astype(int)
    np.add.at(weight, (ip[ok], src[ok], dst), s["weight"].values[ok])
    np.add.at(count, (ip[ok], src[ok], dst), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        conn = np.where(released[:, :, None] > 0, weight / released[:, :, None], np.nan)
    boxes_ = np.arange(nbox)
    return xr.Dataset(
        {
            "connectivity": (("release", "source", "dest"), conn),
            "settled": (("release", "source", "dest"), weight),
            "n_settled": (("release", "source", "dest"), count),
            "released": (("release", "source"), released),
        },
        coords={"release": periods, "source": boxes_, "dest": boxes_},
    )


def build(cfg: Config, group: Group, boxes: Boxes | None = None) -> Path:
    """Settlement and connectivity of a group over every year already run."""
    boxes = boxes or read_boxes(cfg.bgm, cfg.boundary_boxes)
    parts = []
    for year in cfg.years:
        rel_path, traj_path = paths(cfg, group.name, year)
        if not (rel_path.exists() and traj_path.exists()):
            log.warning("%s %d: no run yet, skipped", group.name, year)
            continue
        releases = pd.read_parquet(rel_path)
        parts.append(settle(_read_trajectories(traj_path), releases, boxes, group))
    if not parts:
        raise FileNotFoundError(f"{group.name}: no runs found under {cfg.output}")
    settled = pd.concat(parts, ignore_index=True)
    ds = connectivity(settled, boxes.n)
    ds["box_depth"] = ("source", boxes.depth)
    ds["boundary"] = ("source", boxes.boundary.astype(np.int8))
    ds["connectivity"].attrs = {"long_name": "probability that a larva released in source survives and settles in dest"}
    ds["released"].attrs = {"long_name": "larvae released"}
    ds["settled"].attrs = {"long_name": "larvae settled, weighted by survival"}
    ds.attrs = {
        "group": group.name,
        "max_age_days": group.max_age_days,
        "min_age_days": group.min_age_days,
        "mortality_per_day": group.mortality_per_day,
        "years": " ".join(str(y) for y in cfg.years),
    }
    out = output_path(cfg, group.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.nc")
    ds.to_netcdf(tmp)
    tmp.replace(out)
    table = out.with_name(f"{group.name}_asentamiento.parquet")
    settled.to_parquet(table, index=False)
    return out


def recruit_distribution(conn: np.ndarray, spawners: np.ndarray | None = None) -> np.ndarray:
    """Share of recruits arriving in each box, given the spawning output of each box.

    ``conn`` is (source, dest), e.g. one release period or a mean over periods
    (NaN rows are taken as 0). ``spawners`` (source,) weights each source box
    (e.g. spawning biomass); default equal weight for every source with
    releases. The result sums to 1 (all zeros if nothing settles).
    """
    c = np.nan_to_num(np.asarray(conn, dtype=float))
    if spawners is None:
        spawners = np.isfinite(np.asarray(conn, dtype=float)).any(axis=1).astype(float)
    r = np.asarray(spawners, dtype=float) @ c
    total = r.sum()
    return r / total if total > 0 else r
