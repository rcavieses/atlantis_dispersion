"""Where and when larvae are released.

For every release date, each spawning box gets the same number of particles,
spread uniformly over the part of the box where the hydrodynamic model has
water deep enough for the release depth. Release depth is uniform within the
group's range, cut at the local bottom.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from .bgm import Boxes
from .config import Config, Group

__all__ = ["WaterGrid", "eligible_boxes", "release_dates", "release_points", "release_table"]

log = logging.getLogger(__name__)


@dataclass
class WaterGrid:
    """Rho points of the hydrodynamic grid, to tell water from land at any point."""

    lon: np.ndarray
    lat: np.ndarray
    water: np.ndarray  # bool
    h: np.ndarray  # bottom depth, m

    @classmethod
    def from_croco_grid(cls, path) -> WaterGrid:
        with xr.open_dataset(path) as g:
            return cls(
                lon=g["lon_rho"].values,
                lat=g["lat_rho"].values,
                water=g["mask_rho"].values.astype(bool),
                h=g["h"].values,
            )

    def tree(self, boxes: Boxes):
        from scipy.spatial import cKDTree

        x, y = boxes.project(self.lon.ravel(), self.lat.ravel())
        return cKDTree(np.column_stack([x, y]))

    def nearest(self, tree, x, y):
        """Flat index of the nearest rho point to projected points."""
        _, idx = tree.query(np.column_stack([x, y]))
        return idx


def eligible_boxes(boxes: Boxes, ids: list[int] | None, depth: tuple[float, float] | None) -> np.ndarray:
    """Boolean mask of boxes allowed by a list of ids and/or a mean depth range.

    Islands and boundary boxes are never eligible.
    """
    ok = boxes.water.copy()
    if ids is not None:
        chosen = np.zeros(boxes.n, dtype=bool)
        chosen[np.asarray(ids, dtype=int)] = True
        ok &= chosen
    if depth is not None:
        ok &= (boxes.depth >= depth[0]) & (boxes.depth <= depth[1])
    return ok


def release_dates(group: Group, year: int) -> np.ndarray:
    """Release dates of a year: every ``release_every_days`` from 1 January, in spawning months."""
    start = np.datetime64(f"{year}-01-01T00:00", "s")
    end = np.datetime64(f"{year + 1}-01-01T00:00", "s")
    step = np.timedelta64(int(round(group.release_every_days * 86400)), "s")
    dates = np.arange(start, end, step)
    months = dates.astype("datetime64[M]").astype(int) % 12 + 1
    return dates[np.isin(months, group.spawning_months)]


def release_points(
    boxes: Boxes,
    grid: WaterGrid,
    tree,
    sources: np.ndarray,
    n: int,
    depth_range: tuple[float, float],
    rng: np.random.Generator,
    bottom_margin: float = 1.0,
    surface_margin: float = 0.5,
    max_batches: int = 50,
) -> pd.DataFrame:
    """``n`` random release points in each source box, in model water.

    A point is kept if the nearest rho point is water and deeper than the
    shallowest release depth plus ``bottom_margin``. Boxes where the model has
    no such water get fewer (or no) points, with a warning.
    """
    import shapely

    polys = boxes.polygons()
    rows = []
    zmin = max(depth_range[0], surface_margin)
    for b in np.flatnonzero(sources):
        poly = polys[b]
        x0, y0, x1, y1 = poly.bounds
        xs, ys = [], []
        found = 0
        for _ in range(max_batches):
            m = max(4 * n, 64)
            cx = rng.uniform(x0, x1, m)
            cy = rng.uniform(y0, y1, m)
            inside = shapely.contains_xy(poly, cx, cy)
            cx, cy = cx[inside], cy[inside]
            if cx.size:
                idx = grid.nearest(tree, cx, cy)
                ok = grid.water.ravel()[idx] & (grid.h.ravel()[idx] >= zmin + bottom_margin)
                xs.append(cx[ok])
                ys.append(cy[ok])
                found += int(ok.sum())
            if found >= n:
                break
        x = np.concatenate(xs)[:n] if xs else np.empty(0)
        y = np.concatenate(ys)[:n] if ys else np.empty(0)
        if x.size < n:
            log.warning("box %d: only %d of %d release points in model water", b, x.size, n)
        if x.size == 0:
            continue
        idx = grid.nearest(tree, x, y)
        hmax = grid.h.ravel()[idx] - bottom_margin
        zhi = np.minimum(depth_range[1], hmax)
        z = rng.uniform(zmin, np.maximum(zhi, zmin))
        lon, lat = boxes.unproject(x, y)
        rows.append(pd.DataFrame({"source_box": b, "lon": lon, "lat": lat, "z": z}))
    if not rows:
        return pd.DataFrame(columns=["source_box", "lon", "lat", "z"])
    return pd.concat(rows, ignore_index=True)


def release_table(cfg: Config, group: Group, year: int, boxes: Boxes, grid: WaterGrid, tree=None) -> pd.DataFrame:
    """All particles released by a group in a year.

    Columns: particle_id, release_time, source_box, lon, lat, z. The random
    stream depends only on the seed, the group and the year, so a run can be
    repeated exactly.
    """
    if tree is None:
        tree = grid.tree(boxes)
    sources = eligible_boxes(boxes, group.spawning_boxes, group.spawning_box_depth)
    seed = np.random.SeedSequence([cfg.seed, year, *group.name.encode()])
    rng = np.random.default_rng(seed)
    parts = []
    for date in release_dates(group, year):
        pts = release_points(
            boxes,
            grid,
            tree,
            sources,
            cfg.particles_per_box,
            group.release_depth,
            rng,
            bottom_margin=cfg.physics.bottom_margin,
            surface_margin=cfg.physics.surface_margin,
        )
        pts.insert(0, "release_time", date)
        parts.append(pts)
    if not parts:
        return pd.DataFrame(columns=["particle_id", "release_time", "source_box", "lon", "lat", "z"])
    table = pd.concat(parts, ignore_index=True)
    table.insert(0, "particle_id", np.arange(len(table), dtype=np.int64))
    table["source_box"] = table["source_box"].astype(np.int32)
    return table
