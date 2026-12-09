"""Read CROCO output and turn it into a Parcels FieldSet.

CROCO uses an Arakawa C-grid: tracers and ``w`` at rho points, ``u`` on the
west/east faces and ``v`` on the south/north faces of each rho cell. The
corners of a rho cell are psi points. Parcels' C-grid interpolator expects the
grid *nodes* to be the cell corners, so the SGRID dataset built here uses the
psi points as nodes and the rho points as faces (padding ``both``), which is
the SGRID convention for ROMS/CROCO. ``parcels.convert.croco_to_sgrid`` uses
the rho points as nodes instead, which shifts ``u`` and ``v`` by half a cell.

Vertical convention (as Parcels sees it): depth is positive downwards, index 0
is the surface, and W is positive downwards. CROCO stores index 0 at the
bottom and ``w`` positive upwards, so both are reversed here.

CROCO ``avg`` and ``his`` files store ``w`` (the true vertical velocity, in
m/s) at rho levels. Parcels needs it at w levels (cell top and bottom), so it
is averaged between adjacent rho levels; the bottom w level is set to zero and
the surface one takes the value of the top rho level.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import xarray as xr

__all__ = ["open_croco", "z_w", "w_at_w_levels", "to_sgrid", "domain", "Cells", "fieldset"]

# SGRID topology with psi points as nodes and rho points as faces (both pads).
_SGRID_ATTRS = {
    "cf_role": "grid_topology",
    "topology_dimension": 2,
    "node_dimensions": "xi_u eta_v",
    "face_dimensions": "xi_rho:xi_u (padding:both) eta_rho:eta_v (padding:both)",
    "node_coordinates": "lon lat",
    "vertical_dimensions": "s_rho:s_w (padding:none)",
}

_DROP_FROM_GRID = ("lon_rho", "lat_rho", "lon_u", "lat_u", "lon_v", "lat_v")


def open_croco(
    files: Sequence[str | Path],
    grid_file: str | Path,
    time_origin: str = "2000-01-01",
    variables: Sequence[str] = ("u", "v", "w", "zeta", "temp"),
    chunks: dict | None = None,
) -> xr.Dataset:
    """Open CROCO output files (``avg`` or ``his``) lazily as one dataset.

    Parameters
    ----------
    files
        CROCO output files, in any order; they are sorted by time and
        records repeated across consecutive files are dropped.
    grid_file
        The CROCO grid file (``croco_grd.nc``); ``lon_psi``, ``lat_psi`` and
        the masks are taken from it.
    time_origin
        Date that CROCO's ``time`` (seconds) counts from.
    variables
        Time-varying variables to keep.
    chunks
        Dask chunks; default one record per chunk.
    """
    if chunks is None:
        chunks = {"time": 1}
    files = sorted(str(f) for f in files)
    if not files:
        raise ValueError("no CROCO files given")
    keep = set(variables) | {"time", "h", "hc", "Cs_r", "Cs_w", "Vtransform", "s_rho", "s_w"}
    ds = xr.open_mfdataset(
        files,
        decode_times=False,
        chunks=chunks,
        combine="nested",
        concat_dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
        preprocess=lambda d: d[[v for v in d.variables if v in keep]],
        parallel=False,
    )
    # sort by time and drop the record repeated where two files meet
    _, first = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=np.sort(first))
    seconds = ds["time"].values.astype("float64")
    times = np.datetime64(time_origin, "s") + np.round(seconds).astype("int64").astype("timedelta64[s]")
    ds = ds.assign_coords(time=("time", times, {"axis": "T"}))

    grid = xr.open_dataset(grid_file)
    for name in ("lon_psi", "lat_psi", "mask_rho", "lon_rho", "lat_rho"):
        ds[name] = grid[name].load()
    if "Vtransform" not in ds:
        ds["Vtransform"] = ds.attrs.get("Vtransform", 2)
    return ds


def z_w(ds: xr.Dataset) -> xr.DataArray:
    """Height (m, positive up, 0 at rest sea level) of the w levels at rho points.

    Supports CROCO ``Vtransform`` 1 and 2. Result dims: (time, s_w, eta_rho, xi_rho).
    """
    h = ds["h"]
    hc = float(ds["hc"])
    zeta = ds["zeta"]
    sc = xr.DataArray(_s_coordinate(ds.sizes["s_w"]), dims="s_w")
    cs = ds["Cs_w"]
    vtransform = int(np.asarray(ds["Vtransform"]).item())
    if vtransform == 2:
        z0 = (hc * sc + h * cs) / (hc + h)
        z = zeta + (zeta + h) * z0
    elif vtransform == 1:
        z0 = hc * (sc - cs) + h * cs
        z = z0 + zeta * (1 + z0 / h)
    else:
        raise ValueError(f"unknown Vtransform {vtransform}")
    return z.transpose("time", "s_w", "eta_rho", "xi_rho")


def _s_coordinate(n_w: int) -> np.ndarray:
    """CROCO s at w levels: -1 at the bottom to 0 at the surface."""
    return (np.arange(n_w) - (n_w - 1)) / (n_w - 1)


def w_at_w_levels(w: xr.DataArray) -> xr.DataArray:
    """Move ``w`` from rho levels to w levels (bottom 0, surface = top rho level)."""
    w = w.drop_vars("s_rho", errors="ignore")  # align levels by position, not by value
    n = w.sizes["s_rho"]
    mid = 0.5 * (w.isel(s_rho=slice(0, n - 1)) + w.isel(s_rho=slice(1, n)))
    bottom = xr.zeros_like(w.isel(s_rho=[0]))
    top = w.isel(s_rho=[n - 1])
    out = xr.concat([bottom, mid, top], dim="s_rho").rename(s_rho="s_w")
    out.attrs = w.attrs
    return out.transpose("time", "s_w", "eta_rho", "xi_rho")


def to_sgrid(ds: xr.Dataset, tracers: Sequence[str] = ("temp",)) -> xr.Dataset:
    """Build the SGRID dataset that ``parcels.FieldSet.from_sgrid_conventions`` reads.

    Fields: U, V, W (positive down), the given tracers, ``seafloor`` (``h``),
    ``zeta`` and ``land`` (1 on land, from ``mask_rho``). The vertical axis is reversed
    so that index 0 is the surface.
    """
    rev_r = slice(None, None, -1)
    out = xr.Dataset()
    out["U"] = ds["u"].isel(s_rho=rev_r).fillna(0.0)
    out["V"] = ds["v"].isel(s_rho=rev_r).fillna(0.0)
    out["W"] = (-w_at_w_levels(ds["w"])).isel(s_w=rev_r).fillna(0.0)
    out["W"] = out["W"].chunk({"s_w": -1}) if out["W"].chunks else out["W"]
    for name in tracers:
        out[name] = ds[name].isel(s_rho=rev_r)
    out["seafloor"] = ds["h"].astype("float32")
    out["zeta"] = ds["zeta"]
    out["land"] = (1.0 - ds["mask_rho"]).astype("float32")

    depth = (-z_w(ds)).isel(s_w=rev_r).astype("float32")
    out = out.assign_coords(
        depth=(depth.dims, depth.data, {"axis": "Z", "positive": "down", "units": "m"}),
        lon=(("eta_v", "xi_u"), ds["lon_psi"].values, {"axis": "X", "units": "degrees_east"}),
        lat=(("eta_v", "xi_u"), ds["lat_psi"].values, {"axis": "Y", "units": "degrees_north"}),
        time=("time", ds["time"].values, {"axis": "T"}),
    )
    for dim, axis in (("xi_u", "X"), ("eta_v", "Y"), ("xi_rho", "X"), ("eta_rho", "Y")):
        out = out.assign_coords({dim: (dim, np.arange(out.sizes[dim]), {"axis": axis})})
    out["grid"] = ((), 0, dict(_SGRID_ATTRS))
    extra = [c for c in out.coords if c not in out.dims and c not in ("depth", "lon", "lat", "time")]
    return out.drop_vars(extra)


def domain(ds: xr.Dataset) -> tuple[float, float, float, float]:
    """(lon min, lon max, lat min, lat max) of the psi points: the area Parcels can search."""
    lon, lat = ds["lon_psi"].values, ds["lat_psi"].values
    return float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())


class Cells:
    """Rho cell of any point, found by nearest rho point on the sphere.

    Used by the kernels to look up land and bottom depth where a particle
    would move, without a vertical search (Parcels' field sampling returns 0
    when the depth given is out of the column, which would hide land).
    """

    def __init__(self, lon_rho, lat_rho, mask_rho, h):
        from scipy.spatial import cKDTree

        self.shape = np.shape(lon_rho)
        self.tree = cKDTree(_unit_vectors(np.ravel(lon_rho), np.ravel(lat_rho)))
        self.land = np.ravel(mask_rho) < 0.5
        self.h = np.ravel(h).astype(float)

    @classmethod
    def from_dataset(cls, ds: xr.Dataset) -> Cells:
        return cls(ds["lon_rho"].values, ds["lat_rho"].values, ds["mask_rho"].values, ds["h"].values)

    def index(self, lon, lat) -> np.ndarray:
        """Flat index of the rho cell of each point (NaN positions give index 0)."""
        lon = np.nan_to_num(np.asarray(lon, dtype=float))
        lat = np.nan_to_num(np.asarray(lat, dtype=float))
        _, idx = self.tree.query(_unit_vectors(lon, lat))
        return idx


def _unit_vectors(lon, lat):
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def fieldset(
    files: Sequence[str | Path],
    grid_file: str | Path,
    time_origin: str = "2000-01-01",
    tracers: Sequence[str] = ("temp",),
    windowed: bool = True,
):
    """Open CROCO files and return ``(FieldSet, domain, Cells)``.

    The FieldSet is on a spherical mesh, with C-grid velocity interpolation,
    tracers (``temp``, ``seafloor``, ``zeta``, ``land``) constant within each
    rho cell, and each cell's own column of w levels as its vertical
    coordinate (``XVerticalCoordinateConstant``), so that the surface and
    bottom that the kernels see match the ones Parcels searches in.
    """
    import parcels

    ds = open_croco(files, grid_file, time_origin, variables=("u", "v", "w", "zeta", *tracers))
    sg = to_sgrid(ds, tracers)
    fset = parcels.FieldSet.from_sgrid_conventions(sg)
    for name in (*tracers, "seafloor", "zeta", "land"):
        getattr(fset, name).interp_method = parcels.interpolators.CGrid_Tracer()
    fset.U.grid.z_interp_method = parcels.interpolators.XVerticalCoordinateConstant()
    if windowed:
        fset = fset.to_windowed_arrays()
    return fset, domain(ds), Cells.from_dataset(ds)
