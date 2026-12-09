"""Synthetic CROCO files, BGM and configuration for the tests."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest
import xarray as xr

ORIGIN = np.datetime64("2000-01-01T00:00", "s")
NX, NY, N = 14, 12, 4  # rho points in x and y, s levels
LON0, LAT0, DLON, DLAT = -110.0, 25.0, 0.05, 0.05


def croco_grid():
    """Rho, psi coordinates, mask (east column is land) and a flat 100 m bottom."""
    lon_r = LON0 + DLON * np.arange(NX)
    lat_r = LAT0 + DLAT * np.arange(NY)
    lon_rho, lat_rho = np.meshgrid(lon_r, lat_r)
    lon_psi, lat_psi = np.meshgrid(lon_r[:-1] + DLON / 2, lat_r[:-1] + DLAT / 2)
    mask = np.ones((NY, NX))
    mask[:, -2:] = 0.0  # land on the east
    h = np.full((NY, NX), 100.0)
    return lon_rho, lat_rho, lon_psi, lat_psi, mask, h


def write_grid(path):
    lon_rho, lat_rho, lon_psi, lat_psi, mask, h = croco_grid()
    xr.Dataset(
        {
            "lon_rho": (("eta_rho", "xi_rho"), lon_rho),
            "lat_rho": (("eta_rho", "xi_rho"), lat_rho),
            "lon_psi": (("eta_psi", "xi_psi"), lon_psi),
            "lat_psi": (("eta_psi", "xi_psi"), lat_psi),
            "mask_rho": (("eta_rho", "xi_rho"), mask),
            "h": (("eta_rho", "xi_rho"), h),
        }
    ).to_netcdf(path)


def write_month(path, start: str, n_times: int, u=0.1, v=0.0, temp=20.0):
    """A CROCO-like avg file: uniform u, v, no w, flat sea surface, 12 h records."""
    _, _, _, _, mask, h = croco_grid()
    t = (np.datetime64(start, "s") - ORIGIN).astype(float) + 43200.0 * np.arange(n_times)
    s_w = (np.arange(N + 1) - N) / N
    s_r = (np.arange(N) + 0.5 - N) / N
    umask = mask[:, :-1] * mask[:, 1:]
    vmask = mask[:-1, :] * mask[1:, :]
    ds = xr.Dataset(
        {
            "u": (("time", "s_rho", "eta_rho", "xi_u"), np.broadcast_to(u * umask, (n_times, N, NY, NX - 1)).copy()),
            "v": (("time", "s_rho", "eta_v", "xi_rho"), np.broadcast_to(v * vmask, (n_times, N, NY - 1, NX)).copy()),
            "w": (("time", "s_rho", "eta_rho", "xi_rho"), np.zeros((n_times, N, NY, NX))),
            "temp": (("time", "s_rho", "eta_rho", "xi_rho"), np.broadcast_to(temp * mask, (n_times, N, NY, NX)).copy()),
            "zeta": (("time", "eta_rho", "xi_rho"), np.zeros((n_times, NY, NX))),
            "h": (("eta_rho", "xi_rho"), h),
            "hc": ((), 10.0),
            "Cs_w": (("s_w",), s_w),
            "Cs_r": (("s_rho",), s_r),
            "Vtransform": ((), 2),
        },
        coords={"time": ("time", t), "s_w": ("s_w", s_w), "s_rho": ("s_rho", s_r)},
    )
    ds["time"].attrs["units"] = "second"
    for name in ("u", "v", "w", "temp", "zeta"):
        ds[name] = ds[name].astype("float32")
    ds.to_netcdf(path)


def bgm_text():
    """Two water boxes side by side (west, east), an island inside the west one, and a
    boundary box to the south, in a laea projection centred on the grid."""
    from pyproj import Transformer

    proj = "+proj=laea +lat_0=25.3 +lon_0=-109.7 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    tr = Transformer.from_crs("EPSG:4326", proj, always_xy=True)

    def ring(lon0, lat0, lon1, lat1):
        lons = [lon0, lon1, lon1, lon0, lon0]
        lats = [lat0, lat0, lat1, lat1, lat0]
        return list(zip(*tr.transform(lons, lats), strict=True))

    boxes = [
        ("west", ring(-109.97, 25.10, -109.65, 25.50), -100.0),
        ("east", ring(-109.65, 25.10, -109.45, 25.50), -100.0),
        ("island", ring(-109.90, 25.30, -109.85, 25.35), 0.0),
        ("south", ring(-109.97, 25.02, -109.45, 25.10), -100.0),
    ]
    lines = [f"projection {proj}", f"nbox {len(boxes)}", "nface 0"]
    for i, (_, verts, botz) in enumerate(boxes):
        x, y = np.mean(verts[:-1], axis=0)
        lines += [f"box{i}.label Box{i}", f"box{i}.inside {x} {y}", f"box{i}.botz {botz}", f"box{i}.area 1.0"]
        lines += [f"box{i}.vert {vx} {vy}" for vx, vy in verts]
    return "\n".join(lines) + "\n"


@pytest.fixture
def synthetic(tmp_path):
    """Paths of a synthetic CROCO series (Jan-Feb 2020), its grid and a BGM."""
    grid = tmp_path / "croco_grd.nc"
    write_grid(grid)
    # January starts on 31 Dec 12:00 (as in the real series), February continues
    write_month(tmp_path / "croco_avg_Y2020M01.nc", "2019-12-31T12:00", 64)
    write_month(tmp_path / "croco_avg_Y2020M02.nc", "2020-01-31T12:00", 60)
    bgm = tmp_path / "boxes.bgm"
    bgm.write_text(bgm_text())
    return {"dir": tmp_path, "grid": grid, "bgm": bgm}


@pytest.fixture
def config_file(synthetic):
    path = synthetic["dir"] / "config.yaml"
    path.write_text(
        textwrap.dedent(
            f"""
            hydro:
              files: {synthetic["dir"]}/croco_avg_Y*.nc
              grid: {synthetic["grid"]}
            bgm:
              path: {synthetic["bgm"]}
              boundary_boxes: [3]
            output: {synthetic["dir"]}/out
            years: [2020]
            release:
              particles_per_box: 20
              seed: 3
            physics:
              dt_minutes: 60
              output_hours: 6
              kh: 0.0
            groups:
              - name: pasiva
                spawning_months: [1]
                release_every_days: 10
                release_depth: [5, 20]
                min_age_days: 1
                max_age_days: 3
                mortality_per_day: 0.2
              - name: migra
                spawning_months: [1]
                release_every_days: 40
                release_depth: [5, 10]
                max_age_days: 2
                stages:
                  - {{until_age_days: 2, day_depth: [60, 70], night_depth: [10, 15], swim_speed: 0.01}}
            """
        )
    )
    return path
