"""Fast tests of the pieces that do not run Parcels."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from atlantis_dispersion import croco
from atlantis_dispersion.behaviour import sun_elevation
from atlantis_dispersion.bgm import read_boxes
from atlantis_dispersion.config import Group, load_config
from atlantis_dispersion.connectivity import connectivity, recruit_distribution, settle
from atlantis_dispersion.release import WaterGrid, eligible_boxes, release_dates, release_table
from atlantis_dispersion.simulate import files_for, monthly_files


def test_config(config_file):
    cfg = load_config(config_file)
    assert [g.name for g in cfg.groups] == ["pasiva", "migra"]
    assert cfg.group("migra").stages[0].day_depth == (60.0, 70.0)
    assert cfg.boundary_boxes == [3]
    with pytest.raises(KeyError):
        cfg.group("nada")


def test_group_validation():
    base = dict(name="g", spawning_months=[1], release_every_days=5, release_depth=[0, 10], max_age_days=10)
    Group(**base)
    with pytest.raises(ValueError):
        Group(**{**base, "spawning_months": [13]})
    with pytest.raises(ValueError):
        Group(**{**base, "release_depth": [10, 0]})
    with pytest.raises(ValueError):
        Group(**{**base, "min_age_days": 11})
    with pytest.raises(ValueError):
        Group(**{**base, "name": "no valid"})


def test_bgm_boxes_and_locate(synthetic):
    boxes = read_boxes(synthetic["bgm"], boundary_boxes=[3])
    assert boxes.n == 4
    assert boxes.island.tolist() == [False, False, True, False]
    assert boxes.water.tolist() == [True, True, False, False]
    lon = np.array([-109.8, -109.5, -109.87, -109.7, -100.0])
    lat = np.array([25.2, 25.2, 25.32, 25.05, 25.2])
    # the island lies inside the west box in this BGM: the lower id wins
    assert boxes.locate(lon, lat).tolist() == [0, 1, 0, 3, -1]


def test_release_dates():
    g = Group(name="g", spawning_months=[1, 12], release_every_days=15, release_depth=[0, 10], max_age_days=10)
    d = release_dates(g, 2021)
    assert d[0] == np.datetime64("2021-01-01T00:00")
    months = d.astype("datetime64[M]").astype(int) % 12 + 1
    assert set(months) == {1, 12}
    assert np.all(np.diff(d) % np.timedelta64(15, "D") == np.timedelta64(0, "s"))


def test_release_table(config_file, synthetic):
    cfg = load_config(config_file)
    boxes = read_boxes(cfg.bgm, cfg.boundary_boxes)
    grid = WaterGrid.from_croco_grid(cfg.grid_file)
    g = cfg.group("pasiva")
    t = release_table(cfg, g, 2020, boxes, grid)
    assert t["particle_id"].tolist() == list(range(len(t)))
    assert set(t["source_box"]) == {0, 1}  # island and boundary boxes never spawn
    assert len(t) == 4 * 2 * cfg.particles_per_box  # 4 dates in January
    assert t["z"].between(5, 20).all()
    # all points in their box and in model water
    assert (boxes.locate(t["lon"], t["lat"]) == t["source_box"]).all()
    cells = croco.Cells(grid.lon, grid.lat, grid.water, grid.h)
    assert not cells.land[cells.index(t["lon"], t["lat"])].any()
    # same seed, same table
    pd.testing.assert_frame_equal(t, release_table(cfg, g, 2020, boxes, grid))
    assert eligible_boxes(boxes, [1, 2], None).tolist() == [False, True, False, False]


def test_sun_elevation():
    # March equinox 2020 was on 20 March 03:50 UTC; at noon UTC the sun is near the zenith at (0, 0)
    noon = np.datetime64("2020-03-20T12:00", "s").astype("int64")
    assert sun_elevation(noon, 0.0, 0.0) > 85
    assert sun_elevation(noon + 43200, 0.0, 0.0) < -85
    # Gulf of California (UTC-7): day at 19 UTC, night at 07 UTC
    t = np.datetime64("2020-06-01T19:00", "s").astype("int64")
    assert sun_elevation(t, -110.0, 25.0) > 60
    assert sun_elevation(t + 12 * 3600, -110.0, 25.0) < -30


def test_z_w_and_w_levels(synthetic):
    ds = croco.open_croco(sorted(synthetic["dir"].glob("croco_avg_*.nc")), synthetic["grid"])
    # the record repeated at the join of two months is dropped and times are sorted
    assert np.all(np.diff(ds["time"].values) > np.timedelta64(0, "s"))
    z = croco.z_w(ds.isel(time=[0])).values
    np.testing.assert_allclose(z[0, 0], -100.0)  # bottom
    np.testing.assert_allclose(z[0, -1], 0.0, atol=1e-12)  # surface at zeta = 0
    w = xr.DataArray(np.arange(4.0)[None, :, None, None] * np.ones((1, 4, 2, 2)),
                     dims=("time", "s_rho", "eta_rho", "xi_rho"), coords={"time": [0]})
    ww = croco.w_at_w_levels(w)
    np.testing.assert_allclose(ww.values[0, :, 0, 0], [0.0, 0.5, 1.5, 2.5, 3.0])


def test_monthly_files(synthetic):
    files = monthly_files(str(synthetic["dir"] / "croco_avg_Y*.nc"))
    assert sorted(files) == [(2020, 1), (2020, 2)]
    chosen = files_for(files, np.datetime64("2020-01-05"), np.datetime64("2020-02-02"))
    assert len(chosen) == 2  # December is not there and is not required
    with pytest.raises(FileNotFoundError):
        files_for(files, np.datetime64("2020-01-05"), np.datetime64("2020-03-02"))


def test_settle_and_connectivity(synthetic):
    boxes = read_boxes(synthetic["bgm"], boundary_boxes=[3])
    g = Group(name="g", spawning_months=[1], release_every_days=5, release_depth=[0, 10],
              min_age_days=1, max_age_days=3, mortality_per_day=0.5)
    releases = pd.DataFrame({
        "particle_id": [0, 1, 2, 3],
        "release_time": pd.to_datetime(["2020-01-01"] * 4),
        "source_box": [0, 0, 1, 1],
    })
    t = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    west, east, south = (-109.8, 25.2), (-109.5, 25.2), (-109.7, 25.05)
    rows = []
    # 0: stays in west -> settles in 0 at age 1; 1: moves east, competent there -> 1
    # 2: ends in the boundary box -> does not settle; 3: competent only at age 2 (degree-days not used)
    for pid, path in {0: [west, west, west], 1: [west, east, east], 2: [east, south, south],
                      3: [east, (-100, 25), east]}.items():
        for k, (x, y) in enumerate(path):
            rows.append({"particle_id": pid, "t": t[k], "x": x, "y": y, "age": float(k), "degree_days": 0.0})
    s = settle(pd.DataFrame(rows), releases, boxes, g).set_index("particle_id")
    assert s["settle_box"].tolist() == [0, 1, -1, 1]
    assert s.loc[3, "settle_age"] == 2.0
    np.testing.assert_allclose(s.loc[0, "weight"], np.exp(-0.5))
    assert s.loc[2, "weight"] == 0.0

    ds = connectivity(s.reset_index(), boxes.n)
    c = ds["connectivity"].isel(release=0).values
    np.testing.assert_allclose(c[0, 0], np.exp(-0.5) / 2)
    np.testing.assert_allclose(c[0, 1], np.exp(-0.5) / 2)
    np.testing.assert_allclose(c[1, 1], np.exp(-1.0) / 2)
    assert np.isnan(c[2]).all()  # nothing released from the island
    assert ds["released"].isel(release=0).values.tolist() == [2, 2, 0, 0]


def test_recruit_distribution():
    c = np.array([[0.2, 0.2, 0.0], [0.0, 0.4, 0.0], [np.nan, np.nan, np.nan]])
    r = recruit_distribution(c)
    np.testing.assert_allclose(r, [0.25, 0.75, 0.0])
    r = recruit_distribution(c, spawners=np.array([3.0, 1.0, 5.0]))
    np.testing.assert_allclose(r, [0.6, 1.0, 0.0] / np.float64(1.6))
