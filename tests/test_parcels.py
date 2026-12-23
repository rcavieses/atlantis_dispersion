"""End-to-end tests that run Parcels on the synthetic CROCO series."""

import numpy as np
import pandas as pd
import parcels
import pytest
import xarray as xr

from atlantis_dispersion import croco
from atlantis_dispersion.behaviour import sun_elevation
from atlantis_dispersion.cli import main
from atlantis_dispersion.config import load_config
from atlantis_dispersion.connectivity import output_path
from atlantis_dispersion.simulate import paths

from .conftest import LAT0, LON0


def test_cgrid_velocity_at_cell_centre(synthetic):
    """With psi points as nodes, the velocity at a rho point is the mean of its two faces."""
    files = sorted(synthetic["dir"].glob("croco_avg_*.nc"))
    ds = croco.open_croco(files, synthetic["grid"])
    # make u vary from face to face so that a half-cell shift would show
    ds["u"] = ds["u"] * (1.0 + ds["xi_u"].astype(float))
    fs = parcels.FieldSet.from_sgrid_conventions(croco.to_sgrid(ds))
    j, i = 5, np.arange(2, 10)
    lon, lat = ds["lon_rho"].values[j, i], ds["lat_rho"].values[j, i]
    t = np.zeros(i.size)
    u, v = fs.UV[t, np.full(i.size, 50.0), lat, lon]
    u_ms = u * fs.U.grid.deg2m * np.cos(np.deg2rad(lat))
    expected = 0.1 * 0.5 * ((1.0 + (i - 1)) + (1.0 + i))
    np.testing.assert_allclose(u_ms, expected, rtol=1e-4)
    np.testing.assert_allclose(v, 0.0, atol=1e-12)


def test_run_and_connectivity(config_file):
    assert main(["run", str(config_file)]) == 0
    cfg = load_config(config_file)

    rel_path, traj_path = paths(cfg, "pasiva", 2020)
    rel = pd.read_parquet(rel_path)
    traj = parcels.read_particlefile(str(traj_path)).to_pandas()
    assert set(traj["particle_id"]) <= set(rel["particle_id"])
    assert traj["age"].max() <= 3.0 + 1e-3
    # depth stays within the water column (flat bottom at 100 m)
    assert traj["z"].min() >= 0.0 and traj["z"].max() <= 99.0 + 1e-3
    # no particle ends up on land (the two eastern columns)
    grid = xr.open_dataset(cfg.grid_file)
    cells = croco.Cells(grid["lon_rho"].values, grid["lat_rho"].values, grid["mask_rho"].values, grid["h"].values)
    assert not cells.land[cells.index(traj["x"], traj["y"])].any()
    # eastward drift of 0.1 m/s away from the coast: after one day, ~8.6 km east
    one_day = traj[np.isclose(traj["age"], 1.0, atol=1e-3)].merge(rel, on="particle_id")
    far = one_day[one_day["lon"] < -109.75]
    dx_km = (far["x"] - far["lon"]) * 111.12 * np.cos(np.deg2rad(far["lat"]))
    np.testing.assert_allclose(dx_km, 8.64, rtol=0.02)

    # diel migration: deep by day, shallow by night, once the larvae have had time to swim
    _, traj_path = paths(cfg, "migra", 2020)
    m = parcels.read_particlefile(str(traj_path)).to_pandas()
    m = m[m["age"] > 0.4]
    day = sun_elevation(m["t"].values.astype("datetime64[s]").astype("int64"), m["x"], m["y"]) > 0
    if day.any() and (~day).any():
        assert m.loc[day, "z"].median() > 40 > m.loc[~day, "z"].median()

    # running again skips the years already done
    mtime = traj_path.stat().st_mtime
    assert main(["run", str(config_file), "--group", "migra"]) == 0
    assert traj_path.stat().st_mtime == mtime

    assert main(["conectividad", str(config_file), "--group", "pasiva"]) == 0
    ds = xr.open_dataset(output_path(cfg, "pasiva"))
    c = ds["connectivity"].isel(release=0).values
    released = ds["released"].isel(release=0).values
    assert released[0] > 0 and released[1] > 0 and released[2] == 0
    # nothing settles in islands or boundary boxes, and probabilities are <= 1
    assert np.nansum(c[:, 2:]) == 0
    assert np.all(np.nansum(c, axis=1) <= 1.0 + 1e-9)
    # the eastward flow carries larvae from west to east, never back
    assert c[0, 1] > 0
    assert c[1, 0] == 0


@pytest.mark.parametrize("bad", [LON0 - 1.0])
def test_particles_leaving_the_domain_are_removed(synthetic, bad):
    """A particle released outside the domain edge is removed at the first step."""
    from atlantis_dispersion.behaviour import add_context, kernels
    from atlantis_dispersion.config import Group, Physics
    from atlantis_dispersion.simulate import DOMAIN_EDGE, particle_class

    files = sorted(synthetic["dir"].glob("croco_avg_*.nc"))
    fs, dom, cells = croco.fieldset(files, synthetic["grid"])
    g = Group(name="g", spawning_months=[1], release_every_days=1, release_depth=[0, 10], max_age_days=1)
    add_context(fs, g, Physics(kh=0.0), dom, DOMAIN_EDGE, cells)
    t0 = np.datetime64("2020-01-02T00:00")
    pset = parcels.ParticleSet(fieldset=fs, pclass=particle_class(), x=[dom[0] + 0.01, LON0 + 0.3],
                               y=[LAT0 + 0.2, LAT0 + 0.2], z=[10.0, 10.0], t=[t0, t0])
    pset.execute(kernels(g), runtime=np.timedelta64(2, "h"), dt=np.timedelta64(1, "h"), verbose_progress=False)
    assert len(pset) == 1


def test_vertical_diffusion_stays_well_mixed(synthetic):
    """With kz > 0, reflection at the surface and bottom keeps a uniform depth
    distribution: no pile-up at the limits of the column."""
    from atlantis_dispersion.behaviour import add_context, kernels
    from atlantis_dispersion.config import Group, Physics
    from atlantis_dispersion.simulate import DOMAIN_EDGE, particle_class

    files = sorted(synthetic["dir"].glob("croco_avg_*.nc"))
    ds = croco.open_croco(files, synthetic["grid"])
    ds["u"] = ds["u"] * 0.0
    fs = parcels.FieldSet.from_sgrid_conventions(croco.to_sgrid(ds))
    for name in ("temp", "seafloor", "zeta", "land"):
        getattr(fs, name).interp_method = parcels.interpolators.CGrid_Tracer()
    fs.U.grid.z_interp_method = parcels.interpolators.XVerticalCoordinateConstant()
    cells = croco.Cells.from_dataset(ds)
    g = Group(name="g", spawning_months=[1], release_every_days=1, release_depth=[0, 10], max_age_days=10)
    add_context(fs, g, Physics(kh=0.0, kz=0.03), croco.domain(ds), DOMAIN_EDGE, cells)
    n = 2000
    rng = np.random.default_rng(0)
    t0 = np.datetime64("2020-01-02T00:00")
    pset = parcels.ParticleSet(fieldset=fs, pclass=particle_class(), x=rng.uniform(-109.9, -109.6, n),
                               y=rng.uniform(25.1, 25.4, n), z=np.full(n, 5.0), t=np.full(n, t0))
    np.random.seed(1)
    pset.execute(kernels(g), runtime=np.timedelta64(3, "D"), dt=np.timedelta64(30, "m"), verbose_progress=False)
    z = np.asarray(pset.z)
    top, bottom = 0.5, 99.0
    assert np.mean((z <= top + 1e-3) | (z >= bottom - 1e-3)) < 0.01
    # uniform over [0.5, 99]: each tenth of the column holds about 10 %
    counts, _ = np.histogram(z, bins=np.linspace(top, bottom, 11))
    assert counts.min() / n > 0.07 and counts.max() / n < 0.13
