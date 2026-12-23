"""Parcels kernels for larval development, behaviour and the edges of the water.

Kernels are vectorised (Parcels v4): each receives all active particles at once.
Parameters reach them through ``fieldset.<name>`` context values, set by
:func:`add_context`. Depth ``z`` is positive downwards, in metres; time ``t``
is seconds since the start of the FieldSet; ages are in days.

Order of the kernels in a run (see :func:`kernels`):

1. ``develop``: age, temperature at the particle, degree-days.
2. ``swim`` (only with stages): vertical swimming towards the preferred depth
   range of the current stage, by day or by night.
3. ``parcels.kernels.AdvectionRK2``: horizontal advection.
4. ``vertical_advection``: vertical velocity of the model (Euler step).
5. ``diffuse``: random walk with constant horizontal (``kh``) and vertical
   (``kz``) diffusivity.
6. ``boundaries``: larvae past the maximum age die; particles near the edge
   of the model domain leave it (removed); a sampling error (e.g. the RK2
   midpoint below the bottom of a shallower cell, or a particle exactly on a
   cell edge) replaces the horizontal step by a random nudge of about 1 m; a
   step that would end on land is retried without its diffusive part and,
   if still on land, cancelled; depth is reflected at the free surface and at
   the bottom of the model column.
"""

from __future__ import annotations

import numpy as np
import parcels

from .config import Group, Physics

__all__ = ["sun_elevation", "add_context", "kernels", "develop", "swim", "vertical_advection", "diffuse", "boundaries"]

_DELETE = parcels.StatusCode.Delete
_SUCCESS = parcels.StatusCode.Success


def sun_elevation(epoch_s, lon, lat):
    """Solar elevation (degrees) at UTC time ``epoch_s`` (seconds since 1970) and position.

    Low-precision almanac formulas (about 0.1 degree), enough to tell day from night.
    """
    n = np.asarray(epoch_s, dtype=float) / 86400.0 - 10957.5  # days since J2000.0
    rad = np.pi / 180.0
    mean_long = (280.460 + 0.9856474 * n) % 360.0
    anomaly = ((357.528 + 0.9856003 * n) % 360.0) * rad
    ecl_long = (mean_long + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly)) * rad
    obliquity = (23.439 - 4.0e-7 * n) * rad
    decl = np.arcsin(np.sin(obliquity) * np.sin(ecl_long))
    ra = np.arctan2(np.cos(obliquity) * np.sin(ecl_long), np.cos(ecl_long))
    gmst_deg = ((18.697374558 + 24.06570982441908 * n) % 24.0) * 15.0
    hour_angle = (gmst_deg + np.asarray(lon) - ra / rad) * rad
    latr = np.asarray(lat) * rad
    s = np.sin(latr) * np.sin(decl) + np.cos(latr) * np.cos(decl) * np.cos(hour_angle)
    return np.arcsin(np.clip(s, -1.0, 1.0)) / rad


def add_context(fieldset, group: Group, physics: Physics, domain: tuple[float, float, float, float], edge: float, cells):
    """Put the parameters the kernels need into ``fieldset`` context.

    ``cells`` is a :class:`atlantis_dispersion.croco.Cells` (land and bottom depth by rho cell).
    """
    t0 = fieldset.time_interval.left.astype("datetime64[s]").astype("int64")
    ctx = {
        "epoch0": float(t0),
        "deg2m": float(fieldset.U.grid.deg2m),
        "max_age_days": float(group.max_age_days),
        "dd_base": float(group.degree_days_base),
        "kh": float(physics.kh),
        "kz": float(physics.kz),
        "surface_margin": float(physics.surface_margin),
        "bottom_margin": float(physics.bottom_margin),
        "xmin": float(domain[0] + edge),
        "xmax": float(domain[1] - edge),
        "ymin": float(domain[2] + edge),
        "ymax": float(domain[3] - edge),
        "cells": cells,
    }
    if group.stages:
        ctx["stage_until"] = np.array([s.until_age_days for s in group.stages], dtype=float)
        ctx["day_lo"] = np.array([s.day_depth[0] for s in group.stages], dtype=float)
        ctx["day_hi"] = np.array([s.day_depth[1] for s in group.stages], dtype=float)
        ctx["night_lo"] = np.array([s.night_depth[0] for s in group.stages], dtype=float)
        ctx["night_hi"] = np.array([s.night_depth[1] for s in group.stages], dtype=float)
        ctx["swim_speed"] = np.array([s.swim_speed for s in group.stages], dtype=float)
    for name, value in ctx.items():
        fieldset.add_context(name, value)


def develop(particles, fieldset):  # pragma: no cover
    """Age, temperature and degree-days (death at the maximum age is in ``boundaries``).

    CROCO stores 0 on land, so a temperature of exactly 0 (or NaN) is taken as
    missing and the previous value is kept.
    """
    temp = fieldset.temp[particles.t, particles.z, particles.y, particles.x, particles]
    temp = np.where(np.isfinite(temp) & (temp != 0.0), temp, particles.temp)
    particles.temp = temp
    step_days = particles.dt / 86400.0
    particles.degree_days += np.maximum(np.nan_to_num(temp - fieldset.dd_base), 0.0) * step_days
    particles.age += step_days


def swim(particles, fieldset):  # pragma: no cover
    """Swim towards the preferred depth range of the stage, by day or by night."""
    n_stages = len(fieldset.stage_until)
    stage = np.minimum(np.searchsorted(fieldset.stage_until, particles.age, side="left"), n_stages - 1)
    epoch = fieldset.epoch0 + particles.t
    day = sun_elevation(epoch, particles.x, particles.y) > 0.0
    lo = np.where(day, fieldset.day_lo[stage], fieldset.night_lo[stage])
    hi = np.where(day, fieldset.day_hi[stage], fieldset.night_hi[stage])
    reach = fieldset.swim_speed[stage] * np.abs(particles.dt)
    z = particles.z
    wanted = np.where(z < lo, lo - z, np.where(z > hi, hi - z, 0.0))
    particles.dz += np.clip(wanted, -reach, reach)


def vertical_advection(particles, fieldset):  # pragma: no cover
    """Vertical velocity of the model (positive down), Euler step."""
    _, _, w = fieldset.UVW[particles.t, particles.z, particles.y, particles.x, particles]
    particles.dz += np.nan_to_num(w) * particles.dt


def diffuse(particles, fieldset):  # pragma: no cover
    """Random walk with constant diffusivities (no gradient term needed)."""
    dt = np.abs(particles.dt)
    n = len(particles.x)
    if fieldset.kh > 0:
        s = np.sqrt(2.0 * fieldset.kh * dt)
        kx = np.random.normal(0.0, 1.0, n) * s / (fieldset.deg2m * np.cos(np.deg2rad(particles.y)))
        ky = np.random.normal(0.0, 1.0, n) * s / fieldset.deg2m
    else:
        kx = ky = np.zeros(n)
    # kept apart so that ``boundaries`` can drop only the diffusive part of a step onto land
    particles.kx = kx
    particles.ky = ky
    particles.dx += kx
    particles.dy += ky
    if fieldset.kz > 0:
        particles.dz += np.random.normal(0.0, 1.0, n) * np.sqrt(2.0 * fieldset.kz * dt)


def boundaries(particles, fieldset):  # pragma: no cover
    """Death at the maximum age, domain exits, sampling errors, land, and the vertical
    limits of the water column. Runs last, so no other kernel overrides its states."""
    err = particles.state >= 50
    dead = particles.age > fieldset.max_age_days
    x1 = particles.x + particles.dx
    y1 = particles.y + particles.dy
    lost = (x1 < fieldset.xmin) | (x1 > fieldset.xmax) | (y1 < fieldset.ymin) | (y1 > fieldset.ymax)
    lost |= ~np.isfinite(x1) | ~np.isfinite(y1)
    keep = ~lost

    # a sampling error that is not an exit (e.g. the RK2 midpoint below the bottom
    # of a shallower neighbour, or a particle exactly on a cell edge, where the
    # grid search fails): drop this step's horizontal displacement and nudge the
    # particle about 1 m, so that it does not stay on the edge
    fix = err & keep
    n = len(particles.x)
    nudge = 1.0e-5  # degrees
    particles.dx = np.where(fix, np.random.uniform(-nudge, nudge, n), particles.dx)
    particles.dy = np.where(fix, np.random.uniform(-nudge, nudge, n), particles.dy)
    particles.dz = np.where(fix | ~np.isfinite(particles.dz), 0.0, particles.dz)

    # a step onto land: first try it without its diffusive part, then cancel it
    cells = fieldset.cells
    x1 = np.where(keep, particles.x + particles.dx, particles.x)
    y1 = np.where(keep, particles.y + particles.dy, particles.y)
    on_land = keep & cells.land[cells.index(x1, y1)]
    particles.dx = np.where(on_land, particles.dx - particles.kx, particles.dx)
    particles.dy = np.where(on_land, particles.dy - particles.ky, particles.dy)
    x1 = np.where(keep, particles.x + particles.dx, particles.x)
    y1 = np.where(keep, particles.y + particles.dy, particles.y)
    on_land = keep & cells.land[cells.index(x1, y1)]
    particles.dx = np.where(on_land, 0.0, particles.dx)
    particles.dy = np.where(on_land, 0.0, particles.dy)

    t1 = particles.t + particles.dt
    x1 = np.where(keep, particles.x + particles.dx, particles.x)
    y1 = np.where(keep, particles.y + particles.dy, particles.y)
    h = cells.h[cells.index(x1, y1)]
    # sample zeta at mid-column, where the vertical search cannot fall out of the column
    zeta = np.nan_to_num(fieldset.zeta[t1, 0.5 * h, y1, x1])
    top = -zeta + fieldset.surface_margin
    bottom = np.maximum(h - fieldset.bottom_margin, top)
    # reflect at the surface and the bottom (clipping would pile particles up there
    # under vertical diffusion), then clip whatever a single reflection leaves out
    z1 = particles.z + particles.dz
    z1 = np.where(z1 < top, 2.0 * top - z1, z1)
    z1 = np.where(z1 > bottom, 2.0 * bottom - z1, z1)
    z1 = np.clip(z1, top, bottom)
    particles.dz = np.where(keep, z1 - particles.z, 0.0)

    state = np.where(err, _SUCCESS, particles.state)
    particles.state = np.where(lost | dead, _DELETE, state)


def kernels(group: Group) -> list:
    """Kernels for a group, in order."""
    ks = [develop]
    if group.stages:
        ks.append(swim)
    ks += [parcels.kernels.AdvectionRK2, vertical_advection, diffuse, boundaries]
    return ks
