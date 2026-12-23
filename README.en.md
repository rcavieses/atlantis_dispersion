# atlantis_dispersion

[Español](README.md) | **English**

Larval dispersal with [Parcels](https://github.com/Parcels-code/Parcels) (v4) on the output of the [CROCO](https://www.croco-ocean.org/) ocean model, summarised as **connectivity matrices between the boxes** of an [ATLANTIS](https://github.com/Atlantis-Ecosystem-Model) ecosystem model.

**Author:** Ricardo Cavieses.

## Status

**Under development.** Particle tracking, larval behaviour, settlement and connectivity matrices work and are tested. Still missing: the real parameters of each functional group, and a decision on how connectivity enters the ATLANTIS recruitment parameters (see "Pending decisions").

| Module | What it does |
|---|---|
| `croco.py` | Opens the monthly CROCO files, computes level depths (`Vtransform` 1 and 2), builds the SGRID dataset that Parcels reads and the `FieldSet` |
| `bgm.py` | Reads the boxes of the BGM and tells which box each point falls in |
| `release.py` | Release dates and points by box and group |
| `behaviour.py` | Parcels kernels: development, vertical swimming, vertical advection, diffusion and edges |
| `simulate.py` | Runs one group and one year of releases and writes the trajectories |
| `connectivity.py` | Settlement, connectivity matrices and distribution of recruits by box |
| `cli.py` | `atlantis-dispersion {liberaciones,run,conectividad} CONFIG` |

## Installation

Parcels v4 needs Python ≥ 3.11. With [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12 ~/.virtualenvs/atlantis_dispersion
VIRTUAL_ENV=~/.virtualenvs/atlantis_dispersion uv pip install -e ".[dev]"
```

Tests (synthetic data, about 10 s): `python -m pytest`. A single one: `python -m pytest tests/test_units.py::test_settle_and_connectivity`.

## Usage

Everything that depends on the region (paths, boxes, functional groups) goes in a YAML file; see [examples/ejemplo.yaml](examples/ejemplo.yaml) (comments in Spanish).

```
atlantis-dispersion liberaciones CONFIG.yaml          # how many particles would be released, no run
atlantis-dispersion run CONFIG.yaml --jobs 4          # track every group and year
atlantis-dispersion run CONFIG.yaml --group sardina --year 2021
atlantis-dispersion conectividad CONFIG.yaml          # settlement and matrices
```

`run` skips the groups and years that already have output (`--force` repeats them). Each file is written under a temporary name and renamed at the end, so a file that exists is complete.

### Outputs

Under the configured `output` directory:

- `liberaciones/<group>/<year>.parquet`: one row per particle (id, date, source box, release position and depth).
- `trayectorias/<group>/<year>.parquet`: Parcels output every `output_hours` (`t`, `x` = longitude, `y` = latitude, `z` = depth, `particle_id`, `age`, `temp`, `degree_days`). Read it with `parcels.read_particlefile` or `polars`.
- `conectividad/<group>.nc`: `connectivity(release, source, dest)`, the probability that a larva released in box `source` survives and settles in `dest`, by month of release; plus `settled`, `n_settled` and `released`.
- `conectividad/<group>_asentamiento.parquet`: one row per larva with its settlement box, date and age, and its survival weight.

## Method

### Hydrodynamics

The CROCO average files (`avg`) are used: 12-hourly snapshots undersample the tide, and M2 would show up as a spurious oscillation of about 15 days. A 12 h average removes almost all of the semidiurnal tide, but leaves part of the diurnal one (K1, O1).

CROCO uses an Arakawa C-grid: tracers and `w` at rho points, `u` on the west and east faces of each cell, and `v` on its south and north faces. Parcels' C-grid interpolator (`CGrid_Velocity`) expects the grid nodes to be the cell corners, which in CROCO are the psi points. The SGRID dataset is therefore built with the psi points as nodes and the rho points as faces (`padding: both`), the SGRID convention for ROMS and CROCO. With it, the velocity that Parcels interpolates at the centre of each cell is the mean of its two faces: on the Gulf of California grid the difference is 1e-9 m/s. Parcels 4.0.4's `parcels.convert.croco_to_sgrid` uses the rho points as nodes, and the velocity it gives at rho point *i* is that of its east face: a half-cell shift (`tests/test_parcels.py::test_cgrid_velocity_at_cell_centre` checks our construction; with `croco_to_sgrid` the same test fails).

In the vertical, Parcels sees depth positive downwards with index 0 at the surface, the reverse of CROCO. The depth of the w levels is computed at every rho point and record from `zeta`, `h`, `hc` and `Cs_w`. Each cell uses its own column (`XVerticalCoordinateConstant`), and tracers are constant within each cell (`CGrid_Tracer`).

The `avg` files hold `w`, the true vertical velocity, at rho levels. It is moved to the w levels as the mean of the two neighbouring rho levels. At the bottom `w` is 0, and at the surface it takes the value of the top rho level. Vertical advection is an Euler step with that `w`; horizontal advection is second-order Runge-Kutta (`AdvectionRK2`).

### Release

Each group releases larvae every `release_every_days` days of its spawning months, counted from 1 January. On each date, every box where the group spawns gets `particles_per_box` particles, spread uniformly at random over the part of the box where the model has water (nearest rho point is water and deeper than the release depth). Islands (`botz = 0`) and boundary boxes do not spawn. Release depth is uniform in the group's range, cut at the local bottom. The seed depends only on `seed`, the group and the year, so a run can be repeated exactly.

### Behaviour and edges

The kernels, in this order:

1. `develop`: adds to the age, samples temperature and accumulates degree-days above `degree_days_base`.
2. `swim` (only if the group has `stages`): each stage has a preferred depth range by day and another by night. The larva swims towards that range at up to `swim_speed`. Day and night come from the elevation of the sun at the larva's position and time. With both ranges equal there is no diel migration; with different ranges by stage there is ontogenetic migration.
3. `AdvectionRK2`: horizontal advection.
4. `vertical_advection`: the model's vertical velocity.
5. `diffuse`: random walk with constant horizontal (`kh`) and vertical (`kz`) diffusivity.
6. `boundaries`:
   - larvae past `max_age_days` die;
   - particles less than 0.05° from the edge of the domain leave through the open boundary and are removed;
   - a step that would end on land is retried without its diffusive part and, if it still ends on land, cancelled. This way diffusion does not hold back advection along the coast;
   - depth is reflected at the free surface and at the bottom of the model column, with the margins `surface_margin` and `bottom_margin`. Clipping would pile particles up at those limits under vertical diffusion;
   - if Parcels could not sample the field, the horizontal step is replaced by a random nudge of about 1 m. This happens when the RK2 midpoint falls below the bottom of a shallower neighbouring cell, or when the particle sits exactly on a cell edge, where Parcels' search fails.

Land cells and bottom depth are looked up by the nearest rho point, with no vertical search. Parcels' sampling returns 0 when the depth asked for is outside the column, and that would hide land.

### Settlement and mortality

Settlement is decided after the tracking, from the trajectory records, so its time resolution is `output_hours`. A larva settles in the first record where it meets two conditions:

- it is competent: its age is between `min_age_days` and `max_age_days` and, if the group sets it, it has at least `min_degree_days`;
- it is in a box where its group can settle (`settlement_boxes` and/or `settlement_box_depth`; never islands or boundary boxes).

Mortality does not remove particles: each settled larva carries the weight `exp(-mortality_per_day × age)`, its probability of surviving to settlement. The same run therefore serves for different mortalities.

### Connectivity

`C[s, d]` is the summed weight of the larvae released in `s` that settled in `d`, divided by the number released in `s`. It is computed by month of release. The sum of each row is the fraction of larvae from `s` that survive and settle. Those that leave the domain, find no habitat or die of age do not enter the matrix.

`recruit_distribution(C, spawners)` gives the share of recruits arriving in each box, given the larval output of each source box (e.g. spawning biomass). It is one way to turn connectivity into an ATLANTIS horizontal distribution of recruits.

## Performance

In the Gulf of California (301 × 439 × 32 grid, monthly `avg` files of about 6 GB), with 30 min steps, the cost is about 60 µs per particle and step on an 8-core machine: 4800 larvae tracked for 28 days take about 6 min. Each process uses about 7 GB of memory. Most of the time goes to Parcels' vertical search in the time-varying depth column. `--jobs N` runs N group-year combinations in parallel.

## Pending decisions

- **Functional groups and their parameters.** Which ATLANTIS groups have a dispersive larval phase still has to be defined, and for each: spawning season, larval duration, competency, depths by stage, swimming speed and mortality. The code only has examples.
- **How connectivity enters ATLANTIS.** For example, the horizontal distribution of recruits from the matrix and the spawning biomass by box, or one matrix per season. Which parameters of the biology `.prm` are written, and averaged over what (months, years), is undecided.
- **Diffusion.** `kh` and `kz` are constant. Their values for a ~3 km grid are still to be chosen, or the model's vertical diffusivity (`AKt`) could be used.
- **Time resolution of the hydrodynamics.** With 12 h means, the residual diurnal tide and sub-daily processes remain; whether to average to 24 h is still to be assessed.
- **Boundary boxes and leaving the domain.** For now, larvae that reach a boundary box or leave the domain count as lost.
- **Temperature-dependent mortality and development.** Temperature and degree-days are already stored in each trajectory, but mortality is constant.

## Changes

- **2026-12-23**: vertical reflection at the surface and the bottom (under vertical diffusion, clipping piled particles up at the limits; checked by `test_vertical_diffusion_stays_well_mixed`); a step onto land is retried without its diffusive part before being cancelled.
- **2026-12-09**: first version with Parcels 4.0.4: CROCO reader with psi nodes, release by box, vertical behaviour by stage with diel migration, edges, settlement after tracking, mortality as a weight, and connectivity matrices. Tested with a short run on the Gulf of California CROCO series (January 2020).

## License

GPL-3.0 (see [LICENSE](LICENSE)). Parcels is distributed under the MIT license.
