"""YAML configuration of a dispersal experiment.

Everything specific to a region (paths, boxes, species) lives in the YAML file;
the code only knows the structure below. See ``examples/ejemplo.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

__all__ = ["Stage", "Group", "Physics", "Config", "load_config"]


@dataclass
class Stage:
    """One ontogenetic stage: preferred depth range by day and by night."""

    until_age_days: float
    day_depth: tuple[float, float]
    night_depth: tuple[float, float]
    swim_speed: float = 0.0  # m/s, maximum vertical swimming speed towards the preferred range

    def __post_init__(self):
        self.day_depth = _range(self.day_depth, "day_depth")
        self.night_depth = _range(self.night_depth, "night_depth")
        if self.swim_speed < 0:
            raise ValueError("swim_speed must be >= 0")


@dataclass
class Group:
    """A functional group (or species) and its larval traits."""

    name: str
    spawning_months: list[int]
    release_every_days: float
    release_depth: tuple[float, float]
    max_age_days: float  # larvae still unsettled at this age die
    min_age_days: float = 0.0  # competency starts at this age ...
    min_degree_days: float | None = None  # ... or (if given) at this many degree-days
    degree_days_base: float = 0.0  # temperature subtracted when accumulating degree-days
    mortality_per_day: float = 0.0  # constant instantaneous mortality, applied as a weight
    spawning_boxes: list[int] | None = None  # None: every water box that is not boundary
    spawning_box_depth: tuple[float, float] | None = None  # mean box depth range for spawning
    settlement_boxes: list[int] | None = None  # None: every water box that is not boundary
    settlement_box_depth: tuple[float, float] | None = None  # mean box depth range for settlement
    stages: list[Stage] = field(default_factory=list)  # empty: passive larvae

    def __post_init__(self):
        if not self.name.isidentifier():
            raise ValueError(f"group name {self.name!r} must be a valid identifier (letters, digits, _)")
        if not self.spawning_months or any(m < 1 or m > 12 for m in self.spawning_months):
            raise ValueError(f"{self.name}: spawning_months must be months 1..12")
        self.release_depth = _range(self.release_depth, "release_depth")
        if self.spawning_box_depth is not None:
            self.spawning_box_depth = _range(self.spawning_box_depth, "spawning_box_depth")
        if self.settlement_box_depth is not None:
            self.settlement_box_depth = _range(self.settlement_box_depth, "settlement_box_depth")
        if self.max_age_days <= 0 or self.min_age_days < 0 or self.min_age_days > self.max_age_days:
            raise ValueError(f"{self.name}: need 0 <= min_age_days <= max_age_days and max_age_days > 0")
        if self.release_every_days <= 0:
            raise ValueError(f"{self.name}: release_every_days must be > 0")
        self.stages = [s if isinstance(s, Stage) else Stage(**s) for s in self.stages]
        ages = [s.until_age_days for s in self.stages]
        if ages != sorted(ages):
            raise ValueError(f"{self.name}: stages must be ordered by until_age_days")


@dataclass
class Physics:
    dt_minutes: float = 30.0
    output_hours: float = 12.0
    kh: float = 1.0  # horizontal diffusivity for the random walk, m2/s
    kz: float = 0.0  # vertical diffusivity for the random walk, m2/s
    surface_margin: float = 0.5  # closest a particle gets to the surface, m
    bottom_margin: float = 1.0  # closest a particle gets to the bottom, m


@dataclass
class Config:
    hydro_files: str  # glob of CROCO output files, e.g. .../croco_avg_Y*.nc
    grid_file: Path
    bgm: Path
    output: Path
    years: list[int]
    groups: list[Group]
    time_origin: str = "2000-01-01"
    boundary_boxes: list[int] = field(default_factory=list)
    particles_per_box: int = 50
    seed: int = 0
    physics: Physics = field(default_factory=Physics)

    def group(self, name: str) -> Group:
        for g in self.groups:
            if g.name == name:
                return g
        raise KeyError(f"no group named {name!r}; groups: {[g.name for g in self.groups]}")


def _range(value, name):
    lo, hi = (float(v) for v in value)
    if lo < 0 or hi < lo:
        raise ValueError(f"{name} must be [min, max] with 0 <= min <= max, got {value}")
    return (lo, hi)


def load_config(path: str | Path) -> Config:
    """Read a YAML configuration file."""
    raw = yaml.safe_load(Path(path).read_text())
    hydro = raw["hydro"]
    bgm = raw["bgm"]
    release = raw.get("release", {})
    groups = [Group(**g) for g in raw["groups"]]
    names = [g.name for g in groups]
    if len(set(names)) != len(names):
        raise ValueError(f"group names must be unique: {names}")
    return Config(
        hydro_files=str(hydro["files"]),
        grid_file=Path(hydro["grid"]),
        time_origin=str(hydro.get("time_origin", "2000-01-01")),
        bgm=Path(bgm["path"]),
        boundary_boxes=list(bgm.get("boundary_boxes", [])),
        output=Path(raw["output"]),
        years=list(raw["years"]),
        particles_per_box=int(release.get("particles_per_box", 50)),
        seed=int(release.get("seed", 0)),
        physics=Physics(**raw.get("physics", {})),
        groups=groups,
    )
