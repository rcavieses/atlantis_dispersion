"""Boxes of an ATLANTIS BGM file, and which box a point falls in.

Only the boxes are read (faces are not needed for dispersal). Coordinates in the
BGM are projected (metres) in the system declared by its ``projection`` line.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["Boxes", "read_boxes"]


@dataclass
class Boxes:
    projection: str
    botz: np.ndarray  # mean depth of each box, negative below the surface (0 = island)
    area: np.ndarray  # m2
    verts: list[np.ndarray]  # closed ring of vertices of each box, projected
    boundary: np.ndarray  # bool, boundary boxes (from the configuration)

    @property
    def n(self) -> int:
        return len(self.botz)

    @property
    def depth(self) -> np.ndarray:
        """Mean depth, positive down."""
        return -self.botz

    @property
    def island(self) -> np.ndarray:
        return self.botz >= 0

    @property
    def water(self) -> np.ndarray:
        """Boxes with water that are not boundary boxes."""
        return ~self.island & ~self.boundary

    def polygons(self):
        from shapely.geometry import Polygon

        return [Polygon(v) for v in self.verts]

    def project(self, lon, lat):
        from pyproj import Transformer

        tr = Transformer.from_crs("EPSG:4326", self.projection, always_xy=True)
        return tr.transform(np.asarray(lon), np.asarray(lat))

    def unproject(self, x, y):
        from pyproj import Transformer

        tr = Transformer.from_crs(self.projection, "EPSG:4326", always_xy=True)
        return tr.transform(np.asarray(x), np.asarray(y))

    def locate(self, lon, lat) -> np.ndarray:
        """Box of each point (longitude, latitude in degrees); -1 outside every box.

        A point on the edge between two boxes goes to the lower box id.
        """
        import shapely

        x, y = self.project(lon, lat)
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.full(x.shape, -1, dtype=np.int32)
        ok = np.isfinite(x) & np.isfinite(y)
        if not ok.any():
            return out
        tree = shapely.STRtree(self.polygons())
        pts = shapely.points(x[ok], y[ok])
        ipt, ibox = tree.query(pts, predicate="intersects")
        # keep the lowest box id per point
        order = np.lexsort((ibox, ipt))
        ipt, ibox = ipt[order], ibox[order]
        first = np.r_[True, ipt[1:] != ipt[:-1]]
        idx = np.flatnonzero(ok)
        out[idx[ipt[first]]] = ibox[first]
        return out


def read_boxes(path: str | Path, boundary_boxes=()) -> Boxes:
    """Read the boxes of a BGM file."""
    header: dict[str, str] = {}
    attrs: dict[int, dict[str, str]] = {}
    verts: dict[int, list[list[float]]] = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        key, rest = parts[0], (parts[1].strip() if len(parts) > 1 else "")
        if key.startswith("box") and "." in key:
            num, attr = key[3:].split(".", 1)
            i = int(num)
            if attr == "vert":
                verts.setdefault(i, []).append([float(v) for v in rest.split()])
            else:
                attrs.setdefault(i, {})[attr] = rest
        elif not key.startswith("face") and key != "bnd_vert":
            header[key] = rest
    nbox = int(header["nbox"])
    if sorted(attrs) != list(range(nbox)):
        raise ValueError(f"expected boxes 0..{nbox - 1} in {path}")
    boundary = np.zeros(nbox, dtype=bool)
    for b in boundary_boxes:
        if not 0 <= b < nbox:
            raise ValueError(f"boundary box {b} is not in 0..{nbox - 1}")
        boundary[b] = True
    return Boxes(
        projection=header["projection"],
        botz=np.array([float(attrs[i]["botz"]) for i in range(nbox)]),
        area=np.array([float(attrs[i]["area"]) for i in range(nbox)]),
        verts=[np.array(verts[i]) for i in range(nbox)],
        boundary=boundary,
    )
