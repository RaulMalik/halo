"""Ray-path database extracted from an AODT simulation.

Path geometry is independent of the antenna pattern, so one simulation run can
score any number of antenna configurations (see ranopt.network).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "site",
    "point",
    "gain",
    "departure_az",
    "departure_el",
    "length",
    "bounces",
)


@dataclass(frozen=True)
class PathDatabase:
    """Flat, column-oriented store of every traced path.

    Attributes are parallel arrays of length ``n_paths``; ``site`` and ``point``
    index into ``sites`` and ``points`` respectively.
    """

    site: np.ndarray
    point: np.ndarray
    gain: np.ndarray
    departure_az: np.ndarray
    departure_el: np.ndarray
    length: np.ndarray
    bounces: np.ndarray
    sites: pd.DataFrame
    points: pd.DataFrame

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def n_paths(self) -> int:
        return self.site.size

    def __len__(self) -> int:
        return self.n_paths

    @classmethod
    def from_parquet(cls, directory: str | Path) -> PathDatabase:
        directory = Path(directory)
        paths = pd.read_parquet(directory / "paths.parquet")
        sites = pd.read_parquet(directory / "sites.parquet")
        points = pd.read_parquet(directory / "points.parquet")
        return cls.from_frames(paths, sites, points)

    @classmethod
    def from_frames(cls, paths: pd.DataFrame, sites: pd.DataFrame, points: pd.DataFrame) -> PathDatabase:
        missing = set(REQUIRED_COLUMNS) - set(paths.columns)
        if missing:
            raise ValueError(f"paths frame is missing columns: {sorted(missing)}")

        sites = sites.sort_values("site").reset_index(drop=True)
        points = points.sort_values("point").reset_index(drop=True)

        site_index = {v: i for i, v in enumerate(sites["site"])}
        point_index = {v: i for i, v in enumerate(points["point"])}

        return cls(
            site=paths["site"].map(site_index).to_numpy(np.int32),
            point=paths["point"].map(point_index).to_numpy(np.int32),
            gain=paths["gain"].to_numpy(np.float64),
            departure_az=paths["departure_az"].to_numpy(np.float64),
            departure_el=paths["departure_el"].to_numpy(np.float64),
            length=paths["length"].to_numpy(np.float64),
            bounces=paths["bounces"].to_numpy(np.int16),
            sites=sites,
            points=points,
        )

    def to_parquet(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.as_frame().to_parquet(directory / "paths.parquet", index=False)
        self.sites.to_parquet(directory / "sites.parquet", index=False)
        self.points.to_parquet(directory / "points.parquet", index=False)

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "site": self.sites["site"].to_numpy()[self.site],
                "point": self.points["point"].to_numpy()[self.point],
                "gain": self.gain,
                "departure_az": self.departure_az,
                "departure_el": self.departure_el,
                "length": self.length,
                "bounces": self.bounces,
            }
        )

    def summary(self) -> pd.DataFrame:
        frame = pd.DataFrame({"site": self.site, "point": self.point, "gain": self.gain, "bounces": self.bounces})
        grouped = frame.groupby("site").agg(
            paths=("gain", "size"),
            points_reached=("point", "nunique"),
            best_gain_db=("gain", lambda g: 10 * np.log10(g.max())),
            mean_bounces=("bounces", "mean"),
        )
        grouped.index = self.sites["name"].to_numpy()[grouped.index]
        return grouped
