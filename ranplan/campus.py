"""A traced campus: ray paths indexed per mast, plus the demand zones built on its measurement grid.

The ray paths are read from `data/<campus>/` in the repository (or `$RANPLAN_DATA`), and fetched from my
Hugging Face dataset when they are not on disk.

`Campus.evaluate` computes the same link budget as `ranplan.physics.NetworkEvaluator` (the
implementation validated against the ray tracer) but touches only the paths of the masts that
are switched on, which makes one evaluation cost well under a millisecond per mast.
`tests/test_campus.py` checks the two implementations agree.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download

from .physics import PanelPattern, PathDatabase, RadioConfig

DATA_ENV = "RANPLAN_DATA"
RAY_PATH_REPO = "zerocopyeng/ballerup-campus-raypaths"
DEFAULT_CAMPUS = "ballerup-free"

POWER_RANGE_DBM = (30.0, 46.0)
DOWNTILT_RANGE_DEG = (-5.0, 25.0)


@dataclass(frozen=True)
class Mast:
    """One built mast in the campus's own frame: site index, pointing and power."""

    site: int
    azimuth_deg: float
    downtilt_deg: float
    power_dbm: float


@dataclass(frozen=True)
class LinkState:
    """Per-point radio outcome of a set of masts. `serving` indexes the mast list, -1 if unserved."""

    rsrp_dbm: np.ndarray
    sinr_db: np.ndarray
    rate_mbps: np.ndarray
    serving: np.ndarray
    covered: np.ndarray


@dataclass(frozen=True)
class Zone:
    """A named block of measurement points. `points` indexes the campus measurement grid."""

    key: str
    indoor: bool
    points: np.ndarray


class Campus:
    def __init__(
        self,
        db: PathDatabase,
        pattern: PanelPattern | None = None,
        radio: RadioConfig | None = None,
    ) -> None:
        self.pattern = pattern or PanelPattern()
        self.radio = radio or RadioConfig()
        self.n_sites = db.n_sites
        self.n_points = db.n_points
        self.site_xy = db.sites[["x", "y"]].to_numpy(float).round(1)
        self.site_height_m = float(db.sites["z"].iloc[0])
        self.point_xy = db.points[["x", "y"]].to_numpy(float).round(1)
        self.indoor = db.points["indoor"].to_numpy(bool)

        order = np.argsort(db.site, kind="stable")
        self._point = db.point[order]
        self._gain = db.gain[order]
        self._az = db.departure_az[order]
        self._el = db.departure_el[order]
        counts = np.bincount(db.site, minlength=db.n_sites)
        self._bounds = np.concatenate([[0], np.cumsum(counts)])
        self._noise_mw = 10.0 ** (self.radio.noise_dbm / 10.0)
        self.zones = _build_zones(self.point_xy, self.indoor)

    def mast_power_mw(self, mast: Mast) -> np.ndarray:
        """Received power at every measurement point from one mast, in milliwatts."""
        lo, hi = self._bounds[mast.site], self._bounds[mast.site + 1]
        pattern_db = self.pattern.gain_db(
            self._az[lo:hi],
            self._el[lo:hi],
            boresight_az=mast.azimuth_deg,
            downtilt=mast.downtilt_deg,
        )
        weighted = self._gain[lo:hi] * 10.0 ** ((pattern_db + mast.power_dbm) / 10.0)
        return np.bincount(self._point[lo:hi], weights=weighted, minlength=self.n_points)

    def evaluate(self, masts: Sequence[Mast]) -> LinkState:
        n = self.n_points
        if not masts:
            return LinkState(
                rsrp_dbm=np.full(n, -np.inf),
                sinr_db=np.full(n, -np.inf),
                rate_mbps=np.zeros(n),
                serving=np.full(n, -1),
                covered=np.zeros(n, bool),
            )
        power = np.stack([self.mast_power_mw(m) for m in masts], axis=1)
        serving = np.argmax(power, axis=1)
        signal = power[np.arange(n), serving]
        interference = power.sum(axis=1) - signal

        with np.errstate(divide="ignore"):
            rsrp = 10.0 * np.log10(signal)
            sinr = 10.0 * np.log10(signal / (interference + self._noise_mw))
        covered = rsrp >= self.radio.rsrp_threshold_dbm
        usable = covered & (sinr >= self.radio.min_sinr_db)

        efficiency = np.zeros(n)
        efficiency[usable] = np.minimum(
            np.log2(1.0 + 10.0 ** (sinr[usable] / 10.0)), self.radio.max_spectral_efficiency
        )
        return LinkState(
            rsrp_dbm=rsrp,
            sinr_db=sinr,
            rate_mbps=efficiency * self.radio.bandwidth_hz / 1e6,
            serving=np.where(covered, serving, -1),
            covered=covered,
        )


def _build_zones(point_xy: np.ndarray, indoor: np.ndarray) -> tuple[Zone, ...]:
    """Split the grid into indoor wings and outdoor strips by position along the building.

    The building runs along x. Indoor points are cut into three wings, each halved by depth;
    outdoor points fall on one of the two long sides (three segments each) or at one of the ends.
    """
    x, y = point_xy[:, 0], point_xy[:, 1]
    in_x, in_y = x[indoor], y[indoor]
    x_cuts = np.quantile(in_x, [1 / 3, 2 / 3])
    y_mid = float(np.median(in_y))
    x_lo, x_hi = in_x.min(), in_x.max()
    y_lo, y_hi = in_y.min(), in_y.max()

    segment = np.digitize(x, x_cuts)
    keys = np.empty(len(x), dtype=object)
    for i in range(len(x)):
        if indoor[i]:
            keys[i] = f"in-{segment[i]}-{'hi' if y[i] > y_mid else 'lo'}"
        elif y[i] > y_hi:
            keys[i] = f"out-hi-{segment[i]}"
        elif y[i] < y_lo:
            keys[i] = f"out-lo-{segment[i]}"
        elif x[i] < (x_lo + x_hi) / 2:
            keys[i] = "out-end-0"
        else:
            keys[i] = "out-end-1"
    return tuple(
        Zone(key=key, indoor=key.startswith("in-"), points=np.flatnonzero(keys == key)) for key in sorted(set(keys))
    )


def data_root() -> Path:
    override = os.environ.get(DATA_ENV)
    return Path(override) if override else Path(__file__).resolve().parent.parent / "data"


def campus_folder(name: str = DEFAULT_CAMPUS) -> Path:
    """The folder of a campus's ray paths: the local data folder's, or else the Hugging Face dataset's copy."""
    directory = data_root() / name
    if not (directory / "paths.parquet").exists():
        directory = Path(snapshot_download(RAY_PATH_REPO, repo_type="dataset", allow_patterns=f"{name}/*")) / name
    if not (directory / "paths.parquet").exists():
        raise FileNotFoundError(
            f"no ray-path dataset for campus {name!r} under {data_root()} or in {RAY_PATH_REPO}; "
            f"set {DATA_ENV} to the folder that holds '{name}/'"
        )
    return directory


@lru_cache(maxsize=4)
def load_campus(name: str = DEFAULT_CAMPUS) -> Campus:
    directory = campus_folder(name)
    return Campus(PathDatabase.from_parquet(directory))
