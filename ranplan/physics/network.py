"""Link budget and network-level metrics over a ray-path database.

Path powers are summed incoherently: coherent summation would need per-path
phase and would tie results to sub-wavelength geometry, which is meaningless
at planning scale.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .antenna import PanelPattern
from .pathdb import PathDatabase

THERMAL_NOISE_DBM_PER_HZ = -174.0


@dataclass(frozen=True)
class RadioConfig:
    bandwidth_hz: float = 100e6
    noise_figure_db: float = 7.0
    rsrp_threshold_dbm: float = -100.0
    max_spectral_efficiency: float = 7.4064
    min_sinr_db: float = -6.0

    @property
    def noise_dbm(self) -> float:
        return THERMAL_NOISE_DBM_PER_HZ + 10.0 * np.log10(self.bandwidth_hz) + self.noise_figure_db


@dataclass(frozen=True)
class Deployment:
    """A candidate network: which sites are on, and how each is pointed."""

    active: np.ndarray
    azimuth_deg: np.ndarray
    downtilt_deg: np.ndarray
    tx_power_dbm: np.ndarray

    @classmethod
    def uniform(
        cls,
        n_sites: int,
        active: np.ndarray | None = None,
        azimuth_deg: float = 0.0,
        downtilt_deg: float = 0.0,
        tx_power_dbm: float = 43.0,
    ) -> Deployment:
        mask = np.ones(n_sites, bool) if active is None else np.asarray(active, bool)
        return cls(
            active=mask,
            azimuth_deg=np.full(n_sites, azimuth_deg, float),
            downtilt_deg=np.full(n_sites, downtilt_deg, float),
            tx_power_dbm=np.full(n_sites, tx_power_dbm, float),
        )

    @property
    def n_active(self) -> int:
        return int(self.active.sum())

    def with_active(self, active: np.ndarray) -> Deployment:
        return replace(self, active=np.asarray(active, bool))


@dataclass(frozen=True)
class Metrics:
    rsrp_dbm: np.ndarray
    sinr_db: np.ndarray
    spectral_efficiency: np.ndarray
    serving_site: np.ndarray
    coverage: float
    coverage_outdoor: float
    coverage_indoor: float
    mean_rsrp_dbm: float
    edge_rsrp_dbm: float
    mean_throughput_mbps: float
    edge_throughput_mbps: float
    sites_used: int

    def as_row(self) -> dict[str, float]:
        return {
            "sites_used": self.sites_used,
            "coverage": self.coverage,
            "coverage_outdoor": self.coverage_outdoor,
            "coverage_indoor": self.coverage_indoor,
            "mean_rsrp_dbm": self.mean_rsrp_dbm,
            "edge_rsrp_dbm": self.edge_rsrp_dbm,
            "mean_throughput_mbps": self.mean_throughput_mbps,
            "edge_throughput_mbps": self.edge_throughput_mbps,
        }


class NetworkEvaluator:
    """Turns a `Deployment` into coverage and throughput statistics."""

    def __init__(
        self,
        db: PathDatabase,
        pattern: PanelPattern | None = None,
        radio: RadioConfig | None = None,
    ) -> None:
        self.db = db
        self.pattern = pattern or PanelPattern()
        self.radio = radio or RadioConfig()
        self._flat = db.point * db.n_sites + db.site
        self._cells = db.n_points * db.n_sites
        indoor = db.points["indoor"].to_numpy(bool) if "indoor" in db.points else None
        self._indoor = indoor if indoor is not None else np.zeros(db.n_points, bool)
        self._outdoor = ~self._indoor

    def received_power_dbm(self, deployment: Deployment) -> np.ndarray:
        """(n_points, n_sites) received power; -inf where a site is unreachable."""
        gain_db = self.pattern.gain_db(
            self.db.departure_az,
            self.db.departure_el,
            boresight_az=deployment.azimuth_deg[self.db.site],
            downtilt=deployment.downtilt_deg[self.db.site],
        )
        weighted = self.db.gain * 10.0 ** (gain_db / 10.0)

        totals = np.zeros(self._cells)
        np.add.at(totals, self._flat, weighted)
        totals = totals.reshape(self.db.n_points, self.db.n_sites)

        with np.errstate(divide="ignore"):
            power = 10.0 * np.log10(totals) + deployment.tx_power_dbm[None, :]
        power[:, ~deployment.active] = -np.inf
        return power

    def evaluate(self, deployment: Deployment) -> Metrics:
        power = self.received_power_dbm(deployment)
        if deployment.n_active == 0:
            return self._empty_metrics()

        serving = np.argmax(power, axis=1)
        rsrp = power[np.arange(power.shape[0]), serving]

        linear = np.where(np.isfinite(power), 10.0 ** (power / 10.0), 0.0)
        serving_linear = linear[np.arange(linear.shape[0]), serving]
        interference = linear.sum(axis=1) - serving_linear
        noise = 10.0 ** (self.radio.noise_dbm / 10.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            sinr_db = 10.0 * np.log10(serving_linear / (interference + noise))
        sinr_db = np.nan_to_num(sinr_db, neginf=-np.inf)

        covered = np.isfinite(rsrp) & (rsrp >= self.radio.rsrp_threshold_dbm)
        usable = covered & (sinr_db >= self.radio.min_sinr_db)

        efficiency = np.zeros_like(sinr_db)
        efficiency[usable] = np.minimum(
            np.log2(1.0 + 10.0 ** (sinr_db[usable] / 10.0)),
            self.radio.max_spectral_efficiency,
        )
        throughput_mbps = efficiency * self.radio.bandwidth_hz / 1e6

        # cell-edge convention: percentiles over served users only
        served = throughput_mbps[covered] if covered.any() else np.zeros(1)

        return Metrics(
            rsrp_dbm=rsrp,
            sinr_db=sinr_db,
            spectral_efficiency=efficiency,
            serving_site=np.where(covered, serving, -1),
            coverage=float(covered.mean()),
            coverage_outdoor=self._group_coverage(covered, self._outdoor),
            coverage_indoor=self._group_coverage(covered, self._indoor),
            mean_rsrp_dbm=float(rsrp[covered].mean()) if covered.any() else -np.inf,
            edge_rsrp_dbm=float(np.percentile(rsrp[covered], 5)) if covered.any() else -np.inf,
            mean_throughput_mbps=float(served.mean()),
            edge_throughput_mbps=float(np.percentile(served, 5)),
            sites_used=deployment.n_active,
        )

    def _group_coverage(self, covered: np.ndarray, group: np.ndarray) -> float:
        return float(covered[group].mean()) if group.any() else float("nan")

    def _empty_metrics(self) -> Metrics:
        n = self.db.n_points
        return Metrics(
            rsrp_dbm=np.full(n, -np.inf),
            sinr_db=np.full(n, -np.inf),
            spectral_efficiency=np.zeros(n),
            serving_site=np.full(n, -1),
            coverage=0.0,
            coverage_outdoor=0.0,
            coverage_indoor=0.0,
            mean_rsrp_dbm=-np.inf,
            edge_rsrp_dbm=-np.inf,
            mean_throughput_mbps=0.0,
            edge_throughput_mbps=0.0,
            sites_used=0,
        )


@dataclass(frozen=True)
class Objective:
    """Scalarised planning goal; deployments below the coverage obligation
    rank under every feasible one."""

    coverage_weight: float = 1.0
    edge_throughput_weight: float = 0.25
    mean_throughput_weight: float = 0.05
    site_penalty: float = 0.0
    reference_throughput_mbps: float = 400.0
    min_coverage: float = 0.0
    outdoor_obligation: bool = True
    indoor_weight: float = 0.0

    def __call__(self, metrics: Metrics) -> float:
        obligation = metrics.coverage_outdoor if self.outdoor_obligation else metrics.coverage
        if obligation < self.min_coverage:
            return obligation - 1.0 - self.site_penalty * metrics.sites_used

        edge = metrics.edge_throughput_mbps / self.reference_throughput_mbps
        mean = metrics.mean_throughput_mbps / self.reference_throughput_mbps
        indoor = metrics.coverage_indoor if np.isfinite(metrics.coverage_indoor) else 0.0
        return (
            self.coverage_weight * metrics.coverage
            + self.indoor_weight * indoor
            + self.edge_throughput_weight * edge
            + self.mean_throughput_weight * mean
            - self.site_penalty * metrics.sites_used
        )
