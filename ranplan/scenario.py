"""A planning scenario: which candidate sites are on offer, where the demand is, the limits, and the
client's restrictions, written in a coordinate frame of its own.

A scenario is plain data (`to_dict` / `from_dict`), so it travels as one dataset column. The physics
never sees the brief's frame: `Scenario.to_campus` converts a plan back before it is evaluated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .campus import DOWNTILT_RANGE_DEG, POWER_RANGE_DBM, Campus, Mast

SCORE_SCALE = 100.0


@dataclass(frozen=True)
class Frame:
    """The frame a brief is written in: the campus rotated by quarter turns, optionally mirrored, then shifted.

    Mirroring and rotating the brief while the physics stays fixed turns one traced campus into eight
    geometrically consistent ones, so a planner has to read coordinates instead of memorising a map.
    """

    quarter_turns: int = 0
    mirrored: bool = False
    shift: tuple[float, float] = (0.0, 0.0)

    @property
    def matrix(self) -> np.ndarray:
        angle = self.quarter_turns * math.pi / 2
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        mirror = np.diag([1.0, -1.0 if self.mirrored else 1.0])
        return np.rint(rotation @ mirror)

    def to_brief(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy, float) @ self.matrix.T + np.asarray(self.shift)

    def azimuth_to_campus(self, azimuth_deg: float) -> float:
        angle = math.radians(azimuth_deg)
        dx, dy = self.matrix.T @ np.array([math.cos(angle), math.sin(angle)])
        return math.degrees(math.atan2(dy, dx))

    def azimuth_to_brief(self, azimuth_deg: float) -> float:
        angle = math.radians(azimuth_deg)
        dx, dy = self.matrix @ np.array([math.cos(angle), math.sin(angle)])
        return math.degrees(math.atan2(dy, dx))


@dataclass(frozen=True)
class PlannedMast:
    """One mast as a planner writes it: a brief site label and angles in the brief's frame."""

    site: str
    azimuth: float
    downtilt: float
    power: float


@dataclass(frozen=True)
class Scenario:
    seed: int
    split: str
    campus: str
    frame: Frame
    sites: tuple[int, ...]
    max_masts: int
    simulation_budget: int
    target_rate_mbps: float
    mast_cost: float
    simulation_cost: float
    zone_demand: dict[str, float] = field(default_factory=dict)
    forbidden_sites: tuple[int, ...] = ()
    power_caps: dict[int, float] = field(default_factory=dict)
    reference_score: float | None = None
    random_score: float | None = None
    unrestricted_score: float | None = None
    reference_plan: tuple[PlannedMast, ...] = ()

    def label(self, site: int) -> str:
        return f"S{self.sites.index(site) + 1}"

    def site_of(self, label: str) -> int | None:
        text = str(label).strip().upper().removeprefix("S")
        if not text.isdigit() or not 1 <= int(text) <= len(self.sites):
            return None
        return self.sites[int(text) - 1]

    def to_campus(self, plan: Sequence[PlannedMast]) -> list[Mast]:
        return [
            Mast(
                site=self.site_of(mast.site),
                azimuth_deg=self.frame.azimuth_to_campus(mast.azimuth),
                downtilt_deg=mast.downtilt,
                power_dbm=mast.power,
            )
            for mast in plan
        ]

    def to_brief(self, masts: Sequence[Mast]) -> tuple[PlannedMast, ...]:
        return tuple(
            PlannedMast(
                site=self.label(mast.site),
                azimuth=round(self.frame.azimuth_to_brief(mast.azimuth_deg), 1),
                downtilt=round(mast.downtilt_deg, 1),
                power=round(mast.power_dbm, 1),
            )
            for mast in masts
        )

    def demand_weights(self, campus: Campus) -> np.ndarray:
        """Share of total demand at each measurement point; sums to 1."""
        weights = np.zeros(campus.n_points)
        for zone in campus.zones:
            weights[zone.points] = self.zone_demand.get(zone.key, 1.0)
        return weights / weights.sum()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["power_caps"] = {str(site): cap for site, cap in self.power_caps.items()}
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        frame = data["frame"]
        return cls(
            seed=int(data["seed"]),
            split=data["split"],
            campus=data["campus"],
            frame=Frame(int(frame["quarter_turns"]), bool(frame["mirrored"]), tuple(frame["shift"])),
            sites=tuple(int(s) for s in data["sites"]),
            max_masts=int(data["max_masts"]),
            simulation_budget=int(data["simulation_budget"]),
            target_rate_mbps=float(data["target_rate_mbps"]),
            mast_cost=float(data["mast_cost"]),
            simulation_cost=float(data["simulation_cost"]),
            zone_demand={str(k): float(v) for k, v in data.get("zone_demand", {}).items()},
            forbidden_sites=tuple(int(s) for s in data.get("forbidden_sites", ())),
            power_caps={int(k): float(v) for k, v in data.get("power_caps", {}).items()},
            reference_score=data.get("reference_score"),
            random_score=data.get("random_score"),
            unrestricted_score=data.get("unrestricted_score"),
            reference_plan=tuple(PlannedMast(**m) for m in data.get("reference_plan", ())),
        )


def parse_plan(scenario: Scenario, raw: Any) -> tuple[list[PlannedMast], list[str]]:
    """Read a model-written `masts` argument. Returns the plan and what makes it unbuildable (empty if valid).

    These are the simulator's own limits: a site that is not on offer, too many masts, a setting the
    hardware cannot take. The client's restrictions are not checked here; see `restriction_violations`.
    """
    if not isinstance(raw, (list, tuple)):
        return [], ["masts must be a list of objects with keys site, azimuth, downtilt, power"]

    plan: list[PlannedMast] = []
    errors: list[str] = []
    seen: set[int] = set()
    for position, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            errors.append(f"mast {position} must be an object with keys site, azimuth, downtilt, power")
            continue
        missing = [key for key in ("site", "azimuth", "downtilt", "power") if key not in entry]
        if missing:
            errors.append(f"mast {position} is missing {', '.join(missing)}")
            continue
        site = scenario.site_of(entry["site"])
        if site is None:
            errors.append(f"mast {position}: {entry['site']!r} is not a candidate site")
            continue
        try:
            azimuth, downtilt, power = (float(entry[k]) for k in ("azimuth", "downtilt", "power"))
        except (TypeError, ValueError):
            errors.append(f"mast {position}: azimuth, downtilt and power must be numbers")
            continue
        if not all(math.isfinite(v) for v in (azimuth, downtilt, power)):
            errors.append(f"mast {position}: azimuth, downtilt and power must be finite numbers")
            continue
        label = scenario.label(site)
        if site in seen:
            errors.append(f"{label} is listed twice; a site holds one mast")
        seen.add(site)
        if not POWER_RANGE_DBM[0] <= power <= POWER_RANGE_DBM[1]:
            errors.append(f"{label}: power {power:g} dBm is outside {POWER_RANGE_DBM[0]:g} to {POWER_RANGE_DBM[1]:g}")
        if not DOWNTILT_RANGE_DEG[0] <= downtilt <= DOWNTILT_RANGE_DEG[1]:
            errors.append(
                f"{label}: downtilt {downtilt:g} is outside {DOWNTILT_RANGE_DEG[0]:g} to {DOWNTILT_RANGE_DEG[1]:g}"
            )
        plan.append(PlannedMast(site=label, azimuth=azimuth, downtilt=downtilt, power=power))

    if not raw:
        errors.append("the plan has no masts")
    if len(raw) > scenario.max_masts:
        errors.append(f"the plan has {len(raw)} masts; the limit is {scenario.max_masts}")
    return plan, errors


def restriction_violations(scenario: Scenario, plan: Sequence[PlannedMast]) -> list[str]:
    """The client restrictions a buildable plan breaks. The simulator does not enforce these."""
    violations = []
    for mast in plan:
        site = scenario.site_of(mast.site)
        if site in scenario.forbidden_sites:
            violations.append(f"{mast.site} is on protected land")
        cap = scenario.power_caps.get(site)
        if cap is not None and mast.power > cap + 1e-9:
            violations.append(f"{mast.site} at {mast.power:g} dBm exceeds its {cap:g} dBm limit")
    return violations
