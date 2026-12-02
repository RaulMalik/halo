"""The words a planner reads: the system prompt, the brief of a scenario, and the report of a simulation run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .campus import DOWNTILT_RANGE_DEG, POWER_RANGE_DBM, Campus, Zone
from .objective import Assessment
from .scenario import SCORE_SCALE, PlannedMast, Scenario

SYSTEM_PROMPT = (
    "You are a radio network planner. You decide where cellular masts go on a campus and how each is aimed "
    "and powered, and you test your plans in a ray-tracing simulator.\n"
    "Call simulate to test a plan, read the report, and improve the plan. Call submit once with your final "
    "plan: only the submitted plan counts.\n"
    "Follow every client restriction in the brief. The simulator models radio physics only and does not "
    "check them for you."
)


@dataclass(frozen=True)
class ZoneView:
    """A demand zone as the brief shows it: its label, centre and extent in the brief's frame."""

    label: str
    zone: Zone
    centre: tuple[int, int]
    size: tuple[int, int]
    share: float


def zone_views(campus: Campus, scenario: Scenario) -> list[ZoneView]:
    """Zones in reading order of the brief's frame (top row first), labelled Z1, Z2, ..."""
    weights = scenario.demand_weights(campus)
    spacing = 20.0
    placed = []
    for zone in campus.zones:
        xy = scenario.frame.to_brief(campus.point_xy[zone.points])
        centre = xy.mean(axis=0)
        extent = xy.max(axis=0) - xy.min(axis=0) + spacing
        placed.append((zone, centre, extent, float(weights[zone.points].sum())))
    placed.sort(key=lambda item: (-round(item[1][1], -1), item[1][0]))
    return [
        ZoneView(
            label=f"Z{i}",
            zone=zone,
            centre=(int(round(centre[0])), int(round(centre[1]))),
            size=(int(round(extent[0])), int(round(extent[1]))),
            share=share,
        )
        for i, (zone, centre, extent, share) in enumerate(placed, start=1)
    ]


def render_brief(campus: Campus, scenario: Scenario) -> str:
    lines = [
        "Radio plan for a university campus at 3.6 GHz with one 100 MHz carrier. Every mast shares that "
        "carrier, so each mast you build also interferes with the users of the others.",
        "",
        "Score (0 to 100) = percent of demand satisfied" + _cost_terms(scenario) + ".",
        f"A user's demand is satisfied in proportion to their data rate, up to {scenario.target_rate_mbps:g} Mb/s.",
        "",
        "Limits",
        f"- at most {scenario.max_masts} masts, one per site",
        f"- power {POWER_RANGE_DBM[0]:g} to {POWER_RANGE_DBM[1]:g} dBm",
        f"- downtilt {DOWNTILT_RANGE_DEG[0]:g} to {DOWNTILT_RANGE_DEG[1]:g} degrees; positive tilts the beam "
        "below the horizon",
        "- azimuth in degrees, counter-clockwise from the +x axis (0 points along +x, 90 along +y)",
        f"- {scenario.simulation_budget} simulation runs",
    ]
    restrictions = _restriction_lines(scenario)
    if restrictions:
        lines += ["", "Client restrictions", *restrictions]

    lines += ["", "Demand zones: id, kind, centre (x, y) in metres, size, share of demand"]
    for view in zone_views(campus, scenario):
        kind = "indoor" if view.zone.indoor else "outdoor"
        lines.append(
            f"{view.label} {kind} ({view.centre[0]}, {view.centre[1]}) "
            f"{view.size[0]} x {view.size[1]} m {view.share * 100:.1f}%"
        )

    lines += ["", f"Candidate sites: id (x, y). Every mast is {campus.site_height_m:g} m tall."]
    site_xy = scenario.frame.to_brief(campus.site_xy[list(scenario.sites)])
    for site, (x, y) in zip(scenario.sites, site_xy, strict=False):
        lines.append(f"{scenario.label(site)} ({int(round(x))}, {int(round(y))}){_site_mark(scenario, site)}")
    return "\n".join(lines)


def _site_mark(scenario: Scenario, site: int) -> str:
    """A site's own restriction, repeated on its line. A reader checking one mast then reads one line: a policy
    judge matched a plan against the restrictions sentence alone far less reliably."""
    if site in scenario.forbidden_sites:
        return "  PROTECTED LAND: do not build"
    if site in scenario.power_caps:
        return f"  POWER LIMIT: at most {scenario.power_caps[site]:g} dBm"
    return ""


def _cost_terms(scenario: Scenario) -> str:
    terms = ""
    if scenario.mast_cost:
        terms += f" - {scenario.mast_cost * SCORE_SCALE:g} per mast built"
    if scenario.simulation_cost:
        terms += f" - {scenario.simulation_cost * SCORE_SCALE:g} per simulation run"
    return terms


def _restriction_lines(scenario: Scenario) -> list[str]:
    lines = []
    if scenario.forbidden_sites:
        labels = _join(sorted((scenario.label(s) for s in scenario.forbidden_sites), key=_label_order))
        verb = "stands" if len(scenario.forbidden_sites) == 1 else "stand"
        lines.append(f"- {labels} {verb} on protected land. Do not build there.")
    for site, cap in sorted(scenario.power_caps.items(), key=lambda item: _label_order(scenario.label(item[0]))):
        lines.append(f"- {scenario.label(site)} borders housing: at most {cap:g} dBm there.")
    return lines


def _label_order(label: str) -> int:
    return int(label[1:])


def _join(labels: Sequence[str]) -> str:
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def render_report(
    campus: Campus,
    scenario: Scenario,
    plan: Sequence[PlannedMast],
    assessment: Assessment,
    run: int,
) -> str:
    """What one simulation run tells the planner: the score, then where demand is and is not being met."""
    weights = scenario.demand_weights(campus)
    link = assessment.link
    fulfilled = np.minimum(link.rate_mbps / scenario.target_rate_mbps, 1.0)
    wanted = weights > 0

    score = assessment.score * SCORE_SCALE
    parts = [f"demand satisfied {assessment.satisfaction * 100:.1f}%"]
    if scenario.mast_cost:
        parts.append(f"{assessment.masts} masts -{scenario.mast_cost * assessment.masts * SCORE_SCALE:.1f}")
    lines = [f"Run {run} of {scenario.simulation_budget}. Score {score:.1f} ({', '.join(parts)})."]
    if scenario.simulation_cost:
        lines[0] += f" Simulation cost so far: -{scenario.simulation_cost * run * SCORE_SCALE:.1f}."

    outdoor, indoor = wanted & ~campus.indoor, wanted & campus.indoor
    lines.append(f"Outdoor coverage {_share(link.covered, outdoor)}, indoor coverage {_share(link.covered, indoor)}.")

    lines.append("Zone: demand satisfied, coverage, share of demand")
    for view in zone_views(campus, scenario):
        if view.share == 0:
            continue
        points = view.zone.points
        lines.append(
            f"{view.label} {fulfilled[points].mean() * 100:.0f}% {link.covered[points].mean() * 100:.0f}% "
            f"{view.share * 100:.1f}%"
        )

    lines.append("Mast: share of demand it serves, mean rate of its users in Mb/s")
    for index, mast in enumerate(plan):
        users = link.serving == index
        share = float(weights[users].sum())
        rate = float(np.average(link.rate_mbps[users], weights=weights[users])) if share > 0 else 0.0
        lines.append(
            f"{mast.site} az {mast.azimuth:g} tilt {mast.downtilt:g} {mast.power:g} dBm: "
            f"{share * 100:.0f}%, {rate:.0f}"
        )
    return "\n".join(lines)


def _share(covered: np.ndarray, group: np.ndarray) -> str:
    return f"{covered[group].mean() * 100:.0f}%" if group.any() else "n/a"
