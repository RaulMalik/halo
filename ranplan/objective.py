"""What a plan is worth in a scenario: the share of demand it satisfies, less what it costs to build.

A user's demand counts as satisfied in proportion to their data rate, up to the scenario's target rate.
An unserved user contributes nothing, and a user drowned in interference contributes little, so one
number carries coverage, cell-edge quality and the cost of density.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .campus import Campus, LinkState, Mast
from .scenario import Scenario


@dataclass(frozen=True)
class Assessment:
    """`score` and `satisfaction` are fractions: 1.0 means every user at the target rate."""

    score: float
    satisfaction: float
    masts: int
    link: LinkState


class Objective:
    def __init__(self, campus: Campus, scenario: Scenario) -> None:
        self.campus = campus
        self.scenario = scenario
        self.weights = scenario.demand_weights(campus)

    def assess(self, masts: Sequence[Mast]) -> Assessment:
        link = self.campus.evaluate(masts)
        fulfilled = np.minimum(link.rate_mbps / self.scenario.target_rate_mbps, 1.0)
        satisfaction = float(self.weights @ fulfilled)
        return Assessment(
            score=satisfaction - self.scenario.mast_cost * len(masts),
            satisfaction=satisfaction,
            masts=len(masts),
            link=link,
        )

    def score(self, masts: Sequence[Mast]) -> float:
        return self.assess(masts).score
