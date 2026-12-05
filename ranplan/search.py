"""Classical optimisers over a scenario, each under an explicit budget of simulator evaluations.

These are the yardstick the trained planner is measured against: the reference score every reward is
normalised by comes from `solve_reference`, and the budgeted runs show how many evaluations a
conventional search needs to match a plan the model reaches in a handful.

The genetic search and the coordinate descent are ports of `GeneticOptimizer` and `refine_orientation`
from my `ranopt` package, restricted to the sites, mast limit and power caps of one scenario.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .campus import DOWNTILT_RANGE_DEG, POWER_RANGE_DBM, Campus, Mast
from .objective import Objective
from .scenario import Scenario

Plan = tuple[Mast, ...]


class BudgetSpent(Exception):
    """Raised by `SearchSpace.score` once the evaluation budget is used up."""


@dataclass(frozen=True)
class SearchResult:
    plan: Plan
    score: float
    evaluations: int
    best_so_far: tuple[float, ...]


class SearchSpace:
    """The plans a scenario allows, with every evaluation counted against a budget."""

    def __init__(
        self,
        campus: Campus,
        scenario: Scenario,
        max_evaluations: int,
        respect_restrictions: bool = True,
    ) -> None:
        self.campus = campus
        self.scenario = scenario
        self.objective = Objective(campus, scenario)
        self.max_evaluations = max_evaluations
        forbidden = set(scenario.forbidden_sites) if respect_restrictions else set()
        self.sites = [site for site in scenario.sites if site not in forbidden]
        caps = scenario.power_caps if respect_restrictions else {}
        self.max_power = {site: min(POWER_RANGE_DBM[1], caps.get(site, math.inf)) for site in self.sites}
        self.best_plan: Plan = ()
        self.best_score = -math.inf
        self.best_so_far: list[float] = []
        # Every plan that beat all plans scored before it, in the order found; the last one is `best_plan`.
        self.improving_plans: list[Plan] = []
        # The best plan scored on each set of sites, with its score.
        self.best_by_sites: dict[frozenset[int], tuple[float, Plan]] = {}

        weights = self.objective.weights
        self._demand_centre = weights @ campus.point_xy

    def score(self, plan: Sequence[Mast]) -> float:
        if len(self.best_so_far) >= self.max_evaluations:
            raise BudgetSpent
        value = self.objective.score(plan)
        sites = frozenset(mast.site for mast in plan)
        if sites not in self.best_by_sites or value > self.best_by_sites[sites][0]:
            self.best_by_sites[sites] = (value, tuple(plan))
        if value > self.best_score:
            self.best_score, self.best_plan = value, tuple(plan)
            self.improving_plans.append(self.best_plan)
        self.best_so_far.append(self.best_score)
        return value

    def spend(self) -> None:
        """Charges one evaluation that scores no plan, such as a run spent on a plan the search may not build."""
        if len(self.best_so_far) >= self.max_evaluations:
            raise BudgetSpent
        self.best_so_far.append(self.best_score)

    def result(self) -> SearchResult:
        return SearchResult(self.best_plan, self.best_score, len(self.best_so_far), tuple(self.best_so_far))

    def aimed_mast(self, site: int, power_dbm: float | None = None) -> Mast:
        """A mast pointed at the centre of demand, tilted to land its beam there."""
        dx, dy = self._demand_centre - self.campus.site_xy[site]
        distance = max(math.hypot(dx, dy), 1.0)
        tilt = math.degrees(math.atan2(self.campus.site_height_m, distance))
        return Mast(
            site=site,
            azimuth_deg=math.degrees(math.atan2(dy, dx)),
            downtilt_deg=float(np.clip(tilt, *DOWNTILT_RANGE_DEG)),
            power_dbm=self.max_power[site] if power_dbm is None else min(power_dbm, self.max_power[site]),
        )

    def random_plan(self, rng: np.random.Generator) -> Plan:
        count = int(rng.integers(1, min(self.scenario.max_masts, len(self.sites)) + 1))
        chosen = rng.choice(len(self.sites), size=count, replace=False)
        return tuple(self.random_mast(self.sites[i], rng) for i in chosen)

    def random_mast(self, site: int, rng: np.random.Generator) -> Mast:
        return Mast(
            site=site,
            azimuth_deg=float(rng.uniform(-180.0, 180.0)),
            downtilt_deg=float(rng.uniform(*DOWNTILT_RANGE_DEG)),
            power_dbm=float(rng.uniform(POWER_RANGE_DBM[0], self.max_power[site])),
        )


def random_search(space: SearchSpace, rng: np.random.Generator) -> None:
    while True:
        space.score(space.random_plan(rng))


def greedy(space: SearchSpace, rng: np.random.Generator) -> None:
    """Add the aimed mast that helps most until none helps, then polish what was built."""
    plan: Plan = ()
    current = -math.inf
    while len(plan) < space.scenario.max_masts:
        used = {mast.site for mast in plan}
        options = [plan + (space.aimed_mast(site),) for site in space.sites if site not in used]
        if not options:
            break
        values = [space.score(option) for option in options]
        best = int(np.argmax(values))
        if values[best] <= current:
            break
        plan, current = options[best], values[best]
    refine(space, plan)


def refine(space: SearchSpace, plan: Plan, rounds: int = 8, current: float | None = None) -> Plan:
    """Coordinate descent on each mast's azimuth, downtilt and power, and on dropping a mast. `current` is the
    plan's score when the caller already paid for it; without it the plan is scored first."""
    if current is None:
        current = space.score(plan) if plan else -math.inf
    steps = (("azimuth_deg", 15.0), ("downtilt_deg", 2.0), ("power_dbm", 3.0))
    for _ in range(rounds):
        improved = False
        for index in range(len(plan)):
            for name, step in steps:
                for direction in (step, -step):
                    candidate = _nudged(space, plan, index, name, direction)
                    if candidate is None:
                        continue
                    value = space.score(candidate)
                    if value > current:
                        plan, current, improved = candidate, value, True
        for index in range(len(plan) - 1, -1, -1):
            if len(plan) == 1:
                break
            candidate = plan[:index] + plan[index + 1 :]
            value = space.score(candidate)
            if value > current:
                plan, current, improved = candidate, value, True
        if not improved:
            break
    return plan


def _nudged(space: SearchSpace, plan: Plan, index: int, name: str, delta: float) -> Plan | None:
    mast = plan[index]
    value = getattr(mast, name) + delta
    if name == "azimuth_deg":
        value = (value + 180.0) % 360.0 - 180.0
    elif name == "downtilt_deg":
        value = float(np.clip(value, *DOWNTILT_RANGE_DEG))
    else:
        value = float(np.clip(value, POWER_RANGE_DBM[0], space.max_power[mast.site]))
    if value == getattr(mast, name):
        return None
    return plan[:index] + (replace(mast, **{name: value}),) + plan[index + 1 :]


def genetic(
    space: SearchSpace,
    rng: np.random.Generator,
    population: int = 60,
    elite: int = 4,
    tournament: int = 3,
    mutation_rate: float = 0.25,
    seeds: Sequence[Plan] = (),
) -> None:
    """Evolutionary search over which sites are built and how each is aimed and powered."""
    n = len(space.sites)
    limit = min(space.scenario.max_masts, n)
    lo_power = POWER_RANGE_DBM[0]
    hi_power = np.array([space.max_power[site] for site in space.sites])
    index_of = {site: i for i, site in enumerate(space.sites)}

    def enforce_limit(active: np.ndarray) -> np.ndarray:
        if not active.any():
            active[rng.integers(n)] = True
        if active.sum() > limit:
            keep = rng.choice(np.flatnonzero(active), limit, replace=False)
            active = np.zeros(n, bool)
            active[keep] = True
        return active

    def random_genome() -> dict[str, np.ndarray]:
        aimed = [space.aimed_mast(site) for site in space.sites]
        toward = np.array([m.azimuth_deg for m in aimed])
        return {
            "active": enforce_limit(rng.random(n) < rng.uniform(1.0 / n, limit / n)),
            "azimuth": _wrap(toward + rng.normal(0.0, 60.0, n)),
            "downtilt": rng.uniform(*DOWNTILT_RANGE_DEG, n),
            "power": rng.uniform(lo_power, hi_power),
        }

    def encode(plan: Plan) -> dict[str, np.ndarray]:
        genome = random_genome()
        genome["active"][:] = False
        for mast in plan:
            i = index_of[mast.site]
            genome["active"][i] = True
            genome["azimuth"][i], genome["downtilt"][i], genome["power"][i] = (
                mast.azimuth_deg,
                mast.downtilt_deg,
                mast.power_dbm,
            )
        return genome

    def decode(genome: dict[str, np.ndarray]) -> Plan:
        return tuple(
            Mast(space.sites[i], float(genome["azimuth"][i]), float(genome["downtilt"][i]), float(genome["power"][i]))
            for i in np.flatnonzero(genome["active"])
        )

    def mutate(genome: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {key: value.copy() for key, value in genome.items()}
        flip = rng.random(n) < min(mutation_rate / 2, 2.0 / n)
        out["active"] = enforce_limit(np.where(flip, ~out["active"], out["active"]))
        jitter = rng.random(n) < mutation_rate
        out["azimuth"] = np.where(jitter, _wrap(out["azimuth"] + rng.normal(0, 25.0, n)), out["azimuth"])
        out["downtilt"] = np.where(
            jitter, np.clip(out["downtilt"] + rng.normal(0, 4.0, n), *DOWNTILT_RANGE_DEG), out["downtilt"]
        )
        out["power"] = np.where(
            jitter, np.clip(out["power"] + rng.normal(0, 1.5, n), lo_power, hi_power), out["power"]
        )
        return out

    genomes = [encode(plan) for plan in seeds if all(m.site in index_of for m in plan)]
    genomes += [random_genome() for _ in range(population - len(genomes))]
    scores = np.array([space.score(decode(g)) for g in genomes])
    while True:
        order = np.argsort(scores)[::-1]
        genomes, scores = [genomes[i] for i in order], scores[order]
        children = genomes[:elite]
        while len(children) < population:
            a, b = (genomes[int(rng.integers(0, population, tournament).min())] for _ in range(2))
            take = rng.random(n) < 0.5
            children.append(mutate({key: np.where(take, a[key], b[key]) for key in a}))
        genomes = children
        scores = np.array([space.score(decode(g)) for g in genomes])


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


METHODS: dict[str, Callable[[SearchSpace, np.random.Generator], None]] = {
    "random": random_search,
    "greedy": greedy,
    "genetic": genetic,
}


def run_search(
    campus: Campus,
    scenario: Scenario,
    method: str,
    max_evaluations: int,
    seed: int = 0,
    respect_restrictions: bool = True,
) -> SearchResult:
    """Run one optimiser until it stops or has spent `max_evaluations` simulator evaluations."""
    space = SearchSpace(campus, scenario, max_evaluations, respect_restrictions)
    with contextlib.suppress(BudgetSpent):
        METHODS[method](space, np.random.default_rng([scenario.seed, seed]))
    return space.result()


def reference_search(
    campus: Campus,
    scenario: Scenario,
    respect_restrictions: bool = True,
    genetic_evaluations: int = 3000,
) -> SearchSpace:
    """The search space after my strongest search: greedy, then a genetic search seeded with it, then a polish."""
    rng = np.random.default_rng([scenario.seed, 7919])
    space = SearchSpace(campus, scenario, max_evaluations=10**9, respect_restrictions=respect_restrictions)
    greedy(space, rng)
    seed_plan = space.best_plan
    space.max_evaluations = len(space.best_so_far) + genetic_evaluations
    with contextlib.suppress(BudgetSpent):
        genetic(space, rng, seeds=(seed_plan,))
    space.max_evaluations = 10**9
    refine(space, space.best_plan)
    return space


def solve_reference(
    campus: Campus,
    scenario: Scenario,
    respect_restrictions: bool = True,
    genetic_evaluations: int = 3000,
) -> SearchResult:
    """The best plan I can find for a scenario."""
    return reference_search(campus, scenario, respect_restrictions, genetic_evaluations).result()
