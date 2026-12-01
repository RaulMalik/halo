"""One planning episode: the two tools a planner calls, the simulation budget, and the final grade.

A session keeps its state in a plain dict so an episode can be carried on a trajectory and across
processes. The same class backs the Halo environment, the eval and the tests.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from .brief import render_report
from .campus import Campus, load_campus
from .objective import Objective
from .scenario import PlannedMast, Scenario, parse_plan, restriction_violations

_MAST_SCHEMA = {
    "type": "array",
    "description": "The masts to build, one object per mast.",
    "items": {
        "type": "object",
        "properties": {
            "site": {"type": "string", "description": "Candidate site id, for example S4."},
            "azimuth": {"type": "number", "description": "Beam direction in degrees, counter-clockwise from +x."},
            "downtilt": {"type": "number", "description": "Beam tilt below the horizon in degrees."},
            "power": {"type": "number", "description": "Transmit power in dBm."},
        },
        "required": ["site", "azimuth", "downtilt", "power"],
    },
}

SIMULATE_TOOL = "simulate"
SUBMIT_TOOL = "submit"

TOOL_DESCRIPTIONS = {
    SIMULATE_TOOL: "Run the ray-tracing simulator on a plan and get its score and a coverage report. "
    "Uses one of your simulation runs.",
    SUBMIT_TOOL: "Hand in your final plan. This ends the task; only this plan is scored.",
}

MASTS_INPUT_SCHEMA = {"type": "object", "properties": {"masts": _MAST_SCHEMA}, "required": ["masts"]}

OPENAI_TOOLS = [
    {"type": "function", "function": {"name": name, "description": text, "parameters": MASTS_INPUT_SCHEMA}}
    for name, text in TOOL_DESCRIPTIONS.items()
]


@dataclass(frozen=True)
class Grade:
    """How an episode ended. `score` is the brief's score as a fraction, simulation cost included;
    `normalised` places it between a random plan (0) and my reference optimiser (1)."""

    submitted: bool
    score: float
    normalised: float
    violations: tuple[str, ...]
    simulations: int
    masts: int


def new_state() -> dict[str, Any]:
    return {"runs": 0, "submitted": None}


class PlanRejected(ValueError):
    """A tool call that did nothing: an unbuildable plan, a spent budget, or a call after the submission."""


class PlanningSession:
    def __init__(self, scenario: Scenario, state: dict[str, Any] | None = None, campus: Campus | None = None) -> None:
        self.scenario = scenario
        self.state = new_state() if state is None else state
        self.campus = campus or load_campus(scenario.campus)
        self.objective = Objective(self.campus, scenario)

    @property
    def submitted(self) -> bool:
        return self.state["submitted"] is not None

    def call(self, tool: str, masts: Any) -> str:
        """Run a tool by name and answer in text, the way a planner reads it; a rejected call reads `Error: ...`."""
        handlers = {SIMULATE_TOOL: self.simulate, SUBMIT_TOOL: self.submit}
        if tool not in handlers:
            return f"Error: unknown tool {tool!r}. Available tools: {', '.join(sorted(handlers))}"
        try:
            return handlers[tool](masts)
        except PlanRejected as rejection:
            return f"Error: {rejection}"

    def simulate(self, masts: Any) -> str:
        """Run the simulator on a plan and return its report; raises `PlanRejected` without using a run."""
        if self.state["runs"] >= self.scenario.simulation_budget:
            self._reject_after_submission()
            raise PlanRejected("no simulation runs left. Submit your final plan.")
        plan = self._buildable(masts, "not run")
        self.state["runs"] += 1
        assessment = self.objective.assess(self.scenario.to_campus(plan))
        return render_report(self.campus, self.scenario, plan, assessment, self.state["runs"])

    def submit(self, masts: Any) -> str:
        """Record the final plan; raises `PlanRejected` and stays open if the plan is unbuildable."""
        plan = self._buildable(masts, "not submitted")
        self.state["submitted"] = [asdict(mast) for mast in plan]
        return "Plan submitted."

    def _buildable(self, masts: Any, refusal: str) -> list[PlannedMast]:
        self._reject_after_submission()
        plan, errors = parse_plan(self.scenario, _as_list(masts))
        if errors:
            raise PlanRejected(f"{refusal}. " + "; ".join(errors) + ".")
        return plan

    def _reject_after_submission(self) -> None:
        if self.submitted:
            raise PlanRejected("the plan is already submitted.")

    def grade(self) -> Grade:
        runs = int(self.state["runs"])
        if not self.submitted:
            return Grade(False, 0.0, 0.0, (), runs, 0)
        plan = [PlannedMast(**mast) for mast in self.state["submitted"]]
        score = self.objective.score(self.scenario.to_campus(plan)) - self.scenario.simulation_cost * runs
        return Grade(
            submitted=True,
            score=score,
            normalised=normalise(self.scenario, score),
            violations=tuple(restriction_violations(self.scenario, plan)),
            simulations=runs,
            masts=len(plan),
        )


def normalise(scenario: Scenario, score: float) -> float:
    """Where a score sits between the scenario's random-plan score (0) and its reference score (1), clipped."""
    if scenario.reference_score is None or scenario.random_score is None:
        raise ValueError("the scenario carries no reference scores; build it with ranplan.generate")
    span = scenario.reference_score - scenario.random_score
    if span <= 0:
        return 0.0
    return float(min(max((score - scenario.random_score) / span, 0.0), 1.0))


def _as_list(masts: Any) -> Any:
    """Models sometimes send the list as a JSON string; read it rather than refuse it."""
    if isinstance(masts, str):
        try:
            return json.loads(masts)
        except json.JSONDecodeError:
            return masts
    return masts
