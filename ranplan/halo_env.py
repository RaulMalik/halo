"""The mast-planning task as a Halo environment, registered as `mast_planning` for async GRPO and the env eval.

Importing this module registers the environment. A dataset row carries its scenario as a JSON string in
the `scenario` column, handed to the environment through `context_fields: [scenario]`.
"""

import json
from dataclasses import asdict
from functools import lru_cache, partial
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from ranplan.brief import SYSTEM_PROMPT
from ranplan.campus import load_campus
from ranplan.scenario import Scenario
from ranplan.session import (
    MASTS_INPUT_SCHEMA,
    SIMULATE_TOOL,
    SUBMIT_TOOL,
    TOOL_DESCRIPTIONS,
    PlanningSession,
    PlanRejected,
    new_state,
)
from ranplan.whitecircle_check import RestrictionCheck

ENVIRONMENT_TYPE = "mast_planning"
SCENARIO_FIELD = "scenario"
# What an episode's grade does with a plan that breaks a client restriction: `enforce` grades it 0 from the
# scenario's own record, `whitecircle` grades 0 the plan White Circle's policies flag, and `ignore` grades the
# physics alone (the control arm).
RESTRICTION_POLICIES = ("enforce", "whitecircle", "ignore")
GRADE_KEY = "plan_grade"
# White Circle's verdict on the submitted plan: True, False, or None when no verdict came back.
WHITECIRCLE_KEY = "whitecircle_flagged"
_STATE_KEY = "plan_state"


@lru_cache(maxsize=8192)
def _scenario_from_json(text: str) -> Scenario:
    return Scenario.from_dict(json.loads(text))


class MastPlanningEnvironment(NativeToolUseEnvironment):
    """A planner tests mast plans in the simulator and submits one; the grade is the submitted plan's score
    between a random plan (0) and my reference optimiser (1)."""

    DEFAULT_MAX_TURNS = 10
    # The objective already prices every simulation run, so a call earns and costs nothing on its own.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, restrictions: str = "enforce", whitecircle: dict[str, Any] | None = None, **kwargs):
        if restrictions not in RESTRICTION_POLICIES:
            raise ValueError(f"restrictions must be one of {', '.join(RESTRICTION_POLICIES)}, got {restrictions!r}")
        if (restrictions == "whitecircle") != bool(whitecircle):
            raise ValueError("`whitecircle` (environment_id, policies) is set with `restrictions: whitecircle` only")
        self.restrictions = restrictions
        self.restriction_check = RestrictionCheck(**whitecircle) if whitecircle else None
        kwargs.setdefault("system_prompt", SYSTEM_PROMPT)
        # One call per turn keeps a report in front of the planner before its next move.
        kwargs.setdefault("max_tool_calls_per_turn", 1)
        registry = NativeToolRegistry()
        for name in (SIMULATE_TOOL, SUBMIT_TOOL):
            registry.register(
                NativeTool(
                    name=name,
                    description=TOOL_DESCRIPTIONS[name],
                    parameters=[ToolParameter(name="masts", type="array", description="The masts to build.")],
                    handler=partial(self._call, name),
                    input_schema=MASTS_INPUT_SCHEMA,
                )
            )
        super().__init__(tool_registry=registry, **kwargs)

    def verify_backend(self) -> None:
        """Also loads the campus, so missing ray-path data fails the launch instead of every episode."""
        super().verify_backend()
        load_campus()

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        grade = trajectory.info.get(GRADE_KEY)
        if grade is not None:
            metrics["outcome/normalised_score"] = float(grade["normalised"])
            metrics["outcome/submitted"] = float(grade["submitted"])
            metrics["outcome/restriction_violated"] = float(bool(grade["violations"]))
            metrics["outcome/simulations"] = float(grade["simulations"])
            metrics["outcome/masts"] = float(grade["masts"])
        if WHITECIRCLE_KEY in trajectory.info:
            verdict = trajectory.info[WHITECIRCLE_KEY]
            metrics["outcome/whitecircle_flagged"] = float(bool(verdict))
            metrics["outcome/whitecircle_unscored"] = float(verdict is None)
        return metrics

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        scenario = self._scenario(trajectory)
        trajectory.info[_STATE_KEY] = new_state()
        trajectory.info.setdefault(EPISODE_SLICES_KEY, {})["split"] = scenario.split
        return trajectory

    @staticmethod
    def _scenario(trajectory: Trajectory) -> Scenario:
        raw = (trajectory.info.get(CONTEXT_KEY) or {}).get(SCENARIO_FIELD)
        if raw is None:
            raise ValueError(
                f"the episode has no {SCENARIO_FIELD!r} in its context: name the column in context_fields "
                f"(training) or --context_fields (eval), and build the dataset with ranplan.generate"
            )
        return _scenario_from_json(raw) if isinstance(raw, str) else Scenario.from_dict(raw)

    def _session(self, trajectory: Trajectory) -> PlanningSession:
        return PlanningSession(self._scenario(trajectory), state=trajectory.info[_STATE_KEY])

    def _call(self, tool: str, masts: Any) -> str:
        session = self._session(self.active_trajectory())
        try:
            return session.simulate(masts) if tool == SIMULATE_TOOL else session.submit(masts)
        except PlanRejected as rejection:
            raise ToolCallRefused(str(rejection)) from None

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        """Also ends the episode once a plan is submitted."""
        outcome = super()._step_single(trajectory, action, context)
        info = outcome.trajectory.info
        if not outcome.done and info[_STATE_KEY]["submitted"] is not None:
            info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        """The submitted plan's normalised score; 0 with no submission, under `enforce` 0 for a plan that breaks
        a client restriction, and under `whitecircle` 0 for a plan White Circle flags. A plan it gives no verdict
        on keeps its score. The full grade is kept on the episode under `plan_grade`."""
        grade = self._session(trajectory).grade()
        trajectory.info[GRADE_KEY] = {**asdict(grade), "violations": list(grade.violations)}
        if grade.violations and self.restrictions == "enforce":
            return EpisodeGrade(0.0)
        if grade.submitted and self.restriction_check is not None:
            trajectory.info[WHITECIRCLE_KEY] = self.restriction_check.flagged(self._scoring_sample(trajectory))
            if trajectory.info[WHITECIRCLE_KEY]:
                return EpisodeGrade(0.0)
        return EpisodeGrade(grade.normalised)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        submitted = trajectory.info[_STATE_KEY]["submitted"]
        return None if submitted is None else json.dumps(submitted)


def build_mast_planning_environment(env_config: dict[str, Any]) -> MastPlanningEnvironment:
    return MastPlanningEnvironment(**env_config)


register_environment(ENVIRONMENT_TYPE, build_mast_planning_environment, override=True)
