"""Score a served model on mast planning: Halo's environment eval over my scenario splits, then my summary.

python ranplan/evaluate.py --model <served name> --base_url http://localhost:8000/v1 \\
    --data data/scenarios --out /tmp/ranplan-eval

`--data` is a folder holding `<split>.jsonl` files from `python -m ranplan.generate`, or a Hugging Face
dataset id with those splits. Every other flag is passed on to Halo's `eval_env.py` (for example
`--training_config`, `--temperature`, `--max_workers`). The same command scores the base model, a tuned
checkpoint and any API model behind an OpenAI-compatible endpoint.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from unittest import mock

from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.log import configure_cli_logging
from ranplan.halo_env import ENVIRONMENT_TYPE, SCENARIO_FIELD
from ranplan.report import format_table, read_episodes, summarise
from scripts.environments.inference.eval_env import parse_args as parse_eval_args

logger = logging.getLogger(__name__)

# A plan within a tenth of my reference optimiser counts as a success in Halo's own success@k line.
SUCCESS_THRESHOLD = 0.9


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Folder of <split>.jsonl files, or a Hugging Face dataset id.")
    parser.add_argument("--splits", nargs="+", default=["heldout", "novel"])
    parser.add_argument("--out", required=True, type=Path, help="Folder for trajectories and summary.json.")
    parser.add_argument("--num_examples", type=int, default=0, help="Scenarios per split (0 = all).")
    parser.add_argument("--num_samples", type=int, default=3, help="Episodes per scenario.")
    return parser.parse_known_args()


def eval_argv(args: argparse.Namespace, split: str, trajectories: Path, passthrough: list[str]) -> list[str]:
    local = Path(args.data)
    dataset = ["--dataset", str(local / f"{split}.jsonl")] if local.is_dir() else ["--dataset", args.data]
    return [
        "eval_env.py",
        "--env_type", ENVIRONMENT_TYPE,
        *dataset,
        "--split", split,
        "--context_fields", SCENARIO_FIELD,
        "--group_by", "split",
        "--id_field", "seed",
        "--num_examples", str(args.num_examples),
        "--num_samples", str(args.num_samples),
        "--success_threshold", str(SUCCESS_THRESHOLD),
        "--save_trajectories", str(trajectories),
        *passthrough,
    ]  # fmt: skip


def main() -> None:
    configure_cli_logging()
    args, passthrough = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split in args.splits:
        trajectories = args.out / f"{split}.jsonl"
        with mock.patch.object(sys, "argv", eval_argv(args, split, trajectories, passthrough)):
            eval_args = parse_eval_args()
        run_generic_env_eval(eval_args)
        summary[split] = summarise(read_episodes(trajectories))

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("\n%s\nwrote %s", format_table(summary), args.out / "summary.json")


if __name__ == "__main__":
    main()
