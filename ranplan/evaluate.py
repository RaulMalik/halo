"""Score a served model on mast planning: Halo's environment eval over my scenario splits, then my summary.

python ranplan/evaluate.py --model <served name> --base_url http://localhost:8000/v1 \\
    --data data/scenarios --out /tmp/ranplan-eval

`--data` is a folder holding `<split>.jsonl` files from `python -m ranplan.generate`, or a Hugging Face
dataset id with those splits. Every other flag is passed on to Halo's `eval_env.py` (for example
`--training_config`, `--temperature`, `--max_workers`). The same command scores the base model, a tuned
checkpoint and any API model behind an OpenAI-compatible endpoint.

Without `--base_url` the server is the one `VLLM_SERVER_URL` names, else Halo's local default. `--seed N` makes
the sampling repeatable: with E episodes per scenario, episode k of every scenario is sampled with seed
N * E + k, so runs with different seeds share no sampling seed.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from unittest import mock

from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.env import env_pinned, env_str
from halo.log import configure_cli_logging
from ranplan.halo_env import ENVIRONMENT_TYPE, SCENARIO_FIELD
from ranplan.report import format_table, read_episodes, summarise
from scripts.environments.inference.eval_env import parse_args as parse_eval_args

logger = logging.getLogger(__name__)

# A plan within a tenth of my reference optimiser counts as a success in Halo's own success@k line.
SUCCESS_THRESHOLD = 0.9
SERVER_URL_VARIABLE = "VLLM_SERVER_URL"
EXTRA_BODY_VARIABLE = "HALO_EVAL_EXTRA_BODY"
API_PATH = "/v1"


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Folder of <split>.jsonl files, or a Hugging Face dataset id.")
    parser.add_argument("--splits", nargs="+", default=["heldout", "novel"])
    parser.add_argument("--out", required=True, type=Path, help="Folder for trajectories and summary.json.")
    parser.add_argument("--num_examples", type=int, default=0, help="Scenarios per split (0 = all).")
    parser.add_argument("--num_samples", type=int, default=3, help="Episodes per scenario.")
    parser.add_argument("--seed", type=int, default=None, help="Sampling seed (default: unseeded sampling).")
    return parser.parse_known_args()


def server_flags(passthrough: list[str]) -> list[str]:
    """`--base_url` from `VLLM_SERVER_URL`, with the API path added when the address lacks it; nothing when the
    command line names the server or the variable is unset."""
    address = (env_str(SERVER_URL_VARIABLE) or "").rstrip("/")
    if not address or any(flag.split("=")[0] == "--base_url" for flag in passthrough):
        return []
    return ["--base_url", address if address.endswith(API_PATH) else address + API_PATH]


def eval_argv(
    args: argparse.Namespace, split: str, num_samples: int, trajectories: Path, passthrough: list[str]
) -> list[str]:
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
        "--num_samples", str(num_samples),
        "--success_threshold", str(SUCCESS_THRESHOLD),
        "--save_trajectories", str(trajectories),
        *server_flags(passthrough),
        *passthrough,
    ]  # fmt: skip


def run_eval(argv: list[str]) -> None:
    with mock.patch.object(sys, "argv", argv):
        eval_args = parse_eval_args()
    run_generic_env_eval(eval_args)


def episode_seed(seed: int, num_samples: int, sample: int) -> int:
    """The sampling seed of episode `sample` in a run with `--seed seed`: each run has its own block of
    `num_samples` seeds."""
    return seed * num_samples + sample


def run_seeded(args: argparse.Namespace, split: str, trajectories: Path, passthrough: list[str]) -> None:
    """One eval pass per episode index, each under its own seed, joined into `trajectories` with the first pass's
    meta line. A request carries one seed, so a single pass would sample a scenario's episodes alike."""
    extra_body = json.loads(env_str(EXTRA_BODY_VARIABLE) or "{}")
    with trajectories.open("w") as joined:
        for sample in range(args.num_samples):
            part = trajectories.with_suffix(f".sample{sample}.jsonl")
            with env_pinned(
                EXTRA_BODY_VARIABLE,
                json.dumps({**extra_body, "seed": episode_seed(args.seed, args.num_samples, sample)}),
            ):
                run_eval(eval_argv(args, split, 1, part, passthrough))
            with part.open() as handle:
                for line in handle:
                    record = json.loads(line)
                    if record.get("type") == "episode":
                        record["sample_index"] = sample
                    elif sample:
                        continue
                    joined.write(json.dumps(record) + "\n")
            part.unlink()


def main() -> None:
    configure_cli_logging()
    args, passthrough = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split in args.splits:
        trajectories = args.out / f"{split}.jsonl"
        if args.seed is None:
            run_eval(eval_argv(args, split, args.num_samples, trajectories, passthrough))
        else:
            run_seeded(args, split, trajectories, passthrough)
        summary[split] = summarise(read_episodes(trajectories))

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("\n%s\nwrote %s", format_table(summary), args.out / "summary.json")


if __name__ == "__main__":
    main()
