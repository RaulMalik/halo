"""Score a served model with the eval command, inside Halo's image on Modal.

    modal deploy -m ranplan.modal_eval
    python -m ranplan.modal_eval --model Qwen/Qwen3-4B-Instruct-2507 \\
        --base-url https://<address>/v1 --out ../results/qwen3-4b-base

Run both from the repository root, and deploy again after `ranplan/` or the scenario files change: the
container holds Halo 1.3.0 at /workspace plus the `ranplan/`, scenarios and ray paths of the checkout that
deployed it. It needs no GPU: the model answers from the address given.

The eval runs on Modal whether or not this machine stays connected. The command waits for it and writes the
result files to `--out`; with `--no-wait` it returns at once. Either way the files are kept on the
`ranplan-results` Volume under the name of the `--out` folder, and `modal app logs ranplan-eval` follows a run:

    modal volume get ranplan-results <name> <folder>

`--training-config` scores under a recipe's rollout settings, and `--overrides` changes top-level keys of it
for one run (a JSON object; `null` removes a key). The config the run used is saved beside its results:

    --training-config ranplan/configs/<recipe>.yaml --overrides '{"rollout_max_thinking_tokens": 512}'

`--flags` passes further flags to `ranplan/evaluate.py`. A model behind another service than our own server needs
that service's key: `--api-key-variable OPENROUTER_API_KEY` hands the eval the key of that name from the
repository's .env as it was when the app was deployed.

    --model <provider>/<model> --base-url https://openrouter.ai/api/v1 --api-key-variable OPENROUTER_API_KEY
"""

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal
import yaml

from ranplan.modal_secrets import REPO_ROOT, secret_from_env_file

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
RESULTS_IN_CONTAINER = "/mnt/results"
RESULTS_VOLUME = "ranplan-results"

app = modal.App("ranplan-eval")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": WORKSPACE})
    .add_local_dir(REPO_ROOT / "ranplan", f"{WORKSPACE}/ranplan", ignore=["**/__pycache__", "tests"])
    .add_local_dir(REPO_ROOT / "data" / "scenarios", f"{WORKSPACE}/data/scenarios")
    .add_local_dir(REPO_ROOT / "data" / "ballerup-free", f"{WORKSPACE}/data/ballerup-free")
)
API_KEY_VARIABLES = ("VLLM_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY")
secret = secret_from_env_file(API_KEY_VARIABLES)
results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True, version=2)


# Modal may reclaim an ordinary CPU container mid-run, which cancels the eval; this one is kept, and retried
# if the worker itself fails.
@app.function(
    image=image,
    secrets=[secret],
    volumes={RESULTS_IN_CONTAINER: results},
    cpu=8,
    memory=16384,
    timeout=6 * 3600,
    nonpreemptible=True,
    retries=2,
)
def evaluate(
    name: str,
    model: str,
    base_url: str,
    splits: list[str],
    num_examples: int,
    num_samples: int,
    training_config: str,
    overrides: dict,
    flags: str,
    api_key_variable: str = "",
) -> dict:
    """Runs the eval command into the Volume's `name` folder and returns its exit code, the end of its log and
    every result file as text."""
    folder = Path(RESULTS_IN_CONTAINER) / name
    folder.mkdir(parents=True, exist_ok=True)
    config_flags = []
    if training_config:
        config = yaml.safe_load((Path(WORKSPACE) / training_config).read_text())
        for key, value in overrides.items():
            if value is None:
                config.pop(key, None)
            else:
                config[key] = value
        used_config = folder / "training_config.yaml"
        used_config.write_text(yaml.safe_dump(config, sort_keys=False))
        config_flags = ["--training_config", str(used_config)]
    command = [
        "python", "ranplan/evaluate.py",
        "--model", model,
        "--base_url", base_url,
        "--data", "data/scenarios",
        "--splits", *splits,
        "--num_examples", str(num_examples),
        "--num_samples", str(num_samples),
        "--out", str(folder),
        *config_flags,
        *shlex.split(flags),
    ]  # fmt: skip
    # The eval reads its key from VLLM_API_KEY, so another service's key goes there and never onto a command line.
    env = {**os.environ, "VLLM_API_KEY": os.environ[api_key_variable]} if api_key_variable else None
    lines = []
    output = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
    with subprocess.Popen(command, cwd=WORKSPACE, env=env, **output) as run:
        for line in run.stdout:
            sys.stdout.write(line)
            lines.append(line)
    log = "".join(lines)
    (folder / "eval.log").write_text(log)
    results.commit()
    files = {path.name: path.read_text() for path in folder.iterdir() if path.suffix in (".json", ".jsonl", ".yaml")}
    return {"returncode": run.returncode, "log": log[-6000:], "files": files}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Served model name.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible address of the server, ending in /v1.")
    parser.add_argument("--out", required=True, type=Path, help="Local folder for the result files.")
    parser.add_argument("--splits", nargs="+", default=["heldout", "novel"])
    parser.add_argument("--num-examples", type=int, default=0, help="Scenarios per split (0 = all).")
    parser.add_argument("--num-samples", type=int, default=3, help="Episodes per scenario.")
    parser.add_argument("--training-config", default="", help="Recipe whose rollout settings the eval samples under.")
    parser.add_argument("--overrides", default="{}", help="JSON object of top-level recipe keys for this run.")
    parser.add_argument("--flags", default="", help="Further flags for ranplan/evaluate.py.")
    parser.add_argument(
        "--api-key-variable",
        default="",
        choices=("", *API_KEY_VARIABLES),
        help="Name of the key the endpoint takes (default: the eval's own choice, our server's key first).",
    )
    parser.add_argument("--no-wait", action="store_true", help="Start the eval and return.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    name = args.out.name
    call = modal.Function.from_name(app.name, "evaluate").spawn(
        name,
        args.model,
        args.base_url,
        args.splits,
        args.num_examples,
        args.num_samples,
        args.training_config,
        json.loads(args.overrides),
        args.flags,
        args.api_key_variable,
    )
    fetch = f"modal volume get {RESULTS_VOLUME} {name} {args.out}"
    logger.info("started %s on Modal; if this command is cut off, fetch the results with: %s", call.object_id, fetch)
    if args.no_wait:
        return
    result = call.get()
    args.out.mkdir(parents=True, exist_ok=True)
    for file_name, text in result["files"].items():
        (args.out / file_name).write_text(text)
    logger.info(result["log"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])
    logger.info("wrote %s to %s", ", ".join(sorted(result["files"])), args.out)


if __name__ == "__main__":
    main()
