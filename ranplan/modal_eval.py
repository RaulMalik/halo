"""Score a served model with the eval command, inside Halo's image on Modal.

    modal run -m ranplan.modal_eval --model Qwen/Qwen3-4B-Instruct-2507 \\
        --base-url https://<address>/v1 --out ../results/qwen3-4b-base

Run it from the repository root. The container holds Halo 1.3.0 at /workspace; this adds `ranplan/`, the
scenario files and the ray paths from the checkout. It needs no GPU: the model answers from the address
given. `--flags` passes further flags to `ranplan/evaluate.py`, and the result files land in `--out`.

`--training-config` scores under a recipe's rollout settings, and `--overrides` changes top-level keys of it
for one run (a JSON object; `null` removes a key). The config the run used is saved beside its results:

    --training-config ranplan/configs/<recipe>.yaml --overrides '{"rollout_max_thinking_tokens": 512}'

A long eval outlives a dropped connection when started with `modal run --detach`. The container also keeps
every result file on the `ranplan-results` Volume, under the name of the `--out` folder:

    modal volume get ranplan-results <name> <folder>
"""

import json
import logging
import shlex
import subprocess
from pathlib import Path

import modal
import yaml

from ranplan.modal_secrets import REPO_ROOT, secret_from_env_file

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
RESULTS_IN_CONTAINER = "/mnt/results"

app = modal.App("ranplan-eval")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": WORKSPACE})
    .add_local_dir(REPO_ROOT / "ranplan", f"{WORKSPACE}/ranplan", ignore=["**/__pycache__", "tests"])
    .add_local_dir(REPO_ROOT / "data" / "scenarios", f"{WORKSPACE}/data/scenarios")
    .add_local_dir(REPO_ROOT / "data" / "ballerup-free", f"{WORKSPACE}/data/ballerup-free")
)
secret = secret_from_env_file(("VLLM_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"))
results = modal.Volume.from_name("ranplan-results", create_if_missing=True, version=2)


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
    run = subprocess.run(command, cwd=WORKSPACE, capture_output=True, text=True, check=False)
    log = run.stdout + run.stderr
    (folder / "eval.log").write_text(log)
    results.commit()
    files = {path.name: path.read_text() for path in folder.iterdir() if path.suffix in (".json", ".jsonl", ".yaml")}
    return {"returncode": run.returncode, "log": log[-6000:], "files": files}


@app.local_entrypoint()
def main(
    model: str,
    base_url: str,
    out: str,
    splits: str = "heldout,novel",
    num_examples: int = 0,
    num_samples: int = 3,
    training_config: str = "",
    overrides: str = "{}",
    flags: str = "",
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    folder = Path(out)
    result = evaluate.remote(
        folder.name,
        model,
        base_url,
        splits.split(","),
        num_examples,
        num_samples,
        training_config,
        json.loads(overrides),
        flags,
    )
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in result["files"].items():
        (folder / name).write_text(text)
    logger.info(result["log"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])
    logger.info("wrote %s to %s", ", ".join(sorted(result["files"])), folder)
