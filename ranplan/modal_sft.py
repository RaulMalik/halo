"""Run the supervised stage on Modal: Halo's SFT on the teacher episodes, in Halo's image on one GPU.

    modal deploy -m ranplan.modal_sft
    python -m ranplan.modal_sft --name gemma4-sft-v2 --flags "--num_train_epochs=1"

Run both from the repository root, and deploy again after `ranplan/` or the teacher episodes change: the container
holds the `ranplan/`, `data/expert` and chat templates of the checkout that deployed it. The run lives on Modal
whether or not this machine stays connected. Its checkpoints go to the `ranplan-checkpoints` Volume under
`runs/<name>`, and the last adapter is copied to where `python -m ranplan.modal_merge --name <name>` reads it.
"""

import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import modal
import yaml

from ranplan.modal_merge import ADAPTER_FILES, adapter_path_in_volume
from ranplan.modal_secrets import REPO_ROOT, secret_from_env_file
from ranplan.modal_volumes import CHECKPOINTS_IN_CONTAINER, CHECKPOINTS_VOLUME, WEIGHTS_IN_CONTAINER, WEIGHTS_VOLUME

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
RECIPE = "ranplan/configs/gemma4-26b-a4b-mast-planning-sft-lora.yaml"
RUNS_FOLDER = "runs"
GPU_VARIABLE = "RANPLAN_GPU"
CHAT_TEMPLATE_FILE = "chat_template.jinja"

app = modal.App("ranplan-sft")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": WORKSPACE,
            "HF_HOME": WEIGHTS_IN_CONTAINER,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(REPO_ROOT / "ranplan", f"{WORKSPACE}/ranplan", ignore=["**/__pycache__", "tests"])
    .add_local_dir(REPO_ROOT / "data" / "expert", f"{WORKSPACE}/data/expert")
    .add_local_dir(REPO_ROOT / "jinja-templates" / "gemma4", f"{WORKSPACE}/jinja-templates/gemma4")
)
secret = secret_from_env_file(("HF_TOKEN",))
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True, version=2)
checkpoints = modal.Volume.from_name(CHECKPOINTS_VOLUME, create_if_missing=True, version=2)


def last_checkpoint(run: Path) -> Path | None:
    steps = sorted(run.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
    return steps[-1] if steps else None


def publish_adapter(run: Path, recipe: Path, name: str) -> str:
    """Copies the run's last adapter to the merge tool's folder, with the rollout's chat template in place of the
    supervised one, so the merged model ships the template it is served with. Returns the checkpoint's name."""
    checkpoint = last_checkpoint(run)
    if checkpoint is None:
        raise RuntimeError(f"{run} holds no checkpoint")
    target = Path(CHECKPOINTS_IN_CONTAINER) / adapter_path_in_volume(name)
    target.mkdir(parents=True, exist_ok=True)
    for file in ADAPTER_FILES:
        shutil.copyfile(checkpoint / file, target / file)
    shutil.copyfile(Path(WORKSPACE) / yaml.safe_load(recipe.read_text())["chat_template"], target / CHAT_TEMPLATE_FILE)
    return checkpoint.name


@app.function(
    image=image,
    gpu=os.environ.get(GPU_VARIABLE, "H200"),
    secrets=[secret],
    volumes={WEIGHTS_IN_CONTAINER: weights, CHECKPOINTS_IN_CONTAINER: checkpoints},
    cpu=8,
    memory=65536,
    timeout=6 * 3600,
)
def train(name: str, flags: str) -> dict:
    """Runs the supervised recipe into the Volume's `runs/<name>` and returns its exit code, the end of its log
    and the checkpoint whose adapter was published for the merge."""
    run = Path(CHECKPOINTS_IN_CONTAINER) / RUNS_FOLDER / name
    command = ["python", "ranplan/sft.py", RECIPE, f"--output_dir={run}", *shlex.split(flags)]
    lines = []
    with subprocess.Popen(command, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as job:
        for line in job.stdout:
            sys.stdout.write(line)
            lines.append(line)
    published = publish_adapter(run, Path(WORKSPACE) / RECIPE, name) if job.returncode == 0 else None
    checkpoints.commit()
    weights.commit()
    return {"returncode": job.returncode, "log": "".join(lines)[-8000:], "published": published}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Name of the run, and of the adapter the merge reads.")
    parser.add_argument("--flags", default="", help="Overrides for the recipe, as --key=value.")
    parser.add_argument("--no-wait", action="store_true", help="Start the run and return.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    call = modal.Function.from_name(app.name, "train").spawn(args.name, args.flags)
    logger.info("started %s on Modal; `modal app logs %s` follows it", call.object_id, app.name)
    if args.no_wait:
        return
    result = call.get()
    logger.info(result["log"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])
    logger.info("published the adapter of %s as %s", result["published"], args.name)


if __name__ == "__main__":
    main()
