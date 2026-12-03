"""Fold a trained LoRA adapter into its base on Modal, so the serve app can load the result as one model.

    modal deploy -m ranplan.modal_merge
    python -m ranplan.modal_merge --adapter ../results/gemma4-main-v1/checkpoint-200 --name gemma4-main-v1-step200

Run both from the repository root. The adapter folder (a checkpoint a LoRA run saved) is uploaded to the
`ranplan-checkpoints` Volume, and Halo's merge tool, in Halo's image, writes the standalone checkpoint beside it.
Without `--adapter` the adapter is the one a run on Modal already left there under `<name>`.
The base is read at the commit the adapter records. `RANPLAN_CHECKPOINT=<name>` then serves the result
(`ranplan/modal_serve.py`). The merge needs no GPU and runs whether or not this machine stays connected.

`--flags` replaces the merge tool's flags. The default folds shard by shard with no model in memory.
"""

import argparse
import logging
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

import modal

from ranplan.modal_secrets import secret_from_env_file
from ranplan.modal_volumes import (
    ADAPTERS_FOLDER,
    CHECKPOINTS_IN_CONTAINER,
    CHECKPOINTS_VOLUME,
    WEIGHTS_IN_CONTAINER,
    WEIGHTS_VOLUME,
    merged_checkpoint_path,
)

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
WORKSPACE = "/workspace"
MERGE_SCRIPT = "scripts/after_training/merge_peft_adapters.py"
DEFAULT_FLAGS = "--streaming"
# A run's checkpoint also holds its optimizer schedule, queued rollouts and trainer state, which no merge reads.
ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

app = modal.App("ranplan-merge")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": WORKSPACE, "HF_HOME": WEIGHTS_IN_CONTAINER})
)
secret = secret_from_env_file(("HF_TOKEN",))
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True, version=2)
checkpoints = modal.Volume.from_name(CHECKPOINTS_VOLUME, create_if_missing=True, version=2)


def adapter_path_in_volume(name: str) -> str:
    return f"{ADAPTERS_FOLDER}/{name}"


def merge_command(name: str, flags: str) -> list[str]:
    adapter = PurePosixPath(CHECKPOINTS_IN_CONTAINER) / adapter_path_in_volume(name)
    return [
        "python", MERGE_SCRIPT,
        "--adapter_dir", str(adapter),
        "--output_dir", merged_checkpoint_path(name),
        *shlex.split(flags),
    ]  # fmt: skip


@app.function(
    image=image,
    secrets=[secret],
    volumes={WEIGHTS_IN_CONTAINER: weights, CHECKPOINTS_IN_CONTAINER: checkpoints},
    cpu=8,
    memory=32768,
    timeout=3 * 3600,
    nonpreemptible=True,
)
def merge(name: str, flags: str) -> dict:
    """Runs Halo's merge tool on the uploaded adapter `name` and returns its exit code, the end of its log and the
    files of the merged checkpoint with their sizes in bytes."""
    lines = []
    command = merge_command(name, flags)
    with subprocess.Popen(command, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as run:
        for line in run.stdout:
            sys.stdout.write(line)
            lines.append(line)
    checkpoints.commit()
    weights.commit()
    merged = Path(merged_checkpoint_path(name))
    files = {path.name: path.stat().st_size for path in sorted(merged.iterdir())} if merged.is_dir() else {}
    return {"returncode": run.returncode, "log": "".join(lines)[-8000:], "files": files}


def upload_adapter(folder: Path, name: str) -> None:
    """Puts the adapter's files on the Volume under `name`, replacing an earlier upload. A folder that lacks one of
    them stops the run before anything is sent."""
    missing = [file for file in ADAPTER_FILES if not (folder / file).is_file()]
    if missing:
        raise SystemExit(f"{folder} is not a saved LoRA checkpoint: it has no {', '.join(missing)}.")
    with checkpoints.batch_upload(force=True) as batch:
        for file in ADAPTER_FILES:
            batch.put_file(folder / file, f"{adapter_path_in_volume(name)}/{file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, help="Local folder of the saved LoRA checkpoint, to upload.")
    parser.add_argument("--name", required=True, help="Name of the merged checkpoint, which the serve app takes.")
    parser.add_argument("--flags", default=DEFAULT_FLAGS, help="Flags for Halo's merge tool.")
    parser.add_argument("--no-wait", action="store_true", help="Start the merge and return.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if args.adapter:
        upload_adapter(args.adapter, args.name)
    call = modal.Function.from_name(app.name, "merge").spawn(args.name, args.flags)
    logger.info("started %s on Modal; `modal app logs %s` follows it", call.object_id, app.name)
    if args.no_wait:
        return
    result = call.get()
    logger.info(result["log"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])
    total = sum(result["files"].values())
    logger.info("merged checkpoint %s: %d files, %.1f GB", args.name, len(result["files"]), total / 1e9)


if __name__ == "__main__":
    main()
