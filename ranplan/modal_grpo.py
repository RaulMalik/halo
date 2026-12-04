"""Async GRPO on Modal in one container: the trainer in Halo's image, with Halo's vLLM engine beside it.

    modal deploy -m ranplan.modal_grpo
    python -m ranplan.modal_grpo --pack                    # once per vLLM image tag
    python -m ranplan.modal_grpo --name <run> --base <merged checkpoint> --flags "--max_steps=24"

Halo ships the trainer and the engine as two images, and the weight sync between them needs an IPv4 link. A Modal
function has one image, and Modal's private network between containers is IPv6. Both images are Ubuntu 24.04 with
the same system Python, so `--pack` copies the engine image's Python packages and Halo's engine patches to the
`ranplan-checkpoints` Volume, and a run unpacks them in the trainer's container as a second environment: a venv
around the same interpreter, with nothing of the trainer's on its path. The server starts from it on GPU 0, the
trainer runs on GPU 1, and they meet on localhost.

Run the commands from the repository root, and deploy again after `ranplan/` or the scenario files change. A run
lives on Modal whether or not this machine stays connected. Its checkpoints go to the Volume under `runs/<name>`,
and the engine's log to `runs/<name>.engine.log`. `--base` names a merged checkpoint on the Volume (`ranplan/modal_merge.py`);
without it the run starts from the recipe's model.
"""

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal
import yaml

from ranplan.modal_secrets import REPO_ROOT, secret_from_env_file
from ranplan.modal_volumes import (
    CHECKPOINTS_IN_CONTAINER,
    CHECKPOINTS_VOLUME,
    WEIGHTS_IN_CONTAINER,
    WEIGHTS_VOLUME,
    merged_checkpoint_path,
)

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ENGINE_TAG = "vllm-0.32.0-1.3.0"
ENGINE_IMAGE = f"public.ecr.aws/whitecircle/halo:{ENGINE_TAG}"
WORKSPACE = "/workspace"
RECIPE = "ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml"
# Halo's optional `whitecircle` extra, at the range its pyproject pins.
WHITECIRCLE_SDK = "whitecircle>=0.1.0,<0.2.0"
CHAT_TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
RUNS_FOLDER = "runs"
GPU_VARIABLE = "RANPLAN_GPU"
PORT = 8000
STARTUP_SECONDS = 30 * 60

# Where the engine image keeps what the server imports and loads, relative to its root.
SITE_PACKAGES = "usr/local/lib/python3.12/dist-packages"
SYSTEM_PACKAGES = "usr/lib/python3/dist-packages"
ENGINE_PATHS = (
    SITE_PACKAGES,
    SYSTEM_PACKAGES,
    "usr/local/bin/vllm",
    "opt/vllm_patches",
    "opt/nccl_compat",
    "opt/halo",
    "opt/gpt_oss_reasoning_parser.py",
    "opt/gpt_oss_text_tool_parser.py",
)
# Halo's engine patches name these by their path in the engine image, so they keep it in the trainer's container.
ENGINE_OPT_ENTRIES = tuple(path for path in ENGINE_PATHS if path.startswith("opt/"))
CUDA_LIBRARIES = "/usr/local/cuda/lib64"
ENGINE_PYTHONPATH_FILE = "/engine-pythonpath"
ENGINE_ARCHIVE = f"{CHECKPOINTS_IN_CONTAINER}/engine/{ENGINE_TAG}.tar"
ENGINE_SETTINGS = f"{CHECKPOINTS_IN_CONTAINER}/engine/{ENGINE_TAG}.json"
ENGINE_ROOT = "/opt/engine-root"
ENGINE_OPT_ROOT = "/"
ENGINE_VENV = "/opt/engine-venv"
# What the engine image sets that the server reads; the rest of its environment comes from the trainer's container.
ENGINE_VARIABLE_PREFIXES = ("VLLM_", "NVIDIA_REQUIRE_", "CUDA_VERSION")
# The flags docker-compose.vllm.yml passes for a rollout server that takes weight pushes.
ENGINE_FLAGS = (
    "--port", str(PORT),
    "--tensor-parallel-size", "1",
    "--gpu-memory-utilization", "0.85",
    "--dtype", "auto",
    "--moe-backend", "triton",
    "--return-tokens-as-token-ids",
    "--logprobs-mode", "processed_logprobs",
    "--enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--weight-transfer-config", '{"backend":"nccl"}',
    "--tool-call-parser", "gemma4",
    "--reasoning-parser", "gemma4",
    "--chat-template", f"{WORKSPACE}/{CHAT_TEMPLATE}",
)  # fmt: skip
# One host, no InfiniBand between the two processes.
SYNC_ENVIRONMENT = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"}

app = modal.App("ranplan-grpo")

engine_image = (
    # Halo's vLLM image has `python3` only, and Modal looks for `python`. Its PYTHONPATH loads the engine patches
    # in every interpreter, Modal's own included, so it is kept in a file and cleared for the function.
    modal.Image.from_registry(
        ENGINE_IMAGE, setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python"]
    )
    .entrypoint([])
    .run_commands(f'printf %s "$PYTHONPATH" > {ENGINE_PYTHONPATH_FILE}')
    .env({"PYTHONPATH": ""})
)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": WORKSPACE, "HF_HOME": WEIGHTS_IN_CONTAINER})
    .pip_install(WHITECIRCLE_SDK)
    .add_local_dir(REPO_ROOT / "ranplan", f"{WORKSPACE}/ranplan", ignore=["**/__pycache__", "tests"])
    .add_local_dir(REPO_ROOT / "data" / "scenarios", f"{WORKSPACE}/data/scenarios")
    .add_local_dir(REPO_ROOT / "data" / "ballerup-free", f"{WORKSPACE}/data/ballerup-free")
    .add_local_dir(REPO_ROOT / "jinja-templates" / "gemma4", f"{WORKSPACE}/jinja-templates/gemma4")
)
# The White Circle key is read only by a recipe whose environment asks White Circle about the submitted plan.
secret = secret_from_env_file(("HF_TOKEN", "WHITECIRCLE_API_KEY"))
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True, version=2)
checkpoints = modal.Volume.from_name(CHECKPOINTS_VOLUME, create_if_missing=True, version=2)


@app.function(image=engine_image, volumes={CHECKPOINTS_IN_CONTAINER: checkpoints}, cpu=8, memory=16384, timeout=3600)
def pack_engine() -> dict:
    """Writes the engine image's packages and patches to the Volume as one archive, with the settings a server
    started from them needs. Returns the archive's size in bytes and those settings."""
    cuda = os.path.realpath(CUDA_LIBRARIES).lstrip("/")
    Path(ENGINE_ARCHIVE).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-cf", ENGINE_ARCHIVE, "-C", "/", *ENGINE_PATHS, cuda], check=True)
    settings = {
        "pythonpath": Path(ENGINE_PYTHONPATH_FILE).read_text(),
        "library_path": os.environ.get("LD_LIBRARY_PATH", ""),
        "cuda_libraries": cuda,
        "variables": {name: value for name, value in os.environ.items() if name.startswith(ENGINE_VARIABLE_PREFIXES)},
    }
    Path(ENGINE_SETTINGS).write_text(json.dumps(settings, indent=2))
    checkpoints.commit()
    return {"bytes": Path(ENGINE_ARCHIVE).stat().st_size, "settings": settings}


def unpack_engine() -> dict:
    """Unpacks the archive and builds the venv the server runs from: the system interpreter, the engine's packages
    as its site-packages, and no path of the trainer's. Returns the settings saved with the archive. A container
    that already ran once keeps what it unpacked."""
    root, venv = Path(ENGINE_ROOT), Path(ENGINE_VENV)
    settings = json.loads(Path(ENGINE_SETTINGS).read_text())
    if (venv / "pyvenv.cfg").is_file():
        return settings
    root.mkdir(parents=True)
    subprocess.run(["tar", "-xf", ENGINE_ARCHIVE, "-C", str(root)], check=True)
    site = venv / "lib" / "python3.12" / "site-packages"
    site.parent.mkdir(parents=True)
    site.symlink_to(root / SITE_PACKAGES)
    (venv / "bin").mkdir()
    (venv / "bin" / "python3").symlink_to("/usr/bin/python3.12")
    # The engine image's distribution packages, which a venv leaves out.
    (site / "engine_system_packages.pth").write_text(f"{root / SYSTEM_PACKAGES}\n")
    for entry in ENGINE_OPT_ENTRIES:
        Path(ENGINE_OPT_ROOT, entry).symlink_to(root / entry)
    # Written last: its presence says the steps above are done.
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\ninclude-system-site-packages = false\n")
    return settings


def engine_environment(settings: dict) -> dict[str, str]:
    """The server's environment: the container's, with the engine image's own variables and library path in place
    of the trainer's, and the image's package folder read from where it was unpacked."""
    site = f"{ENGINE_ROOT}/{SITE_PACKAGES}"
    libraries = settings["library_path"].replace(CUDA_LIBRARIES, f"{ENGINE_ROOT}/{settings['cuda_libraries']}")
    variables = {name: value.replace(f"/{SITE_PACKAGES}", site) for name, value in settings["variables"].items()}
    return {
        **os.environ,
        **variables,
        **SYNC_ENVIRONMENT,
        "PYTHONPATH": settings["pythonpath"],
        "LD_LIBRARY_PATH": libraries,
        "VIRTUAL_ENV": ENGINE_VENV,
        "CUDA_VISIBLE_DEVICES": "0",
    }


def engine_command(model: str) -> list[str]:
    return [f"{ENGINE_VENV}/bin/python3", f"{ENGINE_ROOT}/usr/local/bin/vllm", "serve", model, *ENGINE_FLAGS]


def trainer_command(run: Path, model: str, flags: str, recipe: str = RECIPE) -> list[str]:
    return [
        "torchrun", "--nproc_per_node=1", "ranplan/train.py", recipe,
        f"--rollout_server_url=http://localhost:{PORT}",
        f"--output_dir={run}",
        *([f"--model_name_or_path={model}"] if model else []),
        *shlex.split(flags),
    ]  # fmt: skip


def wait_for_server(server: subprocess.Popen, log: Path) -> None:
    """Returns once the server answers its health check; raises with the end of its log if it exits first or
    takes longer than `STARTUP_SECONDS`."""
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"the server exited with {server.returncode}:\n{log.read_text()[-6000:]}")
        try:
            with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(10)
    raise RuntimeError(f"the server did not answer in {STARTUP_SECONDS} s:\n{log.read_text()[-6000:]}")


@app.function(
    image=image,
    gpu=os.environ.get(GPU_VARIABLE, "H200:2"),
    secrets=[secret],
    volumes={WEIGHTS_IN_CONTAINER: weights, CHECKPOINTS_IN_CONTAINER: checkpoints},
    cpu=16,
    memory=131072,
    timeout=24 * 3600,
)
def train(name: str, base: str, flags: str, recipe: str = RECIPE) -> dict:
    """Starts the server from the unpacked engine, runs the trainer against it into the Volume's `runs/<name>`,
    and returns the trainer's exit code with the ends of both logs."""
    run = Path(CHECKPOINTS_IN_CONTAINER) / RUNS_FOLDER / name
    run.parent.mkdir(parents=True, exist_ok=True)
    model = merged_checkpoint_path(base) if base else ""
    settings = unpack_engine()
    # Beside the run's folder: Halo refuses an output folder that already holds a file.
    engine_log = run.with_name(f"{name}.engine.log")
    lines = []
    with engine_log.open("w") as log:
        served = model or yaml.safe_load((Path(WORKSPACE) / recipe).read_text())["model_name_or_path"]
        server = subprocess.Popen(
            engine_command(served), env=engine_environment(settings), cwd=WORKSPACE, stdout=log, stderr=log
        )
        try:
            wait_for_server(server, engine_log)
            trainer_env = {**os.environ, **SYNC_ENVIRONMENT, "CUDA_VISIBLE_DEVICES": "1"}
            command = trainer_command(run, model, flags, recipe)
            with subprocess.Popen(
                command, cwd=WORKSPACE, env=trainer_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            ) as job:
                for line in job.stdout:
                    sys.stdout.write(line)
                    lines.append(line)
        finally:
            server.terminate()
            server.wait(timeout=120)
    checkpoints.commit()
    weights.commit()
    return {"returncode": job.returncode, "log": "".join(lines)[-8000:], "engine_log": engine_log.read_text()[-3000:]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", action="store_true", help="Copy the engine image's packages to the Volume.")
    parser.add_argument("--name", default="", help="Name of the run.")
    parser.add_argument("--base", default="", help="Merged checkpoint on the Volume to start from.")
    parser.add_argument("--recipe", default=RECIPE, help="The run's config, a path in the repository.")
    parser.add_argument("--flags", default="", help="Overrides for the recipe, as --key=value.")
    parser.add_argument("--no-wait", action="store_true", help="Start the run and return.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if args.pack:
        packed = modal.Function.from_name(app.name, "pack_engine").remote()
        logger.info(
            "packed %s: %.1f GB\n%s", ENGINE_TAG, packed["bytes"] / 1e9, json.dumps(packed["settings"], indent=2)
        )
    if not args.name:
        return
    call = modal.Function.from_name(app.name, "train").spawn(args.name, args.base, args.flags, args.recipe)
    logger.info("started %s on Modal; `modal app logs %s` follows it", call.object_id, app.name)
    if args.no_wait:
        return
    result = call.get()
    logger.info("%s\n--- engine\n%s", result["log"], result["engine_log"])
    if result["returncode"] != 0:
        raise SystemExit(result["returncode"])


if __name__ == "__main__":
    main()
