"""Serve a model on Modal from Halo's vLLM image, behind an API key, so the eval command can score it.

    modal deploy -m ranplan.modal_serve                            # Qwen3-4B on one H100
    RANPLAN_SERVE=gemma4-26b modal deploy -m ranplan.modal_serve   # Gemma 4 26B-A4B
    RANPLAN_SERVE=gemma4-26b RANPLAN_CHECKPOINT=<name> modal deploy -m ranplan.modal_serve
    RANPLAN_SERVE=gemma4-26b RANPLAN_ADAPTER=<Hugging Face repository> modal deploy -m ranplan.modal_serve

Run them from the repository root. The third one serves a trained model: the merged checkpoint
`ranplan/modal_merge.py` wrote under `<name>`, with the preset's parsers and template, answering as model
`<name>`. The fourth serves a LoRA adapter beside the preset's base model, answering as the repository's name.
The deploy prints the server's address; `ranplan/modal_eval.py` scores a model behind it, and so does
`ranplan/evaluate.py` on any machine that runs Halo.

The server flags are the ones `docker-compose.vllm.yml` passes, minus the weight-transfer link that only
training needs, so a model answers here the way it does beside the trainer.

HF_TOKEN and VLLM_API_KEY are read from the repository's .env when you deploy. The address is public, so
the deploy stops if VLLM_API_KEY is empty. The server scales to zero after five idle minutes;
`modal app stop ranplan-serve` removes it.
"""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import modal

from ranplan.modal_secrets import REPO_ROOT, secret_from_env_file
from ranplan.modal_volumes import (
    CHECKPOINTS_IN_CONTAINER,
    CHECKPOINTS_VOLUME,
    WEIGHTS_IN_CONTAINER,
    WEIGHTS_VOLUME,
    merged_checkpoint_path,
)

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PORT = 8000
PRESET_VARIABLE = "RANPLAN_SERVE"
CHECKPOINT_VARIABLE = "RANPLAN_CHECKPOINT"
ADAPTER_VARIABLE = "RANPLAN_ADAPTER"
# vLLM refuses an adapter above `--max-lora-rank`, which takes few values. The reported adapter has rank 192.
MAX_LORA_RANK = 256
GPU_VARIABLE = "RANPLAN_GPU"
TEMPLATES_IN_IMAGE = "/jinja-templates"
# The image's PYTHONPATH loads its vLLM patches through a `sitecustomize`, which hides the one Modal's own
# runtime starts from. The build saves the image's value here and clears it; `serve` hands it back to vLLM.
ENGINE_PYTHONPATH_FILE = "/opt/halo-engine-pythonpath"
IDLE_SECONDS = 300
# Gemma 4 26B is about 52 GB of weights to download and load before the first answer.
STARTUP_SECONDS = 30 * 60


@dataclass(frozen=True)
class Preset:
    model: str
    tool_parser: str
    reasoning_parser: str | None = None
    # Path under the repository's `jinja-templates/`.
    chat_template: str | None = None
    gpu: str = "H100"


PRESETS = {
    "qwen3-4b": Preset(model="Qwen/Qwen3-4B-Instruct-2507", tool_parser="hermes"),
    "gemma4-26b": Preset(
        model="google/gemma-4-26B-A4B-it",
        tool_parser="gemma4",
        reasoning_parser="gemma4",
        chat_template="gemma4/gemma4-reasoning-effort.jinja",
    ),
}
DEFAULT_PRESET = "qwen3-4b"


def chosen_preset() -> Preset:
    name = os.environ.get(PRESET_VARIABLE, DEFAULT_PRESET)
    if name not in PRESETS:
        raise SystemExit(f"{PRESET_VARIABLE} must be one of {', '.join(PRESETS)}, got {name!r}")
    return PRESETS[name]


def adapter_name(adapter: str) -> str:
    """The model name a server answers under for the adapter in the Hugging Face repository `adapter`."""
    return adapter.rstrip("/").rsplit("/", 1)[-1]


def serve_command(preset: Preset, api_key: str, checkpoint: str = "", adapter: str = "") -> list[str]:
    """The server's command line for the preset's base model, for the merged checkpoint `checkpoint` of it, or
    for the base with the LoRA adapter of the Hugging Face repository `adapter` beside it."""
    if checkpoint and adapter:
        raise SystemExit(f"set {CHECKPOINT_VARIABLE} or {ADAPTER_VARIABLE}, not both")
    command = [
        "vllm", "serve", merged_checkpoint_path(checkpoint) if checkpoint else preset.model,
        "--port", str(PORT),
        "--api-key", api_key,
        "--dtype", "auto",
        "--moe-backend", "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser", preset.tool_parser,
    ]  # fmt: skip
    if preset.chat_template:
        command += ["--chat-template", f"{TEMPLATES_IN_IMAGE}/{preset.chat_template}"]
    if preset.reasoning_parser:
        command += ["--reasoning-parser", preset.reasoning_parser]
    if checkpoint:
        command += ["--served-model-name", checkpoint]
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", str(MAX_LORA_RANK)]
        command += ["--lora-modules", f"{adapter_name(adapter)}={adapter}"]
    return command


preset = chosen_preset()
app = modal.App("ranplan-serve")

image = (
    # Halo's vLLM image has `python3` only, and Modal looks for `python`.
    modal.Image.from_registry(
        VLLM_IMAGE, setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python"]
    )
    .entrypoint([])
    .run_commands(f'printf %s "$PYTHONPATH" > {ENGINE_PYTHONPATH_FILE}')
    .env(
        {
            "PYTHONPATH": "",
            "HF_HOME": WEIGHTS_IN_CONTAINER,
            PRESET_VARIABLE: os.environ.get(PRESET_VARIABLE, DEFAULT_PRESET),
            CHECKPOINT_VARIABLE: os.environ.get(CHECKPOINT_VARIABLE, ""),
            ADAPTER_VARIABLE: os.environ.get(ADAPTER_VARIABLE, ""),
        }
    )
    .add_local_dir(REPO_ROOT / "jinja-templates", TEMPLATES_IN_IMAGE)
)
# The address is public, so a deploy without a server key stops here.
secret = secret_from_env_file(("HF_TOKEN", "VLLM_API_KEY"), required=("VLLM_API_KEY",))
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True, version=2)
checkpoints = modal.Volume.from_name(CHECKPOINTS_VOLUME, create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu=os.environ.get(GPU_VARIABLE, preset.gpu),
    volumes={WEIGHTS_IN_CONTAINER: weights, CHECKPOINTS_IN_CONTAINER: checkpoints},
    secrets=[secret],
    timeout=24 * 3600,
    scaledown_window=IDLE_SECONDS,
    max_containers=1,
)
@modal.concurrent(max_inputs=128)
@modal.web_server(port=PORT, startup_timeout=STARTUP_SECONDS)
def serve() -> None:
    engine_env = {**os.environ, "PYTHONPATH": Path(ENGINE_PYTHONPATH_FILE).read_text()}
    command = serve_command(
        preset,
        os.environ["VLLM_API_KEY"],
        os.environ.get(CHECKPOINT_VARIABLE, ""),
        os.environ.get(ADAPTER_VARIABLE, ""),
    )
    subprocess.Popen(command, env=engine_env)
