"""Serve a model on Modal from Halo's vLLM image, behind an API key, so the eval command can score it.

    modal deploy ranplan/modal_serve.py                            # Qwen3-4B on one H100
    RANPLAN_SERVE=gemma4-26b modal deploy ranplan/modal_serve.py   # Gemma 4 26B-A4B

The deploy prints the server's address. Score against it from any machine that has this repository:

    python ranplan/evaluate.py --model <served name> --base_url https://<address>/v1 \\
        --data data/scenarios --out <folder>

The server flags are the ones `docker-compose.vllm.yml` passes, minus the weight-transfer link that only
training needs, so a model answers here the way it does beside the trainer.

HF_TOKEN and VLLM_API_KEY are read from the repository's .env when you deploy. The address is public, so
the deploy stops if VLLM_API_KEY is empty. The server scales to zero after ten idle minutes;
`modal app stop ranplan-serve` removes it.
"""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PORT = 8000
PRESET_VARIABLE = "RANPLAN_SERVE"
GPU_VARIABLE = "RANPLAN_GPU"
TEMPLATES_IN_IMAGE = "/jinja-templates"
SECRET_NAMES = ("HF_TOKEN", "VLLM_API_KEY")
IDLE_SECONDS = 600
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


def serve_command(preset: Preset, api_key: str) -> list[str]:
    command = [
        "vllm", "serve", preset.model,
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
    return command


def read_env_file(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name and not name.startswith("#"):
            values[name.strip()] = value.strip().strip("\"'")
    return values


def deploy_secrets(env_file: Path) -> dict[str, str]:
    values = read_env_file(env_file) if env_file.is_file() else {}
    secrets = {name: os.environ.get(name) or values.get(name, "") for name in SECRET_NAMES}
    if not secrets["VLLM_API_KEY"]:
        raise SystemExit(f"Set VLLM_API_KEY in {env_file}: the server's address is public.")
    return secrets


preset = chosen_preset()
app = modal.App("ranplan-serve")

if modal.is_local():
    repo_root = Path(__file__).resolve().parent.parent
    secret = modal.Secret.from_dict(deploy_secrets(repo_root / ".env"))
    image = (
        # Halo's vLLM image has `python3` only, and Modal looks for `python`.
        modal.Image.from_registry(
            VLLM_IMAGE, setup_dockerfile_commands=["RUN ln -sf /usr/bin/python3 /usr/local/bin/python"]
        )
        .entrypoint([])
        .env({PRESET_VARIABLE: os.environ.get(PRESET_VARIABLE, DEFAULT_PRESET)})
        .add_local_dir(repo_root / "jinja-templates", TEMPLATES_IN_IMAGE)
    )
else:
    secret = modal.Secret.from_dict({})
    image = modal.Image.from_registry(VLLM_IMAGE)

weights = modal.Volume.from_name("ranplan-hf-cache", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu=os.environ.get(GPU_VARIABLE, preset.gpu),
    volumes={"/root/.cache/huggingface": weights},
    secrets=[secret],
    timeout=24 * 3600,
    scaledown_window=IDLE_SECONDS,
    max_containers=1,
)
@modal.concurrent(max_inputs=128)
@modal.web_server(port=PORT, startup_timeout=STARTUP_SECONDS)
def serve() -> None:
    subprocess.Popen(serve_command(preset, os.environ["VLLM_API_KEY"]))
