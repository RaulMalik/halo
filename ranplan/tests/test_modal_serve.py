import importlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")

from ranplan.modal_secrets import named_keys  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def modal_serve(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "test-key")
    monkeypatch.delenv("RANPLAN_SERVE", raising=False)
    sys.modules.pop("ranplan.modal_serve", None)
    yield importlib.import_module("ranplan.modal_serve")
    sys.modules.pop("ranplan.modal_serve", None)


def test_every_preset_template_is_in_the_repository(modal_serve):
    for name, preset in modal_serve.PRESETS.items():
        if preset.chat_template:
            assert (REPO_ROOT / "jinja-templates" / preset.chat_template).is_file(), name


def test_serve_command_keys_the_server_and_names_the_parsers(modal_serve):
    command = modal_serve.serve_command(modal_serve.PRESETS["gemma4-26b"], "secret")
    assert command[:3] == ["vllm", "serve", "google/gemma-4-26B-A4B-it"]
    assert command[command.index("--api-key") + 1] == "secret"
    assert command[command.index("--tool-call-parser") + 1] == "gemma4"
    assert command[command.index("--reasoning-parser") + 1] == "gemma4"
    assert command[command.index("--chat-template") + 1] == "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"

    qwen = modal_serve.serve_command(modal_serve.PRESETS["qwen3-4b"], "secret")
    assert qwen[qwen.index("--tool-call-parser") + 1] == "hermes"
    assert "--chat-template" not in qwen and "--reasoning-parser" not in qwen


def test_a_checkpoint_is_served_from_the_volume_under_its_own_name(modal_serve):
    preset = modal_serve.PRESETS["gemma4-26b"]
    command = modal_serve.serve_command(preset, "secret", checkpoint="main-step200")
    assert command[:3] == ["vllm", "serve", "/mnt/checkpoints/merged/main-step200"]
    assert command[command.index("--served-model-name") + 1] == "main-step200"
    assert command[command.index("--chat-template") + 1] == "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
    assert "--served-model-name" not in modal_serve.serve_command(preset, "secret")


def test_an_adapter_is_served_beside_the_base_under_the_name_of_its_repository(modal_serve):
    preset = modal_serve.PRESETS["gemma4-26b"]
    command = modal_serve.serve_command(preset, "secret", adapter="someone/mast-planning")
    assert command[:3] == ["vllm", "serve", "google/gemma-4-26B-A4B-it"]
    assert "--enable-lora" in command and "--served-model-name" not in command
    assert command[command.index("--lora-modules") + 1] == "mast-planning=someone/mast-planning"
    assert int(command[command.index("--max-lora-rank") + 1]) >= 192
    assert "--enable-lora" not in modal_serve.serve_command(preset, "secret")
    with pytest.raises(SystemExit, match="not both"):
        modal_serve.serve_command(preset, "secret", checkpoint="main-step200", adapter="someone/mast-planning")


def test_a_required_key_left_empty_stops_the_run(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=hf_x\nVLLM_API_KEY=\n")
    with pytest.raises(SystemExit, match="VLLM_API_KEY"):
        named_keys(("HF_TOKEN", "VLLM_API_KEY"), required=("VLLM_API_KEY",), env_file=env_file)

    env_file.write_text('# comment\nHF_TOKEN=hf_x\nVLLM_API_KEY="from-file"\nOTHER=1\n')
    keys = named_keys(("HF_TOKEN", "VLLM_API_KEY"), required=("VLLM_API_KEY",), env_file=env_file)
    assert keys == {"HF_TOKEN": "hf_x", "VLLM_API_KEY": "from-file"}


def test_an_unknown_preset_is_refused(modal_serve, monkeypatch):
    monkeypatch.setenv("RANPLAN_SERVE", "gemma")
    with pytest.raises(SystemExit, match="RANPLAN_SERVE"):
        modal_serve.chosen_preset()
