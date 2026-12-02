import importlib
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")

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


def test_deploy_stops_without_a_server_key(modal_serve, monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_API_KEY")
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=hf_x\nVLLM_API_KEY=\n")
    with pytest.raises(SystemExit, match="VLLM_API_KEY"):
        modal_serve.deploy_secrets(env_file)

    env_file.write_text('# comment\nHF_TOKEN=hf_x\nVLLM_API_KEY="from-file"\nOTHER=1\n')
    assert modal_serve.deploy_secrets(env_file) == {"HF_TOKEN": "hf_x", "VLLM_API_KEY": "from-file"}


def test_an_unknown_preset_is_refused(modal_serve, monkeypatch):
    monkeypatch.setenv("RANPLAN_SERVE", "gemma")
    with pytest.raises(SystemExit, match="RANPLAN_SERVE"):
        modal_serve.chosen_preset()
