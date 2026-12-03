from pathlib import Path

import pytest

pytest.importorskip("modal")
if not (Path(__file__).resolve().parents[2] / "data" / "expert").is_dir():
    pytest.skip("the launcher packs data/expert, which ranplan.expert writes", allow_module_level=True)

from ranplan import modal_sft  # noqa: E402


def test_the_last_checkpoint_is_the_highest_step_not_the_last_name(tmp_path):
    for step in (50, 100, 362, 9):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert modal_sft.last_checkpoint(tmp_path).name == "checkpoint-362"
    assert modal_sft.last_checkpoint(tmp_path / "missing") is None


def test_publishing_copies_the_adapter_and_ships_the_rollout_template(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r"
    checkpoint = run / "checkpoint-7"
    checkpoint.mkdir(parents=True)
    for file in modal_sft.ADAPTER_FILES:
        (checkpoint / file).write_text(f"{file} from the run")
    workspace = tmp_path / "workspace"
    (workspace / "templates").mkdir(parents=True)
    (workspace / "templates" / "rollout.jinja").write_text("the rollout template")
    recipe = workspace / "recipe.yaml"
    recipe.write_text("chat_template: templates/rollout.jinja\n")
    monkeypatch.setattr(modal_sft, "WORKSPACE", str(workspace))
    monkeypatch.setattr(modal_sft, "CHECKPOINTS_IN_CONTAINER", str(tmp_path / "volume"))

    assert modal_sft.publish_adapter(run, recipe, "r") == "checkpoint-7"
    published = tmp_path / "volume" / "adapters" / "r"
    assert (published / "adapter_config.json").read_text() == "adapter_config.json from the run"
    assert (published / "chat_template.jinja").read_text() == "the rollout template"
    with pytest.raises(RuntimeError, match="no checkpoint"):
        modal_sft.publish_adapter(tmp_path / "runs" / "empty", recipe, "r")
