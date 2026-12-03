import pytest

pytest.importorskip("modal")

from ranplan import modal_merge  # noqa: E402
from ranplan.modal_volumes import merged_checkpoint_path  # noqa: E402


def test_the_merge_reads_the_uploaded_adapter_and_writes_where_the_server_looks():
    command = modal_merge.merge_command("main-step200", "--streaming --quiet")
    assert command[:2] == ["python", "scripts/after_training/merge_peft_adapters.py"]
    assert command[command.index("--adapter_dir") + 1] == "/mnt/checkpoints/adapters/main-step200"
    assert command[command.index("--output_dir") + 1] == merged_checkpoint_path("main-step200")
    assert command[-2:] == ["--streaming", "--quiet"]


def test_a_folder_that_is_not_a_saved_adapter_is_refused_before_any_upload(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    with pytest.raises(SystemExit, match=r"adapter_model\.safetensors"):
        modal_merge.upload_adapter(tmp_path, "main-step200")
