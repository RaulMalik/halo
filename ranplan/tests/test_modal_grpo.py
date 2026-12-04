import json
from pathlib import Path

import pytest

pytest.importorskip("modal")
for folder in ("scenarios", "ballerup-free"):
    if not (Path(__file__).resolve().parents[2] / "data" / folder).is_dir():
        pytest.skip(f"the launcher packs data/{folder}", allow_module_level=True)

from ranplan import modal_grpo  # noqa: E402

SETTINGS = {
    "pythonpath": "/opt/vllm_patches:/opt/nccl_compat",
    "library_path": "/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
    "cuda_libraries": "usr/local/cuda-13.0/targets/x86_64-linux/lib",
    "variables": {
        "VLLM_NCCL_SO_PATH": "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    },
}


def test_the_server_gets_the_engine_images_paths_and_none_of_the_trainers(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/workspace")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib/python3.12/dist-packages/torch/lib")
    monkeypatch.setenv("HF_HOME", "/mnt/hf")
    env = modal_grpo.engine_environment(SETTINGS)
    assert env["PYTHONPATH"] == "/opt/vllm_patches:/opt/nccl_compat"
    assert env["LD_LIBRARY_PATH"] == (
        "/usr/local/nvidia/lib64:/opt/engine-root/usr/local/cuda-13.0/targets/x86_64-linux/lib"
    )
    assert env["VLLM_NCCL_SO_PATH"] == (
        "/opt/engine-root/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
    )
    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "1" and env["HF_HOME"] == "/mnt/hf"
    assert env["CUDA_VISIBLE_DEVICES"] == "0" and env["NCCL_NET"] == "Socket"


def test_the_server_runs_from_the_venv_and_takes_weight_pushes():
    command = modal_grpo.engine_command("/mnt/checkpoints/merged/base")
    assert command[:4] == [
        "/opt/engine-venv/bin/python3", "/opt/engine-root/usr/local/bin/vllm", "serve", "/mnt/checkpoints/merged/base"
    ]  # fmt: skip
    assert json.loads(command[command.index("--weight-transfer-config") + 1]) == {"backend": "nccl"}
    assert command[command.index("--tool-call-parser") + 1] == "gemma4"
    assert command[command.index("--moe-backend") + 1] == "triton"


def test_the_trainer_meets_the_server_on_localhost_and_starts_from_the_base_it_serves():
    run = Path("/mnt/checkpoints/runs/r")
    command = modal_grpo.trainer_command(run, "/mnt/checkpoints/merged/base", "--max_steps=24 --learning_rate=1e-5")
    assert command[:4] == ["torchrun", "--nproc_per_node=1", "ranplan/train.py", modal_grpo.RECIPE]
    assert "--rollout_server_url=http://localhost:8000" in command and f"--output_dir={run}" in command
    assert "--model_name_or_path=/mnt/checkpoints/merged/base" in command
    assert command[-2:] == ["--max_steps=24", "--learning_rate=1e-5"]
    assert not any(part.startswith("--model_name_or_path") for part in modal_grpo.trainer_command(run, "", ""))
    assert modal_grpo.trainer_command(run, "", "", "ranplan/configs/other.yaml")[3] == "ranplan/configs/other.yaml"


def test_unpacking_builds_a_venv_whose_site_packages_are_the_engines(tmp_path, monkeypatch):
    image = tmp_path / "image"
    for path in modal_grpo.ENGINE_PATHS:
        target = image / path
        if path.endswith(("-packages", "patches", "compat", "halo")):
            target.mkdir(parents=True)
            (target / "marker.py").write_text(path)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(path)
    archive, settings = tmp_path / "engine.tar", tmp_path / "engine.json"
    modal_grpo.subprocess.run(["tar", "-cf", str(archive), "-C", str(image), *modal_grpo.ENGINE_PATHS], check=True)
    settings.write_text(json.dumps(SETTINGS))
    opt = tmp_path / "opt"
    opt.mkdir()
    monkeypatch.setattr(modal_grpo, "ENGINE_ARCHIVE", str(archive))
    monkeypatch.setattr(modal_grpo, "ENGINE_SETTINGS", str(settings))
    monkeypatch.setattr(modal_grpo, "ENGINE_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(modal_grpo, "ENGINE_VENV", str(tmp_path / "venv"))
    monkeypatch.setattr(modal_grpo, "ENGINE_OPT_ROOT", str(tmp_path))

    assert modal_grpo.unpack_engine() == SETTINGS
    site = tmp_path / "venv" / "lib" / "python3.12" / "site-packages"
    assert (site / "marker.py").read_text() == modal_grpo.SITE_PACKAGES
    assert (site / "engine_system_packages.pth").read_text().strip() == str(
        tmp_path / "root" / modal_grpo.SYSTEM_PACKAGES
    )
    assert "include-system-site-packages = false" in (tmp_path / "venv" / "pyvenv.cfg").read_text()
    assert (opt / "vllm_patches" / "marker.py").read_text() == "opt/vllm_patches"
    # A container that is reused finds the venv and unpacks nothing again.
    archive.unlink()
    assert modal_grpo.unpack_engine() == SETTINGS
