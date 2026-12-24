"""Tests for the thin Sanctuary adapter. The integration tests need the global fine-tuning-language-models skill."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
FORGE = SKILL / "scripts" / "forge.py"
sys.path.insert(0, str(SKILL / "scripts"))

import forge
import forge_dataset_builder


def fake_skill(folder, version='{"skill_version": "1.0.0", "contract_version": 1}'):
    (folder / "scripts").mkdir(parents=True)
    (folder / "scripts/train.py").write_text(f"print('''{version}''')")
    return folder


@pytest.fixture
def shared(monkeypatch):
    monkeypatch.delenv(forge.OVERRIDE, raising=False)
    try:
        return forge.find_skill()
    except forge.SharedSkillError:
        pytest.skip("fine-tuning-language-models is not installed globally")


def run(*args, cwd):
    return subprocess.run([sys.executable, str(FORGE), *args], cwd=cwd, capture_output=True, text=True, timeout=60)


def test_missing_skill_gives_the_install_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(forge.OVERRIDE, str(tmp_path))
    assert forge.main(["path"]) == forge.EXIT_UNAVAILABLE
    assert "apm install --global" in capsys.readouterr().err


@pytest.mark.parametrize("version", ["no json", "{}", '{"skill_version": "0.9.0", "contract_version": 1}',
                                     '{"skill_version": "2.0.0", "contract_version": 2}'])
def test_incompatible_skill_is_refused(tmp_path, version):
    with pytest.raises(forge.SharedSkillError):
        forge.check_version(fake_skill(tmp_path / "s", version))


def test_only_global_folders_are_searched(tmp_path, monkeypatch):
    monkeypatch.delenv(forge.OVERRIDE, raising=False)
    project = tmp_path / "project"
    fake_skill(project / ".claude/skills" / forge.SHARED)
    monkeypatch.chdir(project)
    home = tmp_path / "home"
    with pytest.raises(forge.SharedSkillError):
        forge.find_skill(home)
    installed = fake_skill(home / ".agents/skills" / forge.SHARED)
    assert forge.find_skill(home) == installed


def test_caller_arguments_replace_defaults(tmp_path):
    command = forge.command_for("modelfile", tmp_path, ["--gguf", "m", "-o", "x", "--system=Hi"])
    assert command[2:] == ["--gguf", "m", "-o", "x", "--system=Hi"]
    assert "--system-file" in forge.command_for("modelfile", tmp_path, ["--gguf", "m"])


def test_persona_reaches_dataset_payloads_and_modelfile(shared, tmp_path):
    assert forge_dataset_builder.SYSTEM_PROMPT.startswith("You are GUARDIAN-01")
    assert run("eval-payloads", cwd=tmp_path).returncode == 0
    payload = json.loads((tmp_path / "forge/eval/payloads/identity.json").read_text())
    assert payload["messages"][0]["content"] == forge_dataset_builder.SYSTEM_PROMPT
    assert run("modelfile", "--gguf", "m.gguf", cwd=tmp_path).returncode == 0
    assert "GUARDIAN-01" in (tmp_path / "forge/Modelfile").read_text()


def test_built_dataset_validates_and_every_profile_resolves(shared, tmp_path):
    yaml = pytest.importorskip("yaml")
    (tmp_path / "protocols").mkdir()
    (tmp_path / "protocols/one.md").write_text("# One\n\n" + "Synthetic doctrine text. " * 10)
    built = subprocess.run([sys.executable, str(SKILL / "scripts/forge_dataset_builder.py")], cwd=tmp_path, capture_output=True)
    assert built.returncode == 0
    assert run("validate", "forge/data/train.jsonl", cwd=tmp_path).returncode == 0
    for profile in yaml.safe_load((SKILL / "assets/configs/forge_config.yaml").read_text())["profiles"]:
        result = run("train", "--profile", profile, "--dry-run", cwd=tmp_path)
        assert result.returncode == 0 and json.loads(result.stdout)["resolved"]["blockers"] == []
