import io

import inkex
import pytest

import comfyui_extension
from comfyui_extension import ComfyUIExtension
from comfyui_ext.settings import SettingsStore


SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" '
    'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">'
    '<g id="layer1" inkscape:groupmode="layer"><rect id="a" width="10" height="10"/></g>'
    '</svg>'
)


def make_extension(args):
    extension = ComfyUIExtension()
    extension.parse_arguments([*args])
    extension.svg = inkex.load_svg(io.StringIO(SVG)).getroot()
    extension.options.input_file = "input.svg"
    return extension


def patch_settings(monkeypatch, tmp_path):
    settings_path = tmp_path / "settings.json"
    user_dir = tmp_path / "user_workflows"
    monkeypatch.setattr(
        comfyui_extension, "SettingsStore", lambda: SettingsStore(settings_path)
    )
    monkeypatch.setattr(
        comfyui_extension, "default_user_workflow_dir", lambda: user_dir
    )
    return settings_path, user_dir


class TestHeadlessExtension:
    def test_headless_run_saves_settings(self, tmp_path, monkeypatch):
        settings_path, _ = patch_settings(monkeypatch, tmp_path)
        captured = {}

        def fake_run_generation_job(**kwargs):
            captured.update(kwargs)
            return []

        monkeypatch.setattr(
            comfyui_extension, "run_generation_job", fake_run_generation_job
        )
        extension = make_extension([
            "--no-gui",
            "--workflow=basic.api.json",
            "--positive_prompt=cli cat",
            "--cfg_scale=8.5",
            "--seed=0",
            "--batch=3",
        ])
        extension.effect()

        assert captured["profile"].workflow_id == "basic.api.json"
        params = captured["params"]
        assert params.positive_prompt == "cli cat"
        assert params.cfg_scale == 8.5
        assert params.seed == 0
        assert params.batch == 3

        loaded = SettingsStore(settings_path)
        assert loaded.last_workflow_id == "basic.api.json"
        assert loaded.output_defaults()["batch"] == 3
        assert loaded.saved_workflow_params("basic.api.json")["positive_prompt"] == "cli cat"

    def test_cli_validation_failure_aborts(self, tmp_path, monkeypatch):
        patch_settings(monkeypatch, tmp_path)
        monkeypatch.setattr(
            comfyui_extension, "run_generation_job",
            lambda **kwargs: pytest.fail("should not run"),
        )
        extension = make_extension([
            "--no-gui", "--workflow=basic.api.json", "--positive_prompt=   ",
        ])
        with pytest.raises(inkex.AbortExtension, match="positive prompt"):
            extension.effect()

    def test_unknown_workflow_lists_available(self, tmp_path, monkeypatch):
        patch_settings(monkeypatch, tmp_path)
        extension = make_extension(["--no-gui", "--workflow=missing"])
        with pytest.raises(inkex.AbortExtension, match="not found"):
            extension.effect()

    def test_workflow_path_outside_registry(self, tmp_path, monkeypatch):
        patch_settings(monkeypatch, tmp_path)
        workflow_path = tmp_path / "extra.json"
        workflow_path.write_text(
            '{"1":{"class_type":"CLIPTextEncode","inputs":{"text":"x","clip":["9",1]}},'
            '"3":{"class_type":"KSampler","inputs":{"seed":1,"steps":1,"cfg":1.0,'
            '"positive":["1",0]}}}',
            encoding="utf-8",
        )
        captured = {}
        monkeypatch.setattr(
            comfyui_extension, "run_generation_job",
            lambda **kwargs: captured.update(kwargs) or [],
        )
        extension = make_extension([
            "--no-gui", f"--workflow_path={workflow_path}",
        ])
        extension.effect()
        assert captured["profile"].workflow_id == "extra.json"

    def test_image_workflow_requires_selection_headless(self, tmp_path, monkeypatch):
        patch_settings(monkeypatch, tmp_path)
        extension = make_extension(["--no-gui", "--workflow=img2img.api.json"])
        with pytest.raises(inkex.AbortExtension, match="Input Image"):
            extension.effect()
