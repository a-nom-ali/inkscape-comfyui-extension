import json
from pathlib import Path

import pytest

from comfyui_ext.detect import WorkflowFormatError
from comfyui_ext.model import FieldRef, ImageInputSpec
from comfyui_ext.registry import (
    apply_manifest,
    default_bundled_workflow_dir,
    default_workflow_id_name,
    load_profile_from_path,
    manifest_path_for,
    scan_workflows,
)


MINIMAL_WORKFLOW = {
    "1": {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": "hello", "clip": ["9", 1]},
    },
    "2": {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": "bad", "clip": ["9", 1]},
    },
    "3": {
        "class_type": "KSampler",
        "inputs": {
            "seed": 5,
            "steps": 20,
            "cfg": 7.0,
            "denoise": 1.0,
            "positive": ["1", 0],
            "negative": ["2", 0],
            "latent_image": ["4", 0],
        },
    },
    "4": {
        "class_type": "EmptyLatentImage",
        "inputs": {"width": 512, "height": 512, "batch_size": 1},
    },
}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class TestNaming:
    def test_manifest_path_replaces_json_suffix(self):
        assert manifest_path_for(Path("dir/basic.api.json")) == Path(
            "dir/basic.api.comfyui.json"
        )

    def test_default_workflow_id_name(self):
        workflow_id, name = default_workflow_id_name(
            Path("workflow-basic-sdxl-test.api.json")
        )
        assert workflow_id == "workflow-basic-sdxl-test.api.json"
        assert name == "Basic Sdxl Test"

    def test_default_name_strips_api_suffix(self):
        _, name = default_workflow_id_name(Path("basic.api.json"))
        assert name == "Basic"


class TestLoadProfile:
    def test_load_minimal(self, tmp_path):
        path = tmp_path / "basic.api.json"
        write_json(path, MINIMAL_WORKFLOW)
        profile = load_profile_from_path(path)
        assert profile.workflow_id == "basic.api.json"
        assert profile.prompts["positive"] == (FieldRef("1", "text"),)
        assert profile.prompts["negative"] == (FieldRef("2", "text"),)
        assert profile.controls["seed"] == FieldRef("3", "seed")

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_profile_from_path(tmp_path / "nope.json")

    def test_invalid_json_raises_format_error(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{nope", encoding="utf-8")
        with pytest.raises(WorkflowFormatError, match="Invalid JSON"):
            load_profile_from_path(path)

    def test_ui_format_raises_format_error(self, tmp_path):
        path = tmp_path / "ui.json"
        write_json(path, {"nodes": [], "links": [], "last_node_id": 1})
        with pytest.raises(WorkflowFormatError, match="UI format"):
            load_profile_from_path(path)


class TestManifests:
    def make_profile(self, tmp_path):
        path = tmp_path / "basic.api.json"
        write_json(path, MINIMAL_WORKFLOW)
        return load_profile_from_path(path)

    def test_sidecar_metadata_and_defaults(self, tmp_path):
        path = tmp_path / "basic.api.json"
        write_json(path, MINIMAL_WORKFLOW)
        write_json(path.with_suffix(".comfyui.json"), {
            "schema": 1,
            "name": "My Workflow",
            "description": "Help text",
            "order": 5,
            "defaults": {"positive_prompt": "default cat", "cfg_scale": 9.0},
        })
        profile = load_profile_from_path(path)
        assert profile.name == "My Workflow"
        assert profile.description == "Help text"
        assert profile.order == 5
        assert profile.defaults == {
            "positive_prompt": "default cat", "cfg_scale": 9.0
        }
        assert profile.warnings == []

    def test_manifest_overrides_prompts_controls_inputs(self, tmp_path):
        workflow = dict(MINIMAL_WORKFLOW)
        workflow["38"] = {
            "class_type": "LoadImage",
            "inputs": {"image": "x.png", "upload": "image"},
        }
        workflow["3"] = {
            "class_type": "KSampler",
            "inputs": {
                **workflow["3"]["inputs"],
                "latent_image": ["38", 0],
            },
        }
        path = tmp_path / "custom.json"
        write_json(path, workflow)
        manifest = {
            "schema": 1,
            "prompts": {"negative": None, "positive": {"node": "1", "fields": ["text"]}},
            "controls": {"steps": None, "seed": {"node": "3", "field": "seed"}},
            "inputs": {
                "image": {"node": "38", "field": "image", "label": "Art"},
                "mask": {"node": "38", "field": "image", "required": False, "match": "__mask"},
            },
        }
        profile = load_profile_from_path(path)
        warnings = apply_manifest(profile, manifest)
        assert not warnings
        assert "negative" not in profile.prompts
        assert profile.prompts["positive"] == (FieldRef("1", "text"),)
        assert "steps" not in profile.controls
        assert profile.controls["seed"] == FieldRef("3", "seed")
        assert profile.inputs[0].role == "image"
        assert profile.inputs[0].label == "Art"
        assert profile.inputs[1] == ImageInputSpec(
            role="mask", node_id="38", field="image",
            required=False, label="", match="__mask",
        )

    def test_manifest_invalid_refs_warn_and_keep_detection(self, tmp_path):
        profile = self.make_profile(tmp_path)
        original = profile.controls["seed"]
        warnings = apply_manifest(profile, {
            "schema": 2,
            "unknown_key": True,
            "prompts": {"positive": {"node": "99", "fields": ["text"]}},
            "controls": {"seed": {"node": "3", "field": "nope"}, "bogus": {"node": "3", "field": "seed"}},
            "inputs": {"image": {"node": "404", "field": "image"}},
            "defaults": [],
        })
        joined = " ".join(warnings)
        assert "schema" in joined
        assert "Unknown manifest key" in joined
        assert "missing field 99.text" in joined
        assert "missing field 3.nope" in joined
        assert "control 'bogus'" in joined
        assert "missing field 404.image" in joined
        assert "'defaults'" in joined
        assert profile.prompts["positive"] == (FieldRef("1", "text"),)
        assert profile.controls["seed"] == original

    def test_manifest_wrong_types_warn(self, tmp_path):
        profile = self.make_profile(tmp_path)
        warnings = apply_manifest(profile, {
            "prompts": [],
            "controls": "nope",
            "inputs": [],
            "defaults": "nope",
        })
        assert len(warnings) == 4

    def test_malformed_sidecar_json_becomes_warning(self, tmp_path):
        path = tmp_path / "basic.api.json"
        write_json(path, MINIMAL_WORKFLOW)
        path.with_suffix(".comfyui.json").write_text("{bad", encoding="utf-8")
        profile = load_profile_from_path(path)
        assert any("Invalid manifest" in warning for warning in profile.warnings)


class TestScanWorkflows:
    def test_scan_valid_and_invalid_files(self, tmp_path):
        bundled = tmp_path / "bundled"
        user = tmp_path / "user"
        write_json(bundled / "a.json", MINIMAL_WORKFLOW)
        write_json(user / "b.json", MINIMAL_WORKFLOW)
        (user / "broken.json").write_text("{bad", encoding="utf-8")
        write_json(user / "ui.json", {"nodes": [], "links": []})
        write_json(user / "a.comfyui.json", {"schema": 1})

        registry = scan_workflows([("bundled", bundled), ("user", user)])
        ids = [p.workflow_id for p in registry.profiles]
        assert ids == ["a.json", "b.json"]
        assert registry.get("a.json").source == "bundled"
        assert registry.get("b.json").source == "user"
        issue_names = {Path(issue.path).name for issue in registry.issues}
        assert issue_names == {"broken.json", "ui.json"}

    def test_user_overrides_bundled_same_filename(self, tmp_path):
        bundled = tmp_path / "bundled"
        user = tmp_path / "user"
        write_json(bundled / "same.json", MINIMAL_WORKFLOW)
        write_json(user / "same.json", MINIMAL_WORKFLOW)
        write_json(user / "same.comfyui.json", {"schema": 1, "name": "User Version"})
        registry = scan_workflows([("bundled", bundled), ("user", user)])
        assert len(registry.profiles) == 1
        profile = registry.profiles[0]
        assert profile.source == "user"
        assert profile.name == "User Version"

    def test_sorting_by_order_then_name(self, tmp_path):
        directory = tmp_path / "wf"
        write_json(directory / "z.json", MINIMAL_WORKFLOW)
        write_json(directory / "a.json", MINIMAL_WORKFLOW)
        write_json(directory / "m.json", MINIMAL_WORKFLOW)
        write_json(directory / "m.comfyui.json", {"schema": 1, "name": "First", "order": 1})
        registry = scan_workflows([("user", directory)])
        assert [p.name for p in registry.profiles][0] == "First"
        assert [p.workflow_id for p in registry.profiles] == [
            "m.json", "a.json", "z.json"
        ]

    def test_ignores_missing_directories(self, tmp_path):
        registry = scan_workflows([("user", tmp_path / "missing")])
        assert registry.profiles == []
        assert registry.issues == []

    def test_find_by_id_or_name(self, tmp_path):
        directory = tmp_path / "wf"
        write_json(directory / "a.json", MINIMAL_WORKFLOW)
        write_json(directory / "a.comfyui.json", {"schema": 1, "name": "Alpha"})
        registry = scan_workflows([("user", directory)])
        assert registry.find("Alpha").workflow_id == "a.json"
        assert registry.find("a.json").workflow_id == "a.json"
        assert registry.find("alpha").workflow_id == "a.json"
        assert registry.find("missing") is None

    def test_real_bundled_workflows(self):
        registry = scan_workflows([("bundled", default_bundled_workflow_dir())])
        assert len(registry.profiles) == 5
        assert len(registry.issues) == 1
