import json

from comfyui_ext.model import GenerationParams
from comfyui_ext.settings import DEFAULT_SETTINGS, SettingsStore


class TestSettingsStore:
    def test_missing_file_uses_defaults(self, tmp_path):
        store = SettingsStore(tmp_path / "missing.json")
        assert store.api_url == DEFAULT_SETTINGS["api_url"]
        assert store.timeout == 600.0
        assert store.last_workflow_id is None
        assert store.output_defaults() == {"batch": 1, "columns": 4, "gap": 1.0}

    def test_load_partial_and_merge_nested(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({
            "api_url": "http://example:8188",
            "output": {"batch": 3},
            "unknown": 1,
        }), encoding="utf-8")
        store = SettingsStore(path)
        assert store.api_url == "http://example:8188"
        assert store.output_defaults() == {"batch": 3, "columns": 4, "gap": 1.0}
        assert "unknown" not in store.data

    def test_corrupt_file_uses_defaults(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text("{bad", encoding="utf-8")
        assert SettingsStore(path).api_url == DEFAULT_SETTINGS["api_url"]

    def test_save_and_reload(self, tmp_path):
        path = tmp_path / "settings.json"
        store = SettingsStore(path)
        params = GenerationParams(
            positive_prompt="cat", negative_prompt="dog", cfg_scale=8.5,
            denoise=0.4, seed=123, steps=25, guidance=2.5, batch=3,
            columns=2, gap=1.5, timeout=90.0,
        )
        store.store_workflow_params("wf.json", params)
        store.update_connection("http://localhost:8188", 90.0)
        store.save()

        loaded = SettingsStore(path)
        assert loaded.last_workflow_id == "wf.json"
        assert loaded.api_url == "http://localhost:8188"
        assert loaded.timeout == 90.0
        assert loaded.output_defaults() == {"batch": 3, "columns": 2, "gap": 1.5}
        saved = loaded.saved_workflow_params("wf.json")
        assert saved["positive_prompt"] == "cat"
        assert saved["seed"] == 123
        assert saved["guidance"] == 2.5

    def test_saved_params_unknown_workflow_empty(self, tmp_path):
        store = SettingsStore(tmp_path / "s.json")
        assert not store.saved_workflow_params("nope")

    def test_invalid_numeric_settings_fall_back(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text(json.dumps({"timeout": "oops", "availability_timeout": []}), encoding="utf-8")
        store = SettingsStore(path)
        assert store.timeout == 600.0
        assert store.availability_timeout == 15.0

    def test_save_failure_is_suppressed(self, tmp_path):
        store = SettingsStore(tmp_path)
        store.save()
        assert store.data
