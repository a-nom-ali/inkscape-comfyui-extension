"""User settings and workflow directory helpers."""

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import inkex

from .model import GenerationParams


DEFAULT_SETTINGS: Dict[str, Any] = {
    "api_url": "http://127.0.0.1:8188/",
    "timeout": 600.0,
    "availability_timeout": 15.0,
    "last_workflow_id": None,
    "output": {"batch": 1, "columns": 4, "gap": 1.0},
    "workflows": {},
}


def get_user_extensions_dir() -> Path:
    """Returns the current Inkscape user extensions directory."""
    getter = getattr(getattr(inkex, "utils", None), "get_user_directory", None)
    if callable(getter):
        found = getter()
        if found:
            return Path(found)

    profile_dir = os.environ.get("INKSCAPE_PROFILE_DIR")
    if profile_dir:
        return Path(profile_dir) / "extensions"
    if os.name == "nt" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "inkscape" / "extensions"
    return Path.home() / ".config" / "inkscape" / "extensions"


def default_user_workflow_dir() -> Path:
    return get_user_extensions_dir() / "comfyui_workflows"


def default_settings_path() -> Path:
    return get_user_extensions_dir() / "comfyui_settings.json"


class SettingsStore:
    """Loads/saves settings JSON, tolerating missing or corrupt files."""

    def __init__(self, path: Optional[Path] = None, data: Optional[Dict] = None):
        self.path = Path(path) if path is not None else default_settings_path()
        self.data = copy.deepcopy(DEFAULT_SETTINGS)
        if data is not None:
            self._merge(data)
        else:
            self.load()

    def _merge(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        for key, value in data.items():
            if key == "output" and isinstance(value, dict):
                self.data["output"].update(value)
            elif key == "workflows" and isinstance(value, dict):
                self.data["workflows"] = value
            elif key in DEFAULT_SETTINGS:
                self.data[key] = value

    def load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as file:
                raw = json.load(file)
        except (OSError, json.JSONDecodeError):
            return
        self._merge(raw)

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(temp_path, "w", encoding="utf-8") as file:
                json.dump(self.data, file, indent=2)
            os.replace(temp_path, self.path)
        except OSError:
            pass

    @property
    def api_url(self) -> str:
        return str(self.data.get("api_url") or "http://127.0.0.1:8188/")

    @property
    def timeout(self) -> float:
        try:
            return float(self.data.get("timeout", 600.0))
        except (TypeError, ValueError):
            return 600.0

    @property
    def availability_timeout(self) -> float:
        try:
            return float(self.data.get("availability_timeout", 15.0))
        except (TypeError, ValueError):
            return 15.0

    @property
    def last_workflow_id(self) -> Optional[str]:
        value = self.data.get("last_workflow_id")
        return str(value) if value else None

    def output_defaults(self) -> Dict[str, Any]:
        return dict(self.data.get("output") or {})

    def saved_workflow_params(self, workflow_id: str) -> Dict[str, Any]:
        workflows = self.data.get("workflows") or {}
        saved = workflows.get(workflow_id)
        return dict(saved) if isinstance(saved, dict) else {}

    def store_workflow_params(
        self, workflow_id: str, params: GenerationParams
    ) -> None:
        workflows = self.data.setdefault("workflows", {})
        workflows[workflow_id] = {
            "positive_prompt": params.positive_prompt,
            "negative_prompt": params.negative_prompt,
            "cfg_scale": params.cfg_scale,
            "denoise": params.denoise,
            "seed": params.seed,
            "steps": params.steps,
            "guidance": params.guidance,
        }
        self.data["last_workflow_id"] = workflow_id
        self.data["output"] = {
            "batch": params.batch,
            "columns": params.columns,
            "gap": params.gap,
        }

    def update_connection(self, api_url: str, timeout: float) -> None:
        self.data["api_url"] = api_url
        self.data["timeout"] = timeout
