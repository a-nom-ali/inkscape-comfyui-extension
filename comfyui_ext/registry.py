"""Workflow discovery, sidecar manifests, and validation issues."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .detect import WorkflowFormatError, detect_workflow, validate_api_workflow
from .model import (
    CONTROL_KEYS,
    PROMPT_ROLES,
    FieldRef,
    ImageInputSpec,
    WorkflowProfile,
)


class WorkflowManifestError(ValueError):
    """Raised for malformed workflow manifest JSON."""


@dataclass
class RegistryIssue:
    """A workflow file that could not be loaded."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{Path(self.path).name}: {self.message}"


@dataclass
class WorkflowRegistry:
    """Result of scanning workflow directories."""

    profiles: List[WorkflowProfile] = field(default_factory=list)
    issues: List[RegistryIssue] = field(default_factory=list)

    def get(self, workflow_id: str) -> Optional[WorkflowProfile]:
        for profile in self.profiles:
            if profile.workflow_id == workflow_id:
                return profile
        return None

    def find(self, key: str) -> Optional[WorkflowProfile]:
        """Finds a workflow by id, name (case-insensitive), or path."""
        for profile in self.profiles:
            if key in (profile.workflow_id, profile.name):
                return profile
        lowered = key.lower()
        for profile in self.profiles:
            if profile.workflow_id.lower() == lowered or profile.name.lower() == lowered:
                return profile
        return None


def default_bundled_workflow_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "workflows" / "api"


def manifest_path_for(workflow_path: Path) -> Path:
    return workflow_path.with_suffix(".comfyui.json")


def default_workflow_id_name(workflow_path: Path) -> Tuple[str, str]:
    workflow_id = workflow_path.name
    stem = workflow_path.name
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    if stem.lower().endswith(".api"):
        stem = stem[:-4]
    name = re.sub(r"[-_.]+", " ", stem)
    name = re.sub(r"\s+", " ", name).strip()
    if name.lower().startswith("workflow "):
        name = name[len("workflow "):]
    name = name.title() if name else workflow_id
    return workflow_id, name


def _node_field_exists(workflow: Dict[str, Any], node_id: str, field_name: str) -> bool:
    node = workflow.get(str(node_id))
    return isinstance(node, dict) and field_name in node.get("inputs", {})


def _parse_prompt_entry(
    workflow: Dict[str, Any],
    role: str,
    entry: Any,
    warnings: List[str],
) -> Optional[Tuple[FieldRef, ...]]:
    if entry is None:
        return None
    if not isinstance(entry, dict):
        warnings.append(f"Manifest prompt '{role}' must be an object or null.")
        return None
    node_id = entry.get("node")
    if node_id is None:
        warnings.append(f"Manifest prompt '{role}' is missing 'node'.")
        return None
    node_id = str(node_id)
    fields = entry.get("fields")
    if not isinstance(fields, list) or not fields:
        warnings.append(
            f"Manifest prompt '{role}' needs a non-empty 'fields' list."
        )
        return None
    refs: List[FieldRef] = []
    for field_name in fields:
        if not isinstance(field_name, str) or not _node_field_exists(
            workflow, node_id, field_name
        ):
            warnings.append(
                f"Manifest prompt '{role}' references missing field "
                f"{node_id}.{field_name}."
            )
            continue
        refs.append(FieldRef(node_id=node_id, field=field_name))
    return tuple(refs) if refs else None


def _parse_control_entry(
    workflow: Dict[str, Any],
    key: str,
    entry: Any,
    warnings: List[str],
) -> Optional[FieldRef]:
    if entry is None:
        return None
    if key not in CONTROL_KEYS:
        warnings.append(f"Manifest control '{key}' is not supported.")
        return None
    if not isinstance(entry, dict):
        warnings.append(f"Manifest control '{key}' must be an object or null.")
        return None
    node_id = entry.get("node")
    field_name = entry.get("field")
    if node_id is None or not isinstance(field_name, str):
        warnings.append(
            f"Manifest control '{key}' requires 'node' and 'field'."
        )
        return None
    node_id = str(node_id)
    if not _node_field_exists(workflow, node_id, field_name):
        warnings.append(
            f"Manifest control '{key}' references missing field "
            f"{node_id}.{field_name}."
        )
        return None
    return FieldRef(node_id=node_id, field=field_name)


def _parse_input_entry(
    workflow: Dict[str, Any],
    role: str,
    entry: Any,
    warnings: List[str],
) -> Optional[ImageInputSpec]:
    if entry is None:
        return None
    if not isinstance(entry, dict):
        warnings.append(f"Manifest input '{role}' must be an object or null.")
        return None
    node_id = entry.get("node")
    if node_id is None:
        warnings.append(f"Manifest input '{role}' is missing 'node'.")
        return None
    node_id = str(node_id)
    field_name = entry.get("field", "image")
    if not isinstance(field_name, str) or not _node_field_exists(
        workflow, node_id, field_name
    ):
        warnings.append(
            f"Manifest input '{role}' references missing field "
            f"{node_id}.{field_name}."
        )
        return None
    label = entry.get("label", "")
    if not isinstance(label, str):
        label = ""
    required = entry.get("required", True)
    if not isinstance(required, bool):
        required = True
    match = entry.get("match")
    if match is not None and not isinstance(match, str):
        warnings.append(f"Manifest input '{role}' match must be a string or null.")
        match = None
    return ImageInputSpec(
        role=role,
        node_id=node_id,
        field=field_name,
        required=required,
        label=label,
        match=match,
    )


def apply_manifest(
    profile: WorkflowProfile, manifest: Any
) -> List[str]:
    """Applies a parsed manifest dictionary to a profile; returns warnings."""
    warnings: List[str] = []
    if not isinstance(manifest, dict):
        return ["Manifest root must be a JSON object."]

    schema = manifest.get("schema", 1)
    if schema != 1:
        warnings.append(f"Unsupported manifest schema '{schema}'; expected 1.")

    known_keys = {
        "schema", "name", "description", "order", "prompts",
        "controls", "inputs", "defaults",
    }
    for unknown in sorted(set(manifest) - known_keys):
        warnings.append(f"Unknown manifest key '{unknown}'.")

    if isinstance(manifest.get("name"), str) and manifest["name"].strip():
        profile.name = manifest["name"].strip()
    if isinstance(manifest.get("description"), str):
        profile.description = manifest["description"]
    if isinstance(manifest.get("order"), int) and not isinstance(
        manifest.get("order"), bool
    ):
        profile.order = manifest["order"]

    prompts = manifest.get("prompts")
    if isinstance(prompts, dict):
        for role, entry in prompts.items():
            if role not in PROMPT_ROLES:
                warnings.append(f"Manifest prompt role '{role}' is not supported.")
                continue
            refs = _parse_prompt_entry(
                profile.workflow, role, entry, warnings
            )
            if refs is not None:
                profile.prompts[role] = refs
            elif entry is None:
                profile.prompts.pop(role, None)
    elif prompts is not None:
        warnings.append("Manifest 'prompts' must be an object.")

    controls = manifest.get("controls")
    if isinstance(controls, dict):
        for key, entry in controls.items():
            if key not in CONTROL_KEYS:
                warnings.append(f"Manifest control '{key}' is not supported.")
                continue
            ref = _parse_control_entry(
                profile.workflow, key, entry, warnings
            )
            if ref is not None:
                profile.controls[key] = ref
            elif entry is None:
                profile.controls.pop(key, None)
    elif controls is not None:
        warnings.append("Manifest 'controls' must be an object.")

    inputs = manifest.get("inputs")
    if isinstance(inputs, dict):
        existing = {spec.role: spec for spec in profile.inputs}
        order = [spec.role for spec in profile.inputs]
        for role, entry in inputs.items():
            if not isinstance(role, str) or not role:
                warnings.append("Manifest input roles must be non-empty strings.")
                continue
            spec = _parse_input_entry(
                profile.workflow, role, entry, warnings
            )
            if spec is not None:
                if role not in existing:
                    order.append(role)
                existing[role] = spec
            elif entry is None:
                existing.pop(role, None)
                if role in order:
                    order.remove(role)
        profile.inputs = tuple(
            existing[role] for role in order if role in existing
        )
    elif inputs is not None:
        warnings.append("Manifest 'inputs' must be an object.")

    defaults = manifest.get("defaults")
    if isinstance(defaults, dict):
        profile.defaults.update(defaults)
    elif defaults is not None:
        warnings.append("Manifest 'defaults' must be an object.")

    return warnings


def load_workflow_file(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_profile_from_path(
    path: Path,
    source: str = "user",
    workflow_id: Optional[str] = None,
) -> WorkflowProfile:
    """Loads and detects a single workflow file plus optional sidecar."""
    path = Path(path)
    try:
        data = load_workflow_file(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(str(path)) from error
    except json.JSONDecodeError as error:
        raise WorkflowFormatError(f"Invalid JSON: {error}") from error

    validate_api_workflow(data)
    default_id, default_name = default_workflow_id_name(path)
    profile = detect_workflow(
        data,
        workflow_id=workflow_id or default_id,
        name=default_name,
        path=path,
        source=source,
    )

    manifest_path = manifest_path_for(path)
    if manifest_path.is_file():
        try:
            manifest = load_workflow_file(manifest_path)
        except (json.JSONDecodeError, OSError) as error:
            profile.warnings.append(f"Invalid manifest: {error}")
        else:
            profile.warnings.extend(apply_manifest(profile, manifest))

    return profile


def scan_workflows(
    directories: Sequence[Tuple[str, Any]],
) -> WorkflowRegistry:
    """Scans ordered (source, directory) pairs; later sources override earlier."""
    registry = WorkflowRegistry()
    by_id: Dict[str, WorkflowProfile] = {}

    for source, directory in directories:
        dir_path = Path(directory)
        if not dir_path.is_dir():
            continue
        for path in sorted(dir_path.iterdir(), key=lambda p: p.name.lower()):
            if not path.is_file():
                continue
            if path.suffix.lower() != ".json":
                continue
            if path.name.endswith(".comfyui.json"):
                continue
            try:
                profile = load_profile_from_path(path, source=source)
            except (WorkflowFormatError, OSError, ValueError) as error:
                registry.issues.append(RegistryIssue(str(path), str(error)))
                continue
            by_id[profile.workflow_id] = profile

    registry.profiles = sorted(
        by_id.values(),
        key=lambda p: (p.order, p.name.lower(), p.workflow_id.lower()),
    )
    return registry
