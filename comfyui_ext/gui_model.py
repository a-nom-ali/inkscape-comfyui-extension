"""Pure dialog state/validation helpers (no GTK dependency)."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .engine import match_input_ids
from .model import GenerationParams, ImageInputSpec, WorkflowProfile


CONTROL_LABELS = {
    "cfg": "CFG Scale",
    "guidance": "Guidance",
    "denoise": "Denoise",
    "seed": "Seed",
    "steps": "Steps",
}

CONTROL_UI_ORDER = ("cfg", "guidance", "denoise", "seed", "steps")
PARAM_FIELDS = (
    "positive_prompt", "negative_prompt", "cfg_scale", "denoise", "seed",
    "steps", "guidance", "batch", "columns", "gap", "timeout",
    "availability_timeout",
)


def available_controls(profile: WorkflowProfile) -> List[Tuple[str, str]]:
    return [
        (key, CONTROL_LABELS[key])
        for key in CONTROL_UI_ORDER
        if key in profile.controls
    ]


def _overlay_params(
    params: GenerationParams, data: Optional[Dict[str, Any]]
) -> GenerationParams:
    if not isinstance(data, dict):
        return params
    merged = params.to_dict()
    for key in PARAM_FIELDS:
        if key in data and data[key] is not None:
            merged[key] = data[key]
    return GenerationParams.from_dict(merged)


def initial_params(
    profile: WorkflowProfile,
    saved_params: Optional[Dict[str, Any]] = None,
    output_defaults: Optional[Dict[str, Any]] = None,
) -> GenerationParams:
    params = GenerationParams()
    if profile.has_prompt("positive"):
        params.positive_prompt = profile.current_prompt("positive")
    if profile.has_prompt("negative"):
        params.negative_prompt = profile.current_prompt("negative")

    control_attrs = {
        "cfg": "cfg_scale",
        "denoise": "denoise",
        "seed": "seed",
        "steps": "steps",
        "guidance": "guidance",
    }
    for control_key, attr in control_attrs.items():
        value = profile.current_control(control_key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            setattr(params, attr, value)

    if isinstance(profile.defaults, dict):
        params = _overlay_params(params, profile.defaults)
    if isinstance(output_defaults, dict):
        params = _overlay_params(params, output_defaults)
    if isinstance(saved_params, dict):
        params = _overlay_params(params, saved_params)
    return params


def selection_status(
    profile: WorkflowProfile, selected_ids: Sequence[str]
) -> List[Tuple[ImageInputSpec, List[str]]]:
    ids = list(selected_ids)
    return [
        (spec, match_input_ids(spec, ids))
        for spec in profile.inputs
    ]


def validate_submission(
    profile: WorkflowProfile,
    params: GenerationParams,
    selected_ids: Sequence[str],
) -> List[str]:
    errors: List[str] = []
    if profile.has_prompt("positive") and not (params.positive_prompt or "").strip():
        errors.append("Please enter a positive prompt.")

    ids = list(selected_ids)
    for spec, matched in selection_status(profile, ids):
        if spec.required and not matched:
            errors.append(
                f"No selection for {spec.display_label}."
            )

    if params.batch < 1:
        errors.append("Batch must be at least 1.")
    if params.columns < 1:
        errors.append("Columns must be at least 1.")
    if params.gap < 0:
        errors.append("Gap must not be negative.")
    if params.timeout <= 0:
        errors.append("Timeout must be greater than 0.")
    return errors


def workflow_display_name(profile: WorkflowProfile) -> str:
    if profile.source == "user":
        return f"{profile.name} (custom)"
    return profile.name
