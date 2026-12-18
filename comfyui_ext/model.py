"""Data models for the ComfyUI extension redesign."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROMPT_ROLES = ("positive", "negative")
CONTROL_KEYS = ("seed", "steps", "cfg", "denoise", "guidance")


@dataclass(frozen=True)
class FieldRef:
    """Reference to a single input field on a workflow node."""

    node_id: str
    field: str


@dataclass(frozen=True)
class ImageInputSpec:
    """Describes an SVG-backed image input required by a workflow."""

    role: str
    node_id: str
    field: str = "image"
    required: bool = True
    label: str = ""
    match: Optional[str] = None

    @property
    def display_label(self) -> str:
        if self.label:
            return self.label
        return {
            "image": "Input Image",
            "mask": "Mask",
            "pose": "Pose",
        }.get(self.role, self.role.replace("_", " ").title())


@dataclass
class WorkflowProfile:
    """Resolved metadata for one API-format workflow."""

    workflow_id: str
    name: str
    path: Optional[Path] = None
    source: str = "bundled"
    description: str = ""
    order: int = 100
    prompts: Dict[str, Tuple[FieldRef, ...]] = field(default_factory=dict)
    controls: Dict[str, FieldRef] = field(default_factory=dict)
    inputs: Tuple[ImageInputSpec, ...] = ()
    defaults: Dict[str, Any] = field(default_factory=dict)
    workflow: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def has_prompt(self, role: str) -> bool:
        return bool(self.prompts.get(role))

    @property
    def primary_image_input(self) -> Optional[ImageInputSpec]:
        for spec in self.inputs:
            if spec.role == "image":
                return spec
        return None

    @property
    def primary_input(self) -> Optional[ImageInputSpec]:
        """Input that defines the canvas and placement of generated output."""
        primary = self.primary_image_input
        if primary is not None:
            return primary
        for spec in self.inputs:
            if spec.role == "pose":
                return spec
        return None

    @property
    def requires_selection(self) -> bool:
        return any(spec.required for spec in self.inputs)

    def current_value(self, ref: FieldRef) -> Any:
        node = self.workflow.get(str(ref.node_id), {})
        return node.get("inputs", {}).get(ref.field)

    def current_prompt(self, role: str) -> str:
        for ref in self.prompts.get(role, ()):
            value = self.current_value(ref)
            if value is not None:
                return str(value)
        return ""

    def current_control(self, key: str) -> Any:
        ref = self.controls.get(key)
        if ref is None:
            return None
        return self.current_value(ref)


@dataclass
class GenerationParams:
    """User-editable parameters for a generation job."""

    positive_prompt: str = ""
    negative_prompt: str = ""
    cfg_scale: float = 7.0
    denoise: float = 0.75
    seed: int = 0
    steps: int = 20
    guidance: float = 3.5
    batch: int = 1
    columns: int = 4
    gap: float = 1.0
    timeout: float = 600.0
    availability_timeout: float = 15.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "positive_prompt": self.positive_prompt,
            "negative_prompt": self.negative_prompt,
            "cfg_scale": self.cfg_scale,
            "denoise": self.denoise,
            "seed": self.seed,
            "steps": self.steps,
            "guidance": self.guidance,
            "batch": self.batch,
            "columns": self.columns,
            "gap": self.gap,
            "timeout": self.timeout,
            "availability_timeout": self.availability_timeout,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerationParams":
        params = cls()
        for key, value in (data or {}).items():
            if not hasattr(params, key) or value is None:
                continue
            current = getattr(params, key)
            try:
                if isinstance(current, bool):
                    converted = bool(value)
                elif isinstance(current, int) and not isinstance(current, bool):
                    converted = int(value)
                elif isinstance(current, float):
                    converted = float(value)
                else:
                    converted = str(value)
            except (TypeError, ValueError):
                continue
            setattr(params, key, converted)
        return params
