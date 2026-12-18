"""Format validation and graph-based workflow auto-detection."""

from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .model import CONTROL_KEYS, FieldRef, ImageInputSpec, WorkflowProfile


class WorkflowFormatError(ValueError):
    """Raised when a workflow file is not a usable ComfyUI API prompt."""


PROMPT_FIELD_ORDER = ("text", "text_g", "text_l", "clip_l", "t5xxl", "prompt")
RESERVED_SELECTION_MARKERS = ("__mask", "__pose")
LOAD_IMAGE_MIN = "LoadImage"
SAMPLER_CLASSES = (
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
)
SAMPLER_EXCLUDED_FRAGMENTS = ("Select", "Scheduler", "Guider", "Settings")


def validate_api_workflow(data: Any) -> Dict[str, Dict[str, Any]]:
    """Validates that data is a ComfyUI API-format prompt dictionary."""
    if isinstance(data, dict) and isinstance(data.get("nodes"), list):
        raise WorkflowFormatError(
            "ComfyUI UI format detected; export the workflow in API format "
            "(Workflow -> Export (API)) and use that JSON file."
        )
    if not isinstance(data, dict) or not data:
        raise WorkflowFormatError("Workflow JSON must be a non-empty object.")

    for node_id, node in data.items():
        if not isinstance(node, dict):
            raise WorkflowFormatError(
                f"Node '{node_id}' is not an API-format node object."
            )
        if not isinstance(node.get("class_type"), str):
            raise WorkflowFormatError(
                f"Node '{node_id}' is missing a string 'class_type'."
            )
        if "inputs" not in node or not isinstance(node["inputs"], dict):
            raise WorkflowFormatError(
                f"Node '{node_id}' is missing an 'inputs' object."
            )
    return data


def _link_source(value: Any) -> Optional[str]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        source_id = value[0]
        if isinstance(source_id, str):
            return source_id
        if isinstance(source_id, int) and not isinstance(source_id, bool):
            return str(source_id)
    return None


def _node_sort_key(node_id: str) -> Tuple[int, int, str]:
    try:
        return (0, int(node_id), "")
    except (TypeError, ValueError):
        return (1, 0, str(node_id))


def _node_class(node: Dict[str, Any]) -> str:
    return str(node.get("class_type", ""))


def _is_sampler(node: Dict[str, Any]) -> bool:
    class_type = _node_class(node)
    if class_type in SAMPLER_CLASSES:
        return True
    if "KSampler" in class_type or "SamplerCustom" in class_type:
        return not any(part in class_type for part in SAMPLER_EXCLUDED_FRAGMENTS)
    return False


def _is_text_encoder(node: Dict[str, Any]) -> bool:
    class_type = _node_class(node)
    return "TextEncode" in class_type or "CLIPTextEncode" in class_type


def _prompt_fields(node: Dict[str, Any]) -> Tuple[str, ...]:
    inputs = node.get("inputs", {})
    fields = [
        field for field in PROMPT_FIELD_ORDER
        if isinstance(inputs.get(field), str)
    ]
    if fields:
        return tuple(fields)
    if _is_text_encoder(node):
        ignored = {"clip", "clip_name", "type", "device", "model", "vae"}
        fallback = [
            key for key, value in inputs.items()
            if isinstance(value, str) and key not in ignored
            and not key.lower().startswith("clip_")
        ]
        return tuple(fallback)
    return ()


def _iter_links(node: Dict[str, Any]) -> Iterable[Tuple[str, str]]:
    for key, value in node.get("inputs", {}).items():
        source = _link_source(value)
        if source is not None:
            yield key, source


def _reachable_upstream(
    workflow: Dict[str, Dict[str, Any]], start_ids: Iterable[str]
) -> Set[str]:
    seen: Set[str] = set()
    stack = [str(node_id) for node_id in start_ids if str(node_id) in workflow]
    while stack:
        node_id = stack.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        node = workflow.get(node_id)
        if not node:
            continue
        for _, source in _iter_links(node):
            if source not in seen:
                stack.append(source)
    return seen


NON_CONDITIONING_INPUTS = {
    "model", "clip", "image", "images", "control_net", "vae", "samples",
    "latent_image", "noise", "sigmas", "sampler", "bboxes", "pixels", "mask",
    "upload", "clip_vision", "style_model", "control_net_name",
}


def _conditioning_source_ids(node: Dict[str, Any], role: Optional[str]) -> List[str]:
    inputs = node.get("inputs", {})
    if role and role in inputs:
        source = _link_source(inputs[role])
        if source is not None:
            return [source]

    if "conditioning" in inputs:
        source = _link_source(inputs["conditioning"])
        if source is not None:
            return [source]

    class_type = _node_class(node)
    if any(part in class_type for part in ("Conditioning", "Guider", "Control")):
        sources = []
        for key, value in inputs.items():
            source = _link_source(value)
            if source is not None and (
                key.startswith("conditioning")
                or key in ("positive", "negative", "conditioning_to", "conditioning_from")
            ):
                sources.append(source)
        if sources:
            return sources

    return [
        source for key, value in inputs.items()
        if (source := _link_source(value)) is not None
        and key not in NON_CONDITIONING_INPUTS
    ]


def _collect_prompt_refs(
    workflow: Dict[str, Dict[str, Any]], start_id: str, role: Optional[str] = None
) -> Tuple[FieldRef, ...]:
    encoders: List[str] = []
    seen: Set[str] = set()
    stack = [start_id]
    while stack:
        node_id = stack.pop()
        if node_id in seen or node_id not in workflow:
            continue
        seen.add(node_id)
        node = workflow[node_id]
        fields = _prompt_fields(node)
        if fields and _is_text_encoder(node):
            encoders.append(node_id)
            continue
        for source in reversed(_conditioning_source_ids(node, role)):
            if source not in seen:
                stack.append(source)

    refs: List[FieldRef] = []
    for node_id in encoders:
        node_fields = _prompt_fields(workflow[node_id])
        if not node_fields:
            continue
        for field in node_fields:
            ref = FieldRef(node_id=node_id, field=field)
            if ref not in refs:
                refs.append(ref)
    return tuple(refs)


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _pick_sampler(
    workflow: Dict[str, Dict[str, Any]], warnings: List[str]
) -> str:
    candidates = sorted(
        (node_id for node_id, node in workflow.items() if _is_sampler(node)),
        key=_node_sort_key,
    )
    if not candidates:
        raise WorkflowFormatError(
            "No supported sampler node found (expected KSampler, "
            "KSamplerAdvanced, SamplerCustom, or SamplerCustomAdvanced)."
        )
    if len(candidates) > 1:
        decode_related = set()
        for node_id, node in workflow.items():
            class_type = _node_class(node)
            if "VAEDecode" in class_type or "SaveImage" in class_type:
                decode_related.add(node_id)
        decoding = [
            node_id for node_id in candidates
            if node_id in _reachable_upstream(workflow, decode_related)
            or _reachable_upstream(workflow, [node_id]) & decode_related
        ]
        if len(decoding) == 1:
            chosen = decoding[0]
            warnings.append(
                f"Multiple sampler nodes found; using sampler '{chosen}'."
            )
            return chosen
        warnings.append(
            f"Multiple sampler nodes found; using sampler '{candidates[0]}'. "
            "Add a workflow manifest to select another node."
        )
    return candidates[0]


def _detect_controls(
    workflow: Dict[str, Dict[str, Any]], sampler_id: str
) -> "OrderedDict[str, FieldRef]":
    controls: "OrderedDict[str, FieldRef]" = OrderedDict()
    sampler = workflow[sampler_id]
    sampler_inputs = sampler.get("inputs", {})

    direct_fields = {
        "seed": ("seed", "noise_seed"),
        "steps": ("steps",),
        "cfg": ("cfg",),
        "denoise": ("denoise",),
        "guidance": ("guidance",),
    }
    for key in CONTROL_KEYS:
        for field in direct_fields[key]:
            if field in sampler_inputs and not _link_source(sampler_inputs[field]) \
                    and _is_numeric(sampler_inputs[field]):
                controls[key] = FieldRef(sampler_id, field)
                break

    for input_name, source_id in _iter_links(sampler):
        source = workflow.get(source_id)
        if source is None:
            continue
        source_inputs = source.get("inputs", {})

        if input_name in ("noise", "noise_seed"):
            for field in ("noise_seed", "seed"):
                if field in source_inputs and not _link_source(source_inputs[field]):
                    controls.setdefault("seed", FieldRef(source_id, field))
                    break

        if input_name in ("sigmas", "sigmas_link"):
            for field in ("steps", "denoise"):
                if field in source_inputs and not _link_source(source_inputs[field]) \
                        and _is_numeric(source_inputs[field]):
                    controls.setdefault(field, FieldRef(source_id, field))

        if input_name == "guider":
            for node_id, node in _upstream_non_encoders(workflow, source_id):
                node_inputs = node.get("inputs", {})
                if "cfg" in node_inputs and not _link_source(node_inputs["cfg"]):
                    controls.setdefault("cfg", FieldRef(node_id, "cfg"))
                if "guidance" in node_inputs and not _link_source(node_inputs["guidance"]):
                    controls.setdefault("guidance", FieldRef(node_id, "guidance"))

    return controls


def _upstream_non_encoders(
    workflow: Dict[str, Dict[str, Any]], start_id: str
) -> List[Tuple[str, Dict[str, Any]]]:
    result: List[Tuple[str, Dict[str, Any]]] = []
    seen: Set[str] = set()
    stack = [start_id]
    while stack:
        node_id = stack.pop()
        if node_id in seen or node_id not in workflow:
            continue
        seen.add(node_id)
        node = workflow[node_id]
        if _is_text_encoder(node):
            continue
        result.append((node_id, node))
        for _, source in _iter_links(node):
            stack.append(source)
    return result


def _detect_prompts(
    workflow: Dict[str, Dict[str, Any]],
    sampler_id: str,
    warnings: List[str],
) -> Dict[str, Tuple[FieldRef, ...]]:
    prompts: Dict[str, Tuple[FieldRef, ...]] = {}
    sampler = workflow[sampler_id]
    sampler_inputs = sampler.get("inputs", {})

    positive_source = _link_source(sampler_inputs.get("positive"))
    negative_source = _link_source(sampler_inputs.get("negative"))

    guider_id = _link_source(sampler_inputs.get("guider"))
    if guider_id and guider_id in workflow:
        guider_inputs = workflow[guider_id].get("inputs", {})
        if not positive_source:
            positive_source = (
                _link_source(guider_inputs.get("positive"))
                or _link_source(guider_inputs.get("conditioning"))
            )
        if not negative_source:
            negative_source = _link_source(guider_inputs.get("negative"))

    if positive_source:
        refs = _collect_prompt_refs(workflow, positive_source, "positive")
        if refs:
            prompts["positive"] = refs

    if negative_source:
        refs = _collect_prompt_refs(workflow, negative_source, "negative")
        if refs:
            prompts["negative"] = refs

    if "positive" not in prompts:
        warnings.append("No positive prompt encoder was detected.")
    return prompts


def _is_load_image(node: Dict[str, Any]) -> bool:
    return LOAD_IMAGE_MIN in _node_class(node)


def _detect_inputs(
    workflow: Dict[str, Dict[str, Any]],
    sampler_id: str,
    warnings: List[str],
) -> Tuple[ImageInputSpec, ...]:
    sampler = workflow[sampler_id]
    latent_source = _link_source(sampler.get("inputs", {}).get("latent_image"))
    latent_nodes = _reachable_upstream(workflow, [latent_source]) if latent_source else set()

    mask_sources: List[str] = []
    for node in workflow.values():
        for key, source in _iter_links(node):
            if "mask" in key.lower():
                mask_sources.append(source)
    mask_nodes = _reachable_upstream(workflow, mask_sources) if mask_sources else set()

    load_ids = sorted(
        (node_id for node_id, node in workflow.items() if _is_load_image(node)),
        key=_node_sort_key,
    )
    if not load_ids:
        return ()

    primary_candidates = [
        node_id for node_id in load_ids
        if node_id in latent_nodes and node_id not in mask_nodes
    ]
    mask_candidates = [
        node_id for node_id in load_ids
        if node_id in mask_nodes or "LoadImageMask" in _node_class(workflow[node_id])
    ]

    specs: List[ImageInputSpec] = []
    assigned: Set[str] = set()

    if primary_candidates:
        primary_id = primary_candidates[0]
        specs.append(ImageInputSpec(role="image", node_id=primary_id))
        assigned.add(primary_id)
        for extra_id in primary_candidates[1:]:
            warnings.append(
                f"Multiple image inputs feed the latent path; using '{primary_id}' "
                f"as primary and '{extra_id}' as an extra image input."
            )

    if mask_candidates:
        mask_id = mask_candidates[0]
        specs.append(ImageInputSpec(role="mask", node_id=mask_id))
        assigned.add(mask_id)

    pose_sources: List[str] = []
    for node in workflow.values():
        class_type = _node_class(node)
        if not any(
            part in class_type for part in ("ControlNet", "Pose", "Preprocessor")
        ):
            continue
        for key, source in _iter_links(node):
            if key in ("image", "pixels", "input_image"):
                pose_sources.append(source)
    pose_nodes = (
        _reachable_upstream(workflow, pose_sources) if pose_sources else set()
    )
    pose_candidates = [
        node_id for node_id in load_ids
        if node_id in pose_nodes
        and node_id not in assigned
    ]
    if pose_candidates:
        pose_id = pose_candidates[0]
        specs.append(ImageInputSpec(role="pose", node_id=pose_id))
        assigned.add(pose_id)
        for extra_id in pose_candidates[1:]:
            warnings.append(
                f"Multiple pose inputs detected; using '{pose_id}' as pose and "
                f"'{extra_id}' as an auxiliary image input."
            )

    aux_index = 1
    for node_id in load_ids:
        if node_id in assigned:
            continue
        role = f"aux{aux_index}"
        specs.append(ImageInputSpec(
            role=role,
            node_id=node_id,
            label=f"Auxiliary Image {aux_index}",
        ))
        warnings.append(
            f"Unclassified image input node '{node_id}'; add a workflow manifest "
            "if this needs a named role."
        )
        assigned.add(node_id)
        aux_index += 1

    if not specs:
        return ()
    return tuple(specs)


def detect_workflow(
    workflow: Dict[str, Dict[str, Any]],
    workflow_id: str = "",
    name: str = "",
    path: Any = None,
    source: str = "bundled",
) -> WorkflowProfile:
    """Builds a WorkflowProfile by analyzing an API-format workflow graph."""
    validate_api_workflow(workflow)
    warnings: List[str] = []
    sampler_id = _pick_sampler(workflow, warnings)
    prompts = _detect_prompts(workflow, sampler_id, warnings)
    controls = _detect_controls(workflow, sampler_id)
    inputs = _detect_inputs(workflow, sampler_id, warnings)

    if not workflow_id:
        workflow_id = name or "workflow"
    if not name:
        name = workflow_id
    return WorkflowProfile(
        workflow_id=workflow_id,
        name=name,
        path=path,
        source=source,
        prompts=prompts,
        controls=controls,
        inputs=inputs,
        workflow=workflow,
        warnings=warnings,
    )
