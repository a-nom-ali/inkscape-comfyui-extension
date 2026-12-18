"""SVG export/insertion and ComfyUI generation pipeline."""

import base64
import copy
import json
import os
import random
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import inkex
from inkex.command import inkscape
from lxml import etree
from PIL import Image

from .client import normalize_api_url
from .model import GenerationParams, ImageInputSpec, WorkflowProfile


PROMPT_POLL_INTERVAL = 1.0
RESERVED_SELECTION_MARKERS = ("__mask", "__pose")


class GenerationCancelled(Exception):
    """Raised when a running generation is cancelled by the user."""


@dataclass
class CanvasMetrics:
    longest_side: int = 0
    exported_width: int = 0
    exported_height: int = 0


def selected_object_ids(svg) -> List[str]:
    return [
        str(node.get("id"))
        for node in svg.selection
        if node.get("id") is not None
    ]


def _has_reserved_marker(object_id: str) -> bool:
    return any(marker in object_id for marker in RESERVED_SELECTION_MARKERS)


def matches_input_spec(spec: ImageInputSpec, object_id: str) -> bool:
    if spec.match:
        return spec.match in object_id
    if spec.role == "mask":
        return "__mask" in object_id
    if spec.role == "pose":
        return "__pose" in object_id
    return not _has_reserved_marker(object_id)


def match_input_ids(
    spec: ImageInputSpec, selected_ids: List[str]
) -> List[str]:
    return [obj_id for obj_id in selected_ids if matches_input_spec(spec, obj_id)]


def selection_hint(spec: ImageInputSpec) -> str:
    if spec.match:
        return f"an object whose id contains '{spec.match}'"
    if spec.role == "mask":
        return "an object whose id contains '__mask'"
    if spec.role == "pose":
        return "an object whose id contains '__pose'"
    return "an object without '__mask' or '__pose' in its id"


def match_profile_inputs(
    profile: WorkflowProfile, selected_ids: List[str]
) -> Dict[str, List[str]]:
    return {
        spec.role: match_input_ids(spec, selected_ids)
        for spec in profile.inputs
    }


def validate_selection(
    profile: WorkflowProfile, selected_ids: List[str]
) -> Dict[str, List[str]]:
    matched = match_profile_inputs(profile, selected_ids)
    for spec in profile.inputs:
        if spec.required and not matched.get(spec.role):
            raise ValueError(
                f"No selection for {spec.display_label}. Select "
                f"{selection_hint(spec)} in Inkscape."
            )
    return matched


def resolve_seed(seed: int) -> int:
    if seed >= 0:
        return int(seed)
    return random.randint(0, 1000000000)


def apply_seed(workflow: Dict, profile: WorkflowProfile, seed: int) -> None:
    ref = profile.controls.get("seed")
    if ref is not None:
        node = workflow.get(ref.node_id)
        if node is not None:
            node.setdefault("inputs", {})[ref.field] = seed


def apply_parameters(
    workflow: Dict,
    profile: WorkflowProfile,
    params: GenerationParams,
    seed: int,
) -> None:
    for role in ("positive", "negative"):
        text = getattr(params, f"{role}_prompt")
        for ref in profile.prompts.get(role, ()):
            node = workflow.get(ref.node_id)
            if node is not None:
                node.setdefault("inputs", {})[ref.field] = text

    values = {
        "seed": seed,
        "steps": params.steps,
        "cfg": params.cfg_scale,
        "denoise": params.denoise,
        "guidance": params.guidance,
    }
    for key, ref in profile.controls.items():
        if key not in values or values[key] is None:
            continue
        node = workflow.get(ref.node_id)
        if node is not None:
            node.setdefault("inputs", {})[ref.field] = values[key]


def export_objects(input_file: str, object_ids: List[str], output_path: str) -> None:
    if not object_ids:
        raise ValueError("No selected objects for export.")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    try:
        inkscape(
            input_file,
            "--export-type=png",
            f"--export-filename={output_path}",
            "--export-id-only",
            f"--export-id={';'.join(object_ids)}",
            "--export-background-opacity=0.0",
        )
    except OSError as error:
        raise RuntimeError(f"Inkscape command failed: {error}") from error
    if not os.path.isfile(output_path):
        raise FileNotFoundError(f"Export failed: {output_path}")


def process_square_image(
    image_path: str,
    output_path: str,
    metrics: CanvasMetrics,
    main_input_image: bool = False,
) -> str:
    image = Image.open(image_path)
    width, height = image.size
    longest_side = max(width, height)

    if main_input_image:
        metrics.longest_side = longest_side
        metrics.exported_width = width
        metrics.exported_height = height

    if metrics.longest_side <= 0:
        metrics.longest_side = longest_side
        metrics.exported_width = width
        metrics.exported_height = height

    square_image = Image.new(
        "RGBA", (metrics.longest_side, metrics.longest_side), (0, 0, 0, 0)
    )
    offset_x = (metrics.longest_side - width) / 2
    offset_y = (metrics.longest_side - height) / 2
    square_image.paste(image.convert("RGBA"), (int(offset_x), int(offset_y)))
    square_image.save(output_path)
    return output_path


def crop_result_image(
    result_image_path: str,
    output_path: str,
    metrics: CanvasMetrics,
    has_primary_input: bool,
) -> str:
    result_image = Image.open(result_image_path)
    width, height = result_image.size

    if has_primary_input:
        if metrics.longest_side <= 0:
            raise ValueError("Input canvas metrics are missing.")
        result_ratio = width / metrics.longest_side
        offset_x = (metrics.longest_side - metrics.exported_width) / 2
        offset_y = (metrics.longest_side - metrics.exported_height) / 2
        cropped = result_image.crop((
            int(offset_x * result_ratio),
            int(offset_y * result_ratio),
            int((metrics.longest_side - offset_x) * result_ratio),
            int((metrics.longest_side - offset_y) * result_ratio),
        ))
    else:
        metrics.longest_side = max(width, height)
        metrics.exported_width = width
        metrics.exported_height = height
        cropped = result_image.copy()
    cropped.save(output_path)
    return output_path


def encode_image_file(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def build_metadata(
    profile: WorkflowProfile,
    params: GenerationParams,
    seed: int,
    api_url: str,
) -> Dict:
    return {
        "extension": "comfyui",
        "workflow": profile.workflow_id,
        "workflow_name": profile.name,
        "workflow_json_path": str(profile.path) if profile.path else None,
        "positive_prompt": params.positive_prompt,
        "negative_prompt": params.negative_prompt,
        "cfg_scale": params.cfg_scale,
        "denoise": params.denoise,
        "seed": seed,
        "steps": params.steps,
        "guidance": params.guidance,
        "api_url": api_url,
        "inputs": {
            spec.role: spec.node_id for spec in profile.inputs
        },
    }


def insert_result_image(
    svg,
    profile: WorkflowProfile,
    params: GenerationParams,
    metrics: CanvasMetrics,
    cropped_image_path: str,
    metadata: Dict,
    index: int = 0,
) -> None:
    has_primary = profile.primary_input is not None
    if has_primary:
        bbox = svg.selection.bounding_box()
        position = (bbox.left, bbox.top)
        dimensions = (bbox.width, bbox.height)
    else:
        position = (0, 0)
        dimensions = (metrics.exported_width, metrics.exported_height)

    gap = 1.0 + params.gap / 100.0
    columns = max(1, int(params.columns))
    px = position[0] + dimensions[0] * (index % columns) * gap
    py = position[1] + dimensions[1] * (index // columns) * gap

    encoded = encode_image_file(cropped_image_path)
    image_elem = etree.Element(
        inkex.addNS("image", "svg"),
        {
            "x": str(px),
            "y": str(py),
            "width": str(dimensions[0]),
            "height": str(dimensions[1]),
            "{http://www.w3.org/1999/xlink}href": f"data:image/png;base64,{encoded}",
        },
    )
    image_elem.set(
        "{http://www.inkscape.org/namespaces/inkscape}label",
        f"Generated Image: {params.positive_prompt}",
    )
    image_elem.set(
        "{http://www.inkscape.org/namespaces/inkscape}custom_metadata",
        json.dumps(metadata),
    )
    svg.get_current_layer().append(image_elem)


def _extract_history_error(status: Dict) -> str:
    for message in status.get("messages", []):
        if isinstance(message, (list, tuple)) and len(message) >= 2:
            detail = message[1]
            if isinstance(detail, dict) and detail.get("exception_message"):
                return detail["exception_message"]
    return status.get("status_str", "unknown error")


class ComfyPipeline:
    """Runs one workflow job against an SVG document and ComfyUI client."""

    def __init__(
        self,
        client,
        svg,
        input_file: str,
        profile: WorkflowProfile,
        params: GenerationParams,
        tempdir: str,
        progress: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        poll_interval: float = PROMPT_POLL_INTERVAL,
    ):
        self.client = client
        self.svg = svg
        self.input_file = input_file
        self.profile = profile
        self.params = params
        self.tempdir = tempdir
        self.progress = progress
        self.cancel_event = cancel_event
        self.poll_interval = poll_interval

    def _report(self, message: str) -> None:
        if self.progress is not None:
            self.progress(message)

    def _check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled.")

    def _sleep(self, seconds: float) -> None:
        if self.cancel_event is not None:
            if self.cancel_event.wait(seconds):
                raise GenerationCancelled("Generation cancelled.")
        else:
            time.sleep(seconds)

    def run(self) -> List[Tuple[str, Dict]]:
        self._report("Checking ComfyUI server...")
        self.client.wait_until_available(
            timeout=self.params.availability_timeout,
            interval=self.poll_interval,
        )
        self._check_cancel()

        workflow = copy.deepcopy(self.profile.workflow)
        seed = resolve_seed(self.params.seed)
        apply_parameters(workflow, self.profile, self.params, seed)

        metrics = CanvasMetrics()
        self._populate_inputs(workflow, metrics)

        results: List[Tuple[str, Dict]] = []
        for index in range(max(1, int(self.params.batch))):
            if index > 0:
                seed = resolve_seed(self.params.seed)
                apply_seed(workflow, self.profile, seed)
            self._check_cancel()
            label = f"{index + 1}/{self.params.batch}"
            self._report(f"Queuing image {label}...")
            prompt_id = self._queue_prompt(workflow)
            self._report(f"Waiting for ComfyUI ({label})...")
            history_entry = self._wait_for_history(prompt_id)
            self._report(f"Downloading image {label}...")
            image_bytes = self._download_first_image(history_entry, prompt_id)
            raw_path = os.path.join(self.tempdir, f"result_{index}.png")
            with open(raw_path, "wb") as file:
                file.write(image_bytes)
            cropped_path = os.path.join(self.tempdir, f"cropped_{index}.png")
            crop_result_image(
                raw_path,
                cropped_path,
                metrics,
                self.profile.primary_input is not None,
            )
            metadata = build_metadata(
                self.profile,
                self.params,
                seed,
                normalize_api_url(self.client.server_address),
            )
            results.append((cropped_path, metadata))

        self._report("Inserting generated image(s)...")
        for index, (cropped_path, metadata) in enumerate(results):
            self._check_cancel()
            insert_result_image(
                self.svg,
                self.profile,
                self.params,
                metrics,
                cropped_path,
                metadata,
                index,
            )
        self._report("Done.")
        return results

    def _populate_inputs(self, workflow: Dict, metrics: CanvasMetrics) -> None:
        selected = selected_object_ids(self.svg)
        matched = validate_selection(self.profile, selected)
        if not self.profile.inputs:
            return

        primary_role = (
            self.profile.primary_input.role
            if self.profile.primary_input is not None else None
        )
        ordered = sorted(
            enumerate(self.profile.inputs),
            key=lambda pair: (0 if pair[1].role == primary_role else 1, pair[0]),
        )
        for _, spec in ordered:
            object_ids = matched.get(spec.role, [])
            if not object_ids:
                if spec.required:
                    raise ValueError(
                        f"No selection for {spec.display_label}. Select "
                        f"{selection_hint(spec)} in Inkscape."
                    )
                continue
            self._check_cancel()
            self._report(f"Exporting {spec.display_label}...")
            export_path = os.path.join(self.tempdir, f"{spec.role}_export.png")
            export_objects(self.input_file, object_ids, export_path)
            square_path = os.path.join(self.tempdir, f"{spec.role}_square.png")
            is_main = spec.role == primary_role or metrics.longest_side <= 0
            process_square_image(export_path, square_path, metrics, is_main)
            self._check_cancel()
            self._report(f"Uploading {spec.display_label}...")
            uploaded_name = self.client.load_image(square_path)
            node = workflow.get(str(spec.node_id))
            if node is None:
                raise ValueError(
                    f"Workflow is missing input node '{spec.node_id}'."
                )
            node.setdefault("inputs", {})[spec.field] = uploaded_name

    def _queue_prompt(self, workflow: Dict) -> str:
        response = self.client.queue_prompt(workflow)
        if not isinstance(response, dict) or "prompt_id" not in response:
            raise ValueError("ComfyUI response is missing 'prompt_id'.")
        return str(response["prompt_id"])

    def _wait_for_history(self, prompt_id: str) -> Dict:
        deadline = time.monotonic() + self.params.timeout
        while True:
            self._check_cancel()
            history = self.client.get_history(prompt_id)
            entry = history.get(prompt_id)
            if entry is not None:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    message = _extract_history_error(status)
                    raise RuntimeError(f"ComfyUI generation failed: {message}")
                if status.get("completed", True) or entry.get("outputs"):
                    return entry
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {self.params.timeout} seconds waiting for "
                    f"ComfyUI prompt {prompt_id}."
                )
            self._sleep(self.poll_interval)

    def _download_first_image(self, entry: Dict, prompt_id: str) -> bytes:
        for node_output in entry.get("outputs", {}).values():
            for image in node_output.get("images", []):
                return self.client.get_image(
                    image["filename"], image["subfolder"], image["type"]
                )
        raise RuntimeError(
            f"ComfyUI returned no images for prompt {prompt_id}."
        )


def run_generation_job(
    client,
    svg,
    input_file: str,
    profile: WorkflowProfile,
    params: GenerationParams,
    progress: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    poll_interval: float = PROMPT_POLL_INTERVAL,
) -> List[Tuple[str, Dict]]:
    tempdir = tempfile.mkdtemp(prefix="comfyui_ink_")
    try:
        pipeline = ComfyPipeline(
            client=client,
            svg=svg,
            input_file=input_file,
            profile=profile,
            params=params,
            tempdir=tempdir,
            progress=progress,
            cancel_event=cancel_event,
            poll_interval=poll_interval,
        )
        return pipeline.run()
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)
