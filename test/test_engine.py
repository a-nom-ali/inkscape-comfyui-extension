import copy
import io
import json
import threading
from pathlib import Path
from unittest.mock import Mock

import inkex
import pytest
from PIL import Image

from comfyui_ext import engine
from comfyui_ext.engine import (
    CanvasMetrics,
    ComfyPipeline,
    GenerationCancelled,
    apply_parameters,
    apply_seed,
    build_metadata,
    crop_result_image,
    insert_result_image,
    match_input_ids,
    process_square_image,
    resolve_seed,
    run_generation_job,
    selected_object_ids,
    validate_selection,
)
from comfyui_ext.model import GenerationParams, ImageInputSpec
from comfyui_ext.registry import (
    default_bundled_workflow_dir,
    scan_workflows,
)


SVG_MARKUP = (
    '<svg xmlns="http://www.w3.org/2000/svg" '
    'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
    'width="500" height="500" viewBox="0 0 500 500">'
    '<g id="layer1" inkscape:groupmode="layer" inkscape:label="Layer 1">'
    '<rect id="art" x="10" y="20" width="30" height="40" fill="#f00"/>'
    '<g id="mask__mask"><rect x="15" y="25" width="10" height="10" fill="#00f"/></g>'
    '<g id="pose__pose"><rect x="15" y="25" width="10" height="10" fill="#0f0"/></g>'
    '</g></svg>'
)


def load_svg(select=()):
    svg = inkex.load_svg(io.StringIO(SVG_MARKUP)).getroot()
    if select:
        svg.selection.set(*select)
    return svg


def png_bytes(size=(40, 40), color=(255, 0, 0, 255)):
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def write_png(path, size=(40, 40), color=(255, 0, 0, 255)):
    Image.new("RGBA", size, color).save(path)


@pytest.fixture(scope="module")
def profiles():
    registry = scan_workflows([("bundled", default_bundled_workflow_dir())])
    return {p.workflow_id: p for p in registry.profiles}


def make_client(image_bytes=None):
    client = Mock()
    client.server_address = "http://127.0.0.1:8188"
    client.queue_prompt.return_value = {"prompt_id": "p1"}
    client.get_history.return_value = {
        "p1": {
            "status": {"status_str": "success", "completed": True},
            "outputs": {
                "9": {
                    "images": [
                        {"filename": "a.png", "subfolder": "", "type": "output"}
                    ]
                }
            },
        }
    }
    client.get_image.return_value = image_bytes or png_bytes()
    client.load_image.return_value = "uploaded/img.png"
    return client


def image_elements(svg):
    return [
        el for el in svg.iter()
        if el.tag == "{http://www.w3.org/2000/svg}image"
    ]


class TestParameterPopulation:
    def test_basic_sdxl_prompt_fields_and_controls(self, profiles):
        workflow = copy.deepcopy(profiles["basic.api.json"].workflow)
        params = GenerationParams(
            positive_prompt="cat", negative_prompt="ugly",
            cfg_scale=5.5, denoise=0.3, steps=12, seed=42,
        )
        apply_parameters(workflow, profiles["basic.api.json"], params, 42)
        assert workflow["30"]["inputs"]["text_g"] == "cat"
        assert workflow["30"]["inputs"]["text_l"] == "cat"
        assert "text" not in workflow["30"]["inputs"]
        assert workflow["33"]["inputs"]["text_g"] == "ugly"
        assert workflow["3"]["inputs"]["cfg"] == 5.5
        assert workflow["3"]["inputs"]["denoise"] == 0.3
        assert workflow["3"]["inputs"]["steps"] == 12
        assert workflow["3"]["inputs"]["seed"] == 42

    def test_inpainting_plain_text_encoder(self, profiles):
        workflow = copy.deepcopy(profiles["inpainting.api.json"].workflow)
        params = GenerationParams(positive_prompt="eye", negative_prompt="blur")
        apply_parameters(workflow, profiles["inpainting.api.json"], params, 3)
        assert workflow["5"]["inputs"]["text"] == "eye"
        assert "text_l" not in workflow["5"]["inputs"]
        assert "text_g" not in workflow["5"]["inputs"]
        assert workflow["6"]["inputs"]["text"] == "blur"
        assert workflow["9"]["inputs"]["seed"] == 3

    def test_optional_negative_absent_is_skipped(self):
        workflow = {
            "30": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "", "clip": ["4", 1]},
            },
            "3": {"class_type": "KSampler", "inputs": {"seed": 1, "positive": ["30", 0]}},
        }
        from comfyui_ext.detect import detect_workflow
        profile = detect_workflow(workflow)
        params = GenerationParams(positive_prompt="only pos", negative_prompt="ignored")
        apply_parameters(workflow, profile, params, 5)
        assert workflow["30"]["inputs"]["text"] == "only pos"
        assert list(workflow.keys()) == ["30", "3"]
        assert "negative" not in profile.prompts

    def test_guidance_control_flux(self):
        from comfyui_ext.detect import detect_workflow

        workflow = {
            "87": {"class_type": "CLIPTextEncode",
                   "inputs": {"text": "", "clip": ["90", 1]}},
            "88": {"class_type": "FluxGuidance",
                   "inputs": {"guidance": 1.0, "conditioning": ["87", 0]}},
            "22": {"class_type": "BasicGuider",
                   "inputs": {"conditioning": ["88", 0]}},
            "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
            "17": {"class_type": "BasicScheduler",
                   "inputs": {"steps": 10, "denoise": 1.0}},
            "13": {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["25", 0], "guider": ["22", 0],
                              "sigmas": ["17", 0]}},
        }
        profile = detect_workflow(workflow)
        params = GenerationParams(positive_prompt="flux", guidance=4.25, steps=14)
        apply_parameters(workflow, profile, params, 99)
        assert workflow["87"]["inputs"]["text"] == "flux"
        assert workflow["88"]["inputs"]["guidance"] == 4.25
        assert workflow["25"]["inputs"]["noise_seed"] == 99
        assert workflow["17"]["inputs"]["steps"] == 14

    def test_apply_seed_only_changes_seed(self, profiles):
        workflow = copy.deepcopy(profiles["basic.api.json"].workflow)
        workflow["3"]["inputs"]["steps"] = 99
        apply_seed(workflow, profiles["basic.api.json"], 1234)
        assert workflow["3"]["inputs"]["seed"] == 1234
        assert workflow["3"]["inputs"]["steps"] == 99

    def test_resolve_seed_zero_honored_negative_random(self):
        assert resolve_seed(0) == 0
        assert resolve_seed(55) == 55
        value = resolve_seed(-1)
        assert 0 <= value <= 1000000000


class TestSelectionMatching:
    def test_roles_and_custom_match(self):
        assert selected_object_ids(load_svg(("art", "mask__mask"))) == [
            "art", "mask__mask"
        ]
        assert match_input_ids(ImageInputSpec("image", "1"), ["art", "m__mask", "p__pose"]) == ["art"]
        assert match_input_ids(ImageInputSpec("mask", "1"), ["art", "m__mask"]) == ["m__mask"]
        assert match_input_ids(ImageInputSpec("pose", "1"), ["art", "p__pose"]) == ["p__pose"]
        spec = ImageInputSpec("ref", "1", match="ref_")
        assert match_input_ids(spec, ["ref_a", "art"]) == ["ref_a"]

    def test_validate_selection_missing_required(self, profiles):
        profile = profiles["inpainting.api.json"]
        with pytest.raises(ValueError, match="Mask"):
            validate_selection(profile, ["art"])
        matched = validate_selection(profile, ["art", "mask__mask"])
        assert matched == {"image": ["art"], "mask": ["mask__mask"]}


class TestImageHelpers:
    def test_process_square_main(self, tmp_path):
        source = tmp_path / "in.png"
        write_png(source, (40, 20))
        out = tmp_path / "square.png"
        metrics = CanvasMetrics()
        process_square_image(str(source), str(out), metrics, True)
        assert metrics.longest_side == 40
        assert metrics.exported_width == 40
        assert metrics.exported_height == 20
        image = Image.open(out)
        assert image.size == (40, 40)
        assert image.getpixel((0, 0))[3] == 0
        assert image.getpixel((20, 20))[3] == 255

    def test_process_square_mask_uses_existing_canvas(self, tmp_path):
        source = tmp_path / "mask.png"
        write_png(source, (10, 10))
        out = tmp_path / "square_mask.png"
        metrics = CanvasMetrics(longest_side=100, exported_width=40, exported_height=20)
        process_square_image(str(source), str(out), metrics, False)
        image = Image.open(out)
        assert image.size == (100, 100)
        assert image.getpixel((45, 45))[3] == 255
        assert image.getpixel((0, 0))[3] == 0

    def test_crop_result_with_primary_input(self, tmp_path):
        source = tmp_path / "result.png"
        write_png(source, (100, 100), (0, 255, 0, 255))
        out = tmp_path / "cropped.png"
        metrics = CanvasMetrics(longest_side=100, exported_width=40, exported_height=20)
        crop_result_image(str(source), str(out), metrics, True)
        assert Image.open(out).size == (40, 20)

    def test_crop_result_without_input_sets_metrics(self, tmp_path):
        source = tmp_path / "result.png"
        write_png(source, (30, 20))
        out = tmp_path / "cropped.png"
        metrics = CanvasMetrics()
        crop_result_image(str(source), str(out), metrics, False)
        assert Image.open(out).size == (30, 20)
        assert metrics.longest_side == 30
        assert metrics.exported_width == 30
        assert metrics.exported_height == 20

    def test_build_metadata(self, profiles, tmp_path):
        profile = profiles["img2img.api.json"]
        params = GenerationParams(
            positive_prompt="p", negative_prompt="n", cfg_scale=5.0,
            denoise=0.5, steps=30,
        )
        metadata = build_metadata(profile, params, 444, "http://host:8188")
        assert metadata["workflow"] == "img2img.api.json"
        assert metadata["workflow_name"] == "Image to Image (SDXL)"
        assert metadata["positive_prompt"] == "p"
        assert metadata["seed"] == 444
        assert metadata["steps"] == 30
        assert metadata["inputs"] == {"image": "38"}
        assert metadata["api_url"] == "http://host:8188"

    def test_insert_result_image_grid(self, profiles, tmp_path):
        profile = profiles["basic.api.json"]
        svg = load_svg()
        params = GenerationParams(positive_prompt="grid", columns=2, gap=0)
        metrics = CanvasMetrics(exported_width=10, exported_height=10)
        image_path = tmp_path / "x.png"
        write_png(image_path, (10, 10))
        metadata = {"seed": 1}
        for index in range(3):
            insert_result_image(
                svg, profile, params, metrics, str(image_path), metadata, index
            )
        images = image_elements(svg)
        assert len(images) == 3
        assert [
            (float(el.get("x")), float(el.get("y"))) for el in images
        ] == [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]
        assert images[0].get(
            "{http://www.inkscape.org/namespaces/inkscape}label"
        ) == "Generated Image: grid"
        stored = json.loads(images[0].get(
            "{http://www.inkscape.org/namespaces/inkscape}custom_metadata"
        ))
        assert stored["seed"] == 1
        assert images[0].get("{http://www.w3.org/1999/xlink}href").startswith(
            "data:image/png;base64,"
        )

    def test_insert_result_image_uses_selection_bbox(self, profiles, tmp_path):
        profile = profiles["img2img.api.json"]
        svg = load_svg(("art",))
        params = GenerationParams(positive_prompt="bbox")
        metrics = CanvasMetrics(longest_side=40, exported_width=30, exported_height=40)
        image_path = tmp_path / "x.png"
        write_png(image_path, (30, 40))
        insert_result_image(svg, profile, params, metrics, str(image_path), {}, 0)
        element = image_elements(svg)[0]
        assert float(element.get("x")) == pytest.approx(10)
        assert float(element.get("y")) == pytest.approx(20)
        assert float(element.get("width")) == pytest.approx(30)
        assert float(element.get("height")) == pytest.approx(40)

    def test_gap_percentage(self, profiles, tmp_path):
        profile = profiles["basic.api.json"]
        svg = load_svg()
        params = GenerationParams(positive_prompt="gap", columns=2, gap=10)
        metrics = CanvasMetrics(exported_width=10, exported_height=10)
        image_path = tmp_path / "x.png"
        write_png(image_path, (10, 10))
        insert_result_image(svg, profile, params, metrics, str(image_path), {}, 1)
        assert float(image_elements(svg)[0].get("x")) == pytest.approx(11.0)


class TestPipeline:
    def run_pipeline(self, profiles, profile_id, svg, params, client, tmp_path,
                     monkeypatch=None, cancel_event=None, progress=None):
        return ComfyPipeline(
            client=client,
            svg=svg,
            input_file=str(tmp_path / "in.svg"),
            profile=profiles[profile_id],
            params=params,
            tempdir=str(tmp_path),
            progress=progress,
            cancel_event=cancel_event,
        ).run()

    def test_basic_batch_two_and_seed_reroll(self, profiles, tmp_path, monkeypatch):
        client = make_client()
        seen_seeds = []

        def queue_prompt(workflow):
            seen_seeds.append(workflow["3"]["inputs"]["seed"])
            return {"prompt_id": f"p{len(seen_seeds)}"}

        client.queue_prompt.side_effect = queue_prompt
        client.get_history.side_effect = lambda prompt_id: {
            prompt_id: {
                "status": {"status_str": "success", "completed": True},
                "outputs": {"9": {"images": [
                    {"filename": "a.png", "subfolder": "", "type": "output"}
                ]}},
            }
        }
        monkeypatch.setattr(engine, "resolve_seed", Mock(side_effect=[11, 22]))
        progress = []
        params = GenerationParams(
            positive_prompt="batch", seed=-1, batch=2, availability_timeout=5.0,
        )
        svg = load_svg()
        results = self.run_pipeline(
            profiles, "basic.api.json", svg, params, client, tmp_path,
            progress=progress.append,
        )
        assert len(results) == 2
        assert seen_seeds == [11, 22]
        images = image_elements(svg)
        assert len(images) == 2
        seeds = [
            json.loads(el.get(
                "{http://www.inkscape.org/namespaces/inkscape}custom_metadata"
            ))["seed"]
            for el in images
        ]
        assert seeds == [11, 22]
        client.wait_until_available.assert_called_once_with(
            timeout=5.0, interval=1.0
        )
        assert progress[0] == "Checking ComfyUI server..."
        assert progress[-1] == "Done."
        assert any("Waiting for ComfyUI" in message for message in progress)

    def test_image_workflow_exports_and_uploads_once_per_job(
        self, profiles, tmp_path, monkeypatch
    ):
        client = make_client(png_bytes((40, 40)))
        client.load_image.return_value = "up/img.png"
        exported = []

        def fake_export(input_file, object_ids, output_path):
            exported.append((object_ids, output_path))
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            write_png(output_path, (40, 20))

        monkeypatch.setattr(engine, "export_objects", fake_export)
        params = GenerationParams(positive_prompt="img", batch=2, seed=5)
        svg = load_svg(("art",))
        self.run_pipeline(
            profiles, "img2img.api.json", svg, params, client, tmp_path
        )
        assert len(exported) == 1
        assert exported[0][0] == ["art"]
        client.load_image.assert_called_once()
        uploaded_workflows = [
            call.args[0] for call in client.queue_prompt.call_args_list
        ]
        assert len(uploaded_workflows) == 2
        assert uploaded_workflows[0]["38"]["inputs"]["image"] == "up/img.png"
        assert len(image_elements(svg)) == 2

    def test_inpainting_uploads_image_and_mask(self, profiles, tmp_path, monkeypatch):
        client = make_client(png_bytes((100, 100)))
        client.load_image.side_effect = ["img.png", "mask.png"]
        exported = []

        def fake_export(input_file, object_ids, output_path):
            exported.append((object_ids, output_path))
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            size = (40, 20) if "image_export" in output_path else (10, 10)
            write_png(output_path, size)

        monkeypatch.setattr(engine, "export_objects", fake_export)
        params = GenerationParams(positive_prompt="inpaint")
        svg = load_svg(("art", "mask__mask"))
        self.run_pipeline(
            profiles, "inpainting.api.json", svg, params, client, tmp_path
        )
        assert len(exported) == 2
        assert client.load_image.call_count == 2
        workflow = client.queue_prompt.call_args.args[0]
        assert workflow["17"]["inputs"]["image"] == "img.png"
        assert workflow["21"]["inputs"]["image"] == "mask.png"

    def test_pose_workflow_uploads_and_inserts_at_pose_bbox(
        self, profiles, tmp_path, monkeypatch
    ):
        client = make_client(png_bytes((40, 40)))
        client.load_image.return_value = "up/pose.png"
        exported = []

        def fake_export(input_file, object_ids, output_path):
            exported.append((object_ids, output_path))
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            write_png(output_path, (40, 20))

        monkeypatch.setattr(engine, "export_objects", fake_export)
        params = GenerationParams(positive_prompt="pose test", seed=-1)
        svg = load_svg(("pose__pose",))
        self.run_pipeline(
            profiles, "pose.api.json", svg, params, client, tmp_path
        )
        assert len(exported) == 1
        assert exported[0][0] == ["pose__pose"]
        client.load_image.assert_called_once()
        workflow = client.queue_prompt.call_args.args[0]
        assert workflow["9"]["inputs"]["image"] == "up/pose.png"
        images = image_elements(svg)
        assert len(images) == 1
        assert float(images[0].get("x")) == pytest.approx(15)
        assert float(images[0].get("y")) == pytest.approx(25)
        assert float(images[0].get("width")) == pytest.approx(10)
        assert float(images[0].get("height")) == pytest.approx(10)
        metadata = json.loads(images[0].get(
            "{http://www.inkscape.org/namespaces/inkscape}custom_metadata"
        ))
        assert metadata["inputs"] == {"pose": "9"}
        assert metadata["workflow"] == "pose.api.json"

    def test_pose_requires_pose_selection(self, profiles, tmp_path, monkeypatch):
        client = make_client()
        monkeypatch.setattr(
            engine, "export_objects",
            lambda *args, **kwargs: pytest.fail("should not export"),
        )
        svg = load_svg(("art",))
        with pytest.raises(ValueError, match="__pose"):
            self.run_pipeline(
                profiles, "pose.api.json", svg,
                GenerationParams(positive_prompt="pose"), client, tmp_path,
            )
        client.queue_prompt.assert_not_called()

    def test_missing_required_selection_raises_before_network(
        self, profiles, tmp_path
    ):
        client = make_client()
        params = GenerationParams(positive_prompt="img")
        svg = load_svg()
        with pytest.raises(ValueError, match="Input Image"):
            self.run_pipeline(
                profiles, "img2img.api.json", svg, params, client, tmp_path
            )
        client.queue_prompt.assert_not_called()

    def test_missing_prompt_id_raises(self, profiles, tmp_path):
        client = make_client()
        client.queue_prompt.return_value = {}
        svg = load_svg()
        with pytest.raises(ValueError, match="prompt_id"):
            self.run_pipeline(
                profiles, "basic.api.json", svg,
                GenerationParams(positive_prompt="x"), client, tmp_path,
            )

    def test_comfy_error_status_raises(self, profiles, tmp_path):
        client = make_client()
        client.get_history.return_value = {
            "p1": {
                "status": {
                    "status_str": "error",
                    "completed": False,
                    "messages": [
                        ["execution_error", {"exception_message": "CUDA OOM"}]
                    ],
                },
                "outputs": {},
            }
        }
        svg = load_svg()
        with pytest.raises(RuntimeError, match="CUDA OOM"):
            self.run_pipeline(
                profiles, "basic.api.json", svg,
                GenerationParams(positive_prompt="x"), client, tmp_path,
            )
        assert image_elements(svg) == []

    def test_no_images_raises(self, profiles, tmp_path):
        client = make_client()
        client.get_history.return_value = {
            "p1": {
                "status": {"status_str": "success", "completed": True},
                "outputs": {},
            }
        }
        svg = load_svg()
        with pytest.raises(RuntimeError, match="no images"):
            self.run_pipeline(
                profiles, "basic.api.json", svg,
                GenerationParams(positive_prompt="x"), client, tmp_path,
            )

    def test_timeout_raises(self, profiles, tmp_path):
        client = make_client()
        client.get_history.return_value = {}
        svg = load_svg()
        with pytest.raises(TimeoutError, match="Timed out"):
            self.run_pipeline(
                profiles, "basic.api.json", svg,
                GenerationParams(positive_prompt="x", timeout=0),
                client, tmp_path,
            )

    def test_error_leaves_svg_unmodified(self, profiles, tmp_path, monkeypatch):
        client = make_client()
        client.get_history.side_effect = RuntimeError("boom")
        svg = load_svg()
        with pytest.raises(RuntimeError, match="boom"):
            self.run_pipeline(
                profiles, "basic.api.json", svg,
                GenerationParams(positive_prompt="x"), client, tmp_path,
            )
        assert image_elements(svg) == []

    def test_cancel_before_start(self, profiles, tmp_path):
        client = make_client()
        event = threading.Event()
        event.set()
        svg = load_svg()
        with pytest.raises(GenerationCancelled):
            self.run_pipeline(
                profiles, "basic.api.json", svg,
                GenerationParams(positive_prompt="x"), client, tmp_path,
                cancel_event=event,
            )

    def test_cancel_during_polling(self, profiles, tmp_path):
        client = make_client()
        event = threading.Event()

        def history(prompt_id):
            event.set()
            return {}

        client.get_history.side_effect = history
        svg = load_svg()
        with pytest.raises(GenerationCancelled):
            self.run_pipeline(
                profiles, "basic.api.json", svg,
                GenerationParams(positive_prompt="x", timeout=100),
                client, tmp_path, cancel_event=event,
            )

    def test_run_generation_job_cleans_tempdir(
        self, profiles, tmp_path, monkeypatch
    ):
        client = make_client()
        created = tmp_path / "job_tmp"

        def fake_mkdtemp(prefix):
            created.mkdir()
            return str(created)

        monkeypatch.setattr(engine.tempfile, "mkdtemp", fake_mkdtemp)
        svg = load_svg()
        results = run_generation_job(
            client=client,
            svg=svg,
            input_file=str(tmp_path / "in.svg"),
            profile=profiles["basic.api.json"],
            params=GenerationParams(positive_prompt="clean"),
        )
        assert len(results) == 1
        assert not created.exists()
