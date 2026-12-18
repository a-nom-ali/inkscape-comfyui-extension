import pytest

from comfyui_ext.detect import (
    WorkflowFormatError,
    detect_workflow,
    validate_api_workflow,
)
from comfyui_ext.registry import (
    default_bundled_workflow_dir,
    scan_workflows,
)


@pytest.fixture(scope="module")
def bundled():
    return scan_workflows([("bundled", default_bundled_workflow_dir())])


def flux_advanced_workflow():
    return {
        "25": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": 42, "control_after_generate": "fixed"},
        },
        "17": {
            "class_type": "BasicScheduler",
            "inputs": {"scheduler": "simple", "steps": 12, "denoise": 1.0},
        },
        "16": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler"},
        },
        "87": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "flux prompt", "clip": ["90", 1]},
        },
        "88": {
            "class_type": "FluxGuidance",
            "inputs": {"guidance": 3.5, "conditioning": ["87", 0]},
        },
        "22": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["90", 0], "conditioning": ["88", 0]},
        },
        "13": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["25", 0],
                "guider": ["22", 0],
                "sampler": ["16", 0],
                "sigmas": ["17", 0],
                "latent_image": ["77", 0],
            },
        },
        "77": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1024, "height": 1024, "batch_size": 1},
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}},
    }


class TestRealWorkflows:
    def test_basic_detection(self, bundled):
        profile = bundled.get("basic.api.json")
        assert {r.node_id for r in profile.prompts["positive"]} == {"30"}
        assert {r.field for r in profile.prompts["positive"]} == {
            "text_g", "text_l"
        }
        assert {r.node_id for r in profile.prompts["negative"]} == {"33"}
        assert set(profile.controls) == {"seed", "steps", "cfg", "denoise"}
        assert all(ref.node_id == "3" for ref in profile.controls.values())
        assert profile.inputs == ()
        assert profile.warnings == []

    def test_img2img_detection(self, bundled):
        profile = bundled.get("img2img.api.json")
        assert {r.node_id for r in profile.prompts["positive"]} == {"16"}
        assert {r.node_id for r in profile.prompts["negative"]} == {"19"}
        assert profile.controls["seed"].node_id == "36"
        assert [(s.role, s.node_id, s.field) for s in profile.inputs] == [
            ("image", "38", "image")
        ]
        assert profile.requires_selection

    def test_inpainting_detection(self, bundled):
        profile = bundled.get("inpainting.api.json")
        assert {r.node_id for r in profile.prompts["positive"]} == {"5"}
        assert {r.field for r in profile.prompts["positive"]} == {"text"}
        assert {r.node_id for r in profile.prompts["negative"]} == {"6"}
        assert profile.controls["seed"].node_id == "9"
        assert [(s.role, s.node_id, s.field) for s in profile.inputs] == [
            ("image", "17", "image"),
            ("mask", "21", "image"),
        ]

    def test_seamless_detection(self, bundled):
        profile = bundled.get(
            "workflow-basic-sdxl-img2img-workflow-openart-openart.ai.seamless.api.json"
        )
        assert [(s.role, s.node_id) for s in profile.inputs] == [("image", "38")]
        assert profile.controls["seed"].node_id == "36"

    def test_pose_workflow_detection(self, bundled):
        profile = bundled.get("pose.api.json")
        assert profile.name == "Pose (OpenPose ControlNet)"
        assert profile.order == 35
        assert {r.node_id for r in profile.prompts["positive"]} == {"21"}
        assert {r.node_id for r in profile.prompts["negative"]} == {"22"}
        assert {r.node_id for r in profile.prompts["positive"]}.isdisjoint(
            {r.node_id for r in profile.prompts["negative"]}
        )
        assert set(profile.controls) == {"seed", "steps", "cfg", "denoise"}
        assert all(ref.node_id == "26" for ref in profile.controls.values())
        assert [(s.role, s.node_id, s.field) for s in profile.inputs] == [
            ("pose", "9", "image")
        ]
        assert profile.primary_input.role == "pose"
        assert profile.warnings == []

    def test_bundled_names_and_order(self, bundled):
        assert [p.name for p in bundled.profiles] == [
            "Text to Image (SDXL)",
            "Image to Image (SDXL)",
            "Inpainting (Masked)",
            "Pose (OpenPose ControlNet)",
            "Seamless Image to Image",
        ]

    def test_ui_format_file_is_skipped_with_clear_issue(self, bundled):
        messages = [str(issue) for issue in bundled.issues]
        assert any("UI format" in message for message in messages)
        assert any("Workflow -> Export (API)" in message for message in messages)


class TestFormatValidation:
    def test_rejects_ui_format(self):
        with pytest.raises(WorkflowFormatError, match="UI format"):
            validate_api_workflow({"nodes": [], "links": []})

    @pytest.mark.parametrize("data", [None, {}, [], "text"])
    def test_rejects_non_workflow_data(self, data):
        with pytest.raises(WorkflowFormatError):
            validate_api_workflow(data)

    def test_rejects_missing_class_type(self):
        with pytest.raises(WorkflowFormatError, match="class_type"):
            validate_api_workflow({"1": {"inputs": {}}})

    def test_rejects_missing_inputs(self):
        with pytest.raises(WorkflowFormatError, match="inputs"):
            validate_api_workflow({"1": {"class_type": "KSampler"}})

    def test_no_sampler_rejected(self):
        with pytest.raises(WorkflowFormatError, match="No supported sampler"):
            detect_workflow({
                "4": {
                    "class_type": "CheckpointLoaderSimple",
                    "inputs": {"ckpt_name": "x.safetensors"},
                }
            })


class TestAdvancedDetection:
    def test_flux_sampler_custom_advanced(self):
        profile = detect_workflow(flux_advanced_workflow())
        assert {r.node_id for r in profile.prompts["positive"]} == {"87"}
        assert "negative" not in profile.prompts
        assert profile.controls["seed"].node_id == "25"
        assert profile.controls["seed"].field == "noise_seed"
        assert profile.controls["steps"].node_id == "17"
        assert profile.controls["denoise"].node_id == "17"
        assert profile.controls["guidance"].node_id == "88"
        assert "cfg" not in profile.controls
        assert profile.inputs == ()
        assert profile.warnings == []

    def test_cfg_guider_prompts_and_cfg(self):
        workflow = {
            "30": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "pos", "clip": ["4", 1]},
            },
            "31": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "neg", "clip": ["4", 1]},
            },
            "22": {
                "class_type": "CFGGuider",
                "inputs": {
                    "cfg": 6.5,
                    "positive": ["30", 0],
                    "negative": ["31", 0],
                },
            },
            "13": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {"guider": ["22", 0]},
            },
        }
        profile = detect_workflow(workflow)
        assert {r.node_id for r in profile.prompts["positive"]} == {"30"}
        assert {r.node_id for r in profile.prompts["negative"]} == {"31"}
        assert profile.controls["cfg"].node_id == "22"
        assert profile.controls["cfg"].field == "cfg"

    def test_ksampler_advanced_maps_noise_seed(self):
        workflow = {
            "30": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "pos", "clip": ["4", 1]},
            },
            "31": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "neg", "clip": ["4", 1]},
            },
            "3": {
                "class_type": "KSamplerAdvanced",
                "inputs": {
                    "add_noise": "enable",
                    "noise_seed": 7,
                    "steps": 30,
                    "cfg": 8.0,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "positive": ["30", 0],
                    "negative": ["31", 0],
                    "latent_image": ["5", 0],
                },
            },
        }
        profile = detect_workflow(workflow)
        assert profile.controls["seed"].field == "noise_seed"
        assert profile.controls["steps"].field == "steps"
        assert profile.controls["cfg"].field == "cfg"
        assert "denoise" not in profile.controls

    def test_inpainting_mask_path_detection_synthetic(self):
        workflow = {
            "30": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "pos", "clip": ["4", 1]},
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 1, "steps": 20, "cfg": 7.0, "denoise": 1.0,
                    "positive": ["30", 0],
                    "latent_image": ["18", 0],
                },
            },
            "17": {
                "class_type": "LoadImage",
                "inputs": {"image": "a.png", "upload": "image"},
            },
            "21": {
                "class_type": "LoadImage",
                "inputs": {"image": "b.png", "upload": "image"},
            },
            "26": {
                "class_type": "InvertMask",
                "inputs": {"mask": ["21", 1]},
            },
            "18": {
                "class_type": "VAEEncodeForInpaint",
                "inputs": {"pixels": ["17", 0], "mask": ["26", 0]},
            },
        }
        profile = detect_workflow(workflow)
        assert [(s.role, s.node_id) for s in profile.inputs] == [
            ("image", "17"), ("mask", "21")
        ]

    def test_extra_image_becomes_auxiliary_with_warning(self):
        workflow = {
            "30": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "pos", "clip": ["4", 1]},
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 1, "steps": 20, "cfg": 7.0, "denoise": 1.0,
                    "positive": ["30", 0],
                    "latent_image": ["39", 0],
                },
            },
            "38": {
                "class_type": "LoadImage",
                "inputs": {"image": "a.png", "upload": "image"},
            },
            "50": {
                "class_type": "LoadImage",
                "inputs": {"image": "pose.png", "upload": "image"},
            },
            "39": {
                "class_type": "VAEEncode",
                "inputs": {"pixels": ["38", 0]},
            },
        }
        profile = detect_workflow(workflow)
        assert [(s.role, s.node_id) for s in profile.inputs] == [
            ("image", "38"), ("aux1", "50")
        ]
        assert any("'50'" in warning for warning in profile.warnings)

    def test_multiple_samplers_warns(self):
        workflow = {
            "30": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": "pos", "clip": ["4", 1]},
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 1, "steps": 20, "cfg": 7.0, "denoise": 1.0,
                    "positive": ["30", 0],
                },
            },
            "4": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 2, "steps": 20, "cfg": 7.0, "denoise": 1.0,
                    "positive": ["30", 0],
                },
            },
        }
        profile = detect_workflow(workflow)
        assert profile.controls["seed"].node_id == "3"
        assert any("Multiple sampler" in warning for warning in profile.warnings)

    def test_prompt_fields_only_existing_keys(self):
        workflow = {
            "30": {
                "class_type": "CLIPTextEncodeSDXL",
                "inputs": {"text_g": "pos", "text_l": "pos", "clip": ["4", 1]},
            },
            "3": {
                "class_type": "KSampler",
                "inputs": {"seed": 1, "steps": 1, "cfg": 1.0,
                           "positive": ["30", 0]},
            },
        }
        profile = detect_workflow(workflow)
        assert [r.field for r in profile.prompts["positive"]] == [
            "text_g", "text_l"
        ]
