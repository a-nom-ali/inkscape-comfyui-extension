from comfyui_ext.detect import detect_workflow
from comfyui_ext.gui_model import (
    available_controls,
    initial_params,
    selection_status,
    validate_submission,
    workflow_display_name,
)
from comfyui_ext.model import GenerationParams


BASIC = {
    "1": {
        "class_type": "CLIPTextEncodeSDXL",
        "inputs": {"text_g": "workflow pos", "text_l": "workflow pos", "clip": ["9", 1]},
    },
    "2": {
        "class_type": "CLIPTextEncodeSDXL",
        "inputs": {"text_g": "workflow neg", "text_l": "workflow neg", "clip": ["9", 1]},
    },
    "3": {
        "class_type": "KSampler",
        "inputs": {
            "seed": 77, "steps": 15, "cfg": 6.0, "denoise": 0.6,
            "positive": ["1", 0], "negative": ["2", 0],
        },
    },
}

BASIC_IMAGE = {
    **BASIC,
    "4": {
        "class_type": "LoadImage",
        "inputs": {"image": "x.png", "upload": "image"},
    },
    "5": {
        "class_type": "VAEEncode",
        "inputs": {"pixels": ["4", 0]},
    },
}
BASIC_IMAGE["3"] = {
    **BASIC["3"],
    "inputs": {**BASIC["3"]["inputs"], "latent_image": ["5", 0]},
}


def profile(data=None, source="bundled"):
    return detect_workflow(data or BASIC, workflow_id="wf.json", name="WF", source=source)


class TestParams:
    def test_initial_params_reads_workflow_values(self):
        p = profile()
        params = initial_params(p)
        assert params.positive_prompt == "workflow pos"
        assert params.negative_prompt == "workflow neg"
        assert params.seed == 77
        assert params.steps == 15
        assert params.cfg_scale == 6.0
        assert params.denoise == 0.6

    def test_manifest_defaults_override_workflow(self):
        p = profile()
        p.defaults = {"positive_prompt": "manifest prompt", "cfg_scale": 9.0}
        params = initial_params(p)
        assert params.positive_prompt == "manifest prompt"
        assert params.cfg_scale == 9.0
        assert params.steps == 15

    def test_output_and_saved_override(self):
        p = profile()
        params = initial_params(
            p,
            saved_params={"positive_prompt": "saved prompt", "seed": 12},
            output_defaults={"batch": 4, "columns": 2, "gap": 2.0, "timeout": 99.0},
        )
        assert params.positive_prompt == "saved prompt"
        assert params.seed == 12
        assert params.batch == 4
        assert params.columns == 2
        assert params.gap == 2.0
        assert params.timeout == 99.0

    def test_flux_controls_show_guidance_not_cfg(self):
        workflow = {
            "87": {"class_type": "CLIPTextEncode",
                   "inputs": {"text": "flux", "clip": ["90", 1]}},
            "88": {"class_type": "FluxGuidance",
                   "inputs": {"guidance": 3.5, "conditioning": ["87", 0]}},
            "22": {"class_type": "BasicGuider",
                   "inputs": {"conditioning": ["88", 0]}},
            "25": {"class_type": "RandomNoise", "inputs": {"noise_seed": 9}},
            "17": {"class_type": "BasicScheduler",
                   "inputs": {"steps": 12, "denoise": 1.0}},
            "13": {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["25", 0], "guider": ["22", 0],
                              "sigmas": ["17", 0]}},
        }
        p = detect_workflow(workflow)
        controls = available_controls(p)
        assert ("guidance", "Guidance") in controls
        assert ("cfg", "CFG Scale") not in controls
        params = initial_params(p)
        assert params.guidance == 3.5
        assert params.steps == 12


class TestValidation:
    def test_validate_accepts_text_workflow(self):
        assert not validate_submission(profile(), GenerationParams(positive_prompt="x"), [])

    def test_missing_prompt_error(self):
        errors = validate_submission(profile(), GenerationParams(positive_prompt="  "), [])
        assert any("positive prompt" in error.lower() for error in errors)

    def test_image_required(self):
        p = profile(BASIC_IMAGE)
        errors = validate_submission(p, GenerationParams(positive_prompt="x"), [])
        assert errors == ["No selection for Input Image."]

    def test_image_selection_matches_non_reserved(self):
        p = profile(BASIC_IMAGE)
        assert not validate_submission(
            p, GenerationParams(positive_prompt="x"), ["art"]
        )
        errors = validate_submission(
            p, GenerationParams(positive_prompt="x"), ["art__mask"]
        )
        assert errors == ["No selection for Input Image."]

    def test_selection_status_roles(self):
        p = profile(BASIC_IMAGE)
        statuses = selection_status(p, ["art", "m__mask", "p__pose"])
        assert statuses[0][1] == ["art"]

    def test_numeric_ranges(self):
        p = profile()
        errors = validate_submission(
            p,
            GenerationParams(
                positive_prompt="x", batch=0, columns=0, gap=-1, timeout=0
            ),
            [],
        )
        assert len(errors) == 4

    def test_display_name_marks_user_source(self):
        assert workflow_display_name(profile(source="bundled")) == "WF"
        assert workflow_display_name(profile(source="user")) == "WF (custom)"
