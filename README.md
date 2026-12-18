![ComfyUIInkscapeExtension.png](assets/ComfyUIInkscapeExtension.png)
# Inkscape ComfyUI Extension
An Inkscape extension that integrates ComfyUI - turning Inkscape into Recraft++

![Sample.png](assets/Sample.png)

The **Inkscape ComfyUI Extension** integrates Inkscape with the ComfyUI API, enabling users to generate images based on selected SVG objects and specified prompts. This extension facilitates the creation of AI-generated images directly within Inkscape, streamlining the design workflow.

[<img src="assets/support-me-on-patreon.png">](https://www.patreon.com/bePatron?u=26347598)

## Key Features

* **Dynamic workflow picker**: a GTK workflow dialog discovers API-format workflows at runtime and builds its controls from the selected workflow graph.
* **Automatic workflow introspection**: detects prompt encoders, sampler controls, and image/mask inputs for standard SDXL and modern custom-sampler workflows (including Flux-style `SamplerCustomAdvanced` graphs).
* **Bundled + user workflows**: ships SDXL text-to-image, image-to-image, inpainting, seamless img2img, and a pose (OpenPose ControlNet) workflow; add your own via the user workflow folder or the **Import...** button.
* **Workflow manifests**: optional `<workflow>.comfyui.json` sidecars override names, descriptions, ordering, node roles, and defaults.
* **ComfyUI availability polling** with clear connection errors and configurable generation timeout.
* **Batch output** with columns and gap % controls.
* **Metadata embedding** on generated images so settings can be recovered later.

## Dependencies

* Inkscape 1.1 or newer (tested with Inkscape 1.4.2). The dialog requires GTK 3 / PyGObject, which ships with Inkscape.
* ComfyUI API accessible at the configured URL (default: `http://127.0.0.1:8188/`).

## Installation

1. [Set up ComfyUI](https://stable-diffusion-art.com/how-to-install-comfyui/) and make sure its API is reachable.
2. [Install Inkscape](https://inkscape.org/release/inkscape-1.4/).
3. Open the Inkscape user extensions directory:
   - **Edit > Preferences > System** (Inkscape > Settings on macOS)
   - Press **"Open"** next to **User extensions**
4. Copy these files/folders into that directory:
   > `comfyui_extension.py`<br>
   > `comfyui.inx`<br>
   > `comfyui_ext/` (the redesigned implementation package)<br>
   > `assets/` (bundled workflows live in `assets/workflows/api/`)
5. Restart Inkscape to load the extension.

For development, the extension files can be symlinked/junctioned into the user extensions directory instead of copied.

## Workflow Discovery

Two locations are scanned when the ComfyUI dialog opens:

1. **Bundled**: `assets/workflows/api/` next to the extension.
2. **User**: `<user extensions directory>/comfyui_workflows/`.

A user workflow with the same filename overrides the bundled one. Use **Refresh** after adding files, **Open Folder** to manage the user folder, or **Import...** to copy an API-format JSON workflow (and its sidecar manifest, if present) into it.

Only ComfyUI **API format** workflows are accepted. If you select a UI-format workflow (the format with `nodes`/`links` arrays), export it first from ComfyUI via **Workflow -> Export (API)**. Invalid or unsupported files are listed as skipped files in the dialog without blocking other workflows.

### Auto-detection

For each workflow the registry analyzes the node graph:

* **Prompts**: follows conditioning links from the sampler/guider to text encoders (`CLIPTextEncode`, `CLIPTextEncodeSDXL`, Flux text encoders, etc.) and exposes only fields the node actually has (`text`, `text_l`, `text_g`, `clip_l`, `t5xxl`). A negative prompt is optional and only shown when detected.
* **Sampler controls**: detects `KSampler`/`KSamplerAdvanced` fields directly, or follows `SamplerCustomAdvanced`/`CFGGuider`/`BasicGuider` links to `RandomNoise` (seed), `BasicScheduler` (steps/denoise), `FluxGuidance` (guidance), and guider CFG.
* **Image inputs**: traces `LoadImage` nodes feeding the sampler's latent image chain; images feeding mask paths (e.g. through `InvertMask`/`VAEEncodeForInpaint`) become **Mask** inputs; images feeding ControlNet/Pose/preprocessor nodes (without also feeding the latent chain) become **Pose** inputs. Unclassified image inputs are surfaced as auxiliary inputs with a warning.

The dialog only shows the controls relevant to the selected workflow (for example **Guidance** instead of **CFG Scale** for Flux).

### Workflow manifests

Create a sidecar named by replacing the workflow's `.json` suffix with `.comfyui.json` (for example `img2img.api.json` -> `img2img.api.comfyui.json`). Every section is optional and overrides auto-detection:

```json
{
  "schema": 1,
  "name": "FLUX Img2Img",
  "description": "Custom workflow using IP-Adapter",
  "order": 50,
  "prompts": {
    "positive": { "node": "87", "fields": ["text"] },
    "negative": null
  },
  "controls": {
    "seed": { "node": "25", "field": "noise_seed" },
    "steps": { "node": "17", "field": "steps" },
    "denoise": { "node": "17", "field": "denoise" },
    "guidance": { "node": "88", "field": "guidance" }
  },
  "inputs": {
    "image": { "node": "80", "field": "image", "label": "Input Image" }
  },
  "defaults": {
    "positive_prompt": "a cozy cabin at dusk",
    "cfg_scale": 6.0
  }
}
```

Control keys: `seed`, `steps`, `cfg`, `denoise`, `guidance`. Input entries support `role`, `node`, `field` (default `image`), `label`, `required`, and `match` (substring used to match selected SVG object IDs). Set an entry to `null` to remove an auto-detected prompt/control/input. Manifest problems are reported as workflow warnings and the auto-detected values are retained where possible.

## Usage

1. Open **Extensions > Render > ComfyUI**.
2. Choose a workflow in the dropdown. The dialog rebuilds prompts, generation controls, and input requirements for that workflow.
3. Adjust the prompt/controls. The **SVG Inputs** section shows whether the current Inkscape selection satisfies each required input:
   - **Input Image**: selected object(s) without `__mask` or `__pose` in their ID.
   - **Mask**: selected object(s) whose ID contains `__mask`.
   - **Pose**: selected object(s) whose ID contains `__pose`.
   - Additional/auxiliary roles use the manifest's `match` substring (or rely on standard selection rules).
4. Click **Apply**. The dialog shows progress while the job is queued, polled, downloaded, and inserted. **Cancel** stops local waiting without interrupting ComfyUI's shared queue.
5. Restart Inkscape after editing the `.inx` or extension files; Python code is loaded when the extension runs.

### Text To Image

1. Open **Extensions > Render > ComfyUI** and select a text-to-image workflow such as **Text to Image (SDXL)**.
2. Enter your prompt and adjust controls.
3. Press **Apply** and wait for the generated image(s) to appear.

![SampleGroovy.png](assets/SampleGroovy.png)

### Image To Image

1. Draw something and select the object(s) (grouping helps).
2. Open the dialog and select an image-to-image workflow such as **Image to Image (SDXL)** or **Seamless Image to Image**.
3. The **SVG Inputs** section should show the selection as satisfied.
4. Press **Apply**.

![SampleCharacter.png](assets/SampleCharacter.png)

### Inpainting

1. Draw a transparent rectangle matching the full input bounding box and group it.
2. Right-click the group, choose **Object Properties**, set an ID containing `__mask`, and press **Set**.
3. Draw the shapes that should define the mask inside this group.
4. Select both the input object(s) and the mask group.
5. Open the dialog, choose **Inpainting (Masked)**, and press **Apply**.

![SampleGroovy.png](assets/SampleInpaint.png)

### Pose (OpenPose ControlNet)

The bundled **Pose (OpenPose ControlNet)** workflow uses ComfyUI's native SDPose nodes to extract a whole-body OpenPose skeleton from a reference image, then generates a 512×512 SD 1.5 image controlled by that pose.

Required models (edit `assets/workflows/api/pose.api.json` if your filenames differ):

* `models/checkpoints/sdpose_wholebody_fp16.safetensors`
* `models/checkpoints/v1-5-pruned-emaonly.safetensors`
* `models/controlnet/control_v11p_sd15_openpose_fp16.safetensors`

1. Place/import the pose reference image in the SVG and give its object an ID containing `__pose` (Object Properties → ID).
2. Select that object (the pose input uses ID matching `__pose`).
3. Open the ComfyUI dialog and choose **Pose (OpenPose ControlNet)**.
4. Enter a prompt and press **Apply**. The result is inserted at the selected object's bounding box.

### Tips

* Set the seed to `-1` for a random seed. Seed `0` is honored as an explicit seed.
* To inspect values used for an image, select it and open **Edit > XML Editor**; expand the `inkscape:custom_metadata` attribute to see the workflow, prompts, seed, steps, and other settings.
* Join the generated images with the same prompt to refine results; experiment with masks and denoise.
* If ComfyUI is on another machine, update the API URL in the dialog and start ComfyUI with `--listen 0.0.0.0`.

## Security Considerations

* **API interactions**: the extension communicates with the ComfyUI API via HTTP requests. Ensure the configured API URL is trusted and secure.
* **File handling**: temporary files are created during export/generation and removed after each job. Workflow JSON files are read from the bundled and user workflow folders; only API-format dicts are executed/sent to ComfyUI.

## Help Wanted

I'm very open to help from others!

### Ways you could help

* Test with custom workflows and manifests (especially advanced Flux/sampler graphs and multi-input workflows).
* Add manifests or detection improvements for workflows that auto-detection cannot classify.
* Improve the GTK dialog UX (layout, workflow management, per-workflow presets).
* "Relative masking": if a mask element is on top of the input element it should automatically clip the mask according to the input transform/position.
* Suggest features and improvements.

## Credits

* Basic SDXL Txt2Img Workflow by OpenArt:
  https://openart.ai/workflows/openart/basic-sdxl-workflow/P8VEtDSQGYf4pOugtnvO
* Basic SDXL Img2Img Workflow by OpenArt:
  https://openart.ai/workflows/openart/basic-sdxl-img2img-workflow/yrUf3Yj2kqSHVbZsS9vy
* Basic Inpainting modded from Prompting Pixels:
  https://promptingpixels.com/comfyui-workflows/
* Original extension by a-nom-ali.

[<img src="assets/support-me-on-patreon.png">](https://www.patreon.com/bePatron?u=26347598)
