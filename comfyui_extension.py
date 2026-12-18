#!/usr/bin/env python3
"""Inkscape extension integrating ComfyUI image generation into SVG documents."""

from pathlib import Path

import inkex

from comfyui_ext.client import ComfyClient
from comfyui_ext.detect import WorkflowFormatError
from comfyui_ext.engine import run_generation_job, selected_object_ids
from comfyui_ext.gui_model import initial_params, validate_submission
from comfyui_ext.registry import (
    default_bundled_workflow_dir,
    load_profile_from_path,
    scan_workflows,
)
from comfyui_ext.settings import SettingsStore, default_user_workflow_dir


class ComfyUIExtension(inkex.EffectExtension):
    """Inkscape effect extension for ComfyUI workflows."""

    def add_arguments(self, pars):
        pars.add_argument(
            "--no-gui",
            action="store_true",
            default=False,
            help="Run without the GTK workflow picker (for automation).",
        )
        pars.add_argument("--workflow", type=str, default=None,
                          help="Workflow id/name for headless mode.")
        pars.add_argument("--workflow_path", type=str, default=None,
                          help="Workflow JSON path for headless mode.")
        pars.add_argument("--positive_prompt", type=str, default=None)
        pars.add_argument("--negative_prompt", type=str, default=None)
        pars.add_argument("--cfg_scale", type=float, default=None)
        pars.add_argument("--denoise", type=float, default=None)
        pars.add_argument("--seed", type=int, default=None)
        pars.add_argument("--steps", type=int, default=None)
        pars.add_argument("--guidance", type=float, default=None)
        pars.add_argument("--batch", type=int, default=None)
        pars.add_argument("--columns", type=int, default=None)
        pars.add_argument("--gap", type=float, default=None)
        pars.add_argument("--api_url", type=str, default=None)
        pars.add_argument("--timeout", type=float, default=None)

    def _workflow_dirs(self):
        return [
            ("bundled", default_bundled_workflow_dir()),
            ("user", default_user_workflow_dir()),
        ]

    def effect(self):
        settings = SettingsStore()
        workflow_dirs = self._workflow_dirs()
        if self.options.no_gui:
            return self._run_headless(settings, workflow_dirs)

        try:
            # pylint: disable-next=import-outside-toplevel
            from comfyui_ext.gui import run_workflow_dialog
        except ImportError as error:
            raise inkex.AbortExtension(
                f"GTK 3 (PyGObject) is required for the ComfyUI dialog: {error}"
            ) from error

        run_workflow_dialog(
            svg=self.svg,
            input_file=self.options.input_file,
            workflow_dirs=workflow_dirs,
            user_workflow_dir=default_user_workflow_dir(),
            settings=settings,
        )
        return None

    def _resolve_profile(self, registry, settings, workflow_dirs):
        if not registry.profiles and not self.options.workflow and not self.options.workflow_path:
            if registry.issues:
                details = "; ".join(str(issue) for issue in registry.issues)
                raise ValueError(f"No usable workflows found: {details}")
            searched = ", ".join(str(path) for _, path in workflow_dirs)
            raise ValueError(f"No workflows found in: {searched}")

        key = self.options.workflow_path or self.options.workflow
        if key:
            path = Path(key).expanduser()
            if path.is_file():
                resolved = path.resolve()
                for profile in registry.profiles:
                    if profile.path and Path(profile.path).resolve() == resolved:
                        return profile
                return load_profile_from_path(path, source="user")
            profile = registry.find(key)
            if profile is not None:
                return profile
            available = ", ".join(p.name for p in registry.profiles) or "none"
            raise ValueError(
                f"Workflow '{key}' not found. Available workflows: {available}"
            )

        if settings.last_workflow_id:
            profile = registry.get(settings.last_workflow_id)
            if profile is not None:
                return profile
        if registry.profiles:
            return registry.profiles[0]
        raise ValueError("No usable workflows found.")

    def _apply_cli_overrides(self, params):
        overrides = {
            "positive_prompt": self.options.positive_prompt,
            "negative_prompt": self.options.negative_prompt,
            "cfg_scale": self.options.cfg_scale,
            "denoise": self.options.denoise,
            "seed": self.options.seed,
            "steps": self.options.steps,
            "guidance": self.options.guidance,
            "batch": self.options.batch,
            "columns": self.options.columns,
            "gap": self.options.gap,
            "timeout": self.options.timeout,
        }
        for key, value in overrides.items():
            if value is not None:
                setattr(params, key, value)
        return params

    def _run_headless(self, settings, workflow_dirs):
        try:
            registry = scan_workflows(workflow_dirs)
            profile = self._resolve_profile(registry, settings, workflow_dirs)
            defaults = dict(settings.output_defaults())
            defaults.setdefault("timeout", settings.timeout)
            defaults.setdefault("availability_timeout", settings.availability_timeout)
            params = initial_params(
                profile,
                settings.saved_workflow_params(profile.workflow_id),
                defaults,
            )
            params = self._apply_cli_overrides(params)
            params.availability_timeout = settings.availability_timeout

            selected = selected_object_ids(self.svg)
            errors = validate_submission(profile, params, selected)
            if errors:
                raise ValueError("\n".join(errors))

            api_url = self.options.api_url or settings.api_url
            client = ComfyClient(api_url, timeout=max(30.0, params.timeout))
            run_generation_job(
                client=client,
                svg=self.svg,
                input_file=self.options.input_file,
                profile=profile,
                params=params,
            )
            settings.update_connection(api_url, params.timeout)
            settings.store_workflow_params(profile.workflow_id, params)
            settings.save()
        except (ValueError, OSError, WorkflowFormatError, RuntimeError, TimeoutError) as error:
            raise inkex.AbortExtension(str(error)) from error


if __name__ == "__main__":
    ComfyUIExtension().run()
