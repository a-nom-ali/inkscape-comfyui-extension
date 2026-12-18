"""GTK3 workflow picker dialog and runner."""

# gi imports must be ordered with require_version() between them.
# pylint: disable=wrong-import-position,import-error,protected-access
# pylint: disable=consider-using-with

import json
import os
import shutil
import subprocess
import sys
import threading
from functools import partial
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk, Pango  # noqa: E402

from .client import ComfyClient  # noqa: E402
from .detect import WorkflowFormatError, validate_api_workflow  # noqa: E402
from .engine import (  # noqa: E402
    GenerationCancelled,
    run_generation_job,
    selected_object_ids,
)
from .gui_model import (  # noqa: E402
    available_controls,
    initial_params,
    selection_status,
    validate_submission,
    workflow_display_name,
)
from .model import GenerationParams  # noqa: E402
from .registry import scan_workflows  # noqa: E402
from .settings import SettingsStore  # noqa: E402


class WorkflowDialog:
    """Main custom GUI dialog."""

    def __init__(
        self,
        svg,
        input_file,
        workflow_dirs,
        user_workflow_dir,
        settings: SettingsStore,
    ):
        self.svg = svg
        self.input_file = input_file
        self.workflow_dirs = list(workflow_dirs)
        self.user_workflow_dir = Path(user_workflow_dir)
        self.settings = settings
        self.registry = scan_workflows(self.workflow_dirs)
        self.current_profile = None
        self.params_cache = {}
        self.running = False
        self.applied = False
        self.cancel_event = None
        self.worker_thread = None
        self._loading_combo = False
        self._server_checking = False
        self._pulse_source = None
        self._control_getters = {}
        self._control_widgets = {}
        self._input_rows = []

        self.window = Gtk.Window(title="ComfyUI")
        self.window.set_default_size(640, 680)
        self.window.set_border_width(0)
        self.window.connect("delete-event", self._on_delete)
        self.window.connect("destroy", self._on_destroy)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        outer.set_border_width(10)
        self.window.add(outer)

        # Header / workflow picker.
        header = Gtk.Label()
        header.set_markup("<b>ComfyUI Workflows</b>")
        header.set_xalign(0.0)
        outer.pack_start(header, False, False, 0)

        workflow_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.combo = Gtk.ComboBoxText()
        self.combo.set_hexpand(True)
        self.combo.connect("changed", self._on_workflow_changed)
        workflow_row.pack_start(self.combo, True, True, 0)

        self.refresh_button = Gtk.Button(label="Refresh")
        self.refresh_button.connect("clicked", self._on_refresh)
        workflow_row.pack_start(self.refresh_button, False, False, 0)

        self.open_folder_button = Gtk.Button(label="Open Folder")
        self.open_folder_button.connect("clicked", self._on_open_folder)
        workflow_row.pack_start(self.open_folder_button, False, False, 0)

        self.import_button = Gtk.Button(label="Import...")
        self.import_button.connect("clicked", self._on_import)
        workflow_row.pack_start(self.import_button, False, False, 0)
        outer.pack_start(workflow_row, False, False, 0)

        self.description_label = Gtk.Label()
        self.description_label.set_xalign(0.0)
        self.description_label.set_line_wrap(True)
        self.description_label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        outer.pack_start(self.description_label, False, False, 0)

        self.warning_label = Gtk.Label()
        self.warning_label.set_xalign(0.0)
        self.warning_label.set_line_wrap(True)
        self.warning_label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        outer.pack_start(self.warning_label, False, False, 0)

        # Scrollable dynamic body.
        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_vexpand(True)
        outer.pack_start(scrolled, True, True, 0)
        self.body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        scrolled.add(self.body)

        # Prompts.
        self.prompt_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.body.pack_start(self.prompt_section, False, False, 0)

        self.positive_label = Gtk.Label(label="Positive Prompt")
        self.positive_label.set_xalign(0.0)
        self.prompt_section.pack_start(self.positive_label, False, False, 0)
        self.positive_view = self._add_text_view(self.prompt_section, 68)

        self.negative_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.negative_label = Gtk.Label(label="Negative Prompt")
        self.negative_label.set_xalign(0.0)
        self.negative_box.pack_start(self.negative_label, False, False, 0)
        self.negative_view = self._add_text_view(self.negative_box, 52)
        self.prompt_section.pack_start(self.negative_box, False, False, 0)

        separator = Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL)
        self.body.pack_start(separator, False, False, 2)

        # Dynamic generation controls.
        self.generation_label = Gtk.Label()
        self.generation_label.set_markup("<b>Generation</b>")
        self.generation_label.set_xalign(0.0)
        self.body.pack_start(self.generation_label, False, False, 0)
        self.controls_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.body.pack_start(self.controls_box, False, False, 0)

        # Output controls.
        output_grid = Gtk.Grid(column_spacing=10, row_spacing=4)
        self.batch_spin = self._make_spin(1, 100, 1, 0, 1)
        output_grid.attach(Gtk.Label(label="Batch"), 0, 0, 1, 1)
        output_grid.attach(self.batch_spin, 1, 0, 1, 1)
        self.columns_spin = self._make_spin(1, 20, 1, 0, 4)
        output_grid.attach(Gtk.Label(label="Columns"), 0, 1, 1, 1)
        output_grid.attach(self.columns_spin, 1, 1, 1, 1)
        self.gap_spin = self._make_spin(0, 100, 0.5, 2, 1.0)
        output_grid.attach(Gtk.Label(label="Gap %"), 0, 2, 1, 1)
        output_grid.attach(self.gap_spin, 1, 2, 1, 1)
        self.body.pack_start(output_grid, False, False, 0)

        # Inputs.
        self.inputs_frame = Gtk.Frame(label="SVG Inputs")
        self.inputs_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.inputs_box.set_border_width(8)
        self.inputs_frame.add(self.inputs_box)
        self.body.pack_start(self.inputs_frame, False, False, 0)

        # Server connection.
        server_frame = Gtk.Frame(label="ComfyUI Server")
        server_grid = Gtk.Grid(column_spacing=10, row_spacing=6)
        server_grid.set_border_width(8)
        self.api_url_entry = Gtk.Entry()
        self.api_url_entry.set_text(self.settings.api_url)
        self.api_url_entry.set_width_chars(32)
        server_grid.attach(Gtk.Label(label="API URL"), 0, 0, 1, 1)
        server_grid.attach(self.api_url_entry, 1, 0, 1, 1)
        self.timeout_spin = self._make_spin(1, 86400, 10, 0, self.settings.timeout)
        server_grid.attach(Gtk.Label(label="Timeout (s)"), 0, 1, 1, 1)
        server_grid.attach(self.timeout_spin, 1, 1, 1, 1)
        self.check_button = Gtk.Button(label="Check")
        self.check_button.connect("clicked", self._on_check_server)
        server_grid.attach(self.check_button, 2, 0, 1, 1)
        self.server_status_label = Gtk.Label(label="Not checked")
        self.server_status_label.set_xalign(0.0)
        server_grid.attach(self.server_status_label, 1, 2, 2, 1)
        server_frame.add(server_grid)
        self.body.pack_start(server_frame, False, False, 0)

        # Progress + buttons.
        self.progress_bar = Gtk.ProgressBar()
        self.progress_bar.set_no_show_all(True)
        self.progress_bar.hide()
        outer.pack_start(self.progress_bar, False, False, 0)

        bottom = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.status_label = Gtk.Label(label="Ready.")
        self.status_label.set_xalign(0.0)
        self.status_label.set_ellipsize(Pango.EllipsizeMode.END)
        bottom.pack_start(self.status_label, True, True, 0)

        self.cancel_button = Gtk.Button(label="Cancel")
        self.cancel_button.set_no_show_all(True)
        self.cancel_button.connect("clicked", self._on_cancel)
        self.cancel_button.hide()
        bottom.pack_start(self.cancel_button, False, False, 0)

        self.close_button = Gtk.Button(label="Close")
        self.close_button.connect("clicked", self._on_close)
        bottom.pack_start(self.close_button, False, False, 0)

        self.apply_button = Gtk.Button(label="Apply")
        self.apply_button.connect("clicked", self._on_apply)
        bottom.pack_start(self.apply_button, False, False, 0)
        outer.pack_start(bottom, False, False, 0)

        self._populate_combo(self.settings.last_workflow_id)
        self._update_registry_issues()
        if self.current_profile is None:
            self._show_no_workflow_state()

    # ------------------------------------------------------------------ helpers
    def _make_spin(self, minimum, maximum, step, digits, value):
        spin = Gtk.SpinButton.new_with_range(minimum, maximum, step)
        spin.set_digits(digits)
        spin.set_numeric(True)
        spin.set_value(value)
        return spin

    def _add_text_view(self, parent, height):
        scrolled = Gtk.ScrolledWindow()
        scrolled.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scrolled.set_size_request(-1, height)
        view = Gtk.TextView()
        view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        view.set_left_margin(4)
        view.set_right_margin(4)
        view.set_top_margin(4)
        view.set_bottom_margin(4)
        scrolled.add(view)
        parent.pack_start(scrolled, False, False, 0)
        return view

    @staticmethod
    def _text_view_get(view):
        buffer = view.get_buffer()
        start, end = buffer.get_bounds()
        return buffer.get_text(start, end, True)

    @staticmethod
    def _text_view_set(view, text):
        view.get_buffer().set_text(text or "")

    def _set_label(self, label, text, color=None):
        escaped = GLib.markup_escape_text(text or "")
        if color:
            label.set_markup(f'<span foreground="{color}">{escaped}</span>')
        else:
            label.set_text(text or "")

    def _selected_workflow_id(self):
        if self._loading_combo:
            return None
        return self.combo.get_active_id()

    # ------------------------------------------------------------- registry UI
    def _populate_combo(self, preferred_id=None):
        self._loading_combo = True
        try:
            self.combo.remove_all()
            for profile in self.registry.profiles:
                self.combo.append(profile.workflow_id, workflow_display_name(profile))
            target_id = None
            known_ids = [p.workflow_id for p in self.registry.profiles]
            if preferred_id in known_ids:
                target_id = preferred_id
            elif self.current_profile and self.current_profile.workflow_id in known_ids:
                target_id = self.current_profile.workflow_id
            elif known_ids:
                target_id = known_ids[0]
            if target_id:
                self.combo.set_active_id(target_id)
        finally:
            self._loading_combo = False
        profile = self.registry.get(target_id) if target_id else None
        self._load_profile(profile)

    def _update_registry_issues(self):
        self._update_warning_label()

    def _update_warning_label(self):
        parts = []
        profile = self.current_profile
        if profile is not None and profile.warnings:
            parts.append("Workflow warnings:")
            parts.extend(f"• {warning}" for warning in profile.warnings)
        if self.registry.issues:
            parts.append("Skipped workflow files:")
            parts.extend(f"• {issue}" for issue in self.registry.issues)
        if parts:
            color = "#b00020" if self.registry.issues else "#b26a00"
            self._set_label(self.warning_label, "\n".join(parts), color)
        else:
            self.warning_label.set_text("")

    def _show_no_workflow_state(self):
        self.description_label.set_text(
            "No API-format workflows were found. Add workflows to the user "
            "workflow folder or import one."
        )
        self._update_warning_label()
        self.body.set_sensitive(False)
        self.apply_button.set_sensitive(False)

    def _load_profile(self, profile):
        self.current_profile = profile
        self._control_getters.clear()
        self._control_widgets.clear()
        self._input_rows.clear()
        self._clear_box(self.controls_box)
        self._clear_box(self.inputs_box)

        if profile is None:
            self._show_no_workflow_state()
            return

        self.body.set_sensitive(True)
        self.apply_button.set_sensitive(True)

        desc_parts = [profile.description] if profile.description else []
        if profile.path:
            desc_parts.append(f"Source: {profile.source} — {profile.path}")
        self.description_label.set_text("\n".join(desc_parts))
        self._update_warning_label()

        saved = self.settings.saved_workflow_params(profile.workflow_id)
        cached = self.params_cache.get(profile.workflow_id)
        if cached is None:
            defaults = dict(self.settings.output_defaults())
            defaults.setdefault("timeout", self.settings.timeout)
            defaults.setdefault("availability_timeout", self.settings.availability_timeout)
            params = initial_params(profile, saved, defaults)
        else:
            params = cached

        self._set_prompt_views(profile, params)
        self._build_control_rows(profile, params)
        self._set_output_values(params)
        self._build_input_rows(profile)
        self._set_status("Ready.")

    @staticmethod
    def _clear_box(box):
        for child in list(box.get_children()):
            box.remove(child)

    def _set_prompt_views(self, profile, params):
        has_positive = profile.has_prompt("positive")
        has_negative = profile.has_prompt("negative")
        self.positive_label.set_visible(has_positive)
        self.positive_view.get_parent().set_visible(has_positive)
        if has_positive:
            self._text_view_set(self.positive_view, params.positive_prompt)
        self.negative_box.set_visible(has_negative)
        if has_negative:
            self._text_view_set(self.negative_view, params.negative_prompt)

    def _control_spec(self, key, params):
        def read_spin(widget):
            return widget.get_value()

        def read_seed():
            return self._parse_seed(widget_holder["entry"])

        widget_holder = {}
        if key == "cfg":
            widget = self._make_spin(0, 100, 0.5, 2, params.cfg_scale)
            title = "CFG Scale"
            getter = partial(read_spin, widget)
        elif key == "guidance":
            widget = self._make_spin(0, 100, 0.5, 2, params.guidance)
            title = "Guidance"
            getter = partial(read_spin, widget)
        elif key == "denoise":
            widget = self._make_spin(0, 1, 0.05, 3, params.denoise)
            title = "Denoise"
            getter = partial(read_spin, widget)
        elif key == "seed":
            widget = Gtk.Entry()
            widget.set_width_chars(18)
            widget.set_text(str(params.seed))
            widget_holder["entry"] = widget
            title = "Seed (-1 = random)"
            getter = read_seed
        else:
            widget = self._make_spin(1, 10000, 1, 0, params.steps)
            title = "Steps"
            getter = partial(read_spin, widget)
        return title, widget, getter

    @staticmethod
    def _parse_seed(entry):
        text = entry.get_text().strip()
        try:
            return int(text)
        except ValueError:
            return -1

    def _build_control_rows(self, profile, params):
        controls = available_controls(profile)
        if not controls:
            label = Gtk.Label(label="This workflow exposes no editable generation controls.")
            label.set_xalign(0.0)
            self.controls_box.pack_start(label, False, False, 0)
            return
        grid = Gtk.Grid(column_spacing=10, row_spacing=4)
        for row, (key, _label) in enumerate(controls):
            title, widget, getter = self._control_spec(key, params)
            grid.attach(Gtk.Label(label=title), 0, row, 1, 1)
            grid.attach(widget, 1, row, 1, 1)
            self._control_getters[key] = getter
            self._control_widgets[key] = widget
        self.controls_box.pack_start(grid, False, False, 0)

    def _set_output_values(self, params):
        self.batch_spin.set_value(params.batch)
        self.columns_spin.set_value(params.columns)
        self.gap_spin.set_value(params.gap)
        self.timeout_spin.set_value(params.timeout)

    def _build_input_rows(self, profile):
        statuses = selection_status(profile, selected_object_ids(self.svg))
        if not statuses:
            label = Gtk.Label(label="No image input required (text-only workflow).")
            label.set_xalign(0.0)
            self.inputs_box.pack_start(label, False, False, 0)
            return
        for spec, matched in statuses:
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            label = Gtk.Label()
            label.set_markup(f"<b>{GLib.markup_escape_text(spec.display_label)}</b>")
            label.set_xalign(0.0)
            row.pack_start(label, False, False, 0)
            status = Gtk.Label()
            status.set_xalign(0.0)
            status.set_line_wrap(True)
            if matched:
                self._set_label(status, f"Selected: {', '.join(matched)}", "#1b7f3a")
            elif spec.required:
                hint = spec.match or (
                    "__mask" if spec.role == "mask"
                    else "__pose" if spec.role == "pose"
                    else "any non-reserved object"
                )
                self._set_label(
                    status,
                    f"Required — select an object matching '{hint}' in Inkscape.",
                    "#b00020",
                )
            else:
                self._set_label(status, "Optional — not selected", "#666666")
            row.pack_start(status, True, True, 0)
            self.inputs_box.pack_start(row, False, False, 0)

    def _set_status(self, text):
        self.status_label.set_text(text or "")

    # ------------------------------------------------------------ capture state
    def _capture_params(self):
        params = GenerationParams()
        if self.current_profile is not None:
            if self.current_profile.has_prompt("positive"):
                params.positive_prompt = self._text_view_get(self.positive_view)
            if self.current_profile.has_prompt("negative"):
                params.negative_prompt = self._text_view_get(self.negative_view)
        control_attrs = {
            "cfg": "cfg_scale",
            "guidance": "guidance",
            "denoise": "denoise",
            "seed": "seed",
            "steps": "steps",
        }
        for key, getter in self._control_getters.items():
            attr = control_attrs.get(key)
            if attr is None:
                continue
            value = getter()
            if key == "seed":
                value = int(value)
            elif key == "steps":
                value = int(value)
            setattr(params, attr, value)
        params.batch = int(self.batch_spin.get_value())
        params.columns = int(self.columns_spin.get_value())
        params.gap = float(self.gap_spin.get_value())
        params.timeout = float(self.timeout_spin.get_value())
        params.availability_timeout = self.settings.availability_timeout
        return params

    def _store_current_cache(self):
        if self.current_profile is not None:
            self.params_cache[self.current_profile.workflow_id] = self._capture_params()

    # ------------------------------------------------------------- event handlers
    def _on_workflow_changed(self, _widget):
        if self._loading_combo:
            return
        workflow_id = self.combo.get_active_id()
        self._store_current_cache()
        self._load_profile(self.registry.get(workflow_id) if workflow_id else None)

    def _on_refresh(self, _widget=None):
        self._store_current_cache()
        self.registry = scan_workflows(self.workflow_dirs)
        self._populate_combo(self.combo.get_active_id())
        self._update_registry_issues()

    def _on_open_folder(self, _widget):
        try:
            self.user_workflow_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(self.user_workflow_dir))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(self.user_workflow_dir)])
            else:
                subprocess.Popen(["xdg-open", str(self.user_workflow_dir)])
        except OSError as error:
            self._show_error(f"Could not open workflow folder: {error}")

    def _on_import(self, _widget):
        chooser = Gtk.FileChooserDialog(
            title="Import ComfyUI API Workflow",
            transient_for=self.window,
            action=Gtk.FileChooserAction.OPEN,
        )
        chooser.add_buttons(
            "_Cancel", Gtk.ResponseType.CANCEL,
            "_Open", Gtk.ResponseType.ACCEPT,
        )
        file_filter = Gtk.FileFilter()
        file_filter.set_name("JSON workflow files")
        file_filter.add_pattern("*.json")
        chooser.add_filter(file_filter)
        response = chooser.run()
        filename = chooser.get_filename() if response == Gtk.ResponseType.ACCEPT else None
        chooser.destroy()
        if not filename:
            return
        source = Path(filename)
        try:
            with open(source, "r", encoding="utf-8") as file:
                data = json.load(file)
            validate_api_workflow(data)
        except (OSError, json.JSONDecodeError, WorkflowFormatError, ValueError) as error:
            self._show_error(f"Cannot import workflow:\n{error}")
            return

        try:
            self.user_workflow_dir.mkdir(parents=True, exist_ok=True)
            target = self.user_workflow_dir / source.name
            if target.resolve() != source.resolve():
                shutil.copyfile(source, target)
            sidecar = source.with_suffix(".comfyui.json")
            target_sidecar = target.with_suffix(".comfyui.json")
            if sidecar.is_file() and sidecar.resolve() != target_sidecar.resolve():
                if not target_sidecar.exists():
                    shutil.copyfile(sidecar, target_sidecar)
        except OSError as error:
            self._show_error(f"Could not copy workflow:\n{error}")
            return

        self._store_current_cache()
        self.registry = scan_workflows(self.workflow_dirs)
        self._populate_combo(target.name)
        self._update_registry_issues()
        self._set_status(f"Imported {target.name}.")

    def _on_check_server(self, _widget):
        if self._server_checking:
            return
        self._server_checking = True
        self.check_button.set_sensitive(False)
        self._set_label(self.server_status_label, "Checking...", "#666666")
        url = self.api_url_entry.get_text().strip()

        def worker():
            try:
                client = ComfyClient(url if url else None, timeout=5)
                stats = client.get_system_stats(timeout=2.0)
                version = (stats.get("system") or {}).get("comfyui_version") or ""
                message = f"Available — ComfyUI {version}".strip()
                GLib.idle_add(self._server_check_done, message, "#1b7f3a")
            except Exception as error:  # noqa: BLE001
                GLib.idle_add(
                    self._server_check_done, f"Unreachable — {error}", "#b00020"
                )

        threading.Thread(target=worker, daemon=True).start()

    def _server_check_done(self, message, color):
        self._server_checking = False
        self.check_button.set_sensitive(True)
        self._set_label(self.server_status_label, message, color)
        return False

    def _on_close(self, _widget):
        if self.running:
            self._request_cancel()
            return
        self.window.destroy()

    def _on_delete(self, _widget, _event):
        if self.running:
            self._request_cancel()
            return True
        return False

    def _on_destroy(self, _widget):
        if self._pulse_source:
            GLib.source_remove(self._pulse_source)
            self._pulse_source = None
        if Gtk.main_level() > 0:
            Gtk.main_quit()

    def _on_cancel(self, _widget):
        self._request_cancel()

    def _request_cancel(self):
        if self.running and self.cancel_event is not None:
            self.cancel_event.set()
            self.cancel_button.set_sensitive(False)
            self._set_status("Cancelling...")

    def _show_error(self, message):
        dialog = Gtk.MessageDialog(
            transient_for=self.window,
            modal=True,
            message_type=Gtk.MessageType.ERROR,
            buttons=Gtk.ButtonsType.OK,
            text=str(message),
        )
        dialog.set_title("ComfyUI")
        dialog.run()
        dialog.destroy()

    # ------------------------------------------------------------------ running
    def _set_running(self, running):
        self.running = running
        self.body.set_sensitive(
            not running and self.current_profile is not None
        )
        self.apply_button.set_sensitive(not running and self.current_profile is not None)
        self.close_button.set_sensitive(not running)
        self.refresh_button.set_sensitive(not running)
        self.import_button.set_sensitive(not running)
        self.open_folder_button.set_sensitive(not running)
        self.combo.set_sensitive(not running)
        self.cancel_button.set_visible(running)
        self.cancel_button.set_sensitive(running)
        self.progress_bar.set_visible(running)
        if running:
            self.progress_bar.pulse()
            self._pulse_source = GLib.timeout_add(120, self._pulse)
        elif self._pulse_source:
            GLib.source_remove(self._pulse_source)
            self._pulse_source = None

    def _pulse(self):
        if self.running:
            self.progress_bar.pulse()
            return True
        return False

    def _on_apply(self, _widget):
        if self.running or self.current_profile is None:
            return
        self._store_current_cache()
        profile = self.current_profile
        params = self._capture_params()
        selected = selected_object_ids(self.svg)
        errors = validate_submission(profile, params, selected)
        api_url = self.api_url_entry.get_text().strip()
        if not api_url:
            errors.append("Please enter the ComfyUI API URL.")
        if errors:
            self._show_error("\n".join(errors))
            return

        self.cancel_event = threading.Event()
        self._set_running(True)
        self._set_status("Starting...")
        self.worker_thread = threading.Thread(
            target=self._worker,
            args=(profile, params, api_url, self.cancel_event),
            daemon=True,
        )
        self.worker_thread.start()

    def _worker(self, profile, params, api_url, cancel_event):
        try:
            def progress(message):
                GLib.idle_add(self._on_progress, message)

            client = ComfyClient(api_url, timeout=max(30.0, params.timeout))
            run_generation_job(
                client=client,
                svg=self.svg,
                input_file=self.input_file,
                profile=profile,
                params=params,
                progress=progress,
                cancel_event=cancel_event,
            )
        except GenerationCancelled:
            GLib.idle_add(self._on_worker_cancelled)
        except Exception as error:  # noqa: BLE001
            GLib.idle_add(self._on_worker_error, str(error))
        else:
            GLib.idle_add(self._on_worker_success, profile, params, api_url)

    def _on_progress(self, message):
        self._set_status(message)
        return False

    def _on_worker_cancelled(self):
        self._set_running(False)
        self._set_status("Cancelled.")
        return False

    def _on_worker_error(self, message):
        self._set_running(False)
        self._set_status("Error.")
        self._show_error(message)
        return False

    def _on_worker_success(self, profile, params, api_url):
        self.settings.update_connection(api_url, params.timeout)
        self.settings.store_workflow_params(profile.workflow_id, params)
        self.settings.save()
        self.applied = True
        self._set_running(False)
        self._set_status("Done.")
        self.window.destroy()
        return False


def run_workflow_dialog(
    svg,
    input_file,
    workflow_dirs,
    user_workflow_dir,
    settings: SettingsStore,
) -> bool:
    dialog = WorkflowDialog(
        svg=svg,
        input_file=input_file,
        workflow_dirs=workflow_dirs,
        user_workflow_dir=user_workflow_dir,
        settings=settings,
    )
    dialog.window.show_all()
    dialog._set_running(False)
    GLib.idle_add(lambda: dialog._on_check_server(None) or False)
    Gtk.main()
    return dialog.applied
