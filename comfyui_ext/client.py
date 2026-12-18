"""HTTP client for the ComfyUI API."""

import time
import uuid
from urllib.parse import urlparse

import requests


DEFAULT_API_URL = "http://127.0.0.1:8188"
DEFAULT_AVAILABILITY_TIMEOUT = 15.0
DEFAULT_AVAILABILITY_POLL_INTERVAL = 1.0


def normalize_api_url(address, default=DEFAULT_API_URL):
    """Normalizes a ComfyUI API address into a scheme-qualified base URL."""
    address = (address or "").strip().rstrip("/")
    if not address:
        address = default
    if "://" not in address:
        address = f"http://{address}"
    if urlparse(address).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported API URL scheme: {address}")
    return address


class ComfyClient:
    """Small synchronous client for the ComfyUI HTTP API."""

    def __init__(self, server_address=DEFAULT_API_URL, timeout=30):
        self.server_address = normalize_api_url(server_address)
        self.client_id = str(uuid.uuid4())
        self.timeout = timeout

    def _url(self, path):
        return f"{self.server_address}/{path.lstrip('/')}"

    def queue_prompt(self, prompt):
        response = requests.post(
            self._url("/prompt"),
            json={"prompt": prompt, "client_id": self.client_id},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def get_history(self, prompt_id):
        response = requests.get(
            self._url(f"/history/{prompt_id}"), timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def get_image(self, filename, subfolder, folder_type):
        response = requests.get(
            self._url("/view"),
            params={
                "filename": filename,
                "subfolder": subfolder,
                "type": folder_type,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.content

    def get_system_stats(self, timeout=5.0):
        response = requests.get(self._url("/system_stats"), timeout=timeout)
        response.raise_for_status()
        return response.json()

    def is_available(self, timeout=5.0):
        try:
            self.get_system_stats(timeout=timeout)
            return True
        except (requests.RequestException, ValueError):
            return False

    def wait_until_available(
        self,
        timeout=DEFAULT_AVAILABILITY_TIMEOUT,
        interval=DEFAULT_AVAILABILITY_POLL_INTERVAL,
    ):
        """Polls until the server responds or raises ConnectionError."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self.is_available():
                return
            if time.monotonic() >= deadline:
                raise ConnectionError(
                    f"ComfyUI server is not reachable at {self.server_address}. "
                    "Check that ComfyUI is running and the API URL is correct."
                )
            time.sleep(interval)

    def upload_file(self, file, subfolder="", overwrite=False):
        data = {}
        if overwrite:
            data["overwrite"] = "true"
        if subfolder:
            data["subfolder"] = subfolder

        try:
            response = requests.post(
                self._url("/upload/image"),
                files={"image": file},
                data=data,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as error:
            raise requests.exceptions.RequestException(
                f"Upload request failed: {error}"
            ) from error

        payload = response.json()
        if "name" not in payload:
            raise ValueError("Server response is missing the file name.")

        path = payload["name"]
        if payload.get("subfolder"):
            path = f"{payload['subfolder']}/{path}"
        return path

    def load_image(self, filepath):
        with open(filepath, "rb") as file:
            return self.upload_file(file, "", True)
