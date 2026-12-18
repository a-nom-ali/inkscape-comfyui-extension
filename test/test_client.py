import io
from unittest.mock import Mock, patch

import pytest

from comfyui_ext.client import ComfyClient, normalize_api_url


class TestNormalizeApiUrl:
    def test_adds_scheme_and_strips_slash(self):
        assert normalize_api_url("127.0.0.1:8188/") == "http://127.0.0.1:8188"

    def test_preserves_https_and_subpath(self):
        assert (
            normalize_api_url("https://example.com/comfy/")
            == "https://example.com/comfy"
        )

    def test_empty_uses_default(self):
        assert normalize_api_url("") == "http://127.0.0.1:8188"
        assert normalize_api_url(None) == "http://127.0.0.1:8188"

    def test_rejects_unsupported_scheme(self):
        with pytest.raises(ValueError):
            normalize_api_url("ftp://example.com")


class TestComfyClient:
    @patch("comfyui_ext.client.requests.post")
    def test_queue_prompt_posts_json(self, mock_post):
        response = Mock()
        response.json.return_value = {"prompt_id": "1234"}
        mock_post.return_value = response

        client = ComfyClient("127.0.0.1:8188")
        result = client.queue_prompt({"1": {"inputs": {}}})

        assert result == {"prompt_id": "1234"}
        response.raise_for_status.assert_called_once()
        args, kwargs = mock_post.call_args
        assert args[0] == "http://127.0.0.1:8188/prompt"
        assert kwargs["json"]["prompt"] == {"1": {"inputs": {}}}
        assert kwargs["json"]["client_id"] == client.client_id
        assert kwargs["timeout"] == client.timeout

    @patch("comfyui_ext.client.requests.get")
    def test_get_history(self, mock_get):
        response = Mock()
        response.json.return_value = {"p1": {"outputs": {}}}
        mock_get.return_value = response
        client = ComfyClient()
        assert client.get_history("p1") == {"p1": {"outputs": {}}}
        args, _ = mock_get.call_args
        assert args[0] == "http://127.0.0.1:8188/history/p1"

    @patch("comfyui_ext.client.requests.get")
    def test_get_image(self, mock_get):
        response = Mock()
        response.content = b"pngdata"
        mock_get.return_value = response
        client = ComfyClient("http://host:8188/")
        data = client.get_image("a.png", "sub", "output")
        assert data == b"pngdata"
        args, kwargs = mock_get.call_args
        assert args[0] == "http://host:8188/view"
        assert kwargs["params"] == {
            "filename": "a.png",
            "subfolder": "sub",
            "type": "output",
        }

    @patch("comfyui_ext.client.requests.post")
    def test_upload_file_returns_subfolder_path(self, mock_post):
        response = Mock()
        response.json.return_value = {"name": "img.png", "subfolder": "sub"}
        mock_post.return_value = response
        client = ComfyClient("http://localhost:8188")
        with io.BytesIO(b"data") as file_obj:
            path = client.upload_file(file_obj, overwrite=True)
        assert path == "sub/img.png"
        args, kwargs = mock_post.call_args
        assert args[0] == "http://localhost:8188/upload/image"
        assert kwargs["data"] == {"overwrite": "true"}

    @patch("comfyui_ext.client.requests.post")
    def test_upload_file_missing_name_raises(self, mock_post):
        response = Mock()
        response.json.return_value = {}
        mock_post.return_value = response
        client = ComfyClient()
        with pytest.raises(ValueError, match="missing the file name"):
            client.load_image(__file__)

    @patch("comfyui_ext.client.requests.get")
    def test_get_system_stats(self, mock_get):
        response = Mock()
        response.json.return_value = {"system": {"comfyui_version": "0.49.2"}}
        mock_get.return_value = response
        client = ComfyClient()
        assert client.get_system_stats()["system"]["comfyui_version"] == "0.49.2"
        args, kwargs = mock_get.call_args
        assert args[0] == "http://127.0.0.1:8188/system_stats"
        assert kwargs["timeout"] == 5.0

    @patch("comfyui_ext.client.requests.get")
    def test_is_available_true(self, mock_get):
        response = Mock()
        response.json.return_value = {"system": {}}
        mock_get.return_value = response
        assert ComfyClient().is_available() is True

    @patch("comfyui_ext.client.requests.get")
    def test_is_available_false_on_error(self, mock_get):
        import requests
        mock_get.side_effect = requests.ConnectionError("refused")
        assert ComfyClient().is_available() is False

    @patch("comfyui_ext.client.requests.get")
    def test_is_available_false_on_bad_json(self, mock_get):
        response = Mock()
        response.json.side_effect = ValueError("bad json")
        mock_get.return_value = response
        assert ComfyClient().is_available() is False

    @patch("comfyui_ext.client.requests.get")
    def test_wait_until_available_retries(self, mock_get):
        response = Mock()
        response.json.return_value = {"system": {}}
        call_count = {"n": 0}

        def side_effect(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] < 3:
                import requests
                raise requests.ConnectionError("not yet")
            return response

        mock_get.side_effect = side_effect
        client = ComfyClient()
        client.wait_until_available(timeout=5, interval=0)
        assert call_count["n"] == 3

    @patch("comfyui_ext.client.requests.get")
    def test_wait_until_available_times_out(self, mock_get):
        import requests
        mock_get.side_effect = requests.ConnectionError("down")
        client = ComfyClient()
        with pytest.raises(ConnectionError, match="not reachable"):
            client.wait_until_available(timeout=0, interval=0)
