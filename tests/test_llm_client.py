import json
from unittest.mock import patch

from app.llm.client import ConfiguredLLMClient, LLMUnavailableError


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return json.dumps({"choices": [{"message": {"content": "Generated summary"}}]}).encode()


def test_openai_compatible_provider_uses_base_url_and_bearer_key():
    client = ConfiguredLLMClient(
        "https://integrate.api.nvidia.com/v1",
        "z-ai/glm-5.3",
        "test-key",
    )

    with patch("app.llm.client.request.urlopen", return_value=FakeResponse()) as urlopen:
        result = client.generate("system", "user")

    assert result == "Generated summary"
    sent_request = urlopen.call_args.args[0]
    assert sent_request.full_url == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert sent_request.get_header("Authorization") == "Bearer test-key"
    payload = json.loads(sent_request.data)
    assert payload["model"] == "z-ai/glm-5.3"
    assert payload["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]


def test_invalid_provider_fails_before_request():
    client = ConfiguredLLMClient("not-a-provider", "model", "key")

    try:
        client.generate("system", "user")
    except LLMUnavailableError as exc:
        assert str(exc) == "Unsupported LLM provider: not-a-provider"
    else:
        raise AssertionError("Expected invalid provider to fail")
