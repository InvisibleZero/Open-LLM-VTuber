import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import yaml
from loguru import logger
from pydantic import ValidationError

from src.open_llm_vtuber.config_manager.utils import read_yaml, validate_config

FISH_KEY = "SYNTHETIC_FISH_API_KEY"
LLM_KEY = "SYNTHETIC_LLM_API_KEY"


@pytest.fixture
def captured_log():
    messages = []
    sink = logger.add(messages.append, format="{message}", diagnose=False)
    try:
        yield messages
    finally:
        logger.remove(sink)


@pytest.fixture
def fish_tts(monkeypatch):
    # The Fish SDK is optional; neither case needs the real SDK or network access.
    sdk = ModuleType("fish_audio_sdk")
    sdk.Session = Mock()
    sdk.TTSRequest = Mock()
    monkeypatch.setitem(sys.modules, "fish_audio_sdk", sdk)
    name = "src.open_llm_vtuber.tts.fish_api_tts"
    path = Path(__file__).resolve().parents[1] / Path(*name.split(".")).with_suffix(
        ".py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, sdk.Session


@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure"])
def test_fish_init_never_logs_api_key(fish_tts, captured_log, fail):
    module, session = fish_tts
    if fail:
        failure = RuntimeError(f"SDK error with {FISH_KEY}")
        session.side_effect = failure
        with pytest.raises(RuntimeError) as exc:
            module.TTSEngine(FISH_KEY)
        assert exc.value is failure
        expected = "Fish TTS API initialization failed (RuntimeError)"
    else:
        engine = module.TTSEngine(FISH_KEY)
        assert engine.session is session.return_value
        expected = "Fish TTS API initialized"

    session.assert_called_once_with(apikey=FISH_KEY, base_url="https://api.fish.audio")
    output = "".join(captured_log)
    assert expected in output
    assert FISH_KEY not in output


def test_yaml_error_does_not_log_substituted_credential(
    tmp_path, monkeypatch, captured_log
):
    config = tmp_path / "invalid.yaml"
    monkeypatch.setenv("TEST_CONFIG_LLM_KEY", LLM_KEY)
    config.write_text("llm:\n  api_key: [${TEST_CONFIG_LLM_KEY}, }\n", encoding="utf-8")

    with pytest.raises(yaml.YAMLError) as exc:
        read_yaml(str(config))

    # The upstream exception contains a snippet with the substituted value.
    assert LLM_KEY in str(exc.value)
    output = "".join(captured_log)
    assert "Error parsing YAML (ParserError) at line 2, column" in output
    assert LLM_KEY not in output


def test_validation_logs_schema_paths_and_error_types_only(captured_log):
    config = {
        "character_config": {
            "agent_config": {
                "llm_configs": {"openai_llm": {"llm_api_key": [LLM_KEY]}},
            },
        },
        # Free-form keys in a ValidationError location may also be sensitive.
        "system_config": {"tool_prompts": {LLM_KEY: []}},
    }
    with pytest.raises(ValidationError) as exc:
        validate_config(config)

    assert LLM_KEY in str(exc.value)
    output = "".join(captured_log)
    assert (
        "character_config.agent_config.llm_configs.openai_llm.llm_api_key (string_type)"
        in output
    )
    assert "system_config.tool_prompts (string_type)" in output
    assert LLM_KEY not in output
