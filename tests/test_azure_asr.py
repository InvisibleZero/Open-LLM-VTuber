"""Verify Azure ASR language selection without credentials or network access."""

import importlib
import os
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, "en-US,zh-CN"),
        ({"languages": None}, "en-US,zh-CN"),
        ({"languages": ["ja-JP", "fr-FR"]}, "ja-JP,fr-FR"),
        ({"languages": []}, ""),
    ],
)
def test_azure_asr_auto_detection_languages(monkeypatch, kwargs, expected):
    # The module looks up Azure environment defaults at import time.
    getenv = os.getenv

    def without_azure_credentials(key, default=None):
        if key in {"AZURE_API_Key", "AZURE_REGION"}:
            return default
        return getenv(key, default)

    with monkeypatch.context() as env:
        env.setattr(os, "getenv", without_azure_credentials)
        azure_asr = importlib.import_module("src.open_llm_vtuber.asr.azure_asr")

    speech_config = Mock()
    monkeypatch.setattr(azure_asr.speechsdk, "SpeechConfig", speech_config)
    azure_asr.VoiceRecognition(subscription_key="fake", region="test", **kwargs)

    speech_config.return_value.set_property.assert_called_once_with(
        azure_asr.speechsdk.PropertyId.SpeechServiceConnection_AutoDetectSourceLanguages,
        expected,
    )
