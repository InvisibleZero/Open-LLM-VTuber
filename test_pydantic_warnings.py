"""Exercise Pydantic config models with public templates, not local config."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

pytestmark = pytest.mark.filterwarnings(
    "error::pydantic.warnings.PydanticDeprecationWarning"
)
TEMPLATES = Path(__file__).resolve().parent / "config_templates"


@pytest.mark.parametrize("template", ["conf.default.yaml", "conf.ZH.default.yaml"])
def test_config_template_round_trip(template):
    # Keep model imports inside the warning scope when run in isolation.
    from src.open_llm_vtuber.config_manager import Config

    data = yaml.safe_load((TEMPLATES / template).read_text(encoding="utf-8"))
    config = Config.model_validate(data)
    dumped = config.model_dump(by_alias=True)

    assert Config.model_validate(dumped) == config
    assert set(Config.model_json_schema()["properties"]) == {
        "system_config",
        "character_config",
        "live_config",
    }


def test_system_config_rejects_out_of_range_port():
    from src.open_llm_vtuber.config_manager import SystemConfig

    with pytest.raises(ValidationError, match="Port must be between 0 and 65535"):
        SystemConfig.model_validate(
            {
                "conf_version": "test",
                "host": "127.0.0.1",
                "port": 65536,
                "config_alts_dir": "characters",
                "tool_prompts": {},
            }
        )
