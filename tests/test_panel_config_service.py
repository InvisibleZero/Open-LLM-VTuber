# -*- coding: utf-8 -*-
"""panel 配置域（conf.yaml 读写 / 保存白名单）特征测试。

先对旧 panel 跑通，再迁移到 console 配置服务；同一批用例保持通过，
证明路由契约、错误消息、YAML 保留行为没有变化。

所有写入都落到 tmp_path，真实 conf.yaml / logs 一律不碰。
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402
import panel_events  # noqa: E402


CONF_TEXT = """\
# 顶部注释：这两行一个字都不能丢
system_config:
  host: 127.0.0.1
  port: 12393   # 面板端口

character_config:
  conf_uid: char-1
  character_name: "Mili"   # 角色名
  human_name: 主人
  live2d_model_name: mili
  persona_prompt: |
    你是一名 VTuber。
    第二行。
  agent_config:
    agent_settings:
      basic_memory_agent:
        llm_provider: ollama
        faster_first_response: true
        segment_method: punct
        use_mcpp: false
    llm_configs:
      ollama_llm:
        base_url: http://127.0.0.1:11434
        model: "qwen:7b"   # 模型名
        temperature: 0.7
        keep_alive: 5
        unload_at_exit: true
  tts_config:
    tts_model: index_tts
    index_tts:
      api_url: http://127.0.0.1:9880
      speaker: a.wav
      emo_alpha: 0.6
      emo_vector: []
      emo_audio: ""
      use_emo_text: false
      interval_silence: 200
      max_tokens: 0
      timeout: 60
  tts_preprocessor_config:
    remove_special_char: true
    ignore_brackets: true
    ignore_parentheses: true
    ignore_asterisks: true
    ignore_angle_brackets: true
live_config:
  bilibili_live:
    room_ids: [1, 2]
    sessdata: ""   # 凭证占位
"""

STYLE_CONF_TEXT = """\
system_config:
  host: 127.0.0.1
  port: 12393
character_config:
  persona_prompt: |
    你是一名 VTuber。
    ### >>> ONLINE-STYLE >>>
    只说中文。
    ### <<< ONLINE-STYLE <<<
"""


class _Span:
    def __init__(self, args, kwargs):
        self.args = args
        self.kwargs = kwargs
        self.finished = False

    def finish(self):
        self.finished = True


@pytest.fixture
def wired(tmp_path, monkeypatch):
    """把 panel 的配置路径与写入/埋点换成临时对象。"""
    conf = tmp_path / "conf.yaml"
    conf.write_text(CONF_TEXT, encoding="utf-8")
    monkeypatch.setattr(panel, "CONF", str(conf))

    written = {}

    def fake_atomic_write(path, text):
        written["path"] = path
        written["text"] = text

    monkeypatch.setattr(panel, "atomic_write", fake_atomic_write)

    spans = []

    def fake_span(*args, **kwargs):
        span = _Span(args, kwargs)
        spans.append(span)
        return span

    monkeypatch.setattr(panel_events, "panel_events_span", fake_span)
    return conf, written, spans


def test_apply_conf_updates_scalars_and_keeps_comments(wired):
    _, written, spans = wired
    n = panel.apply_conf({
        "llm.temperature": 0.9,
        "character.character_name": "Mili2",
        "live.room_ids": [3, 4],
    })
    assert n == 3
    text = written["text"]
    # 整行注释原样保留
    assert "# 顶部注释：这两行一个字都不能丢" in text
    # 行内注释跟着目标行走，缩进与键名不动
    assert '  character_name: "Mili2"   # 角色名' in text
    assert "        temperature: 0.9" in text
    assert "    room_ids: [3, 4]" in text
    # 埋点：一条 conf 事件，count = 实际写入键数
    assert len(spans) == 1
    assert spans[0].args[0] == "conf"
    assert spans[0].kwargs["kind"] == "config"
    assert spans[0].kwargs["count"] == 3
    assert set(spans[0].kwargs["changes"]) == {
        "llm.temperature", "character.character_name", "live.room_ids"}
    assert spans[0].finished is True


def test_apply_conf_preserves_block_text(wired):
    _, written, _ = wired
    n = panel.apply_conf({"character.persona_prompt": "新的人设\n第二行"})
    assert n == 1
    text = written["text"]
    assert "  persona_prompt: |" in text
    # 块文本按原缩进（键缩进 + 2）逐行写回
    assert "    新的人设\n    第二行\n" in text
    # 块后面的同级键没有被卷进块里
    assert "  agent_config:" in text
    # 块内的旧内容已被替换
    assert "你是一名 VTuber。" not in text


def test_apply_conf_empty_payload_is_noop(wired):
    _, written, spans = wired
    assert panel.apply_conf({}) == 0
    assert written == {}
    assert spans == []


def test_apply_conf_unknown_key_rejected(wired):
    with pytest.raises(ValueError, match="未知配置项: nope.x"):
        panel.apply_conf({"nope.x": 1})


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), float("-inf")])
def test_apply_conf_rejects_blank_and_non_finite(wired, bad):
    with pytest.raises(ValueError, match="不能为空"):
        panel.apply_conf({"llm.temperature": bad})


def test_apply_conf_converts_int_fields(wired):
    _, written, _ = wired
    assert panel.apply_conf({"llm.keep_alive": 10.7}) == 1
    assert "        keep_alive: 10\n" in written["text"]


def test_state_conf_reads_fields(wired):
    out = panel.state_conf()
    assert out["llm.model"] == "qwen:7b"
    assert out["character.character_name"] == "Mili"
    assert out["live.room_ids"] == [1, 2]
    assert out["system.port"] == 12393
    assert out["system.host"] == "127.0.0.1"
    assert out["character.persona_prompt"] == "你是一名 VTuber。\n第二行。"
    assert out["style_system"] == ""


def test_state_conf_splits_and_merges_persona(tmp_path, monkeypatch):
    conf = tmp_path / "conf.yaml"
    conf.write_text(STYLE_CONF_TEXT, encoding="utf-8")
    monkeypatch.setattr(panel, "CONF", str(conf))
    out = panel.state_conf()
    assert out["style_system"] == "只说中文。"
    assert out["character.persona_prompt"] == "你是一名 VTuber。\n\n只说中文。"


def test_check_scope_unknown_and_forbidden():
    with pytest.raises(ValueError, match="未知的保存作用域"):
        panel.check_scope("nope", {})
    with pytest.raises(ValueError, match="「llm」页无权修改：live.room_ids"):
        panel.check_scope("llm", {"live.room_ids": [1]})
    assert panel.check_scope("llm", {"llm.provider": "ollama"}) == []


# ---------------------------------------------------------------- 配置服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import config_service  # noqa: E402


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.config_service as m\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert m.CONF_FIELDS and m.CONF_SCOPES\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_apply_conf_with_injected_io(tmp_path):
    conf = tmp_path / "conf.yaml"
    conf.write_text(CONF_TEXT, encoding="utf-8")
    written, spans = {}, []

    def read_text(path):
        return Path(path).read_text(encoding="utf-8")

    def atomic_write(path, text):
        written["path"] = path
        written["text"] = text

    def emit(*args, **kwargs):
        span = _Span(args, kwargs)
        spans.append(span)
        return span

    n = config_service.apply_conf(
        {"llm.temperature": 0.5},
        str(conf), read_text=read_text, atomic_write=atomic_write, emit=emit)
    assert n == 1
    assert written["path"] == str(conf)
    assert "        temperature: 0.5" in written["text"]
    assert spans[0].args[0] == "conf"
    assert spans[0].kwargs["count"] == 1
    assert spans[0].finished is True
    # 注入的 atomic_write 没有写真实文件
    assert conf.read_text(encoding="utf-8") == CONF_TEXT


def test_service_state_values_is_pure_read(tmp_path):
    conf = tmp_path / "conf.yaml"
    conf.write_text(CONF_TEXT, encoding="utf-8")
    values = config_service.state_values(config_service.load_conf(str(conf)))
    assert values["llm.model"] == "qwen:7b"
    assert values["live.room_ids"] == [1, 2]
    # 纯读取：人设拼接与 system.* 不归 state_values 管
    assert "style_system" not in values
    assert "system.port" not in values


def test_service_check_scope_and_constants_are_self_contained():
    assert "conf" not in config_service.CONF_SCOPES
    with pytest.raises(ValueError, match="未知的保存作用域"):
        config_service.check_scope("nope", {})
    with pytest.raises(ValueError, match="「live」页无权修改：llm.provider"):
        config_service.check_scope("live", {"llm.provider": "ollama"})

