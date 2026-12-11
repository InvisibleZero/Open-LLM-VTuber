# -*- coding: utf-8 -*-
"""panel 弹幕桥配置解析与写回（本批）特征测试。

先对旧 panel.live_bridge_sens_words / live_bridge_parse / live_bridge_write
跑通，再迁移到 console/services/bridge_config_service.py；同一批用例保持通过，
证明：
- 常量表、行正则、敏感词块的解析/写回逐字不变，返回与异常原样保留；
- panel 仍是路径、读取、原子写与常量表的替换点（外部 monkeypatch 生效）；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有文件都落 tmp_path，真实 scripts/live_bridge.py 一律不读写。
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


BRIDGE_TEXT = """\
BRIDGE_PY_MARKER = 1
MIN_CHAR = 2          # 最短字数
MAX_CHAR = 40
USER_COOLDOWN = 10.0
DANMAKU_COOLDOWN = 5.0
WAIT_REPLY_TIMEOUT = 30
QUEUE_MAX = 20
DUPLICATE_WINDOW = 60.0
GIFT_MIN_INTERVAL = 8.0
UNKNOWN_CONST = 999
DEFAULT_SENSITIVE = [
    "加群",
    "vx",
]
"""


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    """把桥文件路径、读取、写入都换成 tmp_path 驱动。

    - BRIDGE_PY 指向 tmp_path 里的一份假文件，真实桥文件完全不碰；
    - read_text 仍走 panel 的真实实现，但包一层记录，便于断言只读了假文件；
    - atomic_write 换成「记录 + 写回假文件」，不触发 backup / os.replace。
    """
    path = tmp_path / "live_bridge.py"
    state = {"text": "", "reads": [], "writes": []}
    real_read_text = panel.read_text

    def fake_read_text(p):
        state["reads"].append(str(p))
        return real_read_text(p)

    def fake_atomic_write(p, text):
        assert str(p) == str(path)
        state["writes"].append(text)
        path.write_text(text, encoding="utf-8")

    monkeypatch.setattr(panel, "BRIDGE_PY", str(path))
    monkeypatch.setattr(panel, "read_text", fake_read_text)
    monkeypatch.setattr(panel, "atomic_write", fake_atomic_write)

    def configure(text=BRIDGE_TEXT):
        path.write_text(text, encoding="utf-8")
        state.update(text=text, reads=[], writes=[])
        return path

    configure.state = state
    configure.path = path
    return configure


# ---------------------------------------------------------------- 敏感词块解析

def test_sens_words_empty_block():
    assert panel.live_bridge_sens_words("") == []


def test_sens_words_literal_list():
    block = '\n    "加群",\n    "vx",\n'
    assert panel.live_bridge_sens_words(block) == ["加群", "vx"]


def test_sens_words_keeps_escaped_quote():
    # 块里是 Python 字面量 "a\"b"，按字面量解析应还原成 a"b
    block = '\n    "a\\"b",\n'
    assert panel.live_bridge_sens_words(block) == ['a"b']


def test_sens_words_drops_non_string_items():
    block = '\n    "keep",\n    3,\n    True,\n'
    assert panel.live_bridge_sens_words(block) == ["keep"]


def test_sens_words_falls_back_to_regex_on_invalid_literal():
    block = '\n    "x"\n    junk = 1\n'
    assert panel.live_bridge_sens_words(block) == ["x"]


# ---------------------------------------------------------------- parse

def test_parse_empty_file(bridge):
    bridge("")
    assert panel.live_bridge_parse() == {"values": {}, "sensitive": []}


def test_parse_values_known_constants(bridge):
    bridge()
    out = panel.live_bridge_parse()
    assert out["values"] == {
        "MIN_CHAR": 2.0,
        "MAX_CHAR": 40.0,
        "USER_COOLDOWN": 10.0,
        "DANMAKU_COOLDOWN": 5.0,
        "WAIT_REPLY_TIMEOUT": 30.0,
        "QUEUE_MAX": 20.0,
        "DUPLICATE_WINDOW": 60.0,
        "GIFT_MIN_INTERVAL": 8.0,
    }


def test_parse_ignores_unknown_constant(bridge):
    bridge()
    assert "UNKNOWN_CONST" not in panel.live_bridge_parse()["values"]


def test_parse_ignores_non_numeric_known_constant(bridge):
    bridge("MIN_CHAR = abc\nMAX_CHAR = 40\n")
    assert panel.live_bridge_parse()["values"] == {"MAX_CHAR": 40.0}


def test_parse_sensitive_words(bridge):
    bridge()
    assert panel.live_bridge_parse()["sensitive"] == ["加群", "vx"]


def test_parse_missing_sensitive_returns_empty(bridge):
    bridge("MIN_CHAR = 2\n")
    assert panel.live_bridge_parse()["sensitive"] == []


def test_parse_reads_only_injected_path(bridge):
    target = bridge()
    panel.live_bridge_parse()
    assert bridge.state["reads"] == [str(target)]


def test_parse_does_not_write(bridge):
    bridge()
    panel.live_bridge_parse()
    assert bridge.state["writes"] == []


def test_parse_uses_patched_line_regex(bridge, monkeypatch):
    """外部 monkeypatch panel.BRIDGE_RE 后仍走补丁。"""
    import re as _re
    monkeypatch.setattr(panel, "BRIDGE_RE",
                        _re.compile(r"^(\s*)([A-Z][A-Z0-9_]*)\s*:\s*(.+?)\s*$"))
    bridge("MIN_CHAR: 3\n")
    assert panel.live_bridge_parse()["values"] == {"MIN_CHAR": 3.0}


def test_write_uses_patched_field_table(bridge, monkeypatch):
    """外部 monkeypatch panel.BRIDGE_FIELDS 后仍走补丁。"""
    monkeypatch.setattr(panel, "BRIDGE_FIELDS", {
        "CUSTOM": {"type": int, "label": "自定义", "min": 0, "max": 10},
    })
    bridge("CUSTOM = 1\n")
    panel.live_bridge_write({"CUSTOM": 2})
    assert bridge.state["writes"][-1] == "CUSTOM = 2\n"


# ---------------------------------------------------------------- write 合法值

def test_write_int_rounds_and_keeps_comment(bridge):
    bridge()
    panel.live_bridge_write({"MIN_CHAR": 3.4})
    text = bridge.state["writes"][-1]
    assert "MIN_CHAR = 3          # 最短字数" in text


def test_write_float_formats_and_keeps_one_decimal(bridge):
    bridge()
    panel.live_bridge_write({"DANMAKU_COOLDOWN": 2.5, "USER_COOLDOWN": 8})
    text = bridge.state["writes"][-1]
    assert "DANMAKU_COOLDOWN = 2.5\n" in text
    assert "USER_COOLDOWN = 8.0\n" in text


def test_write_only_target_line_changes(bridge):
    bridge()
    before = bridge.state["text"]
    panel.live_bridge_write({"MAX_CHAR": 50})
    text = bridge.state["writes"][-1]
    expected = before.replace("MAX_CHAR = 40", "MAX_CHAR = 50")
    assert text == expected


def test_write_preserves_indent(bridge):
    bridge("    MIN_CHAR = 2  # 行内\n")
    panel.live_bridge_write({"MIN_CHAR": 4})
    assert bridge.state["writes"][-1] == "    MIN_CHAR = 4  # 行内\n"


def test_write_calls_atomic_write_once_on_injected_path(bridge):
    target = bridge()
    panel.live_bridge_write({"MIN_CHAR": 3})
    assert len(bridge.state["writes"]) == 1
    assert bridge.state["reads"] == [str(target)]


# ---------------------------------------------------------------- write 非法值

def test_write_unknown_constant_raises(bridge):
    bridge()
    with pytest.raises(ValueError, match="未知常量 NUM_GPUS"):
        panel.live_bridge_write({"NUM_GPUS": 1})


def test_write_non_numeric_raises_label(bridge):
    bridge()
    with pytest.raises(ValueError, match="最短字数 不是数字"):
        panel.live_bridge_write({"MIN_CHAR": "abc"})


def test_write_below_min_raises(bridge):
    bridge()
    with pytest.raises(ValueError, match="最短字数 不能小于 1"):
        panel.live_bridge_write({"MIN_CHAR": 0})


def test_write_above_max_raises(bridge):
    bridge()
    with pytest.raises(ValueError, match="最长字数 不能大于 200"):
        panel.live_bridge_write({"MAX_CHAR": 201})


def test_write_missing_constant_raises(bridge):
    bridge("MAX_CHAR = 40\n")
    with pytest.raises(ValueError, match="没找到常量 MIN_CHAR"):
        panel.live_bridge_write({"MIN_CHAR": 3})


def test_write_invalid_value_does_not_write(bridge):
    bridge()
    with pytest.raises(ValueError):
        panel.live_bridge_write({"MIN_CHAR": 0})
    assert bridge.state["writes"] == []


# ---------------------------------------------------------------- write 敏感词

def test_write_sensitive_rewrites_block(bridge):
    bridge()
    panel.live_bridge_write(sensitive=["加群", "新词"])
    text = bridge.state["writes"][-1]
    body = "\n".join("    " + json.dumps(w, ensure_ascii=False) + "," for w in ["加群", "新词"])
    assert "DEFAULT_SENSITIVE = [\n" + body + "\n]" in text


def test_write_sensitive_unchanged_keeps_text(bridge):
    bridge()
    before = bridge.state["text"]
    panel.live_bridge_write(sensitive=["加群", "vx"])
    assert bridge.state["writes"][-1] == before


def test_write_sensitive_drops_blank_words(bridge):
    bridge()
    panel.live_bridge_write(sensitive=[" 加群 ", "  ", "vx"])
    text = bridge.state["writes"][-1]
    assert '"加群",' in text and '"vx",' in text
    assert text.count('"') == 4


def test_write_sensitive_missing_block_raises(bridge):
    bridge("MIN_CHAR = 2\n")
    with pytest.raises(ValueError, match="没找到 DEFAULT_SENSITIVE 列表"):
        panel.live_bridge_write(sensitive=["x"])


def test_write_values_only_keeps_sensitive_block(bridge):
    bridge()
    panel.live_bridge_write(values={"MIN_CHAR": 3})
    assert 'DEFAULT_SENSITIVE = [\n    "加群",\n    "vx",\n]' in bridge.state["writes"][-1]


def test_write_sensitive_only_keeps_values(bridge):
    bridge()
    panel.live_bridge_write(sensitive=["x"])
    text = bridge.state["writes"][-1]
    assert "MIN_CHAR = 2          # 最短字数" in text
    assert "MAX_CHAR = 40" in text


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _service():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import bridge_config_service
    return bridge_config_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.bridge_config_service as b\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert b.sens_words('\\n    \"x\",\\n') == ['x']\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_field_table_matches_panel():
    svc = _service()
    assert svc.BRIDGE_FIELDS == panel.BRIDGE_FIELDS


def test_service_parse_text_returns_panel_contract():
    svc = _service()
    out = svc.parse_text(
        BRIDGE_TEXT,
        fields=svc.BRIDGE_FIELDS,
        line_re=svc.BRIDGE_RE,
        sens_re=svc.BRIDGE_SENS_RE,
        sens_words_fn=svc.sens_words)
    assert out["values"]["MIN_CHAR"] == 2.0
    assert out["sensitive"] == ["加群", "vx"]


def test_service_write_pure_with_injected_callbacks(tmp_path):
    svc = _service()
    path = tmp_path / "live_bridge.py"
    path.write_text(BRIDGE_TEXT, encoding="utf-8")
    seen = []

    def fake_write(p, text):
        seen.append((str(p), text))

    svc.write_config(
        {"MIN_CHAR": 3}, None,
        bridge_py=str(path),
        read_text=lambda p: path.read_text(encoding="utf-8"),
        write=fake_write,
        fields=svc.BRIDGE_FIELDS,
        sens_re=svc.BRIDGE_SENS_RE,
        sens_words_fn=svc.sens_words)
    assert seen and "MIN_CHAR = 3" in seen[-1][1]


def test_service_uses_injected_field_table(tmp_path):
    svc = _service()
    path = tmp_path / "live_bridge.py"
    path.write_text("CUSTOM = 1\n", encoding="utf-8")
    fields = {"CUSTOM": {"type": int, "label": "自定义", "min": 0, "max": 10}}
    out = svc.parse_text(
        "CUSTOM = 1\n", fields=fields,
        line_re=svc.BRIDGE_RE,
        sens_re=svc.BRIDGE_SENS_RE,
        sens_words_fn=svc.sens_words)
    assert out["values"] == {"CUSTOM": 1.0}
    with pytest.raises(ValueError, match="未知常量 MIN_CHAR"):
        svc.write_config(
            {"MIN_CHAR": 3}, None, bridge_py=str(path),
            read_text=lambda p: path.read_text(encoding="utf-8"),
            write=lambda p, t: None, fields=fields,
            sens_re=svc.BRIDGE_SENS_RE,
            sens_words_fn=svc.sens_words)
