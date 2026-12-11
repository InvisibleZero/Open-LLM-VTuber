# -*- coding: utf-8 -*-
"""panel Modelfile 纯文本解析与参数转换（第六批）特征测试。

先对旧 panel.parse_modelfile / panel.coerce_param 跑通，再迁移到
console/services/modelfile_service.py；同一批用例保持通过，证明：
- 解析用的正则、默认 stop 列表、字段顺序/内容逐字不变；
- panel 仍负责路径选择与文件读取，且 read_text / os.path.exists /
  modelfile_path 仍是 panel 命名空间里的替换点；
- 外部 monkeypatch panel.MF_RE_* / panel.NUM_PARAMS 仍然生效。

所有文件都落 tmp_path，真实 Modelfile 一律不碰。
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


DEFAULT_STOPS = ['"<|im_end|>"', '"<|im_start|>"']


@pytest.fixture
def mf(tmp_path, monkeypatch):
    """把 Modelfile 路径/读取/存在性都换成 tmp_path 驱动。

    只用 tmp_path：不再让 panel 去碰真实的 Models/LLM/merged。
    ``os.path.exists`` 只对本测试的目标路径返回受控值，其余路径委托真实实现，
    避免污染 pytest 自身。
    """
    target = tmp_path / "Modelfile.test"
    state = {"text": "", "exists": True, "reads": []}

    monkeypatch.setattr(panel, "modelfile_path", lambda: str(target))
    monkeypatch.setattr(panel, "read_text", lambda p: state["reads"].append(p) or state["text"])

    real_exists = os.path.exists

    def fake_exists(p):
        if str(p) == str(target):
            return state["exists"]
        return real_exists(p)

    monkeypatch.setattr(panel.os.path, "exists", fake_exists)

    def configure(text, exists=True):
        state["text"] = text
        state["exists"] = exists
        state["reads"] = []
        return target

    configure.state = state
    return configure


# ---------------------------------------------------------------- parse 解析

def test_parse_missing_file_returns_defaults(mf):
    mf("", exists=False)
    out = panel.parse_modelfile()
    assert out == {
        "from": "",
        "template": "",
        "system": "",
        "params": {},
        "stops": DEFAULT_STOPS,
    }


def test_parse_missing_file_does_not_read(mf):
    mf("", exists=False)
    panel.parse_modelfile()
    assert mf.state["reads"] == []


def test_parse_empty_text_returns_defaults(mf):
    mf("")
    assert panel.parse_modelfile() == {
        "from": "", "template": "", "system": "",
        "params": {}, "stops": DEFAULT_STOPS,
    }


def test_parse_full_fields(mf):
    mf(
        'FROM qwen2.5:7b\n'
        '\n'
        'TEMPLATE """{{ .Prompt }}"""\n'
        '\n'
        'SYSTEM """你是一名 VTuber。\n第二行。"""\n'
        '\n'
        'PARAMETER temperature 0.8\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER top_p 0.9\n'
        'PARAMETER stop "<|im_start|>"\n'
    )
    out = panel.parse_modelfile()
    assert out["from"] == "qwen2.5:7b"
    assert out["template"] == "{{ .Prompt }}"
    assert out["system"] == "你是一名 VTuber。\n第二行。"
    assert out["params"] == {"temperature": "0.8", "top_p": "0.9"}
    assert out["stops"] == ['"<|im_end|>"', '"<|im_start|>"']


def test_parse_reads_the_selected_path(mf):
    target = mf("FROM a\n")
    panel.parse_modelfile()
    assert mf.state["reads"] == [str(target)]


def test_parse_from_is_stripped(mf):
    mf("FROM   qwen2.5:7b   \n")
    assert panel.parse_modelfile()["from"] == "qwen2.5:7b"


def test_parse_template_keeps_inner_text(mf):
    mf('TEMPLATE """\n  {{ .Prompt }}\n"""\n')
    assert panel.parse_modelfile()["template"] == "\n  {{ .Prompt }}\n"


def test_parse_template_first_match_only(mf):
    mf('TEMPLATE """first"""\nTEMPLATE """second"""\n')
    assert panel.parse_modelfile()["template"] == "first"


def test_parse_system_strips_only_newlines(mf):
    mf('SYSTEM """\n  缩进正文\n"""\n')
    # 只 strip("\n")，不 strip 空格
    assert panel.parse_modelfile()["system"] == "  缩进正文"


def test_parse_system_multiline(mf):
    mf('SYSTEM """第一行\n第二行"""\n')
    assert panel.parse_modelfile()["system"] == "第一行\n第二行"


def test_parse_stops_keep_order(mf):
    mf(
        'PARAMETER stop "A"\n'
        'PARAMETER stop "B"\n'
        'PARAMETER stop "C"\n'
    )
    assert panel.parse_modelfile()["stops"] == ['"A"', '"B"', '"C"']


def test_parse_no_stop_uses_exact_default_list(mf):
    mf("PARAMETER temperature 0.5\n")
    assert panel.parse_modelfile()["stops"] == DEFAULT_STOPS


def test_parse_unknown_parameter_is_kept(mf):
    mf("PARAMETER num_gpu 99\n")
    assert panel.parse_modelfile()["params"] == {"num_gpu": "99"}


def test_parse_duplicate_parameter_last_wins(mf):
    mf("PARAMETER temperature 0.5\nPARAMETER temperature 0.9\n")
    assert panel.parse_modelfile()["params"] == {"temperature": "0.9"}


def test_parse_ignores_non_parameter_lines(mf):
    mf("RANDOM LINE\n# comment\nPARAMETER top_p 0.9\n")
    assert panel.parse_modelfile()["params"] == {"top_p": "0.9"}


def test_parse_uses_patched_param_regex(mf, monkeypatch):
    """外部 monkeypatch panel.MF_RE_PARAM 后，panel.parse_modelfile 仍走补丁。"""
    monkeypatch.setattr(panel, "MF_RE_PARAM", re.compile(r"^PARAMETER\s+(\S+)=(.+)$"))
    mf("PARAMETER temperature=0.7\n")
    assert panel.parse_modelfile()["params"] == {"temperature": "0.7"}


# ---------------------------------------------------------------- coerce 转换

def test_coerce_temperature_string_to_float():
    got = panel.coerce_param("temperature", "0.7")
    assert got == 0.7 and isinstance(got, float)


def test_coerce_temperature_integer_float_stays_float():
    got = panel.coerce_param("temperature", 1.0)
    assert got == 1.0 and isinstance(got, float)


def test_coerce_top_p_and_min_p_are_float():
    assert panel.coerce_param("top_p", "0.9") == 0.9
    assert panel.coerce_param("min_p", "0.05") == 0.05


def test_coerce_repeat_penalty_is_float():
    got = panel.coerce_param("repeat_penalty", "1.1")
    assert got == 1.1 and isinstance(got, float)


@pytest.mark.parametrize("k,v,expect", [
    ("repeat_last_n", "128", 128),
    ("repeat_last_n", 128.0, 128),
    ("num_predict", "100", 100),
    ("num_predict", 100.0, 100),
    ("num_ctx", "4096", 4096),
    ("num_ctx", 4096.0, 4096),
])
def test_coerce_int_params(k, v, expect):
    got = panel.coerce_param(k, v)
    assert got == expect and isinstance(got, int) and not isinstance(got, bool)


@pytest.mark.parametrize("k,v,expect", [
    ("repeat_last_n", True, 1),
    ("repeat_last_n", False, 0),
    ("num_predict", True, 1),
])
def test_coerce_bool_to_int(k, v, expect):
    got = panel.coerce_param(k, v)
    assert got == expect and isinstance(got, int)


@pytest.mark.parametrize("k,v", [
    ("unknown_key", "keep me"),
    ("from", "qwen"),
    ("stop", '"<|im_end|>"'),
])
def test_coerce_non_numeric_key_passthrough(k, v):
    assert panel.coerce_param(k, v) == v


def test_coerce_numeric_key_bad_value_raises():
    with pytest.raises(ValueError):
        panel.coerce_param("temperature", "abc")


def test_coerce_uses_patched_num_params(monkeypatch):
    """外部 monkeypatch panel.NUM_PARAMS 后，panel.coerce_param 仍走补丁。"""
    monkeypatch.setattr(panel, "NUM_PARAMS", ["custom_num"])
    got = panel.coerce_param("custom_num", "3")
    assert got == 3 and isinstance(got, int)


# ---------------------------------------------------------------- 服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import modelfile_service  # noqa: E402


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.modelfile_service as m\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert m.parse_modelfile_text('FROM x\\n')['from'] == 'x'\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_parse_defaults_self_contained():
    out = modelfile_service.parse_modelfile_text("")
    assert out == {
        "from": "", "template": "", "system": "",
        "params": {}, "stops": modelfile_service.DEFAULT_STOPS,
    }


def test_service_default_stops_exact():
    assert modelfile_service.DEFAULT_STOPS == DEFAULT_STOPS
    assert modelfile_service.NUM_PARAMS == panel.NUM_PARAMS


def test_service_parse_full_text():
    out = modelfile_service.parse_modelfile_text(
        'FROM qwen2.5:7b\n'
        'TEMPLATE """{{ .Prompt }}"""\n'
        'SYSTEM """正文"""\n'
        'PARAMETER temperature 0.8\n'
        'PARAMETER stop "<|im_end|>"\n'
    )
    assert out["from"] == "qwen2.5:7b"
    assert out["template"] == "{{ .Prompt }}"
    assert out["system"] == "正文"
    assert out["params"] == {"temperature": "0.8"}
    assert out["stops"] == ['"<|im_end|>"']


def test_service_parse_uses_injected_regex():
    out = modelfile_service.parse_modelfile_text(
        "PARAMETER temperature=0.7\n",
        re_param=re.compile(r"^PARAMETER\s+(\S+)=(.+)$"))
    assert out["params"] == {"temperature": "0.7"}


def test_service_parse_uses_injected_default_stops():
    out = modelfile_service.parse_modelfile_text("", default_stops=['"X"'])
    assert out["stops"] == ['"X"']


def test_service_coerce_self_contained():
    assert modelfile_service.coerce_param("temperature", "0.7") == 0.7
    assert modelfile_service.coerce_param("num_ctx", "4096") == 4096
    assert modelfile_service.coerce_param("other", "x") == "x"


def test_service_coerce_uses_injected_num_params():
    got = modelfile_service.coerce_param("custom_num", "3", num_params=["custom_num"])
    assert got == 3 and isinstance(got, int)

