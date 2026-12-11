# -*- coding: utf-8 -*-
"""panel Modelfile 路径选择与写入（第七批）特征测试。

先在迁移前对旧 panel.modelfile_path / modelfile_target / write_modelfile 跑通，
迁移后同一批用例保持通过，证明：

- 路径顺序不变：当前模型同名文件 → 最近修改的那份 → 兜底 MODELFILE；
- 写入目标不覆盖别的模型：当前模型没有同名文件时按名字新建；
- 文本顺序不变：FROM / TEMPLATE / SYSTEM / NUM_PARAMS 顺序 / 额外参数 /
  keep_stops 的 stop 列表；
- panel 命名空间里的替换点仍然生效：MODELFILE_DIR、MODELFILE、
  load_conf / get_path / CONF_FIELDS、modelfile_path、parse_modelfile、
  NUM_PARAMS、atomic_write；
- 读写异常原样向上抛。

所有文件都落 tmp_path，真实 Models/LLM/merged 一律不碰。
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


DEFAULT_STOPS = ['"<|im_end|>"', '"<|im_start|>"']


def _conf(model):
    """按真实 CONF_FIELDS["llm.model"] 的嵌套结构造一份最小 conf。"""
    return {
        "character_config": {
            "agent_config": {
                "llm_configs": {"ollama_llm": {"model": model}}
            }
        }
    }


@pytest.fixture
def mfdir(tmp_path, monkeypatch):
    """把 MODELFILE_DIR / MODELFILE / load_conf 全部换到 tmp_path。

    默认模型名为空（走「最新文件 / 兜底」分支），测试用 set_model 指定。
    """
    merged = tmp_path / "merged"
    merged.mkdir()
    state = {"model": ""}

    monkeypatch.setattr(panel, "MODELFILE_DIR", str(merged))
    monkeypatch.setattr(panel, "MODELFILE", str(merged / "Modelfile.default"))
    monkeypatch.setattr(panel, "load_conf", lambda: _conf(state["model"]))

    def set_model(name):
        state["model"] = name

    def touch(name, mtime):
        p = merged / name
        p.write_text("FROM x\n", encoding="utf-8")
        os.utime(p, (mtime, mtime))
        return p

    return SimpleNamespace(
        dir=merged, set_model=set_model, touch=touch, state=state,
        fallback=str(merged / "Modelfile.default"),
    )


# ---------------------------------------------------------------- 路径选择

def test_path_prefers_same_name_file(mfdir):
    """同名文件优先，即使别的文件更新。"""
    mfdir.set_model("lora_mine:latest")
    same = mfdir.touch("Modelfile.lora_mine", 1000)
    mfdir.touch("Modelfile.other", 9000)
    assert panel.modelfile_path() == str(same)


def test_path_newest_file_when_no_same_name(mfdir):
    """当前模型没有同名文件时，取目录里最近修改的那份。"""
    mfdir.set_model("lora_new")
    mfdir.touch("Modelfile.old", 1000)
    newest = mfdir.touch("Modelfile.fresh", 9000)
    assert panel.modelfile_path() == str(newest)


def test_path_strips_tag_before_lookup(mfdir):
    mfdir.set_model("lora_mine:q4_k_m")
    same = mfdir.touch("Modelfile.lora_mine", 1000)
    assert panel.modelfile_path() == str(same)


def test_path_falls_back_when_dir_missing(mfdir, monkeypatch):
    monkeypatch.setattr(panel, "MODELFILE_DIR", str(mfdir.dir / "nope"))
    monkeypatch.setattr(panel, "MODELFILE", mfdir.fallback)
    mfdir.set_model("lora_any")
    assert panel.modelfile_path() == mfdir.fallback


def test_path_falls_back_when_dir_empty(mfdir):
    mfdir.set_model("lora_any")
    assert panel.modelfile_path() == mfdir.fallback


def test_path_falls_back_when_no_modelfile_entries(mfdir):
    mfdir.set_model("lora_any")
    (mfdir.dir / "readme.txt").write_text("x", encoding="utf-8")
    (mfdir.dir / "Modelfile").write_text("FROM y\n", encoding="utf-8")
    assert panel.modelfile_path() == mfdir.fallback


def test_path_ignores_directories(mfdir):
    """名字像 Modelfile.* 的目录不算候选，不能让它抢走最新位置。"""
    mfdir.set_model("lora_any")
    (mfdir.dir / "Modelfile.dir").mkdir()
    real = mfdir.touch("Modelfile.real", 1000)
    os.utime(mfdir.dir / "Modelfile.dir", (9000, 9000))
    assert panel.modelfile_path() == str(real)


def test_path_uses_patched_get_path(mfdir, monkeypatch):
    """panel.get_path 是替换点：补丁后不再按 CONF_FIELDS 取值。"""
    mfdir.set_model("lora_any")
    same = mfdir.touch("Modelfile.custom", 1000)

    def fake_get_path(conf, path, default=None):
        return "custom" if path == "custom.model" else default

    monkeypatch.setattr(panel, "get_path", fake_get_path)
    monkeypatch.setattr(panel, "CONF_FIELDS", {"llm.model": "custom.model"})
    assert panel.modelfile_path() == str(same)


def test_path_uses_patched_conf_fields(mfdir, monkeypatch):
    """panel.CONF_FIELDS 是替换点：字段映射改了也要跟着走。"""
    same = mfdir.touch("Modelfile.deep", 1000)
    monkeypatch.setattr(panel, "load_conf", lambda: {"a": {"b": {"model": "deep"}}})
    monkeypatch.setattr(panel, "CONF_FIELDS", {"llm.model": "a.b.model"})
    assert panel.modelfile_path() == str(same)


def test_path_propagates_load_conf_error(mfdir, monkeypatch):
    def boom():
        raise RuntimeError("conf 坏了")

    monkeypatch.setattr(panel, "load_conf", boom)
    with pytest.raises(RuntimeError, match="conf 坏了"):
        panel.modelfile_path()


# ---------------------------------------------------------------- 写入目标

def test_target_prefers_model_named_file_even_if_missing(mfdir):
    """写入目标是「按当前模型名新建」，不要求文件已存在。"""
    mfdir.set_model("lora_new:latest")
    assert panel.modelfile_target() == str(mfdir.dir / "Modelfile.lora_new")


def test_target_does_not_overwrite_other_models_file(mfdir):
    """没有同名文件时不能把最近修改的那份当成目标。"""
    mfdir.set_model("lora_new")
    mfdir.touch("Modelfile.other", 9000)
    assert panel.modelfile_target() == str(mfdir.dir / "Modelfile.lora_new")
    assert panel.modelfile_target() != panel.modelfile_path()


def test_target_returns_existing_same_name_file(mfdir):
    mfdir.set_model("lora_mine")
    same = mfdir.touch("Modelfile.lora_mine", 1000)
    assert panel.modelfile_target() == str(same)


def test_target_falls_back_to_modelfile_path(mfdir, monkeypatch):
    """模型名为空时退回 panel.modelfile_path —— 后者仍是替换点。"""
    mfdir.set_model("")
    monkeypatch.setattr(panel, "modelfile_path", lambda: "sentinel-path")
    assert panel.modelfile_target() == "sentinel-path"


# ---------------------------------------------------------------- 写入内容

@pytest.fixture
def writer(tmp_path, monkeypatch):
    """把 parse_modelfile / modelfile_target / atomic_write 换成受控实现。"""
    target = tmp_path / "Modelfile.write"
    state = {
        "parsed": {"from": "qwen2.5:7b", "template": "", "system": "",
                   "params": {}, "stops": list(DEFAULT_STOPS)},
        "writes": [],
        "text": None,
    }

    def fake_parse():
        return dict(state["parsed"])

    def fake_write(path, text):
        state["writes"].append((str(path), text))
        state["text"] = text

    monkeypatch.setattr(panel, "parse_modelfile", fake_parse)
    monkeypatch.setattr(panel, "modelfile_target", lambda: str(target))
    monkeypatch.setattr(panel, "atomic_write", fake_write)
    return SimpleNamespace(target=target, state=state)


def test_write_basic_layout(writer):
    text = panel.write_modelfile("人设", {"temperature": 0.8})
    assert text.splitlines() == [
        "FROM qwen2.5:7b",
        "",
        'SYSTEM """人设"""',
        "",
        "PARAMETER temperature 0.8",
        'PARAMETER stop "<|im_end|>"',
        'PARAMETER stop "<|im_start|>"',
    ]
    assert writer.state["writes"] == [(str(writer.target), text)]
    assert text.endswith("\n") and not text.endswith("\n\n")


def test_write_includes_template_after_from(writer):
    writer.state["parsed"]["template"] = "{{ .Prompt }}"
    text = panel.write_modelfile("人设", {})
    lines = text.splitlines()
    assert lines[0] == "FROM qwen2.5:7b"
    assert lines[1] == ""
    assert lines[2] == 'TEMPLATE """{{ .Prompt }}"""'
    assert lines[3] == ""


def test_write_omits_blank_template(writer):
    writer.state["parsed"]["template"] = ""
    assert "TEMPLATE" not in panel.write_modelfile("人设", {})


def test_write_strips_system_newlines_only(writer):
    text = panel.write_modelfile("\n  缩进人设  \n", {})
    assert 'SYSTEM """  缩进人设  """' in text.splitlines()


def test_write_omits_blank_system(writer):
    text = panel.write_modelfile("   \n", {})
    assert "SYSTEM" not in text


def test_write_orders_num_params_then_extras(writer, monkeypatch):
    monkeypatch.setattr(panel, "NUM_PARAMS", ["temperature", "num_ctx"])
    text = panel.write_modelfile("人设", {
        "num_gpu": 99,
        "num_ctx": 4096,
        "temperature": 0.7,
        "custom": "x",
    })
    params = [ln for ln in text.splitlines() if ln.startswith("PARAMETER ")
              and " stop " not in ln]
    assert params == [
        "PARAMETER temperature 0.7",
        "PARAMETER num_ctx 4096",
        "PARAMETER num_gpu 99",
        "PARAMETER custom x",
    ]


def test_write_skips_none_and_empty_params(writer):
    text = panel.write_modelfile("人设", {"temperature": None, "top_p": "", "min_p": 0})
    params = [ln for ln in text.splitlines() if ln.startswith("PARAMETER ")
              and " stop " not in ln]
    # 0 是合法值，不能被当成空
    assert params == ["PARAMETER min_p 0"]


def test_write_keeps_stops_order(writer):
    writer.state["parsed"]["stops"] = ['"A"', '"B"']
    text = panel.write_modelfile("人设", {})
    assert [ln for ln in text.splitlines() if ln.startswith("PARAMETER stop ")] == [
        "PARAMETER stop \"A\"", "PARAMETER stop \"B\""]


def test_write_keep_stops_false_drops_all_stops(writer):
    text = panel.write_modelfile("人设", {"temperature": 0.8}, keep_stops=False)
    assert "PARAMETER stop" not in text
    assert "PARAMETER temperature 0.8" in text


def test_write_uses_patched_parse_modelfile(writer):
    writer.state["parsed"] = {"from": "custom:tag", "template": "T",
                              "system": "", "params": {}, "stops": ['"S"']}
    text = panel.write_modelfile("人设", {})
    assert text.splitlines()[0] == "FROM custom:tag"
    assert 'TEMPLATE """T"""' in text
    assert 'PARAMETER stop "S"' in text


def test_write_returns_text_it_wrote(writer):
    text = panel.write_modelfile("人设", {})
    assert text == writer.state["text"]


def test_write_propagates_atomic_write_error(writer, monkeypatch):
    def boom(path, text):
        raise OSError("磁盘满了")

    monkeypatch.setattr(panel, "atomic_write", boom)
    with pytest.raises(OSError, match="磁盘满了"):
        panel.write_modelfile("人设", {})


def test_write_propagates_parse_error(writer, monkeypatch):
    def boom():
        raise ValueError("解析失败")

    monkeypatch.setattr(panel, "parse_modelfile", boom)
    with pytest.raises(ValueError, match="解析失败"):
        panel.write_modelfile("人设", {})


# ---------------------------------------------------------------- 真实落盘

def test_write_new_file_leaves_other_models_alone(mfdir, monkeypatch):
    """用真实 atomic_write 落盘：新模型只新建自己的文件，别人那份字节不变。"""
    mfdir.set_model("lora_new")
    other = mfdir.touch("Modelfile.other", 9000)
    before = other.read_bytes()

    text = panel.write_modelfile("新人格", {"temperature": 0.8})

    new = mfdir.dir / "Modelfile.lora_new"
    assert new.read_text(encoding="utf-8") == text
    assert other.read_bytes() == before
    assert new != other


def test_write_existing_same_name_file_is_replaced(mfdir, monkeypatch):
    """同名文件已存在时正常覆盖自己那份，并留下 .bak。"""
    mfdir.set_model("lora_mine")
    same = mfdir.touch("Modelfile.lora_mine", 1000)
    panel.write_modelfile("人设", {})

    assert 'SYSTEM """人设"""' in same.read_text(encoding="utf-8")
    assert list(mfdir.dir.glob("Modelfile.lora_mine.bak.*"))
