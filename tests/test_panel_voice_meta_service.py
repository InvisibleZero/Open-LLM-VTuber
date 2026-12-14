"""panel 语音存档 / 情感参数数据层特征测试。

先对旧 panel 入口跑通，再把实现迁到 console/services/voice_meta_service.py；
panel 只留同名薄包装后，同一组用例必须逐条给出同样结果。

覆盖：
- voice_meta / voice_store：缺文件、坏 JSON、非字典结构、默认空字典；
- save_voice_store：建目录、UTF-8 中文、indent=1、写后不留 .tmp；
- _emo_sane：默认结构、向量解析、上下界裁剪、整数化；
- emo_conf：扁平键值、空向量、默认值；
- voice_emo / set_voice_emo：无存档、保存、拒绝非混合音色与不存在音色；
- delete_voice 对存档的连带删除（只测旧入口，不改实现）；
- 旧替换点：panel.voice_file / voice_store / save_voice_store / parse_emo_vector /
  _VOICE_CACHE / time / log 的 monkeypatch 仍然可观察。

全部读写落在 tmp_path，不读真实音频、不启动 IndexTTS、不碰真实 conf。
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel


@pytest.fixture
def voice_paths(tmp_path, monkeypatch):
    """把语音目录、元数据、存档路径全部指到 tmp_path。"""
    voices = tmp_path / "voices"
    blend = voices / "blend"
    blend.mkdir(parents=True)
    meta = voices / "_meta.json"
    store = voices / "_voice_store.json"
    monkeypatch.setattr(panel, "INDEX_VOICES", str(voices))
    monkeypatch.setattr(panel, "INDEX_BLEND", str(blend))
    monkeypatch.setattr(panel, "INDEX_META", str(meta))
    monkeypatch.setattr(panel, "VOICE_STORE", str(store))
    return {"voices": voices, "blend": blend, "meta": meta, "store": store}


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- voice_meta


def test_voice_meta_missing_file_returns_empty_dict(voice_paths):
    assert panel.voice_meta() == {}


def test_voice_meta_broken_json_returns_empty_dict(voice_paths):
    voice_paths["meta"].write_text("{not json", encoding="utf-8")
    assert panel.voice_meta() == {}


@pytest.mark.parametrize(
    "data",
    [
        {"a": {"rel": "pack/a.wav"}},
        ["a", 1],
        "text",
        None,
    ],
)
def test_voice_meta_returns_any_valid_json(voice_paths, data):
    _write_json(voice_paths["meta"], data)
    assert panel.voice_meta() == data


# ---------------------------------------------------------------- voice_store


def test_voice_store_missing_file_returns_empty_dict(voice_paths):
    assert panel.voice_store() == {}


def test_voice_store_broken_json_returns_empty_dict(voice_paths):
    voice_paths["store"].write_text("{not json", encoding="utf-8")
    assert panel.voice_store() == {}


@pytest.mark.parametrize("payload", ['["a"]', '"text"', "123", "null"])
def test_voice_store_non_dict_returns_empty_dict(voice_paths, payload):
    voice_paths["store"].write_text(payload, encoding="utf-8")
    assert panel.voice_store() == {}


def test_voice_store_reads_archive(voice_paths):
    data = {"mix_a": {"emo": {"emo_alpha": 0.8}, "saved_at": "2026-12-11 10:00"}}
    _write_json(voice_paths["store"], data)
    assert panel.voice_store() == data


# ---------------------------------------------------------------- save_voice_store


def test_save_voice_store_creates_directory_and_roundtrips(tmp_path, monkeypatch):
    root = tmp_path / "missing" / "voices"
    store = root / "_voice_store.json"
    monkeypatch.setattr(panel, "INDEX_VOICES", str(root))
    monkeypatch.setattr(panel, "VOICE_STORE", str(store))

    data = {"混合": {"emo": {"emo_vector": [0.5]}, "saved_at": "2026-12-11 10:00"}}
    panel.save_voice_store(data)

    assert panel.voice_store() == data
    assert store.is_file()
    assert not list(root.glob("*.tmp"))


def test_save_voice_store_uses_utf8_and_indent_one(voice_paths):
    data = {"音色": {"emo": {"emo_vector": [0.25, 1.0]}}}
    panel.save_voice_store(data)

    raw = voice_paths["store"].read_text(encoding="utf-8")
    assert "音色" in raw
    assert "\\u" not in raw
    assert raw == json.dumps(data, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- _emo_sane


def test_emo_sane_empty_gives_default_structure():
    assert panel._emo_sane({}) == {
        "emo_vector": [],
        "emo_alpha": 1.0,
        "interval_silence": 200,
        "max_tokens": 120,
        "timeout": 120,
    }


def test_emo_sane_accepts_none_as_empty():
    assert panel._emo_sane(None) == panel._emo_sane({})


@pytest.mark.parametrize(
    "vector",
    [
        "0.5,2,-1,abc",
        [0.5, 2, -1, "abc"],
    ],
)
def test_emo_sane_parses_and_clamps_vector(vector):
    out = panel._emo_sane({"emo_vector": vector})
    assert out["emo_vector"] == [0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_emo_sane_pads_vector_to_eight():
    out = panel._emo_sane({"emo_vector": [0.1, 0.2]})
    assert out["emo_vector"] == [0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_emo_sane_truncates_vector_to_eight():
    out = panel._emo_sane({"emo_vector": [1] * 10})
    assert out["emo_vector"] == [1.0] * 8


def test_emo_sane_all_zero_vector_becomes_empty():
    out = panel._emo_sane({"emo_vector": [0, 0, "bad"]})
    assert out["emo_vector"] == []


def test_emo_sane_clamps_numbers_and_int_casts():
    out = panel._emo_sane(
        {
            "emo_alpha": 5,
            "interval_silence": -5,
            "max_tokens": 1000,
            "timeout": "bad",
        }
    )
    assert out["emo_alpha"] == 1.0
    assert out["interval_silence"] == 0
    assert out["max_tokens"] == 400
    assert out["timeout"] == 120


def test_emo_sane_rounds_alpha_and_truncates_int_fields():
    out = panel._emo_sane(
        {
            "emo_alpha": 0.1234,
            "interval_silence": 45.9,
            "max_tokens": 99.9,
            "timeout": 300.9,
        }
    )
    assert out["emo_alpha"] == 0.12
    assert out["interval_silence"] == 45
    assert out["max_tokens"] == 99
    assert out["timeout"] == 300


def test_emo_sane_prefers_vector_key_over_emo_vector_string():
    out = panel._emo_sane({"vector": [0.3, 0.4], "emo_vector": "1,1,1"})
    assert out["emo_vector"] == [0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_emo_sane_uses_patched_parse_emo_vector(monkeypatch):
    calls = []

    def fake_parse(value):
        calls.append(value)
        return [0.9, 0.1]

    monkeypatch.setattr(panel, "parse_emo_vector", fake_parse)
    out = panel._emo_sane({"emo_vector": "0.9,0.1"})

    assert calls == ["0.9,0.1"]
    assert out["emo_vector"] == [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


# ---------------------------------------------------------------- emo_conf


def test_emo_conf_flattens_vector_without_trailing_zeros():
    out = panel.emo_conf(
        {
            "emo_vector": [0.5, 1.0, 0.25],
            "emo_alpha": 0.8,
            "interval_silence": 150,
            "max_tokens": 90,
            "timeout": 180,
        }
    )
    assert out == {
        "index.emo_vector": "0.5,1,0.25",
        "index.emo_alpha": 0.8,
        "index.interval_silence": 150,
        "index.max_tokens": 90,
        "index.timeout": 180,
    }


def test_emo_conf_defaults_and_empty_vector():
    assert panel.emo_conf({}) == {
        "index.emo_vector": "",
        "index.emo_alpha": 1.0,
        "index.interval_silence": 200,
        "index.max_tokens": 120,
        "index.timeout": 120,
    }
    assert panel.emo_conf(None)["index.emo_vector"] == ""


# ---------------------------------------------------------------- voice_emo


@pytest.mark.parametrize("stem", ["", None])
def test_voice_emo_empty_stem_returns_none(voice_paths, stem):
    assert panel.voice_emo(stem) is None


def test_voice_emo_no_archive_returns_none(voice_paths):
    assert panel.voice_emo("mix_a") is None


def test_voice_emo_returns_saved_emo(voice_paths):
    _write_json(
        voice_paths["store"],
        {
            "mix_a": {"emo": {"emo_alpha": 0.7}, "saved_at": "2026-12-11 10:00"},
        },
    )
    assert panel.voice_emo("mix_a") == {"emo_alpha": 0.7}


def test_voice_emo_empty_emo_dict_returns_none(voice_paths):
    _write_json(voice_paths["store"], {"mix_a": {"emo": {}}})
    assert panel.voice_emo("mix_a") is None


def test_voice_emo_uses_patched_voice_store(monkeypatch):
    monkeypatch.setattr(panel, "voice_store", lambda: {"mix_a": {"emo": {"x": 1}}})
    assert panel.voice_emo("mix_a") == {"x": 1}


# ---------------------------------------------------------------- set_voice_emo


def test_set_voice_emo_requires_name(voice_paths):
    assert panel.set_voice_emo({}) == {
        "ok": False,
        "msg": "先在音色下拉里选一个音色，情感参数是跟着音色存的",
    }
    assert panel.set_voice_emo({"name": "  "})["ok"] is False


def test_set_voice_emo_unknown_voice(voice_paths, monkeypatch):
    monkeypatch.setattr(panel, "voice_file", lambda ref: None)
    assert panel.set_voice_emo({"name": "missing"}) == {
        "ok": False,
        "msg": "音色池里没有「missing」",
    }


def test_set_voice_emo_rejects_non_blend_file(voice_paths, monkeypatch):
    outside = voice_paths["voices"] / "original.wav"
    outside.write_bytes(b"fake")
    monkeypatch.setattr(panel, "voice_file", lambda ref: str(outside))

    out = panel.set_voice_emo({"name": "original"})
    assert out["ok"] is False
    assert "只有混合音色能存情感存档" in out["msg"]
    assert not voice_paths["store"].exists()


def test_set_voice_emo_saves_store_and_invalidates_cache(voice_paths, monkeypatch):
    mix = voice_paths["blend"] / "mix_a.wav"
    mix.write_bytes(b"fake")
    cache = {"sig": "stale", "items": [{"name": "old"}]}
    logs = []
    monkeypatch.setattr(panel, "voice_file", lambda ref: str(mix))
    monkeypatch.setattr(panel, "_VOICE_CACHE", cache)
    monkeypatch.setattr(
        panel, "log", lambda text, tag="panel": logs.append((text, tag))
    )
    monkeypatch.setattr(
        panel,
        "time",
        type(
            "T",
            (),
            {
                "strftime": staticmethod(lambda fmt: "2026-12-11 12:00"),
            },
        ),
    )

    out = panel.set_voice_emo(
        {
            "name": "mix_a",
            "emo": {
                "emo_vector": "0.5,0.25",
                "emo_alpha": 0.8,
                "interval_silence": 150,
                "max_tokens": 90,
                "timeout": 180,
            },
        }
    )

    assert out["ok"] is True
    assert out["name"] == "mix_a"
    assert out["saved_at"] == "2026-12-11 12:00"
    assert out["emo"] == {
        "emo_vector": [0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "emo_alpha": 0.8,
        "interval_silence": 150,
        "max_tokens": 90,
        "timeout": 180,
    }
    assert "不写 conf" in out["msg"]
    assert cache["sig"] is None
    assert panel.voice_store()["mix_a"]["emo"] == out["emo"]
    assert logs and logs[0][1] == "indextts"
    assert "语音存档 mix_a" in logs[0][0]


def test_set_voice_emo_accepts_absolute_path_and_keeps_other_keys(
    voice_paths, monkeypatch
):
    mix = voice_paths["blend"] / "mix_b.wav"
    mix.write_bytes(b"fake")
    _write_json(voice_paths["store"], {"mix_b": {"note": "keep-me"}})
    monkeypatch.setattr(panel, "voice_file", lambda ref: str(mix))
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": None)
    monkeypatch.setattr(
        panel,
        "time",
        type(
            "T",
            (),
            {
                "strftime": staticmethod(lambda fmt: "2026-12-11 12:00"),
            },
        ),
    )

    out = panel.set_voice_emo({"name": str(mix), "emo_alpha": 0.5})

    assert out["ok"] is True
    saved = panel.voice_store()["mix_b"]
    assert saved["note"] == "keep-me"
    assert saved["emo"]["emo_alpha"] == 0.5


def test_set_voice_emo_uses_patched_save_voice_store(voice_paths, monkeypatch):
    mix = voice_paths["blend"] / "mix_c.wav"
    mix.write_bytes(b"fake")
    written = []
    monkeypatch.setattr(panel, "voice_file", lambda ref: str(mix))
    monkeypatch.setattr(panel, "voice_store", dict)
    monkeypatch.setattr(panel, "save_voice_store", lambda d: written.append(d))
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": None)
    monkeypatch.setattr(
        panel,
        "time",
        type(
            "T",
            (),
            {
                "strftime": staticmethod(lambda fmt: "2026-12-11 12:00"),
            },
        ),
    )

    assert panel.set_voice_emo({"name": "mix_c"})["ok"] is True
    assert written and "mix_c" in written[0]
    assert not voice_paths["store"].exists(), "替换保存回调后不应真的落盘"


# ---------------------------------------------------------------- delete_voice 连带删除


def test_delete_voice_removes_archive_entry(voice_paths, monkeypatch):
    mix = voice_paths["blend"] / "mix_del.wav"
    mix.write_bytes(b"fake")
    _write_json(
        voice_paths["store"],
        {
            "mix_del": {"emo": {"emo_alpha": 0.5}},
            "keep": {"emo": {"emo_alpha": 0.9}},
        },
    )
    monkeypatch.setattr(
        panel,
        "list_voices",
        lambda: [
            {
                "key": str(mix),
                "name": "mix_del",
                "path": str(mix),
                "file": "mix_del.wav",
                "source": "blend",
            }
        ],
    )
    monkeypatch.setattr(panel, "load_conf", dict)
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": None)
    monkeypatch.setattr(panel, "_VOICE_CACHE", {"sig": "stale", "items": []})

    assert panel.delete_voice("mix_del")["ok"] is True
    assert not mix.exists()
    assert "mix_del" not in panel.voice_store()
    assert "keep" in panel.voice_store()


# ---------------------------------------------------------------- 语音服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import voice_meta_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import open_llm_vtuber.console.services.voice_meta_service as m\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert m.emo_conf({})['index.emo_vector'] == ''\n"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        check=True,
        capture_output=True,
        text=True,
    )


def test_service_voice_meta_missing_broken_and_any_structure(tmp_path):
    p = tmp_path / "_meta.json"
    assert voice_meta_service.voice_meta(str(p)) == {}

    p.write_text("{bad", encoding="utf-8")
    assert voice_meta_service.voice_meta(str(p)) == {}

    p.write_text(json.dumps(["a", 1]), encoding="utf-8")
    assert voice_meta_service.voice_meta(str(p)) == ["a", 1]


def test_service_voice_store_default_and_non_dict(tmp_path):
    p = tmp_path / "_voice_store.json"
    assert voice_meta_service.voice_store(str(p)) == {}

    p.write_text("{bad", encoding="utf-8")
    assert voice_meta_service.voice_store(str(p)) == {}

    p.write_text('["a"]', encoding="utf-8")
    assert voice_meta_service.voice_store(str(p)) == {}

    data = {"mix": {"emo": {"emo_alpha": 0.5}}}
    p.write_text(json.dumps(data), encoding="utf-8")
    assert voice_meta_service.voice_store(str(p)) == data


def test_service_save_voice_store_creates_nested_dir_and_roundtrips(tmp_path):
    store = tmp_path / "deep" / "voices" / "_voice_store.json"
    data = {"音色": {"emo": {"emo_vector": [0.5]}}}
    assert not store.parent.exists()

    voice_meta_service.save_voice_store(data, path=str(store))

    assert store.parent.is_dir()
    assert voice_meta_service.voice_store(str(store)) == data
    assert not list(store.parent.glob("*.tmp"))


def test_service_save_voice_store_uses_injected_writer(tmp_path):
    p = tmp_path / "store.json"
    calls = []
    voice_meta_service.save_voice_store(
        {"a": 1},
        path=str(p),
        write_json=lambda path, data: calls.append((path, data)),
        makedirs=lambda *a, **k: None,
    )
    assert calls == [(str(p), {"a": 1})]
    assert not p.exists()


def test_service_emo_sane_uses_injected_parser():
    seen = []

    def fake_parse(value):
        seen.append(value)
        return [0.5, 2, -1]

    out = voice_meta_service._emo_sane(
        {"emo_vector": "0.5,2,-1"}, parse_vector=fake_parse
    )
    assert seen == ["0.5,2,-1"]
    assert out == {
        "emo_vector": [0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "emo_alpha": 1.0,
        "interval_silence": 200,
        "max_tokens": 120,
        "timeout": 120,
    }


def test_service_emo_sane_explicit_vector_skips_parser():
    def fail_parse(value):
        raise AssertionError("有 vector 列表时不应调用解析器")

    out = voice_meta_service._emo_sane({"vector": [0.3, 0.4]}, parse_vector=fail_parse)
    assert out["emo_vector"] == [0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_service_emo_conf_empty_and_defaults():
    assert voice_meta_service.emo_conf(None) == {
        "index.emo_vector": "",
        "index.emo_alpha": 1.0,
        "index.interval_silence": 200,
        "index.max_tokens": 120,
        "index.timeout": 120,
    }


def test_service_voice_emo_uses_injected_store():
    def store():
        return {"mix": {"emo": {"emo_alpha": 0.6}}}

    assert voice_meta_service.voice_emo("mix", store=store) == {"emo_alpha": 0.6}
    assert voice_meta_service.voice_emo("", store=store) is None
    assert voice_meta_service.voice_emo("missing", store=store) is None


def _service_emo_kwargs(tmp_path, mix_name="mix", store=None):
    blend = tmp_path / "blend"
    blend.mkdir(exist_ok=True)
    mix = blend / f"{mix_name}.wav"
    mix.write_bytes(b"fake")
    archive = {} if store is None else store
    return (
        {
            "voice_file": lambda ref: str(mix),
            "blend_dir": str(blend),
            "read_store": lambda: archive,
            "write_store": lambda d: None,
            "sane_emo": lambda raw: voice_meta_service._emo_sane(
                raw, parse_vector=lambda v: [0.5]
            ),
            "now": lambda fmt: "2026-12-11 12:00",
            "invalidate_cache": lambda: None,
            "log": lambda text, tag: None,
        },
        mix,
        archive,
    )


def test_service_set_voice_emo_saves_with_injected_dependencies(tmp_path):
    kwargs, _mix, archive = _service_emo_kwargs(tmp_path)
    invalidations, logs = [], []
    kwargs["invalidate_cache"] = lambda: invalidations.append(1)
    kwargs["log"] = lambda text, tag: logs.append((text, tag))

    out = voice_meta_service.set_voice_emo(
        {"name": "mix", "emo": {"emo_vector": "0.5", "emo_alpha": 0.8}}, **kwargs
    )

    assert out["ok"] is True
    assert out["name"] == "mix"
    assert out["saved_at"] == "2026-12-11 12:00"
    assert out["emo"]["emo_vector"] == [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert archive["mix"]["emo"] == out["emo"]
    assert archive["mix"]["saved_at"] == out["saved_at"]
    assert invalidations == [1]
    assert logs == [
        (f"语音存档 mix: emo={out['emo']['emo_vector']} alpha=0.8", "indextts")
    ]


def test_service_set_voice_emo_error_texts(tmp_path):
    kwargs, mix, _ = _service_emo_kwargs(tmp_path)
    assert voice_meta_service.set_voice_emo({}, **kwargs) == {
        "ok": False,
        "msg": "先在音色下拉里选一个音色，情感参数是跟着音色存的",
    }

    kwargs["voice_file"] = lambda ref: None
    assert voice_meta_service.set_voice_emo({"name": "missing"}, **kwargs) == {
        "ok": False,
        "msg": "音色池里没有「missing」",
    }

    kwargs, _mix, _ = _service_emo_kwargs(tmp_path)
    outside = tmp_path / "original.wav"
    outside.write_bytes(b"fake")
    kwargs["voice_file"] = lambda ref: str(outside)
    out = voice_meta_service.set_voice_emo({"name": "original"}, **kwargs)
    assert out["ok"] is False
    assert "只有混合音色能存情感存档" in out["msg"]


def test_service_set_voice_emo_keeps_existing_keys(tmp_path):
    kwargs, mix, archive = _service_emo_kwargs(
        tmp_path, store={"mix": {"note": "keep-me"}}
    )
    out = voice_meta_service.set_voice_emo({"name": str(mix)}, **kwargs)
    assert out["ok"] is True
    assert archive["mix"]["note"] == "keep-me"
    assert "emo" in archive["mix"]
