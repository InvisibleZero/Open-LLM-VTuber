# -*- coding: utf-8 -*-
"""panel 音色文件层（扫描 / 上传 / 删除 / speaker 解析）特征测试。

先对旧 panel 入口跑通并记录基线，再迁移到
console/services/voice_file_service.py；panel 只留同名薄包装后，同一批用例
必须逐条给出同样结果，证明：
- _dir_audio 只收本层音频、按名排序、目录缺失回空；
- _pack_files 递归扫描、跳过隐藏目录 / _trash / 隐藏文件、60 秒缓存与 force；
- _pack_meta 按 rel 建索引、缺文件 / 坏 JSON 回空、按 mtime 缓存；
- list_voices 的三种来源（voices / blend / pack）、元数据合并、去重、缓存与
  _VOICE_CACHE 失效；
- save_voice 的扩展名白名单、路径遍历剥离、非法字符清洗、重名递增、
  base64 / data URL、60MB 上限与成功返回；
- delete_voice 的不存在 / 素材库 / 线上音色拒绝、文件删除、存档清理与日志；
- voice_file 的绝对路径、key / name / file 命中、blend 目录兜底与拒绝越界；
- panel 仍是 INDEX_VOICES / INDEX_BLEND / INDEX_PACKS / INDEX_SCAN / INDEX_META
  / VOICE_STORE / _VOICE_CACHE / _PACK_CACHE / _SCAN_CACHE / time / os /
  wav_duration / voice_meta / voice_store / save_voice_store / log 的替换点；
- 服务不反向 import panel / panel_events，依赖全部由调用方注入。

所有读写落在 tmp_path；音频时长、时钟、日志、base64 解码全部假实现；
不读真实音色目录、不跑 ffmpeg、不联网、不启动任何服务或实播。
"""

import base64
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


class FakeClock:
    """只实现音色文件层用到的三项：time / localtime / strftime。"""

    def __init__(self, now=1000.0):
        self.now = now

    def time(self):
        return self.now

    def localtime(self, ts):
        return ts

    def strftime(self, fmt, ts=None):
        return "MTIME" if fmt == "%m-%d %H:%M" else fmt


@pytest.fixture
def env(tmp_path, monkeypatch):
    """把三处音色目录、元数据、存档路径与三份缓存全部指到 tmp_path。"""
    root = tmp_path
    voices = root / "voices"
    blend = voices / "blend"
    packs = root / "packs"
    voices.mkdir()
    blend.mkdir()
    packs.mkdir()
    meta = voices / "_meta.json"
    store = voices / "_voice_store.json"
    scan = packs / "_scan.json"

    monkeypatch.setattr(panel, "INDEX_VOICES", str(voices))
    monkeypatch.setattr(panel, "INDEX_BLEND", str(blend))
    monkeypatch.setattr(panel, "INDEX_PACKS", str(packs))
    monkeypatch.setattr(panel, "INDEX_SCAN", str(scan))
    monkeypatch.setattr(panel, "INDEX_META", str(meta))
    monkeypatch.setattr(panel, "VOICE_STORE", str(store))
    monkeypatch.setattr(panel, "_VOICE_CACHE", {"sig": None, "items": []})
    monkeypatch.setattr(panel, "_PACK_CACHE", {"t": 0.0, "items": []})
    monkeypatch.setattr(panel, "_SCAN_CACHE", {"mtime": None, "items": {}})
    monkeypatch.setattr(panel, "wav_duration", lambda path: 2.5)
    monkeypatch.setattr(panel, "time", FakeClock())

    logs = []
    monkeypatch.setattr(
        panel, "log",
        lambda text, tag="panel": logs.append((tag, text)) or text)

    return {
        "root": root, "voices": voices, "blend": blend, "packs": packs,
        "meta": meta, "store": store, "scan": scan, "logs": logs,
    }


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _files(directory):
    """目录里的文件名（排除 blend 等子目录），用来断言上传产物。"""
    return sorted(p.name for p in Path(directory).iterdir() if p.is_file())


def _conf(monkeypatch, online=""):
    monkeypatch.setattr(panel, "load_conf", lambda: {})
    monkeypatch.setattr(panel, "get_path", lambda conf, path, d=None: online)
    monkeypatch.setattr(panel, "CONF_FIELDS", {"index.speaker": "S"})


# ---------------------------------------------------------------- _dir_audio

def test_dir_audio_lists_sorted_audio_files_only(env):
    v = env["voices"]
    (v / "b.WAV").write_bytes(b"x")
    (v / "a.mp3").write_bytes(b"x")
    (v / "note.txt").write_text("x")
    (v / "sub").mkdir()
    assert panel._dir_audio(str(v)) == ["a.mp3", "b.WAV"]


def test_dir_audio_missing_dir_returns_empty(env):
    assert panel._dir_audio(str(env["root"] / "nope")) == []


# ---------------------------------------------------------------- _pack_files

def test_pack_files_missing_dir_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "INDEX_PACKS", str(tmp_path / "nope"))
    monkeypatch.setattr(panel, "_PACK_CACHE", {"t": 0.0, "items": ["stale"]})
    assert panel._pack_files() == []


def test_pack_files_walks_recursively_and_skips_noise(env):
    p = env["packs"]
    (p / "a.wav").write_bytes(b"x")
    sub = p / "pk1"
    sub.mkdir()
    (sub / "b.mp3").write_bytes(b"x")
    hidden_dir = p / ".hidden"
    hidden_dir.mkdir()
    (hidden_dir / "c.wav").write_bytes(b"x")
    trash = p / "_trash"
    trash.mkdir()
    (trash / "d.wav").write_bytes(b"x")
    (p / "e.txt").write_text("x")
    (p / ".f.wav").write_bytes(b"x")

    out = panel._pack_files()
    rel = sorted(os.path.relpath(x, str(p)).replace("\\", "/") for x in out)
    assert rel == ["a.wav", "pk1/b.mp3"]


def test_pack_files_cache_ttl_and_force(env, monkeypatch):
    p = env["packs"]
    (p / "a.wav").write_bytes(b"x")
    clock = panel.time
    walks = []
    real_walk = os.walk

    def fake_walk(path):
        walks.append(path)
        return real_walk(path)

    monkeypatch.setattr(panel.os, "walk", fake_walk)

    first = panel._pack_files()
    assert len(walks) == 1
    assert panel._pack_files() is first
    assert len(walks) == 1, "60 秒内应直接吃缓存"

    clock.now += 61
    assert panel._pack_files() == first
    assert len(walks) == 2, "过期后应重扫"

    assert panel._pack_files(force=True) == first
    assert len(walks) == 3, "force 应绕过缓存"


# ---------------------------------------------------------------- _pack_meta

def test_pack_meta_missing_and_broken_json(env):
    assert panel._pack_meta() == {}
    env["scan"].write_text("{bad", encoding="utf-8")
    assert panel._pack_meta() == {}


def test_pack_meta_indexes_by_rel_and_skips_rows_without_rel(env):
    env["scan"].write_text(json.dumps({"items": [
        {"rel": "a.wav", "f0": 100},
        {"f0": 1},
        {"rel": "", "f0": 2},
    ]}), encoding="utf-8")
    assert panel._pack_meta() == {"a.wav": {"rel": "a.wav", "f0": 100}}


def test_pack_meta_caches_until_mtime_changes(env, monkeypatch):
    scan = env["scan"]
    scan.write_text(json.dumps({"items": [{"rel": "a"}]}), encoding="utf-8")
    mtime = [111.0]
    monkeypatch.setattr(panel.os.path, "getmtime", lambda path: mtime[0])

    assert panel._pack_meta() == {"a": {"rel": "a"}}
    scan.write_text(json.dumps({"items": [{"rel": "b"}]}), encoding="utf-8")
    assert panel._pack_meta() == {"a": {"rel": "a"}}, "mtime 未变应吃缓存"

    mtime[0] = 222.0
    assert panel._pack_meta() == {"b": {"rel": "b"}}, "mtime 变了应重读"


# ---------------------------------------------------------------- list_voices

def test_list_voices_empty_dirs(env):
    assert panel.list_voices() == []


def test_list_voices_voices_root_entry_shape(env):
    f = env["voices"] / "hello.wav"
    f.write_bytes(b"12345")

    out = panel.list_voices(force=True)

    assert len(out) == 1
    assert out[0] == {
        "key": "hello",
        "name": "hello",
        "path": str(f),
        "source": "voices",
        "file": "hello.wav",
        "size": 5,
        "mtime": "MTIME",
        "duration": 2.5,
        "group": "本地 · 手动上传",
        "rel": "",
        "f0": None,
        "sex": "?",
        "blend": False,
        "bulk": False,
        "deletable": True,
        "emo": None,
        "emo_saved_at": None,
    }


def test_list_voices_merges_bulk_meta(env):
    v = env["voices"]
    (v / "old.wav").write_bytes(b"x")
    env["meta"].write_text(json.dumps({
        "old": {"rel": "B/old.wav", "group": "G/1", "f0": 120,
                "sex": "F", "bulk": True, "dur": 9.9},
    }), encoding="utf-8")

    out = panel.list_voices(force=True)

    assert len(out) == 1
    item = out[0]
    assert item["rel"] == "B/old.wav"
    assert item["group"] == "本地 · 导入版 / G / 1"
    assert item["f0"] == 120
    assert item["sex"] == "F"
    assert item["bulk"] is True
    assert item["duration"] == 2.5, "wav 仍按实际时长，不用元数据 dur"
    assert item["emo"] is None


def test_list_voices_blend_entry_reads_store(env):
    f = env["blend"] / "mix_a.wav"
    f.write_bytes(b"xy")
    env["store"].write_text(json.dumps({
        "mix_a": {"emo": {"emo_alpha": 0.5}, "saved_at": "2026-12-11 10:00"},
    }), encoding="utf-8")

    out = panel.list_voices(force=True)

    assert len(out) == 1
    item = out[0]
    assert item["key"] == os.path.abspath(str(f))
    assert item["name"] == "mix_a"
    assert item["source"] == "blend"
    assert item["group"] == "混合音色"
    assert item["blend"] is True
    assert item["deletable"] is True
    assert item["emo"] == {"emo_alpha": 0.5}
    assert item["emo_saved_at"] == "2026-12-11 10:00"


def test_list_voices_pack_entry_shape(env):
    pkg = env["packs"] / "PKG" / "B"
    pkg.mkdir(parents=True)
    f = pkg / "v.mp3"
    f.write_bytes(b"abc")

    out = panel.list_voices(force=True)

    assert len(out) == 1
    item = out[0]
    assert item["key"] == os.path.abspath(str(f))
    assert item["name"] == "v"
    assert item["source"] == "pack"
    assert item["file"] == "v.mp3"
    assert item["size"] == 3
    assert item["mtime"] == ""
    assert item["duration"] is None
    assert item["group"] == "素材库 / B"
    assert item["rel"] == "B/v.mp3"
    assert item["deletable"] is False
    assert item["emo"] is None


def test_list_voices_hides_pack_file_covered_by_bulk_meta(env):
    (env["voices"] / "old.wav").write_bytes(b"x")
    env["meta"].write_text(json.dumps({
        "old": {"rel": "B/old.wav", "group": "G", "bulk": True},
    }), encoding="utf-8")
    pkg = env["packs"] / "PKG" / "B"
    pkg.mkdir(parents=True)
    (pkg / "old.wav").write_bytes(b"x")

    out = panel.list_voices(force=True)

    assert len(out) == 1, "素材库里的同一份 rel 不应再列一次"
    assert out[0]["source"] == "voices"


def test_list_voices_cache_until_force_or_new_sig(env, monkeypatch):
    (env["voices"] / "a.wav").write_bytes(b"x")
    calls = []

    def counting_meta():
        calls.append(1)
        return {}

    monkeypatch.setattr(panel, "voice_meta", counting_meta)

    first = panel.list_voices()
    assert len(calls) == 1
    assert panel.list_voices() is first
    assert len(calls) == 1, "签名未变应直接吃 _VOICE_CACHE"

    panel.list_voices(force=True)
    assert len(calls) == 2

    (env["voices"] / "b.wav").write_bytes(b"x")
    panel.list_voices()
    assert len(calls) == 3, "目录内容变了应重建"


# ---------------------------------------------------------------- save_voice

def test_save_voice_writes_file_and_logs(env):
    out = panel.save_voice("My Voice.wav", _b64(b"abc"))

    dst = env["voices"] / "My Voice.wav"
    assert dst.read_bytes() == b"abc"
    assert out == {"ok": True, "msg": "已保存 My Voice.wav", "name": "My Voice"}
    assert env["logs"][-1][0] == "indextts"
    assert "新增音色 My Voice.wav" in env["logs"][-1][1]


def test_save_voice_accepts_data_url_prefix(env):
    panel.save_voice("a.wav", "data:audio/wav;base64," + _b64(b"zz"))
    assert (env["voices"] / "a.wav").read_bytes() == b"zz"


@pytest.mark.parametrize("filename", ["a.txt", "noext"])
def test_save_voice_rejects_unsupported_type(env, filename):
    with pytest.raises(ValueError) as exc:
        panel.save_voice(filename, _b64(b"x"))
    assert "不支持的格式" in str(exc.value)
    assert _files(env["voices"]) == []


def test_save_voice_strips_path_traversal(env):
    out = panel.save_voice("../../outside.wav", _b64(b"x"))

    assert out["name"] == "outside"
    assert (env["voices"] / "outside.wav").exists()
    assert not (env["root"].parent / "outside.wav").exists()
    assert _files(env["voices"]) == ["outside.wav"]


def test_save_voice_sanitizes_illegal_characters(env):
    panel.save_voice("a:b*c?.wav", _b64(b"x"))
    # Windows 的 basename 把 "a:" 当盘符剥掉，剩余 "*c?" 洗成 "_"，这是旧行为
    assert _files(env["voices"]) == ["b_c_.wav"]


def test_save_voice_dedupes_existing_name(env):
    (env["voices"] / "dup.wav").write_bytes(b"old")

    first = panel.save_voice("dup.wav", _b64(b"new"))
    second = panel.save_voice("dup.wav", _b64(b"more"))

    assert first["name"] == "dup_1"
    assert second["name"] == "dup_2"
    assert (env["voices"] / "dup_1.wav").read_bytes() == b"new"
    assert (env["voices"] / "dup_2.wav").read_bytes() == b"more"


def test_save_voice_rejects_oversize_without_writing(env, monkeypatch):
    class Big:
        def __len__(self):
            return 60 * 1024 * 1024 + 1

    monkeypatch.setattr(panel.base64, "b64decode", lambda data: Big())
    with pytest.raises(ValueError) as exc:
        panel.save_voice("big.wav", "x")

    assert str(exc.value) == "文件太大了（>60MB）"
    assert _files(env["voices"]) == []


def test_save_voice_creates_voices_dir(tmp_path, monkeypatch):
    voices = tmp_path / "new" / "voices"
    monkeypatch.setattr(panel, "INDEX_VOICES", str(voices))
    monkeypatch.setattr(panel, "log", lambda text, tag="panel": text)

    assert panel.save_voice("a.wav", _b64(b"x"))["ok"] is True
    assert (voices / "a.wav").read_bytes() == b"x"


# ---------------------------------------------------------------- delete_voice

def test_delete_voice_unknown_ref(env, monkeypatch):
    _conf(monkeypatch)
    with pytest.raises(ValueError) as exc:
        panel.delete_voice("nope")
    assert str(exc.value) == "音色不存在：nope"


def test_delete_voice_rejects_pack_source(env, monkeypatch):
    pkg = env["packs"] / "PKG"
    pkg.mkdir()
    f = pkg / "v.wav"
    f.write_bytes(b"x")
    _conf(monkeypatch)

    with pytest.raises(ValueError) as exc:
        panel.delete_voice(os.path.abspath(str(f)))

    assert "素材库里的文件不能从面板删" in str(exc.value)
    assert f.exists()


@pytest.mark.parametrize("online", ["live", "C:/voices/live.wav"])
def test_delete_voice_rejects_online_voice(env, monkeypatch, online):
    f = env["voices"] / "live.wav"
    f.write_bytes(b"x")
    _conf(monkeypatch, online=online)

    with pytest.raises(ValueError) as exc:
        panel.delete_voice("live")

    assert "线上正在用的音色" in str(exc.value)
    assert f.exists()


def test_delete_voice_removes_file_archive_and_invalidates_cache(env, monkeypatch):
    f = env["blend"] / "mix_a.wav"
    f.write_bytes(b"x")
    env["store"].write_text(json.dumps({
        "mix_a": {"emo": {"a": 1}},
        "keep": {"emo": {"a": 2}},
    }), encoding="utf-8")
    _conf(monkeypatch)

    out = panel.delete_voice("mix_a")

    assert out == {"ok": True, "msg": "已删除 mix_a.wav"}
    assert not f.exists()
    saved = json.loads(env["store"].read_text(encoding="utf-8"))
    assert "mix_a" not in saved
    assert "keep" in saved
    assert panel._VOICE_CACHE["sig"] is None
    assert env["logs"][-1] == ("indextts", "删除音色 mix_a.wav")


def test_delete_voice_without_archive_entry_skips_write(env, monkeypatch):
    f = env["blend"] / "solo.wav"
    f.write_bytes(b"x")
    written = []
    monkeypatch.setattr(panel, "save_voice_store", written.append)
    _conf(monkeypatch)

    assert panel.delete_voice("solo")["ok"] is True
    assert written == [], "存档里没有这个 stem 就不该写回"
    assert not f.exists()


def test_delete_voice_matches_absolute_key(env, monkeypatch):
    f = env["blend"] / "k.wav"
    f.write_bytes(b"x")
    _conf(monkeypatch)

    assert panel.delete_voice(os.path.abspath(str(f)))["ok"] is True
    assert not f.exists()


# ---------------------------------------------------------------- voice_file

@pytest.mark.parametrize("ref", ["", None])
def test_voice_file_empty_returns_none(env, ref):
    assert panel.voice_file(ref) is None


def test_voice_file_absolute_existing_and_missing(env):
    f = env["voices"] / "abs.wav"
    f.write_bytes(b"x")

    assert panel.voice_file(str(f)) == str(f)
    assert panel.voice_file(str(env["voices"] / "no.wav")) is None


def test_voice_file_resolves_key_and_file(env):
    f = env["voices"] / "hello.wav"
    f.write_bytes(b"x")

    assert panel.voice_file("hello") == str(f)
    assert panel.voice_file("hello.wav") == str(f)


def test_voice_file_falls_back_to_blend_stem(env, monkeypatch):
    f = env["blend"] / "blend_y.wav"
    f.write_bytes(b"x")
    monkeypatch.setattr(panel, "list_voices", lambda: [])

    assert panel.voice_file("blend_y") == os.path.abspath(str(f))
    assert panel.voice_file("blend_y.wav") == os.path.abspath(str(f))


def test_voice_file_does_not_escape_blend_dir(env, monkeypatch):
    (env["root"] / "secret.wav").write_bytes(b"x")
    monkeypatch.setattr(panel, "list_voices", lambda: [])

    assert panel.voice_file("../secret.wav") is None


def test_voice_file_falls_back_to_name_match(env, monkeypatch):
    monkeypatch.setattr(panel, "list_voices", lambda: [
        {"key": "K", "name": "zz", "file": "zz.mp3", "path": "P"},
    ])

    assert panel.voice_file("zz.wav") == "P"


# ---------------------------------------------------------------- 语音服务独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _svc():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import voice_file_service
    return voice_file_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.voice_file_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert s.MAX_UPLOAD_BYTES == 60 * 1024 * 1024\n"
        "assert s.PACK_CACHE_TTL == 60\n"
        "assert callable(s.list_voices)\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_dir_audio_uses_injected_os():
    svc = _svc()
    fake_os = types.SimpleNamespace(
        listdir=lambda d: ["b.txt", "a.wav", "sub"],
        path=types.SimpleNamespace(
            isfile=lambda p: os.path.basename(p) != "sub",
            join=os.path.join,
        ),
    )
    assert svc.dir_audio("D", audio_ext=(".wav",), os_module=fake_os) == ["a.wav"]


def test_service_pack_files_cache_and_force(tmp_path):
    svc = _svc()
    packs = tmp_path / "packs"
    packs.mkdir()
    (packs / "a.wav").write_bytes(b"x")
    clock = FakeClock()
    cache = {"t": 0.0, "items": []}

    first = svc.pack_files(packs_dir=str(packs), audio_ext=(".wav",),
                           cache=cache, time_module=clock)
    assert first == [str(packs / "a.wav")]
    assert svc.pack_files(packs_dir=str(packs), audio_ext=(".wav",),
                          cache=cache, time_module=clock) is first

    clock.now += 61
    assert svc.pack_files(packs_dir=str(packs), audio_ext=(".wav",),
                          cache=cache, time_module=clock) == first
    assert svc.pack_files(True, packs_dir=str(packs), audio_ext=(".wav",),
                          cache=cache, time_module=clock) == first
    assert svc.pack_files(packs_dir=str(tmp_path / "nope"),
                          audio_ext=(".wav",), cache=cache,
                          time_module=clock) == []


def test_service_pack_meta_broken_and_cached(tmp_path):
    svc = _svc()
    scan = tmp_path / "_scan.json"
    cache = {"mtime": None, "items": {}}
    mtime = [1.0]

    assert svc.pack_meta(scan_path=str(scan), cache=cache) == {}

    scan.write_text(json.dumps({"items": [{"rel": "a"}]}), encoding="utf-8")
    assert svc.pack_meta(scan_path=str(scan), cache=cache,
                         getmtime=lambda p: mtime[0]) == {"a": {"rel": "a"}}

    scan.write_text("{bad", encoding="utf-8")
    assert svc.pack_meta(scan_path=str(scan), cache=cache,
                         getmtime=lambda p: mtime[0]) == {"a": {"rel": "a"}}

    mtime[0] = 2.0
    assert svc.pack_meta(scan_path=str(scan), cache=cache,
                         getmtime=lambda p: mtime[0]) == {}


def test_service_list_voices_empty_with_injected_deps(tmp_path):
    svc = _svc()
    out = svc.list_voices(
        False,
        voices_dir=str(tmp_path / "v"), blend_dir=str(tmp_path / "b"),
        packs_dir=str(tmp_path / "p"), audio_ext=(".wav",),
        voice_cache={"sig": None, "items": []},
        pack_files=lambda force: [],
        pack_meta=lambda: {},
        voice_meta=lambda: {},
        voice_store=lambda: {},
        wav_duration=lambda path: None,
    )
    assert out == []


def test_service_save_voice_type_size_and_success(tmp_path):
    svc = _svc()
    voices = tmp_path / "voices"
    logs = []

    with pytest.raises(ValueError):
        svc.save_voice("a.txt", _b64(b"x"), voices_dir=str(voices),
                       audio_ext=(".wav",), log=lambda *a: None)
    assert voices.is_dir(), "旧行为先建目录再校验扩展名"
    assert _files(voices) == []

    class Big:
        def __len__(self):
            return 60 * 1024 * 1024 + 1

    with pytest.raises(ValueError) as exc:
        svc.save_voice("big.wav", "x", voices_dir=str(voices),
                       audio_ext=(".wav",), log=lambda *a: None,
                       b64decode=lambda data: Big())
    assert str(exc.value) == "文件太大了（>60MB）"

    out = svc.save_voice("ok.wav", _b64(b"abc"), voices_dir=str(voices),
                         audio_ext=(".wav",),
                         log=lambda text, tag="panel": logs.append((tag, text)))
    assert out["ok"] is True
    assert (voices / "ok.wav").read_bytes() == b"abc"
    assert logs == [("indextts", "新增音色 ok.wav (0 KB)")]


def test_service_delete_voice_rules(tmp_path):
    svc = _svc()

    def kwargs(**over):
        base = dict(
            load_conf=lambda: {}, get_path=lambda c, k, d: "",
            speaker_field="S", list_voices=lambda: [],
            read_store=lambda: {}, write_store=lambda d: None,
            voice_cache={"sig": None}, log=lambda *a: None)
        base.update(over)
        return base

    with pytest.raises(ValueError):
        svc.delete_voice("nope", **kwargs())

    with pytest.raises(ValueError):
        svc.delete_voice("p", **kwargs(list_voices=lambda: [
            {"key": "p", "name": "p", "file": "p.wav",
             "source": "pack", "path": "x"}]))

    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    archive = {"a": {"emo": {}}}
    written = []
    cache = {"sig": "stale"}
    out = svc.delete_voice("a", **kwargs(
        list_voices=lambda: [{"key": "a", "name": "a", "file": "a.wav",
                              "source": "voices", "path": str(f)}],
        read_store=lambda: archive, write_store=written.append,
        voice_cache=cache))

    assert out == {"ok": True, "msg": "已删除 a.wav"}
    assert not f.exists()
    assert "a" not in archive
    assert written == [archive]
    assert cache["sig"] is None


def test_service_voice_file_resolution(tmp_path):
    svc = _svc()
    blend = tmp_path / "blend"
    blend.mkdir()
    mix = blend / "mix.wav"
    mix.write_bytes(b"x")
    absf = tmp_path / "abs.wav"
    absf.write_bytes(b"x")

    def kw(voices):
        return dict(list_voices=lambda: voices, blend_dir=str(blend),
                    audio_ext=(".wav",))

    assert svc.voice_file("", **kw([])) is None
    assert svc.voice_file(str(absf), **kw([])) == str(absf)
    assert svc.voice_file(str(tmp_path / "gone.wav"), **kw([])) is None
    assert svc.voice_file("mix", **kw([])) == os.path.abspath(str(mix))
    assert svc.voice_file("name-x", **kw([
        {"key": "K", "name": "name-x", "file": "f.mp3", "path": "P"},
    ])) == "P"
