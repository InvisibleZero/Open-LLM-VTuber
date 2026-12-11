# -*- coding: utf-8 -*-
"""panel 音色混音 / 试听清理 / 混合音色迁移特征测试。

先用旧 panel 入口跑通并记录基线，再迁移到
console/services/voice_blend_service.py；panel 只留同名薄包装后，同一批
用例必须逐条给出同样结果，证明：
- _ffmpeg_exe 优先取 FFMPEG_DIR\\ffmpeg.exe，缺失时回落 "ffmpeg"；
- _preview_cleanup 只扫 .wav，按 mtime 留最近 keep 个，超过 hours 小时的删除，
  目录读不了 / 单文件删不掉都静默；
- wav_duration_bytes 用 wave 读帧数 / 采样率，坏数据回 None；
- blend_voices 的入参校验、1~15 秒裁剪、15.5 秒上限、单段 4 秒 / 多段 5 秒
  门槛、错误文案不变；
- blend_voices 的 ffmpeg 参数（-t / -ac 1 / -ar 24000 / CLEAN_AF 在前、
  afade 在后）、临时目录、list.txt、preview / blend 命名、返回字典、
  日志文案与 finally 清理不变；
- _blend_dir_migrate 只搬一次 blend_*、目标存在跳过、失败记日志、
  写 _blend_migrated 标记并失效 _VOICE_CACHE；
- panel 仍是 FFMPEG_DIR / INDEX_PREVIEW / INDEX_BLEND / INDEX_VOICES /
  AI_ROOT / CLEAN_AF / BASE_ENV / voice_file / wav_duration / time / log /
  _VOICE_CACHE / subprocess 的替换点。

所有读写落在 tmp_path；ffmpeg 由假 subprocess 代替，绝不执行真实进程；
wav_duration 用假实现；不读真实音频、不启动服务、不联网。
"""

import io
import os
import subprocess
import sys
import types
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel  # noqa: E402


class FakeClock:
    """只实现本域用到的 time / strftime。"""

    def __init__(self, now=1000.0):
        self.now = now

    def time(self):
        return self.now

    def strftime(self, fmt, ts=None):
        return "120000" if fmt == "%H%M%S" else "2026-12-11 12:00"


@pytest.fixture
def env(tmp_path, monkeypatch):
    """把音色目录、临时目录、ffmpeg 与环境全部指到 tmp_path。"""
    root = tmp_path
    voices = root / "voices"
    blend = voices / "blend"
    preview = voices / "_preview"
    blend.mkdir(parents=True)
    preview.mkdir()
    ztemp = root / "z_Temp"
    ztemp.mkdir()
    audio = root / "audio"
    audio.mkdir()
    ffdir = root / "ffmpeg"
    ffdir.mkdir()

    (audio / "a.wav").write_bytes(b"a")
    (audio / "b.wav").write_bytes(b"b")

    monkeypatch.setattr(panel, "INDEX_VOICES", str(voices))
    monkeypatch.setattr(panel, "INDEX_BLEND", str(blend))
    monkeypatch.setattr(panel, "INDEX_PREVIEW", str(preview))
    monkeypatch.setattr(panel, "AI_ROOT", str(root))
    monkeypatch.setattr(panel, "FFMPEG_DIR", str(ffdir))
    monkeypatch.setattr(panel, "CLEAN_AF", "CLEAN")
    monkeypatch.setattr(panel, "BASE_ENV", {"FAKE": "1"})
    monkeypatch.setattr(panel, "_VOICE_CACHE", {"sig": "old", "items": []})
    monkeypatch.setattr(panel, "time", FakeClock())

    paths = {"a": str(audio / "a.wav"), "b": str(audio / "b.wav")}
    monkeypatch.setattr(panel, "voice_file", lambda key: paths.get(key))

    durations = {"p0.wav": 6.0, "p1.wav": 3.0, "out": 9.0}
    monkeypatch.setattr(
        panel, "wav_duration",
        lambda path: durations.get(os.path.basename(path), durations["out"]))

    logs = []
    monkeypatch.setattr(
        panel, "log",
        lambda text, tag="panel": logs.append((tag, text)) or text)

    runs = []
    state = {"fail_at": None, "stderr": "", "list_content": None}

    def fake_run(cmd, **kwargs):
        runs.append((cmd, kwargs))
        if state["fail_at"] is not None and len(runs) == state["fail_at"]:
            return subprocess.CompletedProcess(cmd, 1, "", state["stderr"])
        if "concat" in cmd:
            state["list_content"] = Path(cmd[9]).read_text(encoding="utf-8")
        out = cmd[-1]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"RIFF")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(panel, "subprocess", types.SimpleNamespace(run=fake_run))

    return {
        "root": root, "voices": voices, "blend": blend, "preview": preview,
        "ztemp": ztemp, "ffdir": ffdir, "audio": audio, "logs": logs,
        "runs": runs, "state": state, "durations": durations,
    }


def _items(*pairs):
    return [{"key": k, "name": n, "seconds": s} for k, n, s in pairs]


# ---------------------------------------------------------------- _ffmpeg_exe

def test_ffmpeg_exe_prefers_bundled_binary(env):
    exe = env["ffdir"] / "ffmpeg.exe"
    exe.write_bytes(b"x")
    assert panel._ffmpeg_exe() == str(exe)


def test_ffmpeg_exe_falls_back_to_path(env):
    assert panel._ffmpeg_exe() == "ffmpeg"


# ---------------------------------------------------------------- _preview_cleanup

def test_preview_cleanup_keeps_newest_and_drops_expired(env):
    preview = env["preview"]
    new = preview / "new.wav"
    expired = preview / "expired.wav"
    extra = preview / "extra.wav"
    note = preview / "note.txt"
    for p in (new, expired, extra, note):
        p.write_bytes(b"x")
    os.utime(new, (990, 990))
    os.utime(extra, (980, 980))
    os.utime(expired, (1000 - 7 * 3600, 1000 - 7 * 3600))

    panel._preview_cleanup(keep=1, hours=6)

    assert new.exists()
    assert not expired.exists()
    assert not extra.exists()
    assert note.exists()


def test_preview_cleanup_keeps_recent_within_limit(env):
    preview = env["preview"]
    a = preview / "a.wav"
    b = preview / "b.wav"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    os.utime(a, (995, 995))
    os.utime(b, (990, 990))

    panel._preview_cleanup(keep=8, hours=6)

    assert a.exists() and b.exists()


def test_preview_cleanup_missing_dir_is_silent(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "INDEX_PREVIEW", str(tmp_path / "nope"))
    panel._preview_cleanup()


# ---------------------------------------------------------------- wav_duration_bytes

def test_wav_duration_bytes_reads_frames():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 80)
    assert panel.wav_duration_bytes(buf.getvalue()) == 0.01


@pytest.mark.parametrize("raw", [b"", b"not a wav", b"RIFF"])
def test_wav_duration_bytes_bad_data_returns_none(raw):
    assert panel.wav_duration_bytes(raw) is None


# ---------------------------------------------------------------- blend_voices 校验

@pytest.mark.parametrize("items", [None, [], "a.wav", ({"key": "a"},)])
def test_blend_voices_rejects_empty_or_non_list(env, items):
    with pytest.raises(ValueError, match="至少选一个音色"):
        panel.blend_voices(items)


def test_blend_voices_rejects_unknown_voice(env):
    with pytest.raises(ValueError, match="音色不存在：zzz"):
        panel.blend_voices(_items(("zzz", "无", 6)))


def test_blend_voices_rejects_total_over_limit(env):
    with pytest.raises(ValueError, match=r"总时长 16\.0s 超过 15s"):
        panel.blend_voices(_items(("a", "甲", 15), ("b", "乙", 1)))


def test_blend_voices_single_too_short(env):
    with pytest.raises(ValueError, match=r"总时长 1\.0s 太短，建议 4~15 秒"):
        panel.blend_voices(_items(("a", "甲", 1)))


def test_blend_voices_multi_too_short(env):
    with pytest.raises(ValueError, match="总时长太短，建议 8~15 秒"):
        panel.blend_voices(_items(("a", "甲", 1), ("b", "乙", 2)))


def test_blend_voices_clamps_seconds_to_at_least_one(env):
    with pytest.raises(ValueError, match=r"总时长 1\.0s 太短"):
        panel.blend_voices(_items(("a", "甲", 0.2)))


def test_blend_voices_invalid_seconds_defaults_to_six(env):
    res = panel.blend_voices(
        [{"key": "a", "name": "甲", "seconds": "oops"}])
    assert res["ok"] is True
    assert env["runs"][0][0][7] == "6.000"


# ---------------------------------------------------------------- blend_voices 成功

def test_blend_voices_preview_builds_temp_chain_and_cleans_up(env):
    stale = env["preview"] / "stale.wav"
    stale.write_bytes(b"x")
    os.utime(stale, (1000 - 10 * 3600, 1000 - 10 * 3600))
    env["durations"]["out"] = 9.0

    res = panel.blend_voices(_items(("a", "甲", 6), ("b", "乙", 3)), preview=True)

    assert res["ok"] is True
    assert res["name"] == "preview_甲_乙_120000"
    assert res["preview"] is True
    assert res["key"] == os.path.abspath(res["path"])
    assert Path(res["path"]).parent == env["preview"]
    assert res["duration"] == 9.0
    assert res["parts"] == [
        {"name": "甲", "seconds": 6.0}, {"name": "乙", "seconds": 3.0}]
    assert res["msg"] == (
        "临时组合已拼好（9.0s），没进音色池；确认好用再点「生成混合音色」")
    assert not stale.exists()

    assert len(env["runs"]) == 3
    first, second, concat = (r[0] for r in env["runs"])
    assert first[:4] == ["ffmpeg", "-y", "-v", "error"]
    assert first[4:6] == ["-i", str(env["audio"] / "a.wav")]
    assert first[6:8] == ["-t", "6.000"]
    assert first[8:12] == ["-ac", "1", "-ar", "24000"]
    assert first[12] == "-af"
    assert first[13] == (
        "CLEAN,afade=t=in:st=0:d=0.050,"
        "afade=t=out:st=5.950:d=0.050")
    assert first[14:16] == ["-c:a", "pcm_s16le"]
    assert second[6:8] == ["-t", "3.000"]
    assert second[13] == (
        "CLEAN,afade=t=in:st=0:d=0.050,"
        "afade=t=out:st=2.950:d=0.050")
    assert concat[0] == "ffmpeg"
    assert concat[1:9] == ["-y", "-v", "error", "-f", "concat",
                           "-safe", "0", "-i"]
    listfile = concat[9]
    assert Path(listfile).parent.parent == env["ztemp"]
    assert concat[10:] == ["-c", "copy", res["path"]]
    assert all(r[1] == {"capture_output": True, "text": True,
                        "errors": "replace", "env": {"FAKE": "1"}}
               for r in env["runs"])

    content = env["state"]["list_content"]
    lines = content.splitlines()
    listed = [Path(x[len("file '"):-1]) for x in lines]
    assert [p.name for p in listed] == ["p0.wav", "p1.wav"]
    assert all(p.parent == Path(listfile).parent for p in listed)
    assert "\\" not in content

    assert env["logs"][-1] == (
        "indextts",
        "临时试听 混合音色 preview_甲_乙_120000.wav  9.00s  "
        "甲:6.0s + 乙:3.0s")
    assert list(env["ztemp"].iterdir()) == []


def test_blend_voices_formal_single_goes_to_blend_dir(env):
    env["durations"]["out"] = 4.2

    res = panel.blend_voices(_items(("a", "甲", 6)), preview=False)

    assert res["name"] == "blend_甲_120000"
    assert res["preview"] is False
    assert Path(res["path"]).parent == env["blend"]
    assert res["duration"] == 4.2
    assert res["msg"] == "已生成单段音色 blend_甲_120000.wav（4.2s）"
    assert env["logs"][-1] == (
        "indextts", "单段音色 blend_甲_120000.wav  4.20s  甲:6.0s")


# ---------------------------------------------------------------- blend_voices 失败

def test_blend_voices_transcode_failure_raises_and_cleans(env):
    env["state"]["fail_at"] = 1
    env["state"]["stderr"] = "boom"
    with pytest.raises(RuntimeError, match=r"转码失败（a\.wav）：boom"):
        panel.blend_voices(_items(("a", "甲", 6)))
    assert list(env["ztemp"].iterdir()) == []


def test_blend_voices_invalid_audio_raises(env):
    env["durations"]["p0.wav"] = 0.0
    with pytest.raises(RuntimeError, match="a.wav 读不出有效音频"):
        panel.blend_voices(_items(("a", "甲", 6)))
    assert list(env["ztemp"].iterdir()) == []


def test_blend_voices_concat_failure_raises_and_cleans(env):
    env["state"]["fail_at"] = 2
    env["state"]["stderr"] = "bad concat"
    with pytest.raises(RuntimeError, match="拼接失败：bad concat"):
        panel.blend_voices(_items(("a", "甲", 6)))
    assert list(env["ztemp"].iterdir()) == []


# ---------------------------------------------------------------- _blend_dir_migrate

def test_blend_dir_migrate_moves_once_and_marks(env):
    voices, blend = env["voices"], env["blend"]
    (voices / "blend_x.wav").write_bytes(b"x")
    (voices / "blend_y.wav").write_bytes(b"y")
    (voices / "blend_exists.wav").write_bytes(b"root")
    (blend / "blend_exists.wav").write_bytes(b"dest")
    (voices / "normal.wav").write_bytes(b"n")
    (voices / "notes.txt").write_text("t")

    panel._blend_dir_migrate()

    assert (blend / "blend_x.wav").read_bytes() == b"x"
    assert (blend / "blend_y.wav").read_bytes() == b"y"
    assert not (voices / "blend_x.wav").exists()
    assert not (voices / "blend_y.wav").exists()
    assert (voices / "blend_exists.wav").read_bytes() == b"root"
    assert (blend / "blend_exists.wav").read_bytes() == b"dest"
    assert (voices / "normal.wav").exists()
    mark = voices / "_blend_migrated"
    assert mark.read_text(encoding="utf-8") == "2026-12-11 12:00\n"
    assert panel._VOICE_CACHE["sig"] is None
    assert env["logs"][-1] == ("indextts", "混合音色搬进 voices\\blend\\：2 个")


def test_blend_dir_migrate_skips_when_mark_exists(env):
    voices, blend = env["voices"], env["blend"]
    (voices / "blend_x.wav").write_bytes(b"x")
    (voices / "_blend_migrated").write_text("done", encoding="utf-8")
    panel._VOICE_CACHE["sig"] = "keep"

    panel._blend_dir_migrate()

    assert (voices / "blend_x.wav").exists()
    assert not (blend / "blend_x.wav").exists()
    assert panel._VOICE_CACHE["sig"] == "keep"
    assert env["logs"] == []


def test_blend_dir_migrate_logs_oserror_and_continues(env, monkeypatch):
    voices, blend = env["voices"], env["blend"]
    (voices / "blend_bad.wav").write_bytes(b"bad")
    (voices / "blend_good.wav").write_bytes(b"good")
    real_replace = os.replace

    def replace(src, dst):
        if src.endswith("blend_bad.wav"):
            raise OSError("locked")
        return real_replace(src, dst)

    monkeypatch.setattr(panel.os, "replace", replace)

    panel._blend_dir_migrate()

    assert (voices / "blend_bad.wav").exists()
    assert (blend / "blend_good.wav").exists()
    assert ("indextts", "混合音色迁移失败 blend_bad.wav: locked") in env["logs"]
    assert (voices / "_blend_migrated").exists()
    assert env["logs"][-1] == ("indextts", "混合音色搬进 voices\\blend\\：1 个")


# ---------------------------------------------------------------- 服务层契约

SRC = ROOT / "src"


def _svc():
    """延迟导入服务，保证迁移前也能先跑 panel 基线用例。"""
    from open_llm_vtuber.console.services import voice_blend_service
    return voice_blend_service


def test_service_imports_without_panel_or_panel_events():
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import open_llm_vtuber.console.services.voice_blend_service as s\n"
        "assert 'panel' not in sys.modules, 'service 反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, 'service 反向导入了 panel_events'\n"
        "assert callable(s.ffmpeg_exe)\n"
        "assert callable(s.preview_cleanup)\n"
        "assert callable(s.blend_voices)\n"
        "assert callable(s.blend_dir_migrate)\n"
        "assert callable(s.wav_duration_bytes)\n"
    ) % str(SRC)
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                   check=True, capture_output=True, text=True)


def test_service_ffmpeg_exe_uses_injected_os(tmp_path):
    svc = _svc()
    exe = tmp_path / "ffmpeg.exe"
    fake_os = types.SimpleNamespace(path=types.SimpleNamespace(
        join=os.path.join, exists=lambda p: str(p) == str(exe)))
    assert svc.ffmpeg_exe(ffmpeg_dir=str(tmp_path), os_module=fake_os) == str(exe)
    assert svc.ffmpeg_exe(ffmpeg_dir=str(tmp_path), os_module=os) == "ffmpeg"


def test_service_preview_cleanup_uses_injected_dir(tmp_path):
    svc = _svc()
    preview = tmp_path / "preview"
    preview.mkdir()
    hot = preview / "hot.wav"
    cold = preview / "cold.wav"
    hot.write_bytes(b"x")
    cold.write_bytes(b"x")
    os.utime(hot, (995, 995))
    os.utime(cold, (1000 - 8 * 3600, 1000 - 8 * 3600))
    svc.preview_cleanup(preview_dir=str(preview), keep=8, hours=6,
                        time_module=FakeClock())
    assert hot.exists()
    assert not cold.exists()


def test_service_wav_duration_bytes_uses_injected_wave():
    svc = _svc()

    class FakeWaveFile:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def getnframes(self):
            return 16000

        def getframerate(self):
            return 8000

    class FakeWave:
        @staticmethod
        def open(f, mode):
            return FakeWaveFile()

    class BadWave:
        @staticmethod
        def open(f, mode):
            raise ValueError("bad")

    assert svc.wav_duration_bytes(b"raw", wave_module=FakeWave) == 2.0
    assert svc.wav_duration_bytes(b"raw", wave_module=BadWave) is None


def test_service_blend_voices_injects_all_boundaries(tmp_path):
    import tempfile

    svc = _svc()
    root = tmp_path / "ai"
    ztemp = root / "z_Temp"
    ztemp.mkdir(parents=True)
    preview = tmp_path / "preview"
    blend = tmp_path / "blend"
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.wav").write_bytes(b"a")

    calls, logs, state = [], [], {"list": None}

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if "concat" in cmd:
            state["list"] = Path(cmd[9]).read_text(encoding="utf-8")
        Path(cmd[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(cmd[-1]).write_bytes(b"x")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def mkdtemp(*, prefix, dir):
        assert prefix == "blend_"
        assert dir == str(ztemp)
        return tempfile.mkdtemp(prefix=prefix, dir=dir)

    def wav_duration(path):
        return 6.0 if os.path.basename(path) == "p0.wav" else 9.0

    res = svc.blend_voices(
        [{"key": "a", "name": "甲", "seconds": 6}], preview=True,
        voice_file=lambda key: str(src / "a.wav") if key == "a" else None,
        ffmpeg_exe=lambda: "ffmpegX", wav_duration=wav_duration,
        log=lambda text, tag="panel": logs.append((tag, text)) or text,
        clean_af="CLEAN", env={"E": "1"}, temp_root=str(root),
        preview_dir=str(preview), blend_dir=str(blend), run=run,
        mkdtemp=mkdtemp, time_module=FakeClock())

    assert res["ok"] is True
    assert res["name"] == "preview_甲_120000"
    assert res["preview"] is True
    assert res["duration"] == 9.0
    assert res["msg"].startswith("临时组合已拼好（9.0s）")
    assert Path(res["path"]).parent == preview
    assert calls[0][0][0] == "ffmpegX"
    assert calls[0][0][13].startswith("CLEAN,afade=t=in")
    assert calls[1][0][0] == "ffmpegX"
    assert calls[1][0][10:] == ["-c", "copy", res["path"]]
    assert calls[0][1]["env"] == {"E": "1"}
    assert state["list"].count("\n") == 1
    assert logs[-1] == ("indextts", "临时试听 单段音色 preview_甲_120000.wav  9.00s  甲:6.0s")
    assert list(ztemp.iterdir()) == []


def test_service_blend_dir_migrate_uses_injected_callbacks(tmp_path):
    svc = _svc()
    voices = tmp_path / "voices"
    blend = tmp_path / "blend"
    voices.mkdir()
    (voices / "blend_x.wav").write_bytes(b"x")
    (voices / "other.wav").write_bytes(b"o")
    logs, cache = [], {"sig": "old"}

    svc.blend_dir_migrate(
        voices_dir=str(voices), blend_dir=str(blend),
        dir_audio=lambda d: ["blend_x.wav", "other.wav"],
        voice_cache=cache, log=lambda text, tag="panel": logs.append((tag, text)),
        time_module=FakeClock())

    assert (blend / "blend_x.wav").exists()
    assert not (voices / "blend_x.wav").exists()
    assert (voices / "other.wav").exists()
    assert (voices / "_blend_migrated").read_text(encoding="utf-8") == \
        "2026-12-11 12:00\n"
    assert cache["sig"] is None
    assert logs[-1] == ("indextts", "混合音色搬进 voices\\blend\\：1 个")
