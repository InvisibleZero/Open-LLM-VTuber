"""panel HTTP 适配层（无参包装 / 音频二进制 / 打开目录 / 音色池 / 模型重启）特征测试。

先在旧 panel.py 上跑通并记录基线，再把这些函数的业务实现迁到
console/services；panel 只留同名薄包装后，同一批用例必须逐条给出同样结果，
证明：
- _noarg 仍用 functools.wraps 保留名字，调用时忽略 payload；
- _audio_bytes 按扩展名给 audio/wav 或 audio/mpeg，大小写不敏感；
- 打开服务页固定 12393，打开语料目录优先用 status["dir"]、缺失回落 CORPUS_DIR；
- source_open 去掉 kind/lib 两端空白，目录为空时只回 ok:false、不做任何 IO；
- reveal_voice 命中文件走 explorer /select，未命中退回 voices 根目录；
- _pack_cache_reset 原地 update，不换对象；refresh_voice_pool 强制刷新并计数；
- rebuild_active_model 读 state_conf 的 llm.model，restart_ollama 先停后启；
- panel 仍是 webbrowser / os / corpus_status / source_dir / voice_file /
  subprocess / list_voices / _PACK_CACHE / state_conf / rebuild_model /
  stop_ollama / start_ollama 的替换点。

全部目录创建、浏览器、Explorer、子进程、时钟都假实现，临时文件落 tmp_path；
不打开真实窗口、不启动或停止任何服务、不写真实缓存或配置。
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import panel

# ---------------------------------------------------------------- 假对象


class FakePath:
    """只实现适配层用到的 os.path 三项，isfile 按给定集合判定。"""

    def __init__(self, files=()):
        self.files = set(files)

    def isfile(self, p):
        return p in self.files

    @staticmethod
    def normpath(p):
        return p.replace("/", "\\")

    @staticmethod
    def basename(p):
        return p.replace("\\", "/").rsplit("/", 1)[-1]


class FakeOS:
    """记录 makedirs / startfile，不碰真实文件系统。"""

    def __init__(self, files=(), with_startfile=True):
        self.path = FakePath(files)
        self.dirs = []
        self.opened = []
        if with_startfile:
            self.startfile = self.opened.append

    def makedirs(self, d, exist_ok=False):
        self.dirs.append((d, exist_ok))


class FakeBrowser:
    def __init__(self):
        self.calls = []

    def open(self, url):
        self.calls.append(url)


class FakePopen:
    calls = []

    def __init__(self, argv):
        self.calls.append(argv)


# ---------------------------------------------------------------- _noarg


def test_noarg_wraps_without_payload():
    seen = []

    def fn():
        seen.append("called")
        return {"ok": True}

    wrapped = panel._noarg(fn)
    assert wrapped.__name__ == fn.__name__
    assert wrapped() == {"ok": True}
    assert wrapped(None) == {"ok": True}
    assert wrapped({"ignored": True}) == {"ok": True}
    assert seen == ["called", "called", "called"]


# ---------------------------------------------------------------- _audio_bytes


def test_audio_bytes_mime_by_extension(tmp_path):
    wav = tmp_path / "a.WAV"
    wav.write_bytes(b"RIFF")
    mp3 = tmp_path / "b.mp3"
    mp3.write_bytes(b"ID3")
    assert panel._audio_bytes(str(wav)) == (b"RIFF", "audio/wav")
    assert panel._audio_bytes(str(mp3)) == (b"ID3", "audio/mpeg")


# ---------------------------------------------------------------- 打开页面 / 目录


def test_open_server_page_uses_fixed_port(monkeypatch):
    browser = FakeBrowser()
    monkeypatch.setattr(panel, "webbrowser", browser)
    assert panel.open_server_page() == {"ok": True, "msg": "已在浏览器打开"}
    assert browser.calls == ["http://localhost:12393"]


def test_open_corpus_dir_prefers_status_dir(monkeypatch):
    fake_os = FakeOS()
    monkeypatch.setattr(panel, "os", fake_os)
    monkeypatch.setattr(panel, "corpus_status", lambda: {"dir": "D:/corpus"})
    assert panel.open_corpus_dir() == {"ok": True, "msg": "已打开 D:/corpus"}
    assert fake_os.dirs == [("D:/corpus", True)]
    assert fake_os.opened == ["D:/corpus"]


def test_open_corpus_dir_falls_back_to_constant(monkeypatch):
    fake_os = FakeOS()
    monkeypatch.setattr(panel, "os", fake_os)
    monkeypatch.setattr(panel, "CORPUS_DIR", "D:/fallback")
    monkeypatch.setattr(panel, "corpus_status", lambda: {"dir": ""})
    assert panel.open_corpus_dir() == {"ok": True, "msg": "已打开 D:/fallback"}
    assert fake_os.dirs == [("D:/fallback", True)]


def test_open_corpus_dir_uses_browser_without_startfile(monkeypatch):
    fake_os = FakeOS(with_startfile=False)
    browser = FakeBrowser()
    monkeypatch.setattr(panel, "os", fake_os)
    monkeypatch.setattr(panel, "webbrowser", browser)
    monkeypatch.setattr(panel, "corpus_status", lambda: {"dir": "D:/corpus"})
    panel.open_corpus_dir()
    assert fake_os.opened == []
    assert browser.calls == ["D:/corpus"]


# ---------------------------------------------------------------- source_open


def test_source_open_strips_kind_and_lib(monkeypatch):
    fake_os = FakeOS()
    seen = []

    def source_dir(kind, lib):
        seen.append((kind, lib))
        return "D:/seeds/demo"

    monkeypatch.setattr(panel, "os", fake_os)
    monkeypatch.setattr(panel, "source_dir", source_dir)
    out = panel.source_open({"kind": " seeds ", "lib": " demo "})
    assert seen == [("seeds", "demo")]
    assert out == {"ok": True, "msg": "已打开 D:/seeds/demo"}
    assert fake_os.dirs == [("D:/seeds/demo", True)]
    assert fake_os.opened == ["D:/seeds/demo"]


def test_source_open_empty_body_and_empty_dir(monkeypatch):
    fake_os = FakeOS()
    seen = []

    def source_dir(kind, lib):
        seen.append((kind, lib))
        return ""

    monkeypatch.setattr(panel, "os", fake_os)
    monkeypatch.setattr(panel, "source_dir", source_dir)
    assert panel.source_open(None) == {"ok": False, "msg": "这个源还没有目录"}
    assert seen == [("", "")]
    assert fake_os.dirs == []
    assert fake_os.opened == []


# ---------------------------------------------------------------- reveal_voice


def test_reveal_voice_selects_hit_file(monkeypatch):
    FakePopen.calls = []
    fake_os = FakeOS(files={"D:/voices/mix.wav"})
    monkeypatch.setattr(panel, "os", fake_os)
    monkeypatch.setattr(panel, "subprocess", SimpleNamespace(Popen=FakePopen))
    monkeypatch.setattr(panel, "voice_file", lambda ref: "D:/voices/mix.wav")
    out = panel.reveal_voice({"name": "mix"})
    assert out == {"ok": True, "msg": "已定位 mix.wav"}
    assert FakePopen.calls == [["explorer", "/select,D:\\voices\\mix.wav"]]
    assert fake_os.dirs == []


def test_reveal_voice_falls_back_to_voices_dir(monkeypatch):
    FakePopen.calls = []
    fake_os = FakeOS(files=set())
    seen = []
    monkeypatch.setattr(panel, "os", fake_os)
    monkeypatch.setattr(panel, "subprocess", SimpleNamespace(Popen=FakePopen))
    monkeypatch.setattr(
        panel, "voice_file", lambda ref: seen.append(ref) or "D:/voices/gone.wav"
    )
    monkeypatch.setattr(panel, "INDEX_VOICES", "D:/voices")
    out = panel.reveal_voice(None)
    assert seen == [""]
    assert out == {"ok": True, "msg": "没选中具体音色，已打开 voices 目录"}
    assert fake_os.dirs == [("D:/voices", True)]
    assert FakePopen.calls == [["explorer", "D:\\voices"]]


# ---------------------------------------------------------------- 音色池缓存


def test_pack_cache_reset_updates_in_place(monkeypatch):
    cache = {"t": 99.0, "items": [1, 2]}
    monkeypatch.setattr(panel, "_PACK_CACHE", cache)
    panel._pack_cache_reset()
    assert panel._PACK_CACHE is cache
    assert cache == {"t": 0.0, "items": []}


def test_refresh_voice_pool_forces_list_and_counts(monkeypatch):
    cache = {"t": 99.0, "items": [1]}
    monkeypatch.setattr(panel, "_PACK_CACHE", cache)
    seen = []

    def list_voices(force=False):
        seen.append(force)
        return [{"source": "pack"}, {"source": "pack"}, {"source": "local"}]

    monkeypatch.setattr(panel, "list_voices", list_voices)
    out = panel.refresh_voice_pool()
    assert seen == [True]
    assert cache == {"t": 0.0, "items": []}
    assert out == {"ok": True, "msg": "音色池已刷新：素材库 2 个 + 本地 1 个"}


# ---------------------------------------------------------------- 模型 / Ollama


def test_rebuild_active_model_reads_online_model(monkeypatch):
    seen = []

    def rebuild(model):
        seen.append(model)
        return {"ok": True, "model": model}

    monkeypatch.setattr(panel, "state_conf", lambda: {"llm.model": "mili-v1"})
    monkeypatch.setattr(panel, "rebuild_model", rebuild)
    assert panel.rebuild_active_model() == {"ok": True, "model": "mili-v1"}
    assert seen == ["mili-v1"]


def test_restart_ollama_stop_then_start(monkeypatch):
    order = []

    def stop():
        order.append("stop")
        return {"ok": True, "msg": "stopped"}

    def start():
        order.append("start")
        return {"ok": True, "msg": "started"}

    monkeypatch.setattr(panel, "stop_ollama", stop)
    monkeypatch.setattr(panel, "start_ollama", start)
    assert panel.restart_ollama() == {"ok": True, "msg": "started"}
    assert order == ["stop", "start"]


# ---------------------------------------------------------------- 服务层独立测试

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from open_llm_vtuber.console.services import runtime_action_service as actions
from open_llm_vtuber.console.services import shell_open_service as shell


def test_services_import_without_panel_or_panel_events():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "from open_llm_vtuber.console.services import shell_open_service as s\n"
        "from open_llm_vtuber.console.services import runtime_action_service as r\n"
        "assert 'panel' not in sys.modules, '服务反向导入了 panel'\n"
        "assert 'panel_events' not in sys.modules, '服务反向导入了 panel_events'\n"
        "assert callable(s.reveal_voice) and callable(r.restart_ollama)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert out.returncode == 0, out.stderr


def test_service_open_server_page_uses_default_12393():
    browser = FakeBrowser()
    assert shell.open_server_page(browser=browser) == {
        "ok": True,
        "msg": "已在浏览器打开",
    }
    assert browser.calls == ["http://localhost:12393"]


def test_service_open_corpus_dir_and_source_open():
    browser = FakeBrowser()
    fake_os = FakeOS()
    assert shell.open_corpus_dir(
        status=dict, fallback_dir="D:/corpus", os_module=fake_os, browser=browser
    ) == {"ok": True, "msg": "已打开 D:/corpus"}
    assert shell.open_source_dir(
        {"kind": " k ", "lib": " l "},
        dir_for=lambda kind, lib: "D:/sources" if (kind, lib) == ("k", "l") else "",
        os_module=fake_os,
        browser=browser,
    ) == {"ok": True, "msg": "已打开 D:/sources"}
    assert fake_os.dirs == [("D:/corpus", True), ("D:/sources", True)]
    assert fake_os.opened == ["D:/corpus", "D:/sources"]


def test_service_open_source_dir_without_dir_does_no_io():
    fake_os = FakeOS()
    assert shell.open_source_dir(
        {}, dir_for=lambda kind, lib: "", os_module=fake_os, browser=FakeBrowser()
    ) == {"ok": False, "msg": "这个源还没有目录"}
    assert fake_os.dirs == []
    assert fake_os.opened == []


def test_service_reveal_voice_hit_and_fallback():
    FakePopen.calls = []
    fake_os = FakeOS(files={"D:/voices/mix.wav"})
    assert shell.reveal_voice(
        {"name": "mix"},
        voice_file=lambda ref: "D:/voices/mix.wav",
        fallback_dir="D:/voices",
        os_module=fake_os,
        popen=FakePopen,
    ) == {"ok": True, "msg": "已定位 mix.wav"}
    assert shell.reveal_voice(
        {"name": "gone"},
        voice_file=lambda ref: "D:/voices/gone.wav",
        fallback_dir="D:/voices",
        os_module=fake_os,
        popen=FakePopen,
    ) == {"ok": True, "msg": "没选中具体音色，已打开 voices 目录"}
    assert FakePopen.calls == [
        ["explorer", "/select,D:\\voices\\mix.wav"],
        ["explorer", "D:\\voices"],
    ]
    assert fake_os.dirs == [("D:/voices", True)]


def test_service_pack_cache_reset_keeps_identity():
    cache = {"t": 9.0, "items": [1]}
    actions.pack_cache_reset(cache)
    assert cache == {"t": 0.0, "items": []}


def test_service_refresh_voice_pool_counts_pack_and_local():
    events = []

    def reset():
        events.append("reset")

    def list_voices(force=False):
        events.append(("list", force))
        return [{"source": "pack"}, {"source": "local"}, {"source": "blend"}]

    assert actions.refresh_voice_pool(reset_cache=reset, list_voices=list_voices) == {
        "ok": True,
        "msg": "音色池已刷新：素材库 1 个 + 本地 2 个",
    }
    assert events == ["reset", ("list", True)]


def test_service_rebuild_and_restart_orchestration():
    assert actions.rebuild_active_model(
        state_conf=lambda: {"llm.model": "mili"},
        rebuild_model=lambda m: {"ok": True, "model": m},
    ) == {"ok": True, "model": "mili"}
    order = []

    def stop():
        order.append("stop")

    def start():
        order.append("start")
        return {"ok": True}

    assert actions.restart_ollama(stop=stop, start=start) == {"ok": True}
    assert order == ["stop", "start"]
