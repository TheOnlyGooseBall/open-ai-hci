"""The offline ``builtin`` provider (mocked llama_cpp / downloads), cursor-crop context and vision payloads."""
from __future__ import annotations

import io
import json
import sys
import threading
import types
from pathlib import Path

import pytest

from open_ai_hci import HCIConfig, HCIEngine, LLMConfig, LLMRouter, MouseConfig
from open_ai_hci._llm_models import (
    GGUFUnavailableError,
    cached_model_path,
    ensure_gguf,
    llm_cache_dir,
    resolve_model_spec,
)
from open_ai_hci._optional import is_available
from open_ai_hci.config import BUILTIN_MODELS
from open_ai_hci.processors.ai.llm_router import (
    AnthropicProvider,
    BuiltinProvider,
    GeminiProvider,
    LLMError,
    LLMUnavailable,
    OllamaProvider,
    OpenAICompatibleProvider,
    action_schema,
    build_system_prompt,
    check_connection,
    make_provider,
)
from open_ai_hci.screen_capture import capture_cursor_crop, crop_box
from tests.conftest import make_ctx
from tests.test_llm import FakeHTTP, actions_json, openai_reply

BIG = b"G" * 11_000_000  # bigger than the "implausibly small" guard


# ------------------------------------------------------------------------------ fakes
class FakeLlama:
    """Stands in for ``llama_cpp.Llama``."""

    instances: list[FakeLlama] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls: list[dict] = []
        self.closed = False
        self.reply = actions_json({"action": "hotkey", "keys": ["ctrl", "t"]})
        self.fail_with: Exception | None = None
        self.reject_schema = False
        FakeLlama.instances.append(self)

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with is not None:
            raise self.fail_with
        fmt = kwargs.get("response_format") or {}
        if self.reject_schema and "schema" in fmt:
            raise TypeError("schema not supported")
        return {"choices": [{"message": {"role": "assistant", "content": self.reply}}]}

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_fakes():
    FakeLlama.instances.clear()
    yield


@pytest.fixture
def llama_installed(monkeypatch):
    """Pretend ``llama_cpp`` is importable so make_provider() builds the builtin provider."""
    monkeypatch.setattr("open_ai_hci.processors.ai.llm_router.importlib.util.find_spec", lambda name: object())


@pytest.fixture
def gguf(tmp_path):
    """A 'downloaded' model in a private cache dir."""
    repo, filename, _ = BUILTIN_MODELS["qwen2.5-0.5b"]
    path = tmp_path / "cache" / filename
    path.parent.mkdir(parents=True)
    path.write_bytes(BIG)
    return path


def make_builtin(tmp_path, *, fetch=None, **kw):
    cache = str(tmp_path / "cache")
    return BuiltinProvider(llama_factory=FakeLlama, cache=cache, fetch=fetch or ensure_gguf, **kw)


# ------------------------------------------------------------------------ model files
def test_default_models_are_the_qwen_q4_k_m_ggufs():
    assert BUILTIN_MODELS["qwen2.5-0.5b"][:2] == ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
    assert BUILTIN_MODELS["qwen2.5-1.5b"][:2] == ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
    assert 350 <= BUILTIN_MODELS["qwen2.5-0.5b"][2] <= 450 and 900 <= BUILTIN_MODELS["qwen2.5-1.5b"][2] <= 1000


def test_cache_dir_default_and_override(tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_AI_HCI_HOME", str(tmp_path / "home"))
    assert llm_cache_dir() == tmp_path / "home" / "llm"
    monkeypatch.delenv("OPEN_AI_HCI_HOME")
    assert llm_cache_dir().parts[-3:] == (".cache", "open_ai_hci", "llm")
    assert llm_cache_dir(str(tmp_path / "x")) == tmp_path / "x"


def test_resolve_model_spec(tmp_path):
    assert resolve_model_spec("")[0] == "qwen2.5-0.5b"
    assert resolve_model_spec("QWEN2.5-1.5B")[0] == "qwen2.5-1.5b"
    with pytest.raises(GGUFUnavailableError, match="Unknown built-in model"):
        resolve_model_spec("gpt-5")
    with pytest.raises(GGUFUnavailableError, match="Choose a .gguf"):
        resolve_model_spec("custom")
    with pytest.raises(GGUFUnavailableError, match="Custom model not found"):
        resolve_model_spec("custom", str(tmp_path / "missing.gguf"))
    wrong = tmp_path / "x.bin"
    wrong.write_bytes(b"0")
    with pytest.raises(GGUFUnavailableError):
        resolve_model_spec("custom", str(wrong))
    mine = tmp_path / "mine.gguf"
    mine.write_bytes(b"0" * 2_000_000)
    assert resolve_model_spec("whatever", str(mine)) == ("custom", "", str(mine), 2)


def test_cached_file_is_used_without_any_download(gguf, tmp_path):
    def boom(*a, **k):  # pragma: no cover - must not be called
        raise AssertionError("no network expected")

    assert cached_model_path("qwen2.5-0.5b", "", str(tmp_path / "cache")) == gguf
    assert ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "cache")) == gguf
    assert cached_model_path("qwen2.5-1.5b", "", str(tmp_path / "cache")) is None


def test_custom_gguf_path_is_returned_as_is(tmp_path):
    mine = tmp_path / "mine.gguf"
    mine.write_bytes(b"0" * 100)
    assert ensure_gguf("custom", str(mine)) == mine


def test_auto_download_off_raises_with_manual_instructions(tmp_path):
    with pytest.raises(GGUFUnavailableError) as info:
        ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "empty"), auto_download=False)
    text = str(info.value)
    assert "huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf" in text
    assert "llm.model_path" in text


@pytest.mark.skipif(not is_available("tqdm"), reason="the hub's progress bar needs tqdm")
def test_download_through_huggingface_hub_reports_progress(tmp_path, monkeypatch, caplog):
    calls = []

    def hf_hub_download(repo_id, filename, local_dir, tqdm_class=None):
        calls.append((repo_id, filename, local_dir))
        bar = tqdm_class(total=100, disable=True)
        for _ in range(10):
            bar.update(10)
        out = Path(local_dir) / filename
        out.write_bytes(BIG)
        return str(out)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    seen = []
    with caplog.at_level("INFO", logger="open_ai_hci"):
        path = ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "dl"), progress=lambda d, t: seen.append((d, t)))
    assert path == tmp_path / "dl" / "qwen2.5-0.5b-instruct-q4_k_m.gguf" and path.stat().st_size == len(BIG)
    assert calls == [("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf", str(tmp_path / "dl"))]
    assert seen[0] == (10, 100) and seen[-1] == (100, 100)
    assert "Downloading the built-in LLM qwen2.5-0.5b (about 400 MB" in caplog.text and "100%" in caplog.text
    assert ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "dl")) == path  # second call: cached, hub not touched


def test_older_huggingface_hub_without_tqdm_class(tmp_path, monkeypatch):
    def hf_hub_download(repo_id, filename, local_dir):
        out = Path(local_dir) / filename
        out.write_bytes(BIG)
        return str(out)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    assert ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "old")).is_file()


def test_hub_file_in_another_folder_is_moved_into_the_cache(tmp_path, monkeypatch):
    def hf_hub_download(repo_id, filename, local_dir, tqdm_class=None):
        elsewhere = tmp_path / "hubcache"
        elsewhere.mkdir(exist_ok=True)
        out = elsewhere / filename
        out.write_bytes(BIG)
        return str(out)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    path = ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "dest"))
    assert path.parent == tmp_path / "dest" and path.is_file()


class FakeResponse(io.BytesIO):
    def __init__(self, data, length=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if length is None else length)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_urllib_fallback_when_huggingface_hub_is_missing(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # makes `import huggingface_hub` fail
    urls = []

    def fake_urlopen(url, timeout):
        urls.append(url)
        return FakeResponse(BIG)

    monkeypatch.setattr("open_ai_hci._llm_models.urllib.request.urlopen", fake_urlopen)
    seen = []
    path = ensure_gguf("qwen2.5-1.5b", cache=str(tmp_path / "u"), progress=lambda d, t: seen.append((d, t)))
    assert urls == ["https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"]
    assert path.stat().st_size == len(BIG) and seen[-1] == (len(BIG), len(BIG))
    assert not list((tmp_path / "u").glob("*.part"))


def test_failed_download_gives_manual_instructions_and_leaves_no_partial_file(tmp_path, monkeypatch):
    import urllib.error

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    def offline(url, timeout):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr("open_ai_hci._llm_models.urllib.request.urlopen", offline)
    with pytest.raises(GGUFUnavailableError) as info:
        ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "f"))
    assert "no route to host" in str(info.value) and "Download https://huggingface.co" in str(info.value)
    assert not list((tmp_path / "f").glob("*"))


def test_implausibly_small_download_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr("open_ai_hci._llm_models.urllib.request.urlopen", lambda url, timeout: FakeResponse(b"<html>nope</html>"))
    with pytest.raises(GGUFUnavailableError, match="implausibly small"):
        ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "s"))


def test_hub_errors_are_wrapped(tmp_path, monkeypatch):
    def hf_hub_download(**kw):
        raise OSError("disk full")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=hf_hub_download))
    with pytest.raises(GGUFUnavailableError, match="disk full"):
        ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "e"))


# --------------------------------------------------------------------------- provider
def test_builtin_loads_lazily_and_generates_constrained_json(tmp_path, gguf):
    cfg = LLMConfig(provider="builtin", n_ctx=1024)
    prov = make_provider(cfg, builtin={"llama_factory": FakeLlama, "cache": str(tmp_path / "cache")})
    assert isinstance(prov, BuiltinProvider) and not prov.loaded and prov.is_downloaded()
    assert FakeLlama.instances == []  # nothing loaded by constructing the provider
    out = prov.chat("SYS", "USER")
    llama = FakeLlama.instances[0]
    assert prov.loaded and json.loads(out)["actions"][0]["keys"] == ["ctrl", "t"]
    assert llama.kwargs["model_path"] == str(gguf) and llama.kwargs["n_ctx"] == 1024 and llama.kwargs["verbose"] is False
    assert 1 <= llama.kwargs["n_threads"] <= 8
    call = llama.calls[0]
    assert call["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    fmt = call["response_format"]
    assert fmt["type"] == "json_object" and fmt["schema"]["required"] == ["actions"]
    assert call["temperature"] == 0.0 and call["max_tokens"] == 256
    prov.chat("a", "b")
    assert len(FakeLlama.instances) == 1  # loaded once


def test_n_threads_zero_means_auto_and_explicit_values_win(tmp_path, monkeypatch):
    monkeypatch.setattr("open_ai_hci.processors.ai.llm_router.os.cpu_count", lambda: 16)
    assert make_builtin(tmp_path).n_threads == 8
    monkeypatch.setattr("open_ai_hci.processors.ai.llm_router.os.cpu_count", lambda: 1)
    assert make_builtin(tmp_path).n_threads == 1
    monkeypatch.setattr("open_ai_hci.processors.ai.llm_router.os.cpu_count", lambda: None)
    assert make_builtin(tmp_path).n_threads == 1
    assert make_builtin(tmp_path, n_threads=3).n_threads == 3


def test_schema_follows_allowed_actions_and_max_actions():
    schema = action_schema(LLMConfig(allowed_actions=["click", "scroll"], max_actions=2))
    items = schema["properties"]["actions"]
    assert items["maxItems"] == 2
    assert items["items"]["properties"]["action"]["enum"] == ["click", "scroll", "none"]


def test_plain_json_mode_when_the_schema_is_rejected(tmp_path, gguf):
    prov = make_builtin(tmp_path, schema=action_schema(LLMConfig()))
    prov.ensure_ready()
    FakeLlama.instances[0].reject_schema = True
    assert "actions" in prov.chat("s", "u")
    calls = FakeLlama.instances[0].calls
    assert "schema" in calls[0]["response_format"] and calls[1]["response_format"] == {"type": "json_object"}


def test_json_mode_off_sends_no_response_format(tmp_path, gguf):
    prov = make_builtin(tmp_path)
    prov.chat("s", "u", json_mode=False)
    assert "response_format" not in FakeLlama.instances[0].calls[0]


def test_generation_errors_become_llm_errors(tmp_path, gguf):
    prov = make_builtin(tmp_path)
    prov.ensure_ready()
    FakeLlama.instances[0].fail_with = ValueError("Requested tokens (2000) exceed context window of 1024")
    with pytest.raises(LLMError, match="generation failed.*exceed context window"):
        prov.chat("s", "u")


def test_load_failure_is_an_llm_error(tmp_path, gguf):
    def broken(**kw):
        raise RuntimeError("bad magic")

    prov = BuiltinProvider(llama_factory=broken, cache=str(tmp_path / "cache"))
    with pytest.raises(LLMError, match="could not load .*bad magic"):
        prov.ensure_ready()


def test_missing_model_is_unavailable_not_a_crash(tmp_path):
    prov = BuiltinProvider(llama_factory=FakeLlama, cache=str(tmp_path / "none"), fetch=lambda *a, **k: (_ for _ in ()).throw(GGUFUnavailableError("offline")))
    with pytest.raises(LLMUnavailable, match="offline"):
        prov.chat("s", "u")


def test_ping_requires_a_downloaded_model_and_runs_a_token(tmp_path, gguf):
    empty = BuiltinProvider(llama_factory=FakeLlama, cache=str(tmp_path / "nothing"))
    with pytest.raises(LLMError, match="Download / Load Model"):
        empty.ping()
    prov = make_builtin(tmp_path)
    assert "no server needed" in prov.ping()
    assert FakeLlama.instances[0].calls[-1]["max_tokens"] == 1
    FakeLlama.instances[0].fail_with = RuntimeError("boom")
    with pytest.raises(LLMError, match="test generation failed"):
        prov.ping()


def test_close_frees_the_model(tmp_path, gguf):
    prov = make_builtin(tmp_path)
    prov.ensure_ready()
    llama = FakeLlama.instances[0]
    prov.close()
    assert llama.closed and not prov.loaded
    prov.close()  # idempotent


def test_generation_and_loading_are_serialised(tmp_path, gguf):
    prov = make_builtin(tmp_path)
    inside, overlap = [], []
    real_ready = prov.ensure_ready

    class Slow(FakeLlama):
        def create_chat_completion(self, **kw):
            inside.append(1)
            if len(inside) > 1:
                overlap.append(True)
            threading.Event().wait(0.05)
            inside.pop()
            return super().create_chat_completion(**kw)

    prov._factory = Slow
    real_ready()
    threads = [threading.Thread(target=prov.chat, args=("s", "u")) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not overlap


def test_builtin_does_not_take_images(tmp_path, gguf):
    prov = make_builtin(tmp_path)
    assert prov.supports_image is False
    prov.chat("s", "u", image=b"jpeg")  # silently ignored
    assert "images" not in json.dumps(FakeLlama.instances[0].calls[0]["messages"])


# ----------------------------------------------------------------------------- factory
def test_make_provider_without_llama_cpp_explains_the_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    monkeypatch.setattr("open_ai_hci.processors.ai.llm_router.importlib.util.find_spec", lambda name: None)
    with pytest.raises(LLMUnavailable) as info:
        make_provider(LLMConfig(provider="builtin"))
    assert 'pip install "open-ai-hci[local-llm]"' in str(info.value)
    res = check_connection(LLMConfig(provider="builtin"))
    assert not res.ok and "local-llm" in res.message


def test_make_provider_uses_config_values(monkeypatch, tmp_path):
    monkeypatch.setattr("open_ai_hci.processors.ai.llm_router.importlib.util.find_spec", lambda name: object())
    mine = tmp_path / "m.gguf"
    mine.write_bytes(b"0" * 5)
    prov = make_provider(LLMConfig(provider="builtin", model_path=str(mine), n_ctx=2048, n_threads=2, temperature=0.2, max_tokens=64))
    assert (prov.model, prov.model_path, prov.n_ctx, prov.n_threads, prov.temperature, prov.max_tokens) == ("custom", str(mine), 2048, 2, 0.2, 64)
    assert make_provider(LLMConfig(provider="builtin", model="qwen2.5-1.5b")).model == "qwen2.5-1.5b"


def test_builtin_needs_no_key_and_no_url():
    cfg = LLMConfig(provider="builtin", api_key="", base_url="")
    HCIConfig(llm=cfg).validate()
    assert HCIConfig().llm.provider == "builtin"  # the default since v0.3.0


# ------------------------------------------------------------------------------ router
def build_engine(provider, cfg=None, **router_kw):
    config = HCIConfig(mouse=MouseConfig(enabled=False))
    config.screen.width, config.screen.height = 1920, 1080
    config.llm = cfg or LLMConfig(provider="builtin", enabled=True)
    router = LLMRouter(provider=provider, **router_kw) if provider is not None else LLMRouter(**router_kw)
    engine = HCIEngine(config, sensors=[], processors=[router], actions=[], raise_errors=True)
    engine.setup()
    return engine, router


def wait_for(cond, timeout=5.0):
    import time

    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def pump(engine, router):
    assert router.wait_idle(5)
    engine.process_frame(make_ctx().frame)


def test_router_warms_the_model_on_its_worker_thread_and_reports_status(tmp_path, gguf):
    prov = make_builtin(tmp_path)
    engine, router = build_engine(prov)
    events = []
    engine.on("llm_status", events.append)
    assert wait_for(lambda: prov.loaded)  # loaded by the worker, not by setup()
    engine.process_frame(make_ctx().frame)
    assert [e.state for e in events][-1] == "ready" and "loaded in" in events[-1].message
    engine.close()


def test_router_reports_download_progress(tmp_path):
    gate = threading.Event()

    def fetch(model, model_path, cache=None, progress=None):
        for done in (10, 50, 100):
            progress(done, 100)
        gate.wait(2)
        p = tmp_path / "m.gguf"
        p.write_bytes(BIG)
        return p

    prov = BuiltinProvider(llama_factory=FakeLlama, cache=str(tmp_path / "nothing"), fetch=fetch)
    engine, router = build_engine(prov)
    events = []
    engine.on("llm_status", events.append)
    assert wait_for(lambda: "100%" in router.status)
    gate.set()
    assert wait_for(lambda: prov.loaded)
    engine.process_frame(make_ctx().frame)
    states = [e.state for e in events]
    assert states[0] == "downloading" and states[-1] == "ready"
    assert any("100%" in e.message for e in events)
    assert any(e.progress == 0.5 for e in events)
    engine.close()


def test_warmup_failure_is_a_status_not_a_crash(tmp_path):
    def fetch(*a, **k):
        raise GGUFUnavailableError("no internet")

    prov = BuiltinProvider(llama_factory=FakeLlama, cache=str(tmp_path / "none"), fetch=fetch)
    engine, router = build_engine(prov)
    events = []
    engine.on("llm_status", events.append)
    assert wait_for(lambda: router.status.startswith("no internet") or "no internet" in router.status)
    engine.process_frame(make_ctx().frame)
    assert events[-1].state == "error"
    engine.close()


def router_built_engine(tmp_path, **cfg_kw):
    """An engine whose router builds (and therefore owns) the builtin provider, with llama_cpp mocked."""
    config = HCIConfig(mouse=MouseConfig(enabled=False))
    config.llm = LLMConfig(provider="builtin", enabled=True, **cfg_kw)
    router = LLMRouter(builtin={"llama_factory": FakeLlama, "cache": str(tmp_path / "cache")})
    engine = HCIEngine(config, sensors=[], processors=[router], actions=[], raise_errors=True)
    engine.setup()
    return engine, router, config


def test_end_to_end_offline_command_to_intent(tmp_path, gguf, llama_installed):
    engine, router, _ = router_built_engine(tmp_path)
    intents = []
    engine.on("intent", intents.append)
    assert wait_for(lambda: router.provider is not None and router.provider.loaded)
    FakeLlama.instances[0].reply = actions_json({"action": "hotkey", "keys": ["ctrl", "t"]})
    router.submit("open this in a new tab")
    pump(engine, router)
    assert [(i.intent, i.args, i.origin) for i in intents] == [("hotkey", {"keys": ["ctrl", "t"]}, "llm")]
    engine.close()
    assert FakeLlama.instances[0].closed  # closing the engine frees the model


def test_unchanged_builtin_config_keeps_the_loaded_model(tmp_path, gguf, llama_installed):
    engine, router, config = router_built_engine(tmp_path)
    assert wait_for(lambda: router.provider is not None and router.provider.loaded)
    first = router.provider
    config.llm.temperature = 0.3
    router.reconfigure()
    assert router.provider is first and first.loaded and first.temperature == 0.3
    config.llm.model = "qwen2.5-1.5b"  # a different model: rebuilt, the old one is freed
    router.reconfigure()
    assert router.provider is not first and not first.loaded
    engine.close()


# ---------------------------------------------------------------- cursor crop + vision
class RecordingProvider(OpenAICompatibleProvider):
    supports_image = True

    def __init__(self):
        super().__init__("http://x/v1", "vlm", http=FakeHTTP(openai_reply(actions_json({"action": "click"}))))


def crop_engine(provider, **cfg_kw):
    cfg = LLMConfig(provider="lmstudio", enabled=True, **cfg_kw)
    grabbed = []

    def capture(x, y, size, screen):
        grabbed.append((x, y, size, screen, threading.current_thread().name))
        return b"\xff\xd8JPEG"

    engine, router = build_engine(provider, cfg, capture=capture)
    return engine, router, grabbed


def feed_cursor(engine, x=300, y=200):
    from open_ai_hci.types import CursorState

    ctx = make_ctx()
    ctx.cursor = CursorState(x, y, x, y)
    router = engine.get(LLMRouter)
    router.process(ctx)  # snapshot the live context like a frame would


def test_crop_is_off_by_default_and_never_captured():
    prov = RecordingProvider()
    engine, router, grabbed = crop_engine(prov)
    feed_cursor(engine)
    router.submit("click this")
    pump(engine, router)
    assert grabbed == [] and "image_url" not in json.dumps(prov._http.requests[0]["json"])
    engine.close()


def test_crop_is_captured_on_the_background_thread_and_attached():
    prov = RecordingProvider()
    engine, router, grabbed = crop_engine(prov, include_cursor_crop=True, cursor_crop_size=256)
    feed_cursor(engine, 300, 200)
    router.submit("click this")
    pump(engine, router)
    assert grabbed == [(300, 200, 256, (1920, 1080), "open-ai-hci-llm")]
    body = prov._http.requests[0]["json"]
    content = body["messages"][1]["content"]
    assert content[0]["type"] == "text" and content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "image of the screen region around the pointer" in body["messages"][0]["content"]
    engine.close()


def test_no_cursor_means_no_crop():
    prov = RecordingProvider()
    engine, router, grabbed = crop_engine(prov, include_cursor_crop=True)
    router.submit("click this")  # no frame processed yet: the pointer position is unknown
    pump(engine, router)
    assert grabbed == [] and isinstance(prov._http.requests[0]["json"]["messages"][1]["content"], str)
    engine.close()


def test_failed_capture_falls_back_to_text_only():
    prov = RecordingProvider()
    cfg = LLMConfig(provider="lmstudio", enabled=True, include_cursor_crop=True)
    engine, router = build_engine(prov, cfg, capture=lambda *a: None)
    feed_cursor(engine)
    router.submit("click this")
    pump(engine, router)
    assert isinstance(prov._http.requests[0]["json"]["messages"][1]["content"], str)
    engine.close()


def test_text_only_provider_gets_no_image_and_a_single_warning(tmp_path, gguf, caplog):
    prov = make_builtin(tmp_path)
    cfg = LLMConfig(provider="builtin", enabled=True, include_cursor_crop=True)
    grabbed = []
    engine, router = build_engine(prov, cfg, capture=lambda *a: grabbed.append(a) or b"x")
    assert wait_for(lambda: prov.loaded)
    feed_cursor(engine)
    with caplog.at_level("WARNING", logger="open_ai_hci"):
        for _ in range(2):
            router.submit("click")
            pump(engine, router)
    assert grabbed == [] and caplog.text.count("cannot take images") == 1
    engine.close()


def test_background_objects_reach_the_prompt_context():
    from open_ai_hci.types import DetectedObject

    prov = RecordingProvider()
    engine, router, _ = crop_engine(prov)
    ctx = make_ctx()
    ctx.objects = [DetectedObject("cup", 0.81, (10, 10, 40, 40)), DetectedObject("laptop", 0.66, (0, 0, 9, 9))]
    router.process(ctx)
    router.submit("what is behind me")
    pump(engine, router)
    user = prov._http.requests[0]["json"]["messages"][1]["content"]
    assert '"objects": ["cup (81%)", "laptop (66%)"]' in user
    assert "objects" in prov._http.requests[0]["json"]["messages"][0]["content"]
    engine.close()


def test_provider_image_payloads():
    jpeg = b"\xff\xd8abc"
    b64 = "/9hhYmM="
    h = FakeHTTP(openai_reply("{}"))
    OpenAICompatibleProvider("http://x/v1", "m", http=h).chat("s", "u", image=jpeg)
    assert h.requests[0]["json"]["messages"][1]["content"] == [
        {"type": "text", "text": "u"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ]
    h = FakeHTTP((200, {"message": {"content": "{}"}}))
    OllamaProvider("http://localhost:11434", "llava", http=h).chat("s", "u", image=jpeg)
    assert h.requests[0]["url"].endswith("/api/chat") and h.requests[0]["json"]["messages"][1]["images"] == [b64]
    h = FakeHTTP((200, {"content": [{"type": "text", "text": "{}"}]}))
    AnthropicProvider("https://api.anthropic.com", "claude", "k", http=h).chat("s", "u", image=jpeg)
    assert h.requests[0]["json"]["messages"][0]["content"][0] == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}
    h = FakeHTTP((200, {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}))
    GeminiProvider("https://g/v1beta", "gemini-2.5-flash", "k", http=h).chat("s", "u", image=jpeg)
    assert h.requests[0]["json"]["contents"][0]["parts"][0] == {"inline_data": {"mime_type": "image/jpeg", "data": b64}}
    for cls in (OpenAICompatibleProvider, OllamaProvider, AnthropicProvider, GeminiProvider):
        assert cls.supports_image


def test_requests_without_an_image_are_unchanged():
    h = FakeHTTP(openai_reply("{}"))
    OpenAICompatibleProvider("http://x/v1", "m", http=h).chat("s", "u")
    assert h.requests[0]["json"]["messages"][1] == {"role": "user", "content": "u"}


def test_prompt_mentions_image_only_when_attached():
    assert "attached" not in build_system_prompt(LLMConfig())
    assert "attached" in build_system_prompt(LLMConfig(), has_image=True)


# ------------------------------------------------------------------------ screen capture
class FakeImage:
    def __init__(self, size):
        self.size = size
        self.saved = None
        self.thumb = None

    def convert(self, mode):
        assert mode == "RGB"
        return self

    def thumbnail(self, size):
        self.thumb = size

    def save(self, out, format, quality, optimize):
        self.saved = (format, quality, optimize)
        out.write(b"\xff\xd8fake-jpeg")


@pytest.mark.parametrize(
    "x,y,expected",
    [(960, 540, (704, 284, 1216, 796)), (10, 10, (0, 0, 512, 512)), (1915, 1075, (1408, 568, 1920, 1080))],
)
def test_crop_box_is_centred_and_kept_on_screen(x, y, expected):
    assert crop_box(x, y, 512, (1920, 1080)) == expected


def test_crop_box_on_a_tiny_screen():
    assert crop_box(100, 100, 512, (300, 200)) == (0, 0, 300, 200)


def test_capture_cursor_crop_compresses_to_jpeg():
    seen = []
    img = FakeImage((512, 512))

    def grab(box):
        seen.append(box)
        return img

    out = capture_cursor_crop(960, 540, 512, (1920, 1080), grab=grab)
    assert out == b"\xff\xd8fake-jpeg" and seen == [(704, 284, 1216, 796)]
    assert img.saved == ("JPEG", 70, True) and img.thumb is None


def test_capture_downscales_large_grabs_and_survives_failures():
    img = FakeImage((1024, 1024))
    capture_cursor_crop(500, 500, 512, (1920, 1080), grab=lambda box: img)
    assert img.thumb == (512, 512)

    def broken(box):
        raise OSError("no display")

    assert capture_cursor_crop(1, 1, 512, (1920, 1080), grab=broken) is None


def test_capture_without_pillow_returns_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.ImageGrab", None)
    assert capture_cursor_crop(10, 10) is None


def test_the_suite_cannot_reach_the_internet(tmp_path):
    """Guard for the guard: a router built with the default (downloading) provider must fail fast, not download."""
    import urllib.error
    import urllib.request

    with pytest.raises(urllib.error.URLError, match="disabled in the test suite"):
        urllib.request.urlopen("https://huggingface.co/x", timeout=5)  # noqa: S310
    with pytest.raises(GGUFUnavailableError):
        ensure_gguf("qwen2.5-0.5b", cache=str(tmp_path / "empty"))  # the real download path, now refused immediately
