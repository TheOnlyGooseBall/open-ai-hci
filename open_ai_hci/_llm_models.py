"""Locate / download the GGUF model used by the ``builtin`` LLM provider.

Mirrors :mod:`open_ai_hci._models` (the MediaPipe downloader): a one-time download into
``~/.cache/open_ai_hci/llm/`` (override with ``OPEN_AI_HCI_HOME``), progress written to the log,
and everything runs 100 % offline afterwards.

``huggingface-hub`` (installed by ``pip install "open-ai-hci[local-llm]"``) does the download when it
is importable; otherwise a plain :mod:`urllib` download of the same ``resolve/main`` URL is used.
"""
from __future__ import annotations

import logging
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import BUILTIN_MODELS

__all__ = ["GGUFUnavailableError", "llm_cache_dir", "resolve_model_spec", "cached_model_path", "ensure_gguf", "ProgressFn"]

logger = logging.getLogger("open_ai_hci")

#: ``progress(downloaded_bytes, total_bytes_or_0)``
ProgressFn = Callable[[int, int], None]

_MIN_BYTES = 10_000_000  # a real GGUF is hundreds of MB; anything smaller is an error page
_HF = "https://huggingface.co"


class GGUFUnavailableError(RuntimeError):
    """The model file is missing and could not be downloaded."""


def llm_cache_dir(override: str | None = None) -> Path:
    """Directory where downloaded GGUF models live (``~/.cache/open_ai_hci/llm``)."""
    if override:
        return Path(override).expanduser()
    home = os.environ.get("OPEN_AI_HCI_HOME")
    base = Path(home).expanduser() if home else Path.home() / ".cache" / "open_ai_hci"
    return base / "llm"


def resolve_model_spec(model: str, model_path: str = "") -> tuple[str, str, str, int]:
    """Decide what to load.

    Returns ``(key, repo_id, filename, approx_mb)``. For a local file ``repo_id`` is empty and ``filename`` is the path.

    Raises:
        GGUFUnavailableError: unknown model key, or a custom path that is not an existing ``.gguf`` file.
    """
    key = (model or "").strip().lower()
    if model_path.strip():
        path = Path(model_path.strip()).expanduser()
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise GGUFUnavailableError(f"Custom model not found (it must be an existing .gguf file): {path}")
        return "custom", "", str(path), max(1, path.stat().st_size // 1_000_000)
    if key == "custom":
        raise GGUFUnavailableError("Choose a .gguf file (llm.model_path) for the custom model.")
    key = key or "qwen2.5-0.5b"
    if key not in BUILTIN_MODELS:
        raise GGUFUnavailableError(f"Unknown built-in model {model!r}; choose one of {', '.join(BUILTIN_MODELS)} or a custom .gguf file.")
    repo, filename, mb = BUILTIN_MODELS[key]
    return key, repo, filename, mb


def cached_model_path(model: str, model_path: str = "", cache: str | None = None) -> Path | None:
    """Path of the model if it is already available offline, else ``None``."""
    _, repo, filename, _ = resolve_model_spec(model, model_path)
    if not repo:
        return Path(filename)
    path = llm_cache_dir(cache) / filename
    return path if path.is_file() and path.stat().st_size >= _MIN_BYTES else None


def ensure_gguf(
    model: str,
    model_path: str = "",
    *,
    cache: str | None = None,
    progress: ProgressFn | None = None,
    auto_download: bool = True,
) -> Path:
    """Return a local path to the GGUF file, downloading the default model on first use.

    Args:
        model: A key of :data:`~open_ai_hci.config.BUILTIN_MODELS` (default ``qwen2.5-0.5b``).
        model_path: A local ``.gguf`` file; takes precedence over ``model``.
        cache: Alternative download directory.
        progress: Optional callback ``(downloaded, total)``; the log gets a line every 10 %.
        auto_download: ``False`` raises instead of downloading.

    Raises:
        GGUFUnavailableError: with manual-download instructions when the file cannot be obtained.
    """
    key, repo, filename, mb = resolve_model_spec(model, model_path)
    if not repo:
        return Path(filename)
    target_dir = llm_cache_dir(cache)
    path = target_dir / filename
    if path.is_file() and path.stat().st_size >= _MIN_BYTES:
        return path
    url = f"{_HF}/{repo}/resolve/main/{filename}"
    manual = f"Download {url}\nand either place it at {path}\nor set llm.model_path to the downloaded file."
    if not auto_download:
        raise GGUFUnavailableError(f"The {key} model is not downloaded yet and auto-download is off.\n{manual}")

    logger.info("Downloading the built-in LLM %s (about %d MB, one-time) from %s", key, mb, url)
    target_dir.mkdir(parents=True, exist_ok=True)
    reporter = _Reporter(key, progress)
    try:
        _download(repo, filename, url, target_dir, path, reporter)
    except Exception as exc:  # network, disk, hub errors: always give manual instructions
        raise GGUFUnavailableError(f"Could not download the {key} model ({type(exc).__name__}: {exc}).\n{manual}") from exc
    if not path.is_file() or path.stat().st_size < _MIN_BYTES:
        raise GGUFUnavailableError(f"The downloaded {key} model is implausibly small.\n{manual}")
    logger.info("Built-in LLM ready: %s", path)
    return path


class _Reporter:
    """Turns byte counts into a log line every 10 % and forwards them to the caller's callback."""

    def __init__(self, name: str, callback: ProgressFn | None) -> None:
        self.name, self.callback = name, callback
        self._last_decile = -1
        self._last_time = 0.0

    def __call__(self, done: int, total: int) -> None:
        if self.callback is not None:
            self.callback(done, total)
        if total > 0:
            decile = int(done * 10 / total)
            if decile != self._last_decile:
                self._last_decile = decile
                logger.info("  %s: %d%% (%d / %d MB)", self.name, decile * 10, done // 1_000_000, total // 1_000_000)
        elif time.monotonic() - self._last_time > 5:
            self._last_time = time.monotonic()
            logger.info("  %s: %d MB downloaded", self.name, done // 1_000_000)


def _download(repo: str, filename: str, url: str, target_dir: Path, path: Path, report: _Reporter) -> None:
    try:
        import huggingface_hub
    except ImportError:
        _download_urllib(url, target_dir, path, report)
        return
    kwargs: dict[str, Any] = {"repo_id": repo, "filename": filename, "local_dir": str(target_dir)}
    tqdm_class = _hub_tqdm(report)
    try:
        got = huggingface_hub.hf_hub_download(**kwargs, tqdm_class=tqdm_class) if tqdm_class else huggingface_hub.hf_hub_download(**kwargs)
    except TypeError:  # an older huggingface-hub without tqdm_class: the library's own bar is shown instead
        got = huggingface_hub.hf_hub_download(**kwargs)
    got_path = Path(str(got))
    if got_path.resolve() != path.resolve() and got_path.is_file():
        os.replace(got_path, path)


def _hub_tqdm(report: _Reporter) -> Any | None:
    """A tqdm subclass that mirrors the hub's progress bar into ``report`` (tqdm ships with huggingface-hub).

    ``None`` when tqdm is not importable: the download then simply runs without our progress reporting.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return None

    class _LogTqdm(tqdm):  # type: ignore[misc]
        _counted = 0  # our own count: a disabled bar (HF_HUB_DISABLE_PROGRESS_BARS) never advances ``self.n``

        def update(self, n: float | None = 1) -> bool | None:
            out = super().update(n)
            self._counted += int(n or 0)
            if self.total:
                report(self._counted, int(self.total))
            return out

    return _LogTqdm


def _download_urllib(url: str, target_dir: Path, path: Path, report: _Reporter) -> None:
    tmp_name: str | None = None
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tempfile.NamedTemporaryFile(  # noqa: S310 - fixed https URL
            dir=target_dir, suffix=".part", delete=False
        ) as tmp:
            tmp_name = tmp.name
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(1 << 20):
                tmp.write(chunk)
                done += len(chunk)
                report(done, total)
        os.replace(tmp_name, path)
        tmp_name = None
    except urllib.error.URLError as exc:
        raise GGUFUnavailableError(f"network error: {exc.reason}") from exc
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)
