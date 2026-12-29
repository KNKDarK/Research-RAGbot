"""Ollama access extracted from the legacy ``engine.py``.

Legacy behaviours carried over:

* reachability probe equivalent to ``_ollama_available()``
  (``GET /api/version``), but uncached and failure-explicit;
* embedding and generation calls for the configured models, including
  the exponential-backoff retry helper (``invoke_with_retry``);
* configured temperature / context / prediction limits on generation.

Deliberate differences from the legacy module:

* Implemented on the standard-library HTTP client, so Phase 1 needs no
  LangChain install and downloads no models. It talks to a *locally
  already-running* Ollama server only.
* Importing this module mutates **no** environment variables. In
  particular it never sets ``HSA_OVERRIDE_GFX_VERSION``,
  ``OLLAMA_NUM_GPU``, or any other GPU override (the legacy module sets
  the first at import; that behaviour is not carried into the backend).
* No layer-placement control is exposed. Ollama is used with
  provider-managed placement; any future explicit-offload provider
  (e.g. llama.cpp) would apply placement only when a model is loaded at
  a request boundary — never during an active generation. This client
  has no API that could move layers mid-generation.
* Model availability is an exact tag match against ``GET /api/tags``;
  a configured generation tag is required (see
  ``Settings.require_llm_model``) and is never invented here.
"""

from __future__ import annotations

import codecs
import json
import math
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from ragbot.config import Settings
from ragbot.providers.base import GenerationChunk

__all__ = [
    "EMBED_INPUT_SERIALIZATION",
    "EMBED_NORMALIZATION",
    "OllamaClient",
    "OllamaError",
    "OllamaUnavailable",
    "StreamTransport",
    "Transport",
    "invoke_with_retry",
]

#: Provider-reported timing/count keys copied from terminal stream
#: records when present (never fabricated when absent).
_STREAM_INFO_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
)

# Embedding identity recorded in index fingerprints (Phase 3). The
# serialization is the verbatim chunk text (no prefix/suffix added by
# this client); normalization is "none" — vectors are used exactly as
# the model returns them (some models return unit-norm vectors, but
# this client never renormalizes). Changing either changes vector
# compatibility and therefore the index fingerprint.
EMBED_INPUT_SERIALIZATION = "verbatim-text-v1"
EMBED_NORMALIZATION = "none-provider-returned-v1"

# (method, url, json payload or None, timeout seconds) -> (HTTP status, body)
Transport = Callable[
    [str, str, "dict[str, object] | None", float], tuple[int, dict[str, object]]
]

# Streaming variant: yields raw response-body chunks (arbitrary byte
# splits, possibly mid-UTF-8-character or mid-JSON-record). Closing
# the returned iterator must close the underlying HTTP response.
StreamTransport = Callable[
    [str, str, "dict[str, object] | None", float], Iterator[bytes]
]

T = TypeVar("T")


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) else None


class OllamaError(RuntimeError):
    """Ollama returned an error status or a malformed response.

    ``status`` carries the HTTP status when the server responded (used
    by callers to distinguish transient 5xx failures from permanent
    4xx configuration errors); it is ``None`` for malformed bodies.
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class OllamaUnavailable(OllamaError):
    """Ollama could not be reached at all (connection refused, timeout...)."""


def _urllib_transport(
    method: str,
    url: str,
    payload: dict[str, object] | None,
    timeout: float,
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {}
        return int(exc.code), parsed if isinstance(parsed, dict) else {}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaUnavailable(f"cannot reach Ollama at {url}: {exc}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OllamaError(f"Ollama returned a non-JSON response from {url}") from exc
    if not isinstance(body, dict):
        raise OllamaError(f"Ollama returned a non-object JSON response from {url}")
    return status, body


def _urllib_stream_transport(
    method: str,
    url: str,
    payload: dict[str, object] | None,
    timeout: float,
) -> Iterator[bytes]:
    """Yield response-body chunks; always closes the HTTP response."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        detail = ""
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, dict):
            error_value = parsed.get("error")
            detail = (
                f": {error_value}"
                if isinstance(error_value, str) and error_value
                else ""
            )
        raise OllamaError(
            f"Ollama {method} {url} returned HTTP {int(exc.code)}{detail}",
            status=int(exc.code),
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaUnavailable(f"cannot reach Ollama at {url}: {exc}") from exc
    try:
        while True:
            try:
                chunk = response.read(8192)
            except (TimeoutError, OSError) as exc:
                raise OllamaUnavailable(
                    f"Ollama stream from {url} failed mid-response: {exc}"
                ) from exc
            if not chunk:
                break
            yield chunk
    finally:
        response.close()


def invoke_with_retry(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn`` with exponential backoff + jitter (extracted legacy helper).

    ``sleep`` is injectable so tests never wait in real time.
    """
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")
    if base_delay < 0 or max_delay < 0:
        raise ValueError("base_delay and max_delay must be >= 0")
    last_exception: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - retry policy is generic
            last_exception = exc
            if attempt < max_retries:
                delay = min(base_delay * (2**attempt), max_delay)
                sleep(delay + random.uniform(0, delay * 0.1))
    assert last_exception is not None  # for type checkers; loop ran >= 1 time
    raise last_exception


@dataclass(frozen=True)
class RunningModel:
    """One ``/api/ps`` entry — verified fields only, absent stays None.

    ``size``/``size_vram``/``expires_at`` are whatever the server
    returned; a missing field is reported unknown, never derived.
    Presence here proves nothing about which model a request is
    using or about any CPU/GPU layer split.
    """

    name: str | None
    model: str | None
    size_bytes: int | None
    size_vram_bytes: int | None
    expires_at: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "model": self.model,
            "size_bytes": self.size_bytes,
            "size_vram_bytes": self.size_vram_bytes,
            "expires_at": self.expires_at,
        }


class OllamaClient:
    """Thin, typed client for a local Ollama HTTP server.

    Satisfies :class:`ragbot.providers.base.EmbeddingProvider`,
    ``GenerationProvider``, and ``ModelCatalogProvider`` structurally.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Transport | None = None,
        timeout: float = 10.0,
        stream_transport: StreamTransport | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be > 0 seconds")
        self._settings = settings
        self._transport: Transport = transport or _urllib_transport
        self._stream_transport: StreamTransport = (
            stream_transport or _urllib_stream_transport
        )
        self._timeout = timeout
        # Phase 7B: operator-activated profile options (allowlisted,
        # per-request). Empty = settings-derived options exactly as
        # before. Transitions only ever change this while the
        # application is idle (coordinator barrier), so a stream in
        # flight can never observe a mid-stream change.
        self._profile_lock = threading.Lock()
        self._profile_options: dict[str, Any] = {}

    @property
    def settings(self) -> Settings:
        return self._settings

    # -- Phase 7B profile options (allowlisted, requested-only) ----------------

    #: The only generation-option keys this client will ever send
    #: from a profile. Anything else (e.g. num_gpu) is rejected here
    #: as defense in depth behind the adapter allowlist.
    PROFILE_OPTION_KEYS = frozenset({"num_ctx", "num_predict", "temperature"})

    def set_profile_options(self, options: Mapping[str, Any] | None) -> dict[str, Any]:
        """Replace profile-requested generation options.

        Only allowlisted keys with numeric values are accepted;
        anything else raises ``ValueError`` and leaves the current
        options untouched. Returns the effective options now in force.
        """
        candidate: dict[str, Any] = dict(options) if options else {}
        for key, value in candidate.items():
            if key not in self.PROFILE_OPTION_KEYS:
                raise ValueError(f"profile option {key!r} is not allowlisted")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"profile option {key!r} must be numeric")
        with self._profile_lock:
            self._profile_options = candidate
        return self.generation_options()

    def generation_options(self) -> dict[str, Any]:
        """Effective generation options (settings + profile overrides)."""
        with self._profile_lock:
            overrides = dict(self._profile_options)
        options: dict[str, Any] = {
            "temperature": self._settings.temperature,
            "num_ctx": self._settings.num_ctx,
            "num_predict": self._settings.num_predict,
        }
        options.update(overrides)
        return options

    @property
    def profile_options(self) -> dict[str, Any]:
        """Currently applied profile-requested options (a copy)."""
        with self._profile_lock:
            return dict(self._profile_options)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> dict[str, object]:
        url = f"{self._settings.ollama_url}{path}"
        status, body = self._transport(method, url, payload, self._timeout)
        if status != 200:
            detail = body.get("error")
            suffix = f": {detail}" if isinstance(detail, str) and detail else ""
            raise OllamaError(
                f"Ollama {method} {path} returned HTTP {status}{suffix}", status=status
            )
        return body

    # -- health / catalog ---------------------------------------------------

    def is_available(self) -> bool:
        """True iff ``GET /api/version`` succeeds. Never raises for outages."""
        try:
            self._request("GET", "/api/version")
        except OllamaError:
            return False
        return True

    def version(self) -> str:
        body = self._request("GET", "/api/version")
        version = body.get("version")
        if not isinstance(version, str) or not version.strip():
            raise OllamaError("Ollama /api/version response has no version string")
        return version.strip()

    def list_models(self) -> list[str]:
        body = self._request("GET", "/api/tags")
        models = body.get("models")
        if not isinstance(models, list):
            raise OllamaError("Ollama /api/tags response has no models list")
        names: list[str] = []
        for entry in models:
            name = entry.get("name") if isinstance(entry, Mapping) else None
            if not isinstance(name, str):
                raise OllamaError(
                    "Ollama /api/tags response contains a malformed model entry"
                )
            names.append(name)
        return names

    def list_running_models(self) -> list[RunningModel]:
        """Read-only ``GET /api/ps`` inspection (Phase 7A).

        Never loads, unloads, pulls, or reloads anything. Older
        servers without the endpoint surface as ``OllamaError``
        with ``status=404``; malformed bodies raise ``OllamaError``.
        Individual absent fields map to ``None`` (unknown) — no
        layer split or placement is derived from this response.
        """
        body = self._request("GET", "/api/ps")
        models = body.get("models")
        if not isinstance(models, list):
            raise OllamaError("Ollama /api/ps response has no models list")
        running: list[RunningModel] = []
        for entry in models:
            if not isinstance(entry, Mapping):
                raise OllamaError(
                    "Ollama /api/ps response contains a malformed model entry"
                )
            name = entry.get("name")
            model = entry.get("model")
            if not isinstance(name, str) and not isinstance(model, str):
                raise OllamaError("Ollama /api/ps entry has neither name nor model")
            running.append(
                RunningModel(
                    name=name if isinstance(name, str) else None,
                    model=model if isinstance(model, str) else None,
                    size_bytes=_optional_int(entry.get("size")),
                    size_vram_bytes=_optional_int(entry.get("size_vram")),
                    expires_at=(
                        entry.get("expires_at")
                        if isinstance(entry.get("expires_at"), str)
                        else None
                    ),
                )
            )
        return running

    def is_model_available(self, model: str) -> bool:
        """Exact tag match only — ``qwen:x`` does not match ``qwen:x:2b``."""
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        return model.strip() in self.list_models()

    # -- inference ----------------------------------------------------------

    # Fingerprint identity used by the Phase 3 indexing layer. These
    # mirror the module constants; fakes/substitutes must declare their
    # own values so incompatible behaviour cannot share an index.
    provider_name = "ollama"
    input_serialization = EMBED_INPUT_SERIALIZATION
    normalization = EMBED_NORMALIZATION

    def embed(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Embed texts, one vector per input, order preserved.

        ``batch_size`` bounds each HTTP request (``None`` = one request
        for all inputs, the historical behaviour). Batches are embedded
        sequentially and concatenated, so result order never changes.
        A missing model is reported by the server as an error — this
        client never pulls models. Every vector is validated: numeric,
        non-empty, finite, and a consistent dimension across the call.
        """
        if not texts:
            raise ValueError("texts must contain at least one item")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be > 0 when given")
        cleaned: list[str] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"texts[{index}] must be a non-empty string")
            cleaned.append(text)
        model_name = (model or self._settings.embed_model).strip()

        chunks = (
            [cleaned]
            if batch_size is None
            else [
                cleaned[i : i + batch_size] for i in range(0, len(cleaned), batch_size)
            ]
        )
        result: list[list[float]] = []
        dimension: int | None = None
        for batch in chunks:
            vectors = self._embed_batch(batch, model_name)
            for vector in vectors:
                if dimension is None:
                    dimension = len(vector)
                elif len(vector) != dimension:
                    raise OllamaError(
                        "Ollama /api/embed returned inconsistent embedding dimensions"
                    )
                result.append(vector)
        return result

    def _embed_batch(self, batch: list[str], model_name: str) -> list[list[float]]:
        body = self._request(
            "POST", "/api/embed", {"model": model_name, "input": batch}
        )
        embeddings = body.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise OllamaError(
                "Ollama /api/embed response must contain one embedding per input"
            )
        result: list[list[float]] = []
        dimension: int | None = None
        for vector in embeddings:
            if (
                not isinstance(vector, list)
                or not vector
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in vector
                )
            ):
                raise OllamaError(
                    "Ollama /api/embed response contains a malformed or "
                    "non-finite embedding"
                )
            if dimension is None:
                dimension = len(vector)
            elif len(vector) != dimension:
                raise OllamaError(
                    "Ollama /api/embed returned inconsistent embedding dimensions"
                )
            result.append([float(value) for value in vector])
        return result

    def generate(self, prompt: str, *, model: str | None = None) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        # Raises ConfigurationError if no exact local tag was configured;
        # this client never substitutes an invented/default model.
        model_name = (model or self._settings.require_llm_model()).strip()

        body = self._request(
            "POST",
            "/api/generate",
            {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": self.generation_options(),
            },
        )
        response = body.get("response")
        if not isinstance(response, str):
            raise OllamaError("Ollama /api/generate response has no response text")
        return response

    def generate_stream(
        self, prompt: str, *, model: str | None = None
    ) -> Iterator[GenerationChunk]:
        """Stream a completion as exact provider fragments.

        Uses ``POST /api/generate`` with ``stream=true``, the exact
        configured model tag, and the configured generation options.
        JSON-lines records are reassembled across arbitrary transport
        reads (including splits inside UTF-8 characters); blank lines
        are skipped; provider ``error`` records, malformed JSON,
        invalid shapes, and EOF before the terminal ``done`` record
        raise :class:`OllamaError` (connection/timeout problems raise
        :class:`OllamaUnavailable`). Reasoning/thinking fields are
        never yielded as answer text. Closing this iterator (consumer
        cancellation/disconnect) closes the underlying HTTP response
        via the transport iterator's ``close()``.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        model_name = (model or self._settings.require_llm_model()).strip()
        payload: dict[str, object] = {
            "model": model_name,
            "prompt": prompt,
            "stream": True,
            "options": self.generation_options(),
        }
        yield from self._iter_generate_stream(payload)

    def _iter_generate_stream(
        self, payload: dict[str, object]
    ) -> Iterator[GenerationChunk]:
        url = f"{self._settings.ollama_url}/api/generate"
        stream = self._stream_transport("POST", url, payload, self._timeout)
        decoder = codecs.getincrementaldecoder("utf-8")()
        buffer = ""
        saw_done = False
        try:
            for raw_chunk in stream:
                if not isinstance(raw_chunk, (bytes, bytearray, memoryview)):
                    raise OllamaError("Ollama stream transport yielded non-bytes")
                try:
                    buffer += decoder.decode(bytes(raw_chunk))
                except UnicodeDecodeError as exc:
                    raise OllamaError("Ollama stream contained invalid UTF-8") from exc
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    chunk = _parse_stream_record(line)
                    if chunk is None:
                        continue
                    saw_done = saw_done or chunk.done
                    yield chunk
                    if chunk.done:
                        return
            try:
                buffer += decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                raise OllamaError("Ollama stream contained invalid UTF-8") from exc
            if buffer.strip():
                chunk = _parse_stream_record(buffer)
                if chunk is not None:
                    saw_done = saw_done or chunk.done
                    yield chunk
            if not saw_done:
                raise OllamaError("Ollama stream ended without a terminal done record")
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()


def _parse_stream_record(line: str) -> GenerationChunk | None:
    """Parse one JSON-lines record; ``None`` for blank lines."""
    text = line.strip()
    if not text:
        return None
    try:
        record: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise OllamaError("Ollama stream contained a malformed JSON record") from exc
    if not isinstance(record, dict):
        raise OllamaError("Ollama stream record is not a JSON object")
    error_value = record.get("error")
    if error_value is not None:
        detail = error_value if isinstance(error_value, str) else "provider error"
        raise OllamaError(f"Ollama generation failed: {detail}")
    fragment = record.get("response", "")
    if not isinstance(fragment, str):
        raise OllamaError("Ollama stream record has a non-text response fragment")
    done_value = record.get("done", False)
    if not isinstance(done_value, bool):
        raise OllamaError("Ollama stream record has a non-boolean done flag")
    info: dict[str, Any] = {}
    if done_value:
        for key in _STREAM_INFO_KEYS:
            value = record.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                info[key] = value
    return GenerationChunk(text=fragment, done=done_value, info=info)
