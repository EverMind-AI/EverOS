"""Startup check: does the configured embedding match this index?

Two things can silently ruin a memory store, and neither shows up until a
search comes back empty:

- the model returns **fewer** dimensions than the vector column is built for,
  so nothing can ever be stored (issue #434); or
- the model is **not the one** that produced the stored vectors, so distances
  between them mean nothing.

Both are compared here, both are reported together, and either one stops
startup. The third member of that family -- the column being the wrong width
for the current configuration -- is already caught by each backend's own
schema verification, which runs just before this.

:class:`EmbeddingProvenance` is built once by the application bootstrap
from the embedding settings and whether a provider was configured; it keeps
the width its probe measured for ``/health``. The backend is passed to
:meth:`~EmbeddingProvenance.verify` rather than looked up, which also lets a
test hand over a stub store.
"""

from __future__ import annotations

__all__ = ["PROBE_TEXT", "EmbeddingProvenance", "ProvenanceStore"]

import hashlib
import json
from typing import Protocol
from urllib.parse import urlsplit

from everos.component.embedding import build_embedding_provider
from everos.config import EmbeddingSettings
from everos.core.errors import EmbeddingProvenanceError
from everos.core.observability.logging import get_logger

logger = get_logger(__name__)

PROBE_TEXT = "everos embedding dimension probe"
"""Text sent to measure the model's output width.

Changing it changes what every start costs: one embed call against whatever
the provider bills for.
"""

_PROBE_DIM = 1 << 20
"""Width asked of the probe provider, far beyond any real model.

``OpenAIEmbeddingProvider`` slices its result to ``dim`` before returning, so
asking for the configured width would make a too-long vector impossible to
observe -- the slice would hand back exactly ``dim`` floats either way. A
huge value makes the slice a no-op and the real length visible.
"""

_PROBE_TIMEOUT_SECONDS = 5.0
"""Budget for the probe, separate from the write path's.

The write path can afford to wait: its 30 seconds times three retries buy a
batch of vectors. The probe buys one integer, and it sits in front of every
`everos` command -- inheriting that budget turns a blackholed endpoint into a
two-minute hang on `cascade status`.
"""

_READ_FAILED = object()
"""Sentinel: the attestation could not be read, as opposed to being absent.

Absent means "not attested yet" and is answered by writing the current
configuration. Unreadable means the old value is still out there, unseen, so
writing would bury it and every later model swap would go unnoticed.
"""


ENDPOINT_CHANGED_WARNING = (
    "Embedding endpoint changed since index attestation. "
    "Verify that it serves the same model."
)
ENDPOINT_HISTORY_UNAVAILABLE = "Embedding endpoint history unavailable."


def embedding_endpoint_fingerprint(base_url: str | None) -> str | None:
    """Digest the effective URL identity without exposing paths or credentials."""
    if not base_url:
        return None
    try:
        parsed = urlsplit(base_url)
        scheme = parsed.scheme.lower()
        port = parsed.port
        host = parsed.hostname
    except ValueError:
        return None
    if not scheme or not host:
        return None
    if (scheme, port) in {("http", 80), ("https", 443)}:
        port = None
    identity = [scheme, host.lower(), port, parsed.path.rstrip("/")]
    return hashlib.sha256(
        json.dumps(identity, separators=(",", ":")).encode()
    ).hexdigest()


def embedding_route_fingerprint(settings: EmbeddingSettings) -> str | None:
    """Identify explicit URLs or a LiteLLM provider's SDK-default route."""
    if settings.base_url or getattr(settings, "api_type", None) != "litellm":
        return embedding_endpoint_fingerprint(settings.base_url)
    provider, separator, _ = (settings.model or "").partition("/")
    if not provider or not separator:
        return None
    return hashlib.sha256(f"litellm-default:{provider}".encode()).hexdigest()


def embedding_endpoint_warnings(recorded: str | None, current: str | None) -> list[str]:
    """Compare stored digests; missing history is distinct from a moved endpoint."""
    if not recorded:
        return [ENDPOINT_HISTORY_UNAVAILABLE]
    return [ENDPOINT_CHANGED_WARNING] if current and recorded != current else []


class ProvenanceStore(Protocol):
    """Producer metadata stored with the index."""

    async def read_embedding_model(self) -> str | None: ...

    async def read_embedding_endpoint(self) -> str | None: ...

    async def write_embedding_attestation(
        self, model: str, endpoint: str | None
    ) -> None: ...


class EmbeddingProvenance:
    """Checks the configured embedding against an index; remembers the probe.

    Args:
        settings: The ``[embedding]`` section the index is checked against.
        configured: Whether the application has an embedding provider. No
            provider means a keyword-only deployment, which has nothing to
            check.
    """

    def __init__(self, settings: EmbeddingSettings, *, configured: bool) -> None:
        self._settings = settings
        self._configured = configured
        self._last_probe: int | None = None

    @property
    def last_probe(self) -> int | None:
        """Width the probe measured during the last verification.

        ``None`` when the probe did not run or could not reach the service. This
        is a snapshot, not a liveness check: a service that recovers after startup
        does not change it, because re-probing on every read would put a network
        call behind an endpoint meant for high-frequency polling.
        """
        return self._last_probe

    async def attest_rebuild(self, store: ProvenanceStore) -> None:
        """Record the resolved producer after a successful, locked rebuild."""
        if self._configured:
            await store.write_embedding_attestation(
                self._settings.model or "",
                embedding_route_fingerprint(self._settings),
            )

    async def probe_dimension(self) -> int | None:
        """Measure the model's real output width, or ``None`` if it cannot be asked.

        Failure is deliberately not fatal: an unreachable embedding service is an
        operational condition the daemon already tolerates, and turning it into a
        refusal to start would make a transient outage look like a misconfigured
        index.
        """
        settings = self._settings.model_copy(
            update={"timeout_seconds": _PROBE_TIMEOUT_SECONDS, "max_retries": 0}
        )
        try:
            provider = build_embedding_provider(settings, dim=_PROBE_DIM)
            return len(await provider.embed(PROBE_TEXT))
        except (
            Exception
        ) as exc:  # ponytail: narrowing means enumerating two SDKs' errors
            logger.warning("embedding_probe_failed", error=repr(exc))
            return None

    async def verify(
        self, store: ProvenanceStore, *, may_attest: bool = True
    ) -> list[str]:
        """Compare configuration against what the model and the index actually say.

        Collects every mismatch before reporting, so an operator who got two
        things wrong sees both at once instead of fixing one, restarting, and
        being told about the next.

        Args:
            store: the backend that keeps this index's attestation.
            may_attest: whether an unattested index may be written to. Only the
                phases that hold the exclusive lock pass ``True``: a read-only
                command writing the index would break the invariant ``_runtime``
                documents (every command that writes passes ``exclusive=True``),
                and on a shared Milvus cluster it would be a write issued from a
                read-only phase. A read-only phase that finds no attestation says
                so and moves on.

        Returns:
            The findings that did **not** stop startup, in the order they were
            logged. Returned as well as logged because what counts as "warned"
            is this function's own answer: whether a structlog event is
            interceptable depends on how logging happens to be configured, so a
            caller (or a test) asserting through the log is reading the wrong
            layer.

        Raises:
            EmbeddingProvenanceError: on a too-narrow model or a changed model.
        """
        self._last_probe = None
        settings = self._settings

        # No provider can be built -> keyword-only deployment. The condition is
        # the factory's own, not `model` alone: default.toml ships a model and a
        # base_url with an empty api_key, so gating on the model name would attest
        # a model that never produced a single vector -- and then refuse to start
        # once a real one was configured.
        if not self._configured:
            logger.info(
                "embedding_provenance_skipped", reason="embedding_not_configured"
            )
            return []

        errors: list[str] = []
        warnings: list[str] = []

        length = await self.probe_dimension()
        self._last_probe = length
        if length is not None and length < settings.dim:
            errors.append(
                f"embedding model {settings.model!r} produces {length} dimensions, "
                f"configured dim is {settings.dim}.\n"
                f"    1. set EVEROS_EMBEDDING__DIM={length} "
                f"(or [embedding] dim = {length})\n"
                f"    2. then run: everos cascade rebuild   "
                f"(tables were already created at {settings.dim})"
            )
        elif length is not None and length > settings.dim:
            # This fires on the shipped default (a 2560-dim Matryoshka model
            # against dim=1024), so the text has to say that the common case is
            # intended -- a warning every start that reads like a defect teaches
            # operators to ignore warnings.
            warnings.append(
                f"embedding model {settings.model!r} returns {length} dimensions but "
                f"the vector column is {settings.dim} wide, so the last "
                f"{length - settings.dim} are truncated on every write. For a model "
                f"trained for it (Matryoshka -- the shipped default is one) that is "
                f"the intended usage, and cosine distance needs no renormalising; "
                f"with any other model recall degrades. To stop truncating, set "
                f"[embedding] dimensions = {settings.dim} and let the server shorten "
                f"it, or dim = {length} then run `everos cascade rebuild`."
            )
        if settings.dimensions is not None and settings.dimensions != settings.dim:
            warnings.append(
                f"[embedding] dimensions={settings.dimensions} differs from "
                f"dim={settings.dim}: tables are built at dim, while the server "
                f"truncates its output to dimensions."
            )

        try:
            recorded: object = await store.read_embedding_model()
        except Exception as exc:  # ponytail: see probe_dimension
            warnings.append(
                f"could not read this index's embedding provenance ({exc!r}); "
                f"leaving the recorded model untouched."
            )
            recorded = _READ_FAILED

        try:
            endpoint: object = await store.read_embedding_endpoint()
        except Exception:
            warnings.append(ENDPOINT_HISTORY_UNAVAILABLE)
            endpoint = _READ_FAILED

        if (
            recorded is not _READ_FAILED
            and recorded is not None
            and recorded != settings.model
        ):
            errors.append(
                f"model: index built with {recorded!r}, config uses "
                f"{settings.model!r}\n"
                f"    stored vectors are not comparable across models\n"
                f"    Recover with: everos cascade rebuild   (stop the server first)"
            )

        current_endpoint = embedding_route_fingerprint(settings)
        if isinstance(endpoint, str) and endpoint:
            warnings.extend(embedding_endpoint_warnings(endpoint, current_endpoint))
        if length is None:
            warnings.append(
                "Embedding probe unavailable; endpoint attestation deferred."
            )

        for detail in warnings:
            logger.warning("embedding_provenance_warning", detail=detail)
        if errors:
            # Attesting is deliberately *after* this. A refused start that wrote
            # anyway would stamp the rejected configuration onto an index some
            # other model built, and the operator who then put the real model
            # back would be told their index was built by the one that never
            # wrote a vector -- and sent to rebuild for nothing.
            raise EmbeddingProvenanceError(
                "embedding configuration does not match this index:\n"
                + "\n".join(f"  - {error}" for error in errors)
            )

        if recorded is None or endpoint is None:
            if (
                not may_attest
                or length is None
                or recorded is _READ_FAILED
                or endpoint is _READ_FAILED
                or (endpoint is not None and endpoint != current_endpoint)
            ):
                finding = (
                    "this index has no recorded embedding model or endpoint; "
                    "it will be recorded after a successful verification under the "
                    "index lock, without replacing known endpoint history."
                )
                # Logged as well as returned: every caller today discards the
                # return value, so returning it alone made this finding
                # unreachable -- and a read-only `cascade status` right after an
                # upgrade is exactly when someone would want to see it.
                logger.info("embedding_provenance_unrecorded", hint=finding)
                return [*warnings, finding]
            try:
                await self.attest_rebuild(store)
            except Exception as exc:  # ponytail: see probe_dimension
                # A read-only mount, or a Milvus role with describe but not
                # alter. Not being able to write down which model built an index
                # is not a reason to refuse to open it.
                logger.warning("embedding_provenance_write_failed", error=repr(exc))
                return [*warnings, f"could not record the embedding model ({exc!r})"]
            logger.info(
                "embedding_provenance_recorded",
                model=settings.model,
                hint="if this index was built by a different model, run "
                "`everos cascade rebuild`",
            )
        return warnings
