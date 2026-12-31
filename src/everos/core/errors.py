"""Cross-cutting exception hierarchy for EverOS.

All application exceptions derive from ``AppError``, split into four branches:

- ``DomainError`` — business-rule violations (not-found, conflict, invalid
  input, path traversal, unsupported format).
- ``InfrastructureError`` — transient storage and external-service failures
  (retryable).
- ``CapabilityError`` — permanent server-side capability gaps (not retryable).
- ``ConfigurationError`` — misconfiguration detected at runtime.

Any layer may raise ``AppError`` subclasses; the entrypoints layer catches
them and maps them to aligned HTTP responses.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from everos.config import missing_config_error


@dataclass(frozen=True, slots=True)
class UpstreamErrorDetail:
    """Diagnostic detail, masked by the provider before construction.

    HTTP translation may use the status without changing exception classes or
    internal retry policy. Mask the complete message before this class caps it.
    """

    service: Literal["llm", "embedding", "rerank"]
    status: int | None
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "message", self.message[:500])


class ErrorCode(StrEnum):
    """Machine-readable error codes returned in the API error envelope.

    Each code maps to exactly one HTTP status code. Clients can switch on
    this value to decide retry / display / routing behaviour without parsing
    the human-readable ``message`` field.
    """

    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"
    INVALID_INPUT = "INVALID_INPUT"
    EXTRACTION_EMPTY = "EXTRACTION_EMPTY"
    BAD_REQUEST = "BAD_REQUEST"
    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    EXTERNAL_SERVICE_UNAVAILABLE = "EXTERNAL_SERVICE_UNAVAILABLE"
    CAPABILITY_UNAVAILABLE = "CAPABILITY_UNAVAILABLE"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    PROVIDER_NOT_CONFIGURED = "PROVIDER_NOT_CONFIGURED"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    QUEUE_SATURATED = "QUEUE_SATURATED"
    SESSION_BUSY = "SESSION_BUSY"
    PURGE_IN_PROGRESS = "PURGE_IN_PROGRESS"
    CROSS_SITE_REFUSED = "CROSS_SITE_REFUSED"
    PURGE_NONCE_INVALID = "PURGE_NONCE_INVALID"


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


class AppError(Exception):
    """Root for all EverOS application exceptions."""


# ---------------------------------------------------------------------------
# Domain branch — client-side / business-rule errors
# ---------------------------------------------------------------------------


class DomainError(AppError):
    """Business-rule violation originating in the domain or service layer."""


class NotFoundError(DomainError):
    """A requested resource does not exist."""


class DocumentNotFoundError(NotFoundError):
    """A document with the given identifier was not found."""


class TopicNotFoundError(NotFoundError):
    """A knowledge topic with the given identifier was not found."""


class ConflictError(DomainError):
    """An operation conflicts with existing state (e.g. duplicate resource)."""


class DuplicateDocumentError(ConflictError):
    """A document with the same identifier already exists."""


class ArchiveConflictError(ConflictError):
    """An archive export or import conflicts with existing filesystem state."""


class InvalidInputError(DomainError):
    """Input does not meet domain rules."""


class ArchiveIntegrityError(InvalidInputError):
    """A portable memory archive failed format, layout, checksum, or count checks."""


class ArchiveRebuildError(ArchiveIntegrityError):
    """Restored Markdown is in place, but rebuilding the derived index failed."""


class ExtractionEmptyError(InvalidInputError):
    """An extraction pipeline produced no output when output was required."""


class FilterError(InvalidInputError):
    """A caller-supplied filter expression is invalid or malformed."""


class SessionBufferQuarantinedError(InvalidInputError):
    """The session's buffered messages were set aside after repeated failures.

    Boundary detection answered, but with an unusable reply, on several
    consecutive calls for one session: the buffer holds something the model
    cannot segment. Rather than fail every later call on that session for
    good, the stage moves the buffer (and this call's messages) to the
    ``quarantine`` track and lets the session continue. Infrastructure
    failures (no quota, network) are not counted: those are transient and
    propagate as :class:`ExternalServiceError` instead.
    """


class EmbeddingInputError(InvalidInputError):
    """The embedding provider rejected the input itself, not the request.

    Deliberately in the domain branch rather than under
    :class:`EmbeddingServiceError`: the cascade worker retries the whole
    ``ExternalServiceError`` branch, and a text the provider refuses -- over the
    model's token limit, empty, malformed -- is refused identically every time.
    Retrying it burns the row's budget and, because the worker holds its slot
    across the backoff, blocks the rows queued behind it. Measured once at
    8 unembeddable rows stalling 220 good ones.

    A row that raises this is marked permanently failed and surfaces in
    ``cascade fix``, which is the correct destination: the md has to change
    before the embedding can ever succeed.
    """

    def __init__(
        self, *args: object, upstream: UpstreamErrorDetail | None = None
    ) -> None:
        super().__init__(*args)
        self.upstream = upstream


class PathTraversalError(DomainError):
    """A write target resolved outside the configured memory root.

    Raised by the markdown writer as a defense-in-depth backstop: any
    caller-supplied identifier that becomes a path segment (``app_id`` /
    ``project_id`` / ``sender_id`` -> ``owner_id``) is validated at the DTO
    layer, but this containment check does not depend on every such id being
    sanitised upstream. The API layer maps it to HTTP 400.
    """


class UnsupportedModalityError(DomainError):
    """The uploaded file format is not supported (e.g. video, unknown type).

    Wraps everalgo's ``NotImplementedError`` / dispatch ``ValueError`` so
    the caller gets a stable 415 instead of a raw 500.
    """


class PayloadTooLargeError(DomainError):
    """An ``async_mode`` memorize request exceeds ``max_payload_bytes``.

    The batch was **not** accepted. The API layer maps it to HTTP 413; the
    caller should split the batch or send it synchronously.
    """


class QueueSaturatedError(DomainError):
    """The async memorize queue is at its per-session or global cap.

    The batch was **not** accepted. The API layer maps it to HTTP 429; the
    caller must retry later or buffer the batch itself -- never drop it.
    """


class SessionBusyError(DomainError):
    """A memory deletion found its session still being memorized.

    Nothing was deleted. The API layer maps it to HTTP 503 ``SESSION_BUSY``;
    the caller retries later.
    """


class PurgeInProgressError(DomainError):
    """A write named the app / project a running purge is clearing.

    Nothing was written. The API layer maps it to HTTP 409
    ``PURGE_IN_PROGRESS``; the message names the job to poll, and the caller
    resends once that job has ended.
    """


class PurgeNonceInvalidError(DomainError):
    """A purge confirmation named an unknown, expired or already-used nonce.

    Nothing was deleted. The API layer maps it to HTTP 404
    ``PURGE_NONCE_INVALID``; the caller requests a new nonce.
    """


class DeletionIncompleteError(AppError):
    """A memory deletion failed after it had started removing things.

    Part of the scope may be gone. Sending the same request again finishes
    it. The API layer maps it to HTTP 500.
    """


# ---------------------------------------------------------------------------
# Infrastructure branch — transient failures (retryable)
# ---------------------------------------------------------------------------


class InfrastructureError(AppError):
    """Transient failure in a storage adapter or external service."""


class StorageError(InfrastructureError):
    """A markdown or SQLite persistence operation failed."""


class VectorStoreError(InfrastructureError):
    """A LanceDB vector-store operation failed."""


class ExternalServiceError(InfrastructureError):
    """An external service (LLM, embedding, rerank) returned an error or timed out."""

    def __init__(
        self, *args: object, upstream: UpstreamErrorDetail | None = None
    ) -> None:
        super().__init__(*args)
        self.upstream = upstream


class VectorStoreBusyError(ExternalServiceError):
    """A LanceDB table's write lock could not be taken, or the critical
    section it guards overran its deadline.

    Deliberately under :class:`ExternalServiceError` rather than
    :class:`VectorStoreError`: the cascade worker retries that branch, and a
    contended or slow table is exactly the transient condition retrying is
    for. Under :class:`VectorStoreError` the row would be marked permanently
    failed and need a manual ``cascade fix``.
    """


class MemoryRootLockedError(InfrastructureError):
    """Another process holds this memory root's exclusive lock.

    A running ``everos server`` (or an exclusive CLI command) holds it; the
    caller stops that process first or tries again later.
    """


class LLMServiceError(ExternalServiceError):
    """The configured LLM provider returned an error or timed out."""


class BoundaryLLMError(LLMServiceError):
    """The boundary detector's LLM call failed before any state was written.

    Boundary detection is the only memorization stage that runs before the
    memcell and session buffer are persisted, so retrying just this step
    cannot duplicate a memcell. Downstream LLM failures are not replay-safe
    and must not be retried this way (issue #516).
    """


class EmbeddingServiceError(ExternalServiceError):
    """The configured embedding provider returned an error or timed out."""


class RerankServiceError(ExternalServiceError):
    """The configured rerank provider returned an error or timed out."""


# ---------------------------------------------------------------------------
# Capability branch — permanent server-side gaps (not retryable)
# ---------------------------------------------------------------------------


class CapabilityError(AppError):
    """A required server-side capability is not available.

    Unlike ``InfrastructureError`` (transient — retry may help),
    ``CapabilityError`` signals a permanent gap that requires admin
    action (install a dependency, enable a feature).
    """


class MultimodalNotEnabledError(CapabilityError):
    """Multimodal parsing capability is not available.

    Raised when the ``everos[multimodal]`` extra is not installed, or when
    a required system dependency (LibreOffice for Office documents) is absent.
    """


class TokenizerAssetError(CapabilityError):
    """The token-counting encoding the algorithm library needs is unavailable.

    Raised at startup when tiktoken's ``o200k_base`` encoding can neither be
    read from its cache nor downloaded (offline host, TLS interception).
    Admin action: allow the one-time download, or ship the cached file.
    """


# ---------------------------------------------------------------------------
# Configuration branch — misconfiguration detected at runtime
# ---------------------------------------------------------------------------


class ConfigurationError(AppError):
    """A required configuration is missing or invalid.

    Raised when a mandatory setting (e.g. embedding model, rerank provider)
    is not configured but the code path requires it.
    """


class SchemaMigrationIncompleteError(AppError):
    """A schema migration was started but never marked applied.

    The ledger is the authority for migration progress. The startup error names
    the migration and its previous failure so an operator can inspect the
    database instead of guessing from a raw SQLite exception.
    """


class IndexSchemaMismatchError(ConfigurationError):
    """Base for "the stored index does not match the current configuration".

    Each backend raises its own subclass with its own wording, but every
    caller wants the same thing: tell the operator what drifted and stop,
    because there is no online migration. The common base exists so the CLI
    can render the message without importing a concrete backend -- importing
    the Milvus one would drag in an optional extra.
    """


class IndexRebuildIncompleteError(ConfigurationError):
    """The rebuilt index still has pending or failed rows.

    The command must not report success: the index does not yet reflect every
    markdown source, and the operator needs the queue summary to decide
    whether to retry or inspect the failing files.
    """


class EmbeddingProvenanceError(ConfigurationError):
    """The configured embedding does not match what this index was built with.

    Covers both halves of that check: a model whose output is narrower than
    the configured vector column (nothing would ever be storable), and a
    model name that differs from the one recorded when the index was built
    (the stored vectors are not comparable to anything the new model
    produces). Both are recoverable only by changing configuration back or
    rebuilding, so this is raised before any index is opened for use.
    """


# TOML section name for each provider kind, keyed by the `provider` argument
# passed to `ProviderNotConfiguredError`.
_PROVIDER_SECTIONS: dict[str, str] = {
    "llm": "llm",
    "embedding": "embedding",
    "rerank": "rerank",
    "multimodal_llm": "multimodal",
}


class ProviderNotConfiguredError(ConfigurationError):
    """Raised when a runtime path requires a provider that is not configured.

    Maps to HTTP 422 via the FastAPI exception handler; the message is
    directly user-facing and points at the toml file for remediation.

    Args:
        provider: Which provider is missing. One of ``"llm"``,
            ``"embedding"``, ``"rerank"``, ``"multimodal_llm"``.
        feature: Optional user-facing feature that required this
            provider (e.g. ``"knowledge"``, ``"agent_hybrid"``).
        alternative_hint: Optional alternative workaround the user can
            take without configuring the missing provider (e.g. flip
            ``enable_llm_rerank=true`` to use the LLM lane).
    """

    def __init__(
        self,
        provider: str,
        feature: str | None = None,
        alternative_hint: str | None = None,
    ) -> None:
        self.provider = provider
        self.feature = feature
        self.alternative_hint = alternative_hint
        section = _PROVIDER_SECTIONS.get(provider, provider)
        field_label = f"Provider '{provider}'"
        if feature:
            field_label += f" (required by {feature})"
        message = missing_config_error(field_label, section)
        if alternative_hint:
            message += f" Alternative: {alternative_hint}"
        super().__init__(message)


# ---------------------------------------------------------------------------
# Backward compatibility aliases
# ---------------------------------------------------------------------------

# Renamed in v0.2 — old names kept for external consumers.
DocumentAlreadyExistsError = DuplicateDocumentError
ValidationError = InvalidInputError


class LLMNotConfiguredError(RuntimeError):
    """Raised when an LLM section is missing ``api_key`` or ``base_url``.

    A ``RuntimeError`` rather than an ``AppError``: it is raised while the
    application is assembled and by use cases that need a model. The HTTP
    API answers it with 422 ``PROVIDER_NOT_CONFIGURED``, like
    :class:`ProviderNotConfiguredError`. It lives here so a use case can
    raise it without depending on the LLM provider package.
    """
