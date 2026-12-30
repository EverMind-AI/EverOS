"""Application settings.

Loaded by :func:`load_settings`. Source priority (later wins):

    1. ``config/default.toml`` (shipped values; lowest priority)
    2. ``<root>/everos.toml`` (user config; optional; ``<root>`` resolved by
       :func:`resolve_root`)
    3. ``EVEROS_<SECTION>__<KEY>`` environment variables
    4. Init args passed programmatically (highest priority)

The memory root is resolved by :func:`resolve_root`:
``explicit arg > EVEROS_ROOT env > ~/.everos``.

The settings tree mirrors the TOML structure: ``settings.sqlite.busy_timeout_ms``
maps to ``[sqlite].busy_timeout_ms`` and to ``EVEROS_SQLITE__BUSY_TIMEOUT_MS``.

``load_settings`` is ``functools.cache``-d so callers in hot paths (e.g.
:mod:`everos.core.utils.datetime`) don't re-parse the TOML on every
call. Tests that mutate environment variables must call
``load_settings.cache_clear()`` after the mutation to invalidate.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Iterable, Mapping
from enum import StrEnum
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from everos.core.utils.redact import redact_url

from .providers import ProviderName, ProviderReference, ProviderSettings

_DEFAULT_TOML_PATH = Path(__file__).parent / "default.toml"
_DEFAULT_ROOT = Path("~/.everos")


def resolve_root(explicit: str | None = None) -> Path:
    """Resolve the memory-root path.

    Priority: explicit arg > EVEROS_ROOT env > ~/.everos default.

    Args:
        explicit: Caller-supplied path string (e.g. from ``--root`` CLI flag).

    Returns:
        Absolute resolved path to the memory root.
    """
    if explicit:
        return Path(explicit).expanduser().resolve()
    from_env = os.environ.get("EVEROS_ROOT")
    if from_env:
        return Path(from_env).expanduser().resolve()
    return _DEFAULT_ROOT.expanduser().resolve()


ResponseFormatMode = Literal["json_schema", "json_object", "prompt_only"]
"""How an LLM section asks its endpoint for JSON; see
:attr:`LLMClientSettings.response_format_mode`."""


class MemorySettings(BaseModel):
    """Memory configuration."""

    timezone: str = "UTC"
    """Effective timezone for date buckets and timestamps.

    Default ``"UTC"``. Override via ``[memory] timezone = "..."`` in
    TOML or ``EVEROS_MEMORY__TIMEZONE`` env var. Validated against
    :class:`zoneinfo.ZoneInfo` at load time, so an invalid name fails
    fast (no silent fallback). This is the **sole** source of truth for
    the project's effective timezone — the OS ``TZ`` env var is *not*
    consulted, keeping the configuration deterministic.
    """

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"invalid timezone: {redact_url(v)!r}") from exc
        return v


class ApiSettings(BaseModel):
    """HTTP API server bind configuration.

    Default ``host = "127.0.0.1"`` keeps the server on loopback only,
    matching the threat model in ``SECURITY.md``: EverOS ships **no
    built-in authentication**, so binding to a routable interface
    (``0.0.0.0`` etc.) without your own gateway / auth layer in front
    is unsupported.

    A browser can still reach a loopback server: a page of another site can
    send it requests, and DNS rebinding can make such a page same-origin with
    it. Requests are therefore refused when their ``Host`` is a public domain
    name not listed in ``allowed_hosts``, or when they carry the ``Origin`` of
    another site not listed in ``cors_origins``.

    Env binding:
        EVEROS_API__HOST
        EVEROS_API__PORT
        EVEROS_API__ALLOWED_HOSTS   (JSON list, e.g. '["memory.example.com"]')
        EVEROS_API__CORS_ORIGINS    (JSON list, e.g. '["http://localhost:3000"]')
    """

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    allowed_hosts: list[str] = []
    """Public domain names this server is reached under, such as a reverse
    proxy's (``"*"`` accepts any). IP addresses, single-label names and the
    reserved ``localhost`` / ``internal`` / ``test`` / ``invalid`` /
    ``home.arpa`` domains are always accepted.

    Entries are bare host names, lower-cased at load; an entry with a scheme,
    path or port is rejected instead of silently never matching (the guard
    compares the name without its port)."""
    cors_origins: list[str] = []
    """Browser origins (``scheme://host[:port]``) allowed to call the API from
    another site, such as a local web UI. Empty: none. ``"*"`` is rejected:
    the API has no authentication, so it would let every site read, write and
    purge memories.

    Entries are normalised (lower case, no trailing ``/``, no default port) so
    the cross-site guard and CORS compare the string a browser sends; an entry
    with a path, query, fragment, userinfo or no scheme is rejected at load
    time instead of silently never matching."""

    @field_validator("allowed_hosts")
    @classmethod
    def _normalise_hosts(cls, v: list[str]) -> list[str]:
        out = []
        for raw in v:
            host = raw.strip().lower()
            if host == "*":
                out.append(host)
                continue
            try:
                parts = urlsplit(f"//{host}")
                port = parts.port
            except ValueError:
                port = parts = None
            if (
                not host
                or parts is None
                or any(c in host for c in "/@?#")
                or port is not None
                or parts.hostname != host.strip("[]")
            ):
                raise ValueError(
                    f"allowed_hosts entry {redact_url(raw)!r} is not a host name; "
                    "list the "
                    "bare name without scheme, path or port, e.g. memory.example.com"
                )
            out.append(parts.hostname)
        return out

    @field_validator("cors_origins")
    @classmethod
    def _normalise_origins(cls, v: list[str]) -> list[str]:
        out = []
        for raw in v:
            origin = raw.strip().rstrip("/").lower()
            if origin == "*":
                raise ValueError(
                    'cors_origins entry "*" is not allowed: EverOS has no '
                    "authentication, so it would let every web site read, write "
                    "and purge memories; list the origins that need access"
                )
            parts = urlsplit(origin)
            try:
                port = parts.port
            except ValueError:
                port = -1
            if (
                parts.scheme not in ("http", "https")
                or not parts.hostname
                or port == -1
                or "@" in parts.netloc
                or parts.path
                or parts.query
                or parts.fragment
                or "#" in origin
            ):
                raise ValueError(
                    f"cors_origins entry {redact_url(raw)!r} is not an origin; use "
                    "scheme://host[:port], e.g. http://localhost:3000"
                )
            if (parts.scheme, port) in (("http", 80), ("https", 443)):
                origin = origin.rsplit(":", 1)[0]
            out.append(origin)
        return out


class SqliteSettings(BaseModel):
    """SQLite tunables applied as PRAGMAs on every new connection."""

    journal_mode: Literal["WAL", "DELETE", "MEMORY", "OFF", "TRUNCATE", "PERSIST"] = (
        "WAL"
    )
    synchronous: Literal["FULL", "NORMAL", "OFF", "EXTRA"] = "NORMAL"
    foreign_keys: bool = True
    temp_store: Literal["DEFAULT", "FILE", "MEMORY"] = "MEMORY"
    busy_timeout_ms: int = Field(default=5000, ge=0)
    pool_size: int = Field(default=5, ge=1)
    """Connections the pool keeps open. SQLAlchemy's own default; named here so
    the next two are tunable alongside it rather than inherited invisibly."""
    max_overflow: int = Field(default=10, ge=0)
    """Extra connections allowed above ``pool_size`` under load."""
    pool_timeout_seconds: float = Field(default=30.0, gt=0)
    """How long a caller waits for a free connection before raising.

    The reason this is configurable rather than left at the library default: a
    checkout that never returns turns every later caller into a silent hang. Two
    benchmark servers died exactly that way -- aiosqlite connection threads grew
    from a steady 6-10 to 20 and 58, with 7 and 22 of them parked inside
    ``aiosqlite``'s connect path, and every SQLite file stopped being written
    (one froze for 3h33m, the other 2h17m). Neither process was dead: HTTP still
    answered, the event loop still ran, and the OME queue simply stopped
    draining because no strategy could persist its own result. A bounded wait
    converts that into a loud, retryable error instead.
    """
    pool_recycle_seconds: int = Field(default=1800, ge=-1)
    """Discard and reopen a connection older than this; ``-1`` disables.

    A leaked-but-idle connection is reclaimed on its next checkout attempt
    instead of being held for the life of the process."""
    pool_pre_ping: bool = True
    """Verify a pooled connection is alive before handing it out.

    Costs one round trip per checkout against a local file; buys detection of
    connections whose underlying aiosqlite thread is no longer serviceable --
    the state both stalled servers were in."""
    journal_size_limit_bytes: int = Field(default=64 * 1024 * 1024, ge=0)
    cache_size_kb: int = Field(default=2048, ge=0)


class LLMTask(StrEnum):
    """A place the application calls an LLM; each has an optional ``[llm.<task>]``.

    The values are a stable configuration interface -- section names in
    ``everos.toml`` and ``EVEROS_LLM__<TASK>__<FIELD>`` variables -- so renaming
    one breaks every config that sets it.
    """

    BOUNDARY = "boundary"
    LANGUAGE = "language"
    EPISODE = "episode"
    SUMMARY = "summary"
    ATOMIC_FACT = "atomic_fact"
    PROFILE = "profile"
    REFLECTION = "reflection"
    AGENT_CASE = "agent_case"
    AGENT_SKILL = "agent_skill"
    KNOWLEDGE = "knowledge"
    SEARCH = "search"
    DECIDER = "decider"


LLM_TASK_DEFAULTS: Final[Mapping[LLMTask, Mapping[str, Any]]] = MappingProxyType(
    {
        LLMTask.LANGUAGE: MappingProxyType(
            {
                "temperature": 0.0,
                "max_tokens": 64,
                "timeout_seconds": 3.0,
                "sdk_max_retries": 0,
                "invalid_reply_retries": 0,
            }
        ),
        LLMTask.DECIDER: MappingProxyType(
            {
                "timeout_seconds": 60.0,
                "sdk_max_retries": 0,
                "invalid_reply_retries": 1,
            }
        ),
    }
)
"""Fields a task takes from its own default, not from ``[llm]``, when its section
leaves them unset.

The language decision runs in the write path, before every memcell's episode.
A failed call falls back to the source script for a clearly Chinese or Japanese
conversation, and otherwise leaves the episode's language to the episode model.
So it gets one bounded attempt: the reply is a one-word label (64 tokens, no room
for a model that thinks first), and a slow or unusable reply is given up after
3 seconds rather than resent -- the SDK retries are 0 so the deadline is the
whole wait. A reply cut off at the 64-token cap is still sent once more, as for
every task: ``truncated_reply_retries`` has no task default.

The decider runs inside a search request, so one round's deadline and retry
budget are bounded by the caller waiting on it, not by ``[llm]``'s
background-extraction values. The values are the ones ``[decider]`` shipped
with. The output cap is not among them: the decider inherits ``[llm]``'s
``max_tokens``, so a model that thinks before it answers has room to.
``sdk_max_retries`` is 0 because ``[decider].retries`` already retries
at its own layer and the two multiply -- four decider attempts times three SDK
requests against a 60s deadline was a 728s round."""


def _blank_to_none(value: object) -> object:
    """Read a blank string as an absent value, so the field inherits.

    A config template's ``api_key = ""`` must not mask the key it inherits.
    """
    if isinstance(value, SecretStr):
        return value if value.get_secret_value() else None
    return None if value == "" else value


def _reject_unknown_keys(
    data: object, section: str, valid: Mapping[str, Iterable[str]]
) -> None:
    """Fail on a key ``section`` does not define, listing every valid one.

    Args:
        data: The raw section, before field validation.
        section: The section's TOML name, for the message.
        valid: Valid key names by kind (e.g. ``"fields"``, ``"tasks"``).

    Raises:
        ValueError: ``data`` is a mapping with a key outside ``valid``.
    """
    if not isinstance(data, Mapping):
        return
    known = {name for names in valid.values() for name in names}
    unknown = sorted(str(key) for key in data if key not in known)
    if unknown:
        listing = "; ".join(
            f"{kind}: {', '.join(names)}" for kind, names in valid.items()
        )
        raise ValueError(
            f"unknown key {', '.join(map(repr, unknown))} in [{section}]; "
            f"valid {listing}"
        )


class LLMClientSettings(BaseModel):
    """Everything one LLM client is built from.

    ``[llm]`` (:class:`LLMSettings`) holds these for every task, and an
    ``[llm.<task>]`` section (:class:`LLMTaskSettings`) can override any of
    them for one task. Provider-agnostic field names -- the project follows the
    OpenAI API protocol, so any OpenAI-compatible endpoint plugs in via
    ``base_url``.
    """

    model_config = ConfigDict(extra="forbid")

    model: str = "gpt-4.1-mini"
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, repr=False)
    timeout_seconds: float = Field(default=60.0, gt=0)
    """Per-request deadline handed to the algo client.

    Matches the algo default, so leaving it alone changes nothing. It exists
    because extraction latency is a property of the endpoint, not of this
    project: a hosted frontier model answers an extraction prompt in seconds,
    while a self-hosted mid-size model on a shared gateway can take minutes for
    the same prompt. Without this the deadline was unreachable from config, and
    a slow endpoint could only fail -- three attempts, three timeouts, one
    dead-lettered memory.
    """
    extra: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Provider-specific request fields merged into every chat call.

    An escape hatch for what the OpenAI protocol does not cover, kept generic
    because each gateway spells its own knobs differently. The case it was added
    for: a reasoning model served over an OpenAI-compatible endpoint keeps
    thinking by default, and thinking is billed against ``max_tokens`` -- so an
    extraction call can spend its entire budget reasoning and return an empty
    ``content``, which reads downstream as "the model found no facts" rather
    than as a misconfiguration.

    **Non-standard fields must be nested under ``extra_body``.** These entries
    are passed as keyword arguments to the OpenAI SDK's ``create()``, which
    raises ``TypeError`` on an unrecognised top-level name and forwards only
    ``extra_body`` into the request JSON. Getting this wrong fails loudly at the
    first call, which is the good case; getting it *absent* is the quiet one::

        EVEROS_LLM__EXTRA='{"extra_body":
            {"chat_template_kwargs": {"enable_thinking": false}}}'

    Measured on one gateway with an atomic-facts prompt: nested = 12.7s and 2264
    characters, bare = ``TypeError``, omitted = 42.4s and **zero** characters.

    Merged under the per-call ``extra``, so a caller can still override a key.
    """

    response_format_mode: ResponseFormatMode = "json_schema"
    """How the reply format is requested from the endpoint.

    ``json_schema`` sends the strict schema of the operator's reply model,
    ``json_object`` sends JSON mode, ``prompt_only`` sends neither and relies on
    the prompt (the reply is still JSON, and is still validated locally). It is
    a deployment choice because endpoint support differs: everalgo's contract
    (``llm-contract.md`` §7.2) measured 24 of 32 OpenRouter endpoints for one
    model accepting a strict schema, 29 accepting JSON mode, and all 32 with
    neither -- and sending a format the provider lacks reroutes the request.
    """
    invalid_reply_retries: int = Field(default=1, ge=0)
    """Extra attempts of the identical request after a reply that fails
    validation against the operator's model, has no choice, or was aborted by
    the server. Bounded here, cheaply, rather than by rerunning the whole
    operator; ``0`` hands the first failure straight to the caller."""
    truncated_reply_retries: int = Field(default=1, ge=0)
    """Extra attempts of the identical request after a reply that reached the
    output cap (``finish_reason`` ``length``), counted apart from
    ``invalid_reply_retries``. A sampled reply that ran away to the cap usually
    finishes when sent again; one that is long by nature reaches it again, which
    only a larger ``max_tokens`` fixes -- a retry never raises it. ``0`` hands
    the cut-off reply straight to the caller."""
    temperature: float | None = None
    """Sampling temperature sent when an operator's call names none.

    A default, never an override: everalgo's agentic retrieval sets its own
    temperatures per call and keeps them. That is why it is a field and not an
    ``extra`` entry -- ``extra`` is merged last and would overwrite them.
    ``None`` leaves it out of the request."""
    max_tokens: int | None = Field(default=None, ge=1)
    """Output cap sent when an operator's call names none; ``None`` leaves it
    out of the request. A reasoning model bills its thinking against it."""
    sdk_max_retries: int | None = Field(default=None, ge=0)
    """Transport retries inside the OpenAI SDK; ``None`` keeps the SDK default.
    They multiply with ``invalid_reply_retries``, ``truncated_reply_retries``
    and any retry an operator layers on top."""


class LLMClientOverrides(ProviderReference):
    """Optional connection and request fields inherited by chat and parser tasks."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    model: str | None = None
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, repr=False)
    timeout_seconds: float | None = Field(default=None, gt=0)
    extra: dict[str, Any] | None = Field(default=None, repr=False)
    response_format_mode: ResponseFormatMode | None = None
    invalid_reply_retries: int | None = Field(default=None, ge=0)
    truncated_reply_retries: int | None = Field(default=None, ge=0)
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    sdk_max_retries: int | None = Field(default=None, ge=0)

    @field_validator("model", "api_key", "base_url", mode="before")
    @classmethod
    def _blank_inherits(cls, value: object) -> object:
        return _blank_to_none(value)


class LLMTaskSettings(LLMClientOverrides):
    """One task's ``[llm.<task>]``: any of ``[llm]``'s fields, for that task only.

    Every field defaults to ``None``, meaning "inherit from ``[llm]``", and
    each field is decided on its own: a section that names only ``model`` keeps
    ``[llm]``'s endpoint, key and ``extra``. ``extra`` is one value -- written,
    it replaces ``[llm].extra`` whole; it is never merged key by key. A blank
    ``model``, ``api_key`` or ``base_url`` inherits too. Field meanings are
    those of :class:`LLMClientSettings`.
    """

    @model_validator(mode="before")
    @classmethod
    def _known_keys_only(cls, data: object) -> object:
        _reject_unknown_keys(data, "llm.<task>", {"fields": cls.model_fields})
        return data


RETIRED_LLM_TASKS: Final[Mapping[str, str]] = MappingProxyType(
    {"foresight": "foresight extraction was removed after 1.7.0"}
)
"""``[llm.<task>]`` sections of tasks that no longer exist, and why.

Users' configs still carry them: such a section is dropped with a startup
warning (``llm.task.retired``) instead of failing the load like an unknown one.
"""


class LLMSettings(LLMClientSettings, ProviderReference):
    """``[llm]``: the LLM every task uses, and an optional section per task.

    Configuring ``[llm]`` alone runs everything. A task section
    (:class:`LLMTaskSettings`) overrides any field for that one task; what it
    leaves unset comes from ``[llm]``, except the language and decider fields
    listed in :data:`LLM_TASK_DEFAULTS`. The section names are
    :class:`LLMTask`'s values; an unknown section or field fails the load,
    naming the valid ones, except a retired task's (:data:`RETIRED_LLM_TASKS`),
    which is dropped and reported in :attr:`retired_tasks`.

    Env binding (via parent ``Settings``):
        EVEROS_LLM__MODEL, EVEROS_LLM__API_KEY, EVEROS_LLM__BASE_URL ... one
        per :class:`LLMClientSettings` field
        EVEROS_LLM__<TASK>__<FIELD>, e.g. EVEROS_LLM__BOUNDARY__MODEL
    """

    boundary: LLMTaskSettings = LLMTaskSettings()
    """Boundary detection: cutting a session's messages into memcells."""
    language: LLMTaskSettings = LLMTaskSettings()
    """Naming each memcell's conversation language, which its episode and the
    extractions after it are written in."""
    episode: LLMTaskSettings = LLMTaskSettings()
    """Episode extraction from each memcell."""
    summary: LLMTaskSettings = LLMTaskSettings()
    """The episode's display summary, written offline from the stored episode
    (the ``summarize_episode`` strategy) over the placeholder it is stored with."""
    atomic_fact: LLMTaskSettings = LLMTaskSettings()
    """Atomic-fact extraction."""
    profile: LLMTaskSettings = LLMTaskSettings()
    """User-profile extraction."""
    reflection: LLMTaskSettings = LLMTaskSettings()
    """Episode reflection."""
    agent_case: LLMTaskSettings = LLMTaskSettings()
    """Agent-case extraction, and the case gate when it is enabled."""
    agent_skill: LLMTaskSettings = LLMTaskSettings()
    """Agent-skill extraction and skill clustering."""
    knowledge: LLMTaskSettings = LLMTaskSettings()
    """Topic extraction from uploaded knowledge documents."""
    search: LLMTaskSettings = LLMTaskSettings()
    """Search-time calls: agentic retrieval and the LLM rerank lane."""
    decider: LLMTaskSettings = LLMTaskSettings()
    """The multi-round retrieval decider (``llm_multiround``). Replaces the LLM
    fields of ``[decider]``, which are still read (see :class:`DeciderSettings`)."""

    _retired_tasks: tuple[str, ...] = PrivateAttr(default=())

    @property
    def retired_tasks(self) -> tuple[str, ...]:
        """Retired task sections this load dropped, for the startup warning."""
        return self._retired_tasks

    @model_validator(mode="wrap")
    @classmethod
    def _known_keys_only(
        cls, data: object, handler: ModelWrapValidatorHandler[LLMSettings]
    ) -> LLMSettings:
        if not isinstance(data, Mapping):
            return handler(data)
        retired = tuple(sorted(str(k) for k in data if k in RETIRED_LLM_TASKS))
        data = {k: v for k, v in data.items() if k not in RETIRED_LLM_TASKS}
        _reject_unknown_keys(
            data,
            "llm",
            {"fields": LLMTaskSettings.model_fields, "tasks": list(LLMTask)},
        )
        settings = handler(data)
        settings._retired_tasks = retired
        return settings


class DeciderSettings(BaseModel):
    """``[decider]``: how the multi-round retrieval loop runs.

    The decider's LLM is a task, ``[llm.decider]`` (see :class:`LLMSettings`).
    The LLM fields first below are this section's former spelling of it, still
    read so that existing configs and ``EVEROS_DECIDER__*`` launch scripts keep
    working: each one set applies to the decider unless ``[llm.decider]`` sets
    the same field, and startup logs a deprecation warning. Unset (``None``, or
    blank for ``model`` / ``api_key`` / ``base_url``) they play no part.

    The loop-tuning fields used to exist only as ``EVEROS_LLMMR_*`` environment
    variables read once at import time inside
    :mod:`everos.memory.search.llm_multiround`. That made them undiscoverable -- nothing
    in the config named them, so an operator could not find out they existed, let
    alone set one from a file. They are declared here for the same reason the model
    is: a run's behaviour should be readable off its configuration. The legacy env
    names still win when set, so nothing in flight changes.

    Env binding (via parent ``Settings``):
        EVEROS_DECIDER__MAX_ROUNDS ... and one per loop-tuning field
        EVEROS_DECIDER__MODEL / __API_KEY / __BASE_URL / __TIMEOUT_SECONDS /
        __EXTRA / __MAX_TOKENS / __SDK_MAX_RETRIES / __RESPONSE_FORMAT_MODE /
        __INVALID_REPLY_RETRIES (deprecated: EVEROS_LLM__DECIDER__*)
    """

    # ── deprecated: the decider's LLM, now [llm.decider] ─────────────────
    model: str | None = None
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, repr=False)
    timeout_seconds: float | None = Field(default=None, gt=0)
    extra: dict[str, Any] | None = Field(default=None, repr=False)
    max_tokens: int | None = Field(default=None, ge=1)
    sdk_max_retries: int | None = Field(default=None, ge=0)
    response_format_mode: ResponseFormatMode | None = None
    invalid_reply_retries: int | None = Field(default=None, ge=0)

    @field_validator("model", "api_key", "base_url", mode="before")
    @classmethod
    def _blank_inherits(cls, value: object) -> object:
        return _blank_to_none(value)

    # ── multi-round loop tuning ──────────────────────────────────────────
    max_rounds: int = Field(default=3, ge=1)
    """Hard cap on retrieval rounds. The cost bound: each round is one decider call
    plus one recall per sub-query."""
    seed_topk: int = Field(default=50, ge=1)
    """Round-0 block size -- how many candidates the original question contributes."""
    subq_topk: int = Field(default=20, ge=1)
    """Per-sub-query block size on round >= 1. Narrower than the seed on purpose:
    breadth comes from having several blocks, not from each being large."""
    max_subqueries: int = Field(default=3, ge=1)
    """Breadth cap -- gap-covering sub-queries the decider may issue per round."""
    rrf_k: int = Field(default=60, ge=1)
    """RRF smoothing constant for fusing each sub-query's sparse and dense lists."""
    no_new_core_patience: int = Field(default=1, ge=0)
    """Stop after this many consecutive rounds add no new core (after >= 1 round)."""
    per_subquery_guarantee: int = Field(default=1, ge=0)
    """Final-injection backfill: guarantee this many top non-core candidates per
    sub-query a slot, so every facet keeps coverage instead of being crowded out by
    one strong sub-query."""
    retries: int = Field(default=3, ge=0)
    """Retries on a transient decider failure before falling back to a fixed core."""
    retry_backoff_seconds: float = Field(default=0.5, ge=0)
    """Base delay between decider retries, doubled per attempt. Retrying a reasoning
    decider back-to-back tends to reproduce the same empty completion, so the pause is
    what makes the attempts meaningfully independent."""
    core_overflow: bool = False
    """Let the core-first stage exceed ``top_k`` (the pre-2026-08-06 behaviour).
    Measured at 316/1522 questions (20.8%) returning more items than asked for on
    SubtleMemory, up to 68 for ``top_k=20`` -- which breaks the ``top_k`` contract and
    invalidates any same-budget comparison. Set only to reproduce a pre-fix run."""
    full_text: bool = False
    """Show the decider the full episode text instead of the stored summary.

    Stores disagree about which column holds the full text: some hold a 200-character
    prefix in ``summary`` with the full text in ``episode``. On those, the decider picks
    core from a preview roughly 7x shorter than what the answering model is shown, which
    measurably costs core recall. Default off so an in-flight comparison cannot change
    behaviour mid-run."""
    fallback_core: int = Field(default=3, ge=0)
    """Core size to fall back to when every decider attempt fails.

    Not 0: an empty core silently disables core-first injection -- the very mechanism
    under test -- and is indistinguishable in the output from a decider that chose
    nothing on purpose."""


class SharedProfileFallback(BaseModel):
    """One authorized user and destination, with a dedicated profile source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    app_id: str
    user_id: str
    project_id: str
    source_project_id: str

    @field_validator("app_id", "user_id", "project_id", "source_project_id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if value in {".", ".."} or not re.fullmatch(r"[a-zA-Z0-9_.@+-]+", value):
            raise ValueError("expected an exact, path-safe scope ID")
        return value

    @model_validator(mode="after")
    def _validate_projects(self) -> SharedProfileFallback:
        if self.app_id == "default_app" or "default_project" in {
            self.project_id,
            self.source_project_id,
        }:
            raise ValueError("use default instead of a default directory name")
        if self.project_id == self.source_project_id:
            raise ValueError("shared profile source must differ from the destination")
        return self


class ProfileSettings(BaseModel):
    """User-profile extraction (the ``extract_user_profile`` strategy).

    The LLM it runs on is ``[llm.profile]``, like every other task's.

    Env binding (via parent ``Settings``):
        EVEROS_PROFILE__MAX_EPISODES_PER_CALL
    """

    shared_fallbacks: list[SharedProfileFallback] = Field(default_factory=list)
    """Opt-in, single-hop fallback for user profile recall in named projects."""

    @model_validator(mode="after")
    def _validate_fallbacks(self) -> ProfileSettings:
        targets = {(r.app_id, r.user_id, r.project_id) for r in self.shared_fallbacks}
        if len(targets) != len(self.shared_fallbacks):
            raise ValueError(
                "only one shared profile source per destination is allowed"
            )
        return self

    max_episodes_per_call: int = Field(default=10, gt=0)
    """Most episodes one extraction call folds, the triggering one included.
    Episodes are folded one owner at a time; a run also folds that owner's newer
    episodes still waiting, and their own runs then find nothing left to do, so a
    backlog drains in about ``1 / max_episodes_per_call`` of the calls. Larger
    means fewer, longer calls and a longer prompt; 1 folds each episode alone."""


class VisionSettings(LLMClientOverrides):
    """Visual parsing defaults and per-ingress file overrides."""

    add_image: LLMClientOverrides = LLMClientOverrides()
    add_pdf: LLMClientOverrides = LLMClientOverrides()
    knowledge_image: LLMClientOverrides = LLMClientOverrides()
    knowledge_pdf: LLMClientOverrides = LLMClientOverrides()


class AudioSettings(LLMClientOverrides):
    """Audio parsing defaults and per-ingress overrides."""

    add: LLMClientOverrides = LLMClientOverrides()
    knowledge: LLMClientOverrides = LLMClientOverrides()


class MultimodalSettings(LLMClientSettings, ProviderReference):
    """Multimodal parsing LLM config (everalgo-parser).

    Default client mirroring ``[llm]``. The model must accept multimodal
    ``image_url`` parts (image / pdf / audio); it is kept independent from
    the main ``[llm]`` so parsing can target a vision/audio-capable
    endpoint without affecting boundary / extraction.

    Env binding (via parent ``Settings``):
        EVEROS_MULTIMODAL__MODEL
        EVEROS_MULTIMODAL__API_KEY
        EVEROS_MULTIMODAL__BASE_URL
        EVEROS_MULTIMODAL__MAX_CONCURRENCY
        EVEROS_MULTIMODAL__FILE_URI_ALLOW_DIRS
        EVEROS_MULTIMODAL__FILE_URI_MAX_BYTES
        EVEROS_MULTIMODAL__URI_ALLOW_HOSTS
        EVEROS_MULTIMODAL__URI_MAX_BYTES
        EVEROS_MULTIMODAL__URI_PROXY
    """

    # A rejected value is not echoed: api_key and uri_proxy carry credentials.
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    vision: VisionSettings = VisionSettings()
    audio: AudioSettings = AudioSettings()
    model: str = "google/gemini-3.8-flash"
    max_concurrency: int = 4

    # ``file://`` content-item support (read locally by EverOS, not everalgo).
    file_uri_allow_dirs: list[str] = []
    """Base dirs ``file://`` uris may be read from. Empty (the default) refuses
    every ``file://`` uri; list directories to opt in."""
    file_uri_max_bytes: int = 50 * 1024 * 1024
    """Max size (bytes) of a ``file://`` asset; larger files are rejected."""

    # ``http(s)`` content items (fetched by EverOS, then parsed by everalgo).
    uri_allow_hosts: list[str] = []
    """Host names and networks (CIDR, e.g. ``10.0.0.0/8``) an ``http(s)`` uri
    may reach although they are private. Empty (the default): only public
    addresses are fetched; loopback, private, link-local (cloud metadata) and
    reserved addresses are refused, on every redirect too."""
    uri_max_bytes: int = Field(default=50 * 1024 * 1024, ge=1)
    """Max size (bytes) of a fetched ``http(s)`` body; larger ones are refused."""
    uri_proxy: SecretStr | None = None
    """HTTP proxy ``http(s)`` uris are fetched through, for a network that has
    no direct way out (``http://user:pass@proxy.corp:3128``). Unset (the
    default): EverOS connects directly to the address it checked and ignores
    ``HTTP_PROXY`` / ``HTTPS_PROXY``. Set, the proxy resolves and connects, so
    what it can reach decides what a uri can reach: use an egress proxy that
    refuses private addresses. Hosts that resolve locally are still checked."""

    @field_validator("uri_allow_hosts")
    @classmethod
    def _normalise_uri_hosts(cls, v: list[str]) -> list[str]:
        """Each entry is a CIDR network or a bare host name.

        Anything else (a URL, a port, a bad prefix) would never match, so it
        fails at load time instead.
        """
        out = []
        for raw in v:
            entry = raw.strip().lower()
            try:
                out.append(str(ipaddress.ip_network(entry, strict=False)))
                continue
            except ValueError:
                pass
            if not entry or any(c in entry for c in "/:@?#[] "):
                raise ValueError(
                    f"uri_allow_hosts entry {redact_url(raw)!r} is neither a host name "
                    "nor a "
                    "CIDR network; use e.g. docs.corp or 10.0.0.0/8"
                )
            out.append(entry)
        return out

    @field_validator("uri_proxy", mode="before")
    @classmethod
    def _blank_proxy(cls, v: object) -> object:
        return _blank_to_none(v)

    @field_validator("uri_proxy")
    @classmethod
    def _check_proxy(cls, v: SecretStr | None) -> SecretStr | None:
        if v is None:
            return v
        parts = urlsplit(v.get_secret_value().strip())
        try:
            port = parts.port
        except ValueError:
            port = -1
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or port == -1
            or parts.path not in ("", "/")
            or parts.query
            or parts.fragment
        ):
            raise ValueError(
                "uri_proxy is not a proxy URL; use scheme://[user:pass@]host:port, "
                "e.g. http://proxy.corp:3128"
            )
        return SecretStr(v.get_secret_value().strip())


class EmbeddingSettings(ProviderReference):
    """Embedding client configuration.

    OpenAI-compatible embedding endpoint. ``model`` / ``api_key`` /
    ``base_url`` are required at runtime when the embedding capability
    is enabled; the runtime knobs (``timeout`` etc.) have sensible
    defaults.

    Env binding:
        EVEROS_EMBEDDING__MODEL
        EVEROS_EMBEDDING__API_KEY
        EVEROS_EMBEDDING__BASE_URL
        EVEROS_EMBEDDING__DIMENSIONS
        EVEROS_EMBEDDING__TIMEOUT_SECONDS
        EVEROS_EMBEDDING__MAX_RETRIES
        EVEROS_EMBEDDING__BATCH_SIZE
        EVEROS_EMBEDDING__MAX_CONCURRENT
        EVEROS_EMBEDDING__QUERY_MAX_CONCURRENT
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    model: str | None = None
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, repr=False)
    dimensions: int | None = None
    """API-level ``dimensions`` parameter for MRL-capable models.
    When set, passed to the embedding API so the server truncates
    with proper re-normalization. When ``None`` (default), the
    parameter is omitted and client-side truncation to ``dim``
    handles dimension alignment."""
    dim: int = Field(default=1024, ge=1)
    """Width of the ``vector`` column in every index table.

    The embedding model must return **at least** this many dimensions; a
    longer vector is truncated to this width, which only preserves recall
    for Matryoshka-trained models. A shorter one is refused at startup.
    Changing it invalidates every stored vector, so the index has to be
    rebuilt (``everos cascade rebuild``)."""
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    batch_size: int = Field(default=10, ge=1)
    max_concurrent: int = Field(default=10, ge=1)
    query_max_concurrent: int = Field(default=16, ge=1)
    """Concurrency budget reserved for interactive query embeds, separate
    from ``max_concurrent``, which the cascade's background writes draw on.

    Sharing one budget means a burst of writes queues ahead of the query a
    user is waiting on. Measured under three concurrent writers: vector
    search p50 48 s on the shared budget, against 0.49 s for the keyword
    leg, which needs no embedding at all (issue #473). Total in-flight
    requests to the endpoint are ``max_concurrent + query_max_concurrent``;
    lower this if the endpoint is rate-limited.

    Each hybrid or vector search holds one slot for one embedding call,
    so the sustainable search rate is about this value divided by the
    endpoint's per-call latency: at 4 and a remote endpoint answering in
    ~0.45 s, hybrid search capped near 9 requests/s and a steady 10/s
    queued without bound (p50 64 s); at 16 the same load held p50 0.42 s,
    p95 1.45 s. Size it as searches per second x per-call latency, with
    headroom."""


class RerankSettings(ProviderReference):
    """Rerank client configuration.

    Unlike LLM / embedding (single OpenAI-compatible shape), rerank API
    schemas differ between providers — DeepInfra uses ``POST {base_url}/
    {model}`` with a custom body, vLLM uses ``POST {base_url}/rerank``
    with ``{model, query, documents}``. Inline routes set ``provider``.
    A named endpoint supplies its format unless explicitly constrained.

    Env binding:
        EVEROS_RERANK__PROVIDER
        EVEROS_RERANK__MODEL
        EVEROS_RERANK__API_KEY
        EVEROS_RERANK__BASE_URL
        EVEROS_RERANK__TIMEOUT_SECONDS
        EVEROS_RERANK__MAX_RETRIES
        EVEROS_RERANK__BATCH_SIZE
        EVEROS_RERANK__MAX_CONCURRENT
    """

    provider: Literal["deepinfra", "vllm", "dashscope"] = "deepinfra"
    model: str | None = None
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, repr=False)
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    batch_size: int = Field(default=10, ge=1)
    max_concurrent: int = Field(default=50, ge=1)


class BoundaryDetectionSettings(BaseModel):
    """How a session's buffered messages are cut into memcells.

    The hard limits apply to ``batch`` only; ``step`` keeps everalgo's own step
    defaults. Every other cutting parameter is everalgo's ``BoundaryDetector``
    default.

    Env binding:
        EVEROS_BOUNDARY_DETECTION__STRATEGY
        EVEROS_BOUNDARY_DETECTION__HARD_TOKEN_LIMIT
        EVEROS_BOUNDARY_DETECTION__HARD_MSG_LIMIT
    """

    hard_token_limit: int = Field(default=65536, ge=1)
    """``batch``: leading segments are cut without the model until the chat
    messages left hold fewer tokens than this."""
    hard_msg_limit: int = Field(default=500, ge=1)
    """``batch``: likewise, until fewer chat messages than this are left."""
    strategy: Literal["batch", "step"] = "batch"
    """``batch`` asks the model once per call for every cut in the buffer
    (``BoundaryDetector.adetect_batch``). ``step`` asks once per message
    whether it starts a new episode (``BoundaryDetector.adetect_step``), as the
    EverAlgo LoCoMo reference run does. ``step`` handles chat messages only; a
    tool row fails the call, so it suits ``[memorize] mode = "chat"``."""


class AsyncQueueSettings(BaseModel):
    """``async_mode`` memorize queue (``[memorize.async_queue]``).

    With ``enabled`` off, ``async_mode=true`` requests run synchronously; the
    worker still drains rows accepted earlier. Up to ``max_concurrency``
    batches are delivered at once, never two from one session: a session's
    batches run in arrival order, sessions run side by side, so one slow
    session does not hold up the others; ``1`` serialises everything. The
    three caps bound the queue: a session
    over ``max_pending_per_session`` or a process over ``max_pending_total``
    rejects new rows with 429, and a body over ``max_payload_bytes`` with
    413. A delivered row drops its body at once, so pending and delivered rows
    stay around ``max_pending_total * max_payload_bytes``. A failed row keeps
    its body for re-sending, but only the newest failed bodies up to
    ``max_failed_payload_bytes`` in total; older ones are emptied (the row and
    its ``last_error`` stay). SQLite does not shrink the file after a purge.
    The caps are checked without a lock, so concurrent requests overshoot a
    little.

    A row that fails ``max_attempts`` times (``retry_backoff_seconds``
    apart) is marked ``failed`` and skipped so one bad batch cannot hold
    up its session. The default is a single attempt: ``memorize()`` is
    not atomic (boundary detection writes memcells and consumes the
    session buffer before extraction runs), so re-running a batch after a
    partial failure duplicates memcells or reports success with the
    episode missing. Raise it only where that is acceptable. A row that was
    in flight when the process died is requeued and replayed on the next
    start (at-least-once); one that has been replayed ``max_replays`` times
    without ever finishing is marked ``failed`` instead, so a batch that
    kills the process cannot crash-loop it forever. Every row, whatever its
    status, is deleted ``row_retention_hours`` (default seven days) after
    it was created.

    Env binding:
        EVEROS_MEMORIZE__ASYNC_QUEUE__ENABLED
        EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_CONCURRENCY
        EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_PENDING_PER_SESSION
        EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_PENDING_TOTAL
        EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_PAYLOAD_BYTES
        EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_FAILED_PAYLOAD_BYTES
        EVEROS_MEMORIZE__ASYNC_QUEUE__SCAN_INTERVAL_SECONDS
        EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_ATTEMPTS
        EVEROS_MEMORIZE__ASYNC_QUEUE__RETRY_BACKOFF_SECONDS
        EVEROS_MEMORIZE__ASYNC_QUEUE__MAX_REPLAYS
        EVEROS_MEMORIZE__ASYNC_QUEUE__ROW_RETENTION_HOURS
    """

    enabled: bool = True
    max_concurrency: int = Field(default=4, ge=1)
    max_pending_per_session: int = Field(default=50, ge=1)
    max_pending_total: int = Field(default=200, ge=1)
    max_payload_bytes: int = Field(default=4 * 1024 * 1024, ge=1)
    max_failed_payload_bytes: int = Field(default=64 * 1024 * 1024, ge=0)
    scan_interval_seconds: float = Field(default=5.0, gt=0)
    max_attempts: int = Field(default=1, ge=1)
    retry_backoff_seconds: float = Field(default=2.0, ge=0)
    max_replays: int = Field(default=3, ge=1)
    row_retention_hours: float = Field(default=7 * 24.0, gt=0, le=366 * 24.0)


class InputLogSettings(BaseModel):
    """``/add`` input log (``[memorize.input_log]``).

    Enabled by default now that session deletion and purge remove the
    corresponding lines (issue #537).
    """

    enabled: bool = True
    retention_days: int = Field(default=30, ge=1)
    max_inline_bytes: int = Field(default=1024 * 1024, ge=1)


class MemorizeSettings(BaseModel):
    """Memorize use-case configuration.

    ``mode`` selects what boundary detection sees and which pipelines are
    dispatched. A service process serves one mode at a time; toggling
    requires a restart.

        - ``"chat"``  -> tool rows are dropped before boundary detection and
          only the user-memory pipeline runs.
        - ``"agent"`` -> tool rows stay in the cells (the model sees only the
          chat messages) and both user-memory + agent-memory pipelines run.

    ``session_lock_timeout_seconds`` caps how long one ``add()`` / ``flush()``
    invocation can hold the per-session lock. Covers boundary LLM call +
    memcell DB writes + (synchronous portion of) pipeline dispatch. Stops
    a stuck LLM from deadlocking subsequent concurrent calls on the same
    session_id: on timeout the outer ``asyncio.timeout`` cancels the task
    and the lock auto-releases.

    ``delete_wait_seconds`` caps how long a memory deletion of one session
    waits for that session's memorize lock (an ``add()`` in progress); past
    it the deletion answers 503 ``SESSION_BUSY`` and deletes nothing.

    ``resume_total_budget_seconds`` bounds the whole startup resume; when it
    expires, the remaining sessions stay eligible for the next start.
    ``resume_session_timeout_seconds`` bounds one session inside that budget.

    Env binding:
        EVEROS_MEMORIZE__MODE
        EVEROS_MEMORIZE__SESSION_LOCK_TIMEOUT_SECONDS
        EVEROS_MEMORIZE__DELETE_WAIT_SECONDS
        EVEROS_MEMORIZE__RESUME_TOTAL_BUDGET_SECONDS
        EVEROS_MEMORIZE__RESUME_SESSION_TIMEOUT_SECONDS
        EVEROS_MEMORIZE__ASYNC_QUEUE__*  (see :class:`AsyncQueueSettings`)
        EVEROS_MEMORIZE__INPUT_LOG__*    (see :class:`InputLogSettings`)
    """

    mode: Literal["chat", "agent"] = "agent"
    session_lock_timeout_seconds: float = Field(default=360.0, gt=0)
    delete_wait_seconds: float = Field(default=10.0, gt=0)
    resume_total_budget_seconds: float = Field(default=30.0, gt=0)
    resume_session_timeout_seconds: float = Field(default=5.0, gt=0)
    async_queue: AsyncQueueSettings = AsyncQueueSettings()
    input_log: InputLogSettings = InputLogSettings()


class AgentMemorySettings(BaseModel):
    """Agent-memory extraction (``[agent_memory]``).

    ``case_gate_enabled`` puts everalgo's correctness gate in front of
    agent-case extraction: the extraction LLM judges whether the
    conversation's work was completed correctly, and only admitted
    conversations become cases (each admitted case then drives skill
    extraction whatever its quality score). It costs one extra LLM call per
    conversation up to the gate's length threshold. Off, cases are admitted
    by everalgo's complexity and value filters, as before. Needs a restart.

    Env binding:
        EVEROS_AGENT_MEMORY__CASE_GATE_ENABLED
    """

    case_gate_enabled: bool = False


class ClusteringSettings(BaseModel):
    """Geometry-clustering tunables.

    Env binding:
        EVEROS_CLUSTERING__THRESHOLD
        EVEROS_CLUSTERING__TIME_WINDOW_DAYS
    """

    threshold: float = Field(default=0.65, gt=0, le=1)
    time_window_days: float = Field(default=7.0, gt=0)


class LanceDBSettings(BaseModel):
    """LanceDB tunables.

    ``read_consistency_seconds``:
      ``None`` (omitted) → no consistency check (highest performance).
      ``0``              → strict consistency (every read).
      ``>0``             → eventual (interval between checks).

    ``index_cache_size_bytes``:
      Upper bound on LanceDB's global *index* cache (``GlobalIndexCache``
      in lance crate). Each cached entry is one opened FTS / vector /
      scalar index reader and **holds the file descriptors of its on-disk
      ``_indices/<uuid>/...`` files**.

      LanceDB's own default is ``None`` (unbounded), which on a long-
      running daemon means every new index UUID created by an
      ``optimize()`` call adds a fresh reader to the cache, and its
      FDs are never released — they leak monotonically until
      ``EMFILE`` (os error 24). Verified locally: 30 optimize cycles
      take FD usage from 0 to ~960 against macOS's default ``ulimit -n``
      of 256 / Linux's 1024.

      Setting a byte cap turns the cache into a real LRU: when it
      exceeds the cap, the oldest readers are dropped, Rust ``Drop``
      runs ``close(fd)``, and the FD pressure resolves itself.

      Cap → steady-state FD upper bound (measured under 30 add+optimize
      cycles with the real ``Episode`` schema and 100-query stress):

      ===========  =================  ===================
      cap          FD upper bound     query latency (100q)
      ===========  =================  ===================
      ``2 MB``     ~45                ~5 ms
      ``4 MB``     ~52                ~3 ms
      ``8 MB``     ~140               ~2.4 ms
      ``16 MB``    ~290               ~2.3 ms   ← default, low limit
      ``32 MB``    ~630               ~1.4 ms
      ``unbound``  >960 (leaks)       ~1.3 ms
      ===========  =================  ===================

      EverOS's measured steady-state working set after a 12 h
      ``rebuild_indexes`` cycle is ~50-100 readers / 3-6 MB resident
      (5 tables × ~7 BM25 columns × ~10 part_N entries each), so
      ``16 MB`` gives ~3× headroom for burst traffic and stale-but-not-
      yet-evicted readers, while the FD ceiling (~290) stays well below
      common ulimits (macOS default 256 needs ``ulimit -n 1024`` first;
      Linux default 1024 is fine out of the box).

      Unset (the default) it is chosen when the connection opens: 64 MB
      when the open-file soft limit is at least 8192 (``everos server
      start`` raises it to 32768 where the hard limit allows), else 16 MB.
      64 MB holds a 161k-row IVF_RQ vector index and its BM25 readers, so
      hybrid search stops re-reading them, and 200 write / optimize /
      retrain rounds kept descriptors flat at 64 MB (2026-11); see
      ``infra.persistence.lancedb._base.connection``. Never more than
      64 MB is chosen: the cap is what bounds the stale readers.

      Set ``EVEROS_LANCEDB__INDEX_CACHE_SIZE_BYTES`` to pin a value, e.g.
      lower under a tight ``ulimit -n`` (containers / dev boxes).

    ``metadata_cache_size_bytes``:
      Upper bound on LanceDB's session metadata cache. An earlier note here
      said this cache was free of FD pressure and could stay unbounded. That
      was wrong, and it is the setting that actually decides whether a
      long-running writer's descriptor count converges.

      Lance keys these entries by dataset *version* (``ManifestKey{version}``),
      so every commit inserts new ones, and ``cleanup`` deleting the files
      underneath does not evict them — upstream ``lance-format/lance#7718``.
      Each surviving entry keeps its index reader, and the reader keeps the
      descriptors of its ``_indices/<uuid>/`` files, which POSIX will not
      release on unlink.

      **This setting chooses where the descriptor count converges.** It is
      not a capacity knob. Descriptors track surviving cache entries, not
      bytes, so the plateau lands at roughly
      ``cap / bytes-per-entry x handles-per-entry``: quadruple the cap and
      the plateau quadruples with it, it just takes proportionally longer
      to get there. Measured on 7 tables with the index cache at 16 MB,
      counting one descriptor per numeric ``lsof`` row:

      ===============  =============  ==========================
      metadata cap     converges at   reached by
      ===============  =============  ==========================
      ``1 MB``         ~216           round 31          ← default
      ``4 MB``         814            round 125
      unbounded        never          607 and climbing at 80
      ===============  =============  ==========================

      So size it from the descriptor ceiling you can afford, not from how
      much room the cache "needs". 1 MB leaves roughly 4x headroom under
      Linux's default ``ulimit -n`` of 1024. Raising it for a deployment
      whose manifests genuinely do not fit means raising ``ulimit -n`` by
      the same factor.

      Query latency was flat across every cap tried (BM25 2.0-2.9 ms,
      vector 3.9-4.5 ms at equal data volume), so the tight cap costs
      nothing measurable — the thrash this note used to predict did not
      appear. Not measured: a corpus of tens of GB per table, or object
      storage, where a miss is a network round trip rather than a local
      read.
    """

    read_consistency_seconds: float | None = None
    index_cache_size_bytes: int | None = None
    metadata_cache_size_bytes: int = 1024 * 1024
    vector_index_min_rows: int = Field(default=2000, ge=1)
    """Rows (with a non-null vector) a table needs before its vector columns
    get an ANN index. Below this a brute-force scan is cheaper than the
    index; above it the scan grows linearly with the table — 27k rows of
    1024-dim vectors was 112 MB and ~0.6 s per query on a laptop SSD, and
    a hybrid search runs two or three of them. Applied by the cascade worker
    only: its first rebuild sweep after server start builds a missing index
    and the heavy maintenance beat keeps it healthy. The CLI never builds
    one (it would race the running server's commits)."""
    max_concurrent_queries: int = Field(default=32, ge=1)
    """Search queries (keyword, vector, filtered scan) one process runs on
    LanceDB at once; the rest wait for a slot. One agentic search fans out to
    about 28 of them. Uncapped, a burst opened every data file of a table once
    per query (981 descriptors at peak against a 1024 soft limit, 2026-11) and
    turned all their results into Python objects on the event loop together."""


class CascadeSettings(BaseModel):
    """Cascade on/off switches and maintenance cadences.

    ``enabled``:
      Whether the server runs the cascade at all (watcher + scanner + worker).
      Turned off, md edits never reach the index -- only useful for a run that
      does not search, or one that drives ``everos cascade sync`` itself.

    ``watcher_enabled``:
      Whether the filesystem watcher runs. The scanner already re-derives the
      same truth from the filesystem every ``scan_interval_seconds``, so the
      only thing lost is latency: an md edit is picked up within one scan
      instead of immediately. That trade is forced on a shared host, where
      inotify watches are a per-user kernel resource -- an IDE indexing the
      workspace can hold 350k of the 524k ceiling by itself, and every EverOS
      server then dies at startup with ``OSError: [Errno 28] inotify watch
      limit reached``. Unlike ``enabled = false`` this keeps the worker, so md
      still reaches the index -- which an ingesting run cannot do without.

    The cadences below are *how often* each background job runs, not how long
    it is allowed to take — the deadlines that bound a hung call stay as
    constants next to the code they guard, sized from measurement, because a
    wrong value there either masks a hang or manufactures failures.

    ``optimize_heartbeat_seconds``:
      Idle sweep that offers every kind to the optimizer, so an unindexed tail
      left by a crash is merged even without new writes.

    ``optimize_prune_interval_seconds``:
      How often the heavy beat runs: reclaim the files of superseded dataset
      versions. Raise it if the write-lock hold is disruptive, lower it if disk
      transients are.

    ``optimize_prune_retention_seconds``:
      Passed straight to LanceDB as ``cleanup_older_than`` — versions replaced
      longer ago than this become eligible for deletion. It only has to outlive
      an in-flight read (sub-second). Shorter shrinks the transient footprint of
      superseded data fragments, but note it also decides how long index files
      keep a manifest that names them: below LanceDB's 7-day unverified window,
      index files lose that reference and wait out the full 7 days.

    ``optimize_rebuild_interval_seconds``:
      Full index rebuild per kind, which collapses the active index fragment
      count that every ``optimize()`` grows. Bounded by rebuild cost, not
      correctness — a missed sweep only defers cleanup.

    ``scan_interval_seconds``:
      How often the scanner walks the memory root for what the watcher
      missed: files written while the daemon was down, editors that
      move-replace, and mounts that deliver no filesystem events at all (a
      Windows directory bound into WSL2 or a container). On such a mount this
      is the only path an md edit takes to the index, so it is the
      edit-to-searchable latency. Every sweep also ``stat``-s every md file,
      which over a slow mount is the cost to weigh against it.

    ``delete_fence_warn_entries``:
      A memory deletion fences the index rows it removed while earlier
      cascade runs are still in flight, so they cannot write them back. The
      fence empties as those runs end; holding more entries than this logs
      ``memory_delete_fence_large``, a sign that some run is not ending.
    """

    enabled: bool = True
    watcher_enabled: bool = True
    optimize_heartbeat_seconds: float = 60.0
    optimize_prune_interval_seconds: float = 300.0
    optimize_prune_retention_seconds: float = 60.0
    optimize_rebuild_interval_seconds: float = 12 * 60 * 60.0
    scan_interval_seconds: float = Field(default=30.0, gt=0)
    delete_fence_warn_entries: int = Field(default=100_000, gt=0)


class OmeSettings(BaseModel):
    """Offline memory engine (OME) tunables.

    Engine-wide knobs only. Per-strategy overrides (enable / gate / cron) live
    in ``<memory-root>/ome.toml``, a separate file the engine reads itself.

    ``max_concurrent_runs``:
      Engine-wide cap on concurrent strategy invocations. The default suits an
      interactive install; a bulk ingest of many conversations is throttled by
      it long before the machine is, since each slot spends almost all its
      time waiting on a remote extraction call rather than using CPU.

    ``run_timeout_seconds``:
      Wall-clock ceiling on one strategy attempt; ``0`` (or ``None``) disables
      it -- TOML has no null, so ``0`` is the operator's off switch.
      Without a ceiling, a coroutine parked on an await that carries no
      deadline of its own (a lock held by another stuck coroutine, a
      connection-pool wait) keeps its slot forever: it never raises, so it
      never retries. The 30-minute default is a deadlock backstop, not a
      latency target.
    """

    max_concurrent_runs: int = Field(default=20, gt=0)
    run_timeout_seconds: float | None = Field(default=1800.0, ge=0)

    @field_validator("run_timeout_seconds")
    @classmethod
    def _zero_disables(cls, value: float | None) -> float | None:
        return value or None


class IndexSettings(BaseModel):
    """Rebuildable derived-index backend selection."""

    backend: Literal["lancedb", "milvus"] = "lancedb"


class TokenizerSettings(BaseModel):
    """Keyword (BM25) tokenizer shared by indexing and search.

    Both sides must tokenize alike, so changing ``name`` requires rebuilding the
    index. ``jieba`` handles mixed Chinese / English text; ``nltk`` reproduces
    the EverAlgo LoCoMo harness and is English only.
    """

    name: Literal["jieba", "nltk"] = "jieba"


class MilvusSettings(BaseModel):
    """Remote Milvus Server or Zilliz Cloud connection settings."""

    uri: str = Field(default="", repr=False)
    token: SecretStr = SecretStr("")
    db_name: str = ""
    consistency_level: Literal["Strong", "Bounded", "Session", "Eventually"] = "Session"
    collection_prefix: str = Field(default="everos", min_length=1)

    @field_validator("collection_prefix")
    @classmethod
    def _validate_collection_prefix(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError(
                "collection_prefix must start with a letter or underscore and "
                "contain only letters, digits, and underscores"
            )
        return value


class KnowledgeSearchSettings(BaseModel):
    """``[knowledge.search]`` — retrieval tuning for the knowledge module."""

    recall_n: int = 200
    rerank_n: int = 50
    mass_top_m: int = 50
    lam: float = Field(0.1, alias="lambda")
    top_k_cap: int = 100

    model_config = ConfigDict(populate_by_name=True)


class KnowledgeSettings(BaseModel):
    """``[knowledge]`` — knowledge module configuration."""

    max_upload_bytes: int = 52_428_800  # 50 MiB
    search: KnowledgeSearchSettings = KnowledgeSearchSettings()


class LoggingSettings(BaseModel):
    """``[logging]`` — the process's console log output.

    ``everos server start --log-level`` and ``EVEROS_LOG_LEVEL`` override
    ``level`` for the server; interactive commands log ``WARNING`` (``INFO``
    with ``--verbose``) whatever it says.

    Env binding:
        EVEROS_LOGGING__LEVEL
    """

    level: str = "INFO"


class ObservabilitySettings(BaseModel):
    """``[observability]`` — OpenTelemetry tracing export.

    Off by default. When ``enabled`` is true a ``TracerProvider`` is built
    once at startup and standard OTLP/HTTP spans are exported to
    ``endpoint``. The signal is pure OpenTelemetry — vendor-neutral — so it
    works with any OTLP backend (Langfuse, an OTel Collector, ...); EverOS
    does not depend on any vendor SDK.

    ``langfuse_*`` are convenience credentials for pushing recall-quality
    *scores* to Langfuse (a Langfuse-specific REST call, independent of the
    OTLP span stream). Leave unset for a pure vendor-neutral OTLP export.

    Env binding:
        EVEROS_OBSERVABILITY__ENABLED
        EVEROS_OBSERVABILITY__EXPORTER
        EVEROS_OBSERVABILITY__ENDPOINT
        EVEROS_OBSERVABILITY__SERVICE_NAME
        EVEROS_OBSERVABILITY__SAMPLE_RATE
        EVEROS_OBSERVABILITY__LANGFUSE_PUBLIC_KEY / __LANGFUSE_SECRET_KEY
        EVEROS_OBSERVABILITY__LANGFUSE_HOST
        EVEROS_OBSERVABILITY__EMIT_RECALL_SCORES
        EVEROS_OBSERVABILITY__RECALL_HIT_THRESHOLD
    """

    enabled: bool = False
    exporter: Literal["otlp_http", "none"] = "otlp_http"
    endpoint: str = Field(default="", repr=False)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    service_name: str = "everos"
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    # Privacy: when False (default) spans carry metadata only — no query text,
    # extracted memory, or .md paths. Set True to also emit request/response
    # content as span input/output (redacted + truncated).
    capture_content: bool = False

    # Langfuse scores (recall-quality feedback) — optional, Langfuse-specific.
    langfuse_public_key: str | None = Field(default=None, repr=False)
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = Field(default=None, repr=False)
    emit_recall_scores: bool = True
    # ``hit`` threshold: only meaningful for calibrated-score methods
    # (HYBRID LR / rerank / agentic). Not bounded to [0, 1] because raw
    # BM25 scores are unbounded; tune per method on the eval side.
    recall_hit_threshold: float = 0.6


class PurgeSettings(BaseModel):
    """``[purge]`` — online clearing of a project, an app or the whole root.

    Nothing is blocked while a purge runs; the budget bounds how long one can
    take, its wait for in-flight work included.

    Env binding:
        EVEROS_PURGE__RUN_BUDGET_SECONDS
        EVEROS_PURGE__NONCE_TTL_SECONDS
        EVEROS_PURGE__COUNT_TIMEOUT_SECONDS
    """

    run_budget_seconds: float = Field(default=7200.0, gt=0)
    """Total running time across attempts before the job ends ``failed``."""
    nonce_ttl_seconds: float = Field(default=300.0, gt=0)
    """How long a confirmation nonce from ``POST /memory/purge`` stays valid."""
    count_timeout_seconds: float = Field(default=30.0, gt=0)
    """Per-store limit on counting a purge summary; a slow store reads null."""


class _NamedConnectionDefaults(TomlConfigSettingsSource):
    """A named route supplies the connection in place of the packaged fallback."""

    def __init__(self, settings_cls: type[BaseSettings], sections: list[str]) -> None:
        super().__init__(settings_cls)
        self._sections = sections

    def __call__(self) -> dict[str, Any]:
        defaults = super().__call__()
        for section in self._sections:
            for name in ("api_key", "base_url"):
                defaults.get(section, {}).pop(name, None)
            if section == "rerank":
                # Only an operator-supplied format constrains a named endpoint.
                defaults[section].pop("provider", None)
        return defaults


def _normalize_provider_headers(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize HTTP field names before settings sources merge their dictionaries."""
    if not isinstance(registry := data.get("providers"), Mapping):
        return data
    providers = dict(registry)
    for name, provider in registry.items():
        if isinstance(provider, Mapping) and isinstance(
            headers := provider.get("headers"), Mapping
        ):
            providers[name] = {
                **provider,
                "headers": {
                    k.lower() if isinstance(k, str) else k: v
                    for k, v in headers.items()
                },
            }
    return {**data, "providers": providers}


class Settings(BaseSettings):
    """Top-level application settings."""

    memory: MemorySettings = MemorySettings()
    api: ApiSettings = ApiSettings()
    sqlite: SqliteSettings = SqliteSettings()
    lancedb: LanceDBSettings = LanceDBSettings()
    index: IndexSettings = IndexSettings()
    tokenizer: TokenizerSettings = TokenizerSettings()
    milvus: MilvusSettings = MilvusSettings()
    llm: LLMSettings = LLMSettings()
    providers: dict[ProviderName, ProviderSettings] = Field(default_factory=dict)
    decider: DeciderSettings = DeciderSettings()
    profile: ProfileSettings = ProfileSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    rerank: RerankSettings = RerankSettings()
    boundary_detection: BoundaryDetectionSettings = BoundaryDetectionSettings()
    memorize: MemorizeSettings = MemorizeSettings()
    agent_memory: AgentMemorySettings = AgentMemorySettings()
    clustering: ClusteringSettings = ClusteringSettings()
    cascade: CascadeSettings = CascadeSettings()
    ome: OmeSettings = OmeSettings()
    multimodal: MultimodalSettings = MultimodalSettings()
    knowledge: KnowledgeSettings = KnowledgeSettings()
    logging: LoggingSettings = LoggingSettings()
    observability: ObservabilitySettings = ObservabilitySettings()
    purge: PurgeSettings = PurgeSettings()

    model_config = SettingsConfigDict(
        env_prefix="EVEROS_",
        env_nested_delimiter="__",
        toml_file=_DEFAULT_TOML_PATH,
        extra="ignore",
        # An error echoes the failing section's input, credentials included: a
        # mistyped key under [llm] would print the api_key next to it. Only the
        # outermost model's setting applies to nested errors.
        hide_input_in_errors=True,
    )

    def __init__(self, *, _everos_root: Path | None = None, **kwargs: object) -> None:
        """Initialise settings, optionally pinning the memory-root for testing.

        Args:
            _everos_root: Override the memory root used to locate
                ``everos.toml``. Intended for tests only; pass ``None``
                (the default) in production to use :func:`resolve_root`.
            **kwargs: Forwarded verbatim to :class:`pydantic_settings.BaseSettings`.
        """
        if _everos_root is not None:
            # Temporarily inject EVEROS_ROOT so that settings_customise_sources
            # (a classmethod that cannot access instance state) picks it up via
            # resolve_root().  We restore the original value after super().__init__
            # returns to avoid leaking the override into the process environment.
            _prev = os.environ.get("EVEROS_ROOT")
            os.environ["EVEROS_ROOT"] = str(_everos_root)
            try:
                super().__init__(**kwargs)
            finally:
                if _prev is None:
                    os.environ.pop("EVEROS_ROOT", None)
                else:
                    os.environ["EVEROS_ROOT"] = _prev
        else:
            super().__init__(**kwargs)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Source order: init_args > env_vars > everos.toml > default.toml."""
        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            env_settings,
        ]
        # Attempt to load <root>/everos.toml if it exists.
        everos_toml = resolve_root() / "everos.toml"
        if everos_toml.is_file():
            sources.append(
                TomlConfigSettingsSource(settings_cls, toml_file=everos_toml)
            )
        layers = [_normalize_provider_headers(source()) for source in sources]
        # Only operator sources choose whether a named route replaces defaults.
        named_sections = [
            name
            for name in ("llm", "embedding", "rerank", "multimodal")
            if next(
                (
                    section["provider_ref"]
                    for layer in layers
                    if isinstance(section := layer.get(name), Mapping)
                    and "provider_ref" in section
                ),
                None,
            )
        ]
        return (
            *(InitSettingsSource(settings_cls, layer) for layer in layers),
            _NamedConnectionDefaults(settings_cls, named_sections),
        )


@cache
def load_settings() -> Settings:
    """Load settings from default.toml + environment variables (cached).

    Cached at the module level — every caller sees the same instance until
    something explicitly clears the cache (``load_settings.cache_clear()``).
    Tests that monkeypatch environment variables must call
    ``cache_clear`` after each mutation to pick the new env up.
    """
    return Settings()
