"""Core parse dispatch — wraps everalgo-parser with LLM injection and error mapping.

``everalgo-parser`` is an optional dependency (``everos[multimodal]``).
All imports are deferred so this module is safe to import without the extra.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from everalgo.llm import LLMClient
from everalgo.types import Modality, get_modality, get_modality_from_mime

from everos.config import missing_config_error
from everos.core.errors import MultimodalNotEnabledError, UnsupportedModalityError

from ._fetch import is_http_uri

if TYPE_CHECKING:
    from everalgo.types import ParsedContent, RawFile


@lru_cache(maxsize=1)
def parser_available() -> bool:
    """Whether ``everalgo.parser`` is importable.

    Memoised: the underlying ``import everalgo.parser`` pulls in heavy
    PDF/Office dependencies (``pypdf``, ``python-docx``, ...) that would
    block the event loop for hundreds of ms — unacceptable inside
    ``async def health()`` on a liveness probe. First call at startup
    (via ``build_application``) pays the import cost off the
    request path; subsequent calls hit the cache instantly.

    The cache is process-wide. Tests that patch ``sys.modules`` to
    swap the ``everalgo.parser`` module in or out must invoke
    :meth:`parser_available.cache_clear` between assertions to avoid
    cross-test contamination.
    """
    try:
        import everalgo.parser  # noqa: F401
    except ImportError:
        return False
    return True


def require_parser() -> None:
    """Raise when the parser extra is not installed.

    Raises:
        MultimodalNotEnabledError: When ``everalgo.parser`` cannot be imported.
    """
    if not parser_available():
        raise MultimodalNotEnabledError(
            "Multimodal parsing requires the parser extra. "
            "Install with: pip install 'everos[multimodal]'"
        )


@dataclass(frozen=True)
class MultimodalClients:
    """Select the parser client after hydration, following everalgo dispatch."""

    routes: Mapping[str, LLMClient]

    def for_file(
        self, raw: RawFile, ingress: Literal["add", "knowledge"]
    ) -> LLMClient | None:
        """Use the fetched Content-Type for URLs and prefer local file extensions."""
        modality = Modality.UNKNOWN
        if raw.extension and not (raw.uri and is_http_uri(raw.uri)):
            modality = get_modality(raw.extension)
        if modality is Modality.UNKNOWN and raw.mime:
            modality = get_modality_from_mime(raw.mime)
        if modality is Modality.AUDIO:
            return self.routes.get(f"audio.{ingress}")
        if modality is Modality.IMAGE:
            return self.routes.get(f"vision.{ingress}_image")
        if modality is Modality.PDF:
            return self.routes.get(f"vision.{ingress}_pdf")
        return self.routes.get("vision")


type ParserClient = LLMClient | MultimodalClients


async def aparse_file(
    raw_file: RawFile,
    *,
    llm: ParserClient | None,
    ingress: Literal["add", "knowledge"] = "add",
) -> ParsedContent:
    """Parse a file via everalgo-parser with the multimodal LLM client.

    Args:
        raw_file: Hydrated ``RawFile`` with ``content`` bytes or ``uri``.
        ingress: Which upload path supplied the file.
        llm: A shared client, scenario clients, or ``None`` if unconfigured.

    Returns:
        Parsed text content with modality metadata.

    Raises:
        LLMNotConfiguredError: ``llm`` is ``None``.
        MultimodalNotEnabledError: Parser not installed or system dep missing.
        UnsupportedModalityError: File format not supported by the parser.
    """
    from everalgo.parser import aparse  # Deferred: optional dep
    from everalgo.parser import url as url_parser

    from everos.component.llm import LLMCallError, LLMNotConfiguredError
    from everos.core.errors import LLMServiceError

    if isinstance(llm, MultimodalClients):
        llm = llm.for_file(raw_file, ingress)
    if llm is None:
        raise LLMNotConfiguredError(
            missing_config_error("Multimodal LLM api_key and base_url", "multimodal")
        )
    try:
        if raw_file.uri and is_http_uri(raw_file.uri):
            if not raw_file.content:
                # everalgo would fetch the uri itself, past the address policy.
                raise ValueError(
                    f"uri {raw_file.uri!r} was not fetched; nothing to parse"
                )
            # Fetched by EverOS under its address policy: parse it as the web
            # page it is (Content-Type routing, page metadata), not as a file.
            return await url_parser.aparse(raw_file, llm=llm)
        return await aparse(raw_file, llm=llm)
    except NotImplementedError as exc:
        raise UnsupportedModalityError(f"modality not supported: {exc}") from exc
    except LLMCallError as exc:
        raise LLMServiceError(str(exc), upstream=exc.upstream) from exc
    except ValueError as exc:
        raise UnsupportedModalityError(str(exc)) from exc
    except RuntimeError as exc:
        raise MultimodalNotEnabledError(str(exc)) from exc
