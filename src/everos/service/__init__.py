"""Application layer: assembly plus four use-case facades.

:func:`build_application` builds an :class:`Application` from settings; an
entry point holds that one object and calls its facades --
:class:`MemoryService` (add / flush / search / get),
:class:`KnowledgeService` (knowledge documents and search),
:class:`OpsService` (cascade, OME, health, tasks) and :class:`PurgeService`
(clear a project, an app or the whole root). One CLI command or API
endpoint maps to one facade method.

External usage::

    from everos.config import load_settings
    from everos.service import build_application

    application = build_application(load_settings())
    await application.start()            # a server; a CLI command skips this
    result = await application.memory.add(
        payload, request_id="req-1", async_mode=False, defer_extraction=False
    )
    await application.aclose()
"""

from everos.core.errors import ArchiveConflictError as ArchiveConflictError
from everos.core.errors import ArchiveIntegrityError as ArchiveIntegrityError
from everos.core.errors import ArchiveRebuildError as ArchiveRebuildError
from everos.core.errors import DocumentNotFoundError as DocumentNotFoundError
from everos.core.errors import DuplicateDocumentError as DuplicateDocumentError
from everos.core.errors import ExtractionEmptyError as ExtractionEmptyError
from everos.core.errors import TopicNotFoundError as TopicNotFoundError
from everos.memory import DEVICE_OWNER_SEPARATOR as DEVICE_OWNER_SEPARATOR
from everos.memory import MAX_OWNER_ID_LENGTH as MAX_OWNER_ID_LENGTH
from everos.memory import DeviceLine as DeviceLine
from everos.memory import speaker_owner_id as speaker_owner_id
from everos.memory.get import GetRequest as GetRequest
from everos.memory.get import GetResponse as GetResponse
from everos.memory.search import SearchRequest as SearchRequest
from everos.memory.search import SearchResponse as SearchResponse

from .bootstrap import RERANK_SCENARIOS as RERANK_SCENARIOS
from .bootstrap import Application as Application
from .bootstrap import ArchiveExportResult as ArchiveExportResult
from .bootstrap import ArchiveFileEntry as ArchiveFileEntry
from .bootstrap import ArchiveImportResult as ArchiveImportResult
from .bootstrap import ArchiveManifest as ArchiveManifest
from .bootstrap import ArchiveVerifyResult as ArchiveVerifyResult
from .bootstrap import LLMTaskResolution as LLMTaskResolution
from .bootstrap import Providers as Providers
from .bootstrap import build_application as build_application
from .bootstrap import build_providers as build_providers
from .bootstrap import check_model_routes as check_model_routes
from .bootstrap import configure_process as configure_process
from .bootstrap import describe_llm_tasks as describe_llm_tasks
from .bootstrap import describe_multimodal_tasks as describe_multimodal_tasks
from .bootstrap import embedding_endpoint_warning as embedding_endpoint_warning
from .bootstrap import export_memory_root as export_memory_root
from .bootstrap import import_memory_archive as import_memory_archive
from .bootstrap import resolve_embedding_settings as resolve_embedding_settings
from .bootstrap import resolve_rerank_settings as resolve_rerank_settings
from .bootstrap import verify_memory_archive as verify_memory_archive
from .knowledge import CategoryOverview as CategoryOverview
from .knowledge import CreateDocumentResult as CreateDocumentResult
from .knowledge import DeleteResult as DeleteResult
from .knowledge import DocumentContext as DocumentContext
from .knowledge import DocumentDetail as DocumentDetail
from .knowledge import DocumentListResult as DocumentListResult
from .knowledge import DocumentOverviewItem as DocumentOverviewItem
from .knowledge import KnowledgeExtractor as KnowledgeExtractor
from .knowledge import KnowledgeService as KnowledgeService
from .knowledge import PatchResult as PatchResult
from .knowledge import SearchHit as SearchHit
from .knowledge import SearchKnowledgeResult as SearchKnowledgeResult
from .knowledge import TopicDetail as TopicDetail
from .knowledge import TopicOverview as TopicOverview
from .memory import TASK_STATUSES as TASK_STATUSES
from .memory import FlushResult as FlushResult
from .memory import MemorizeResult as MemorizeResult
from .memory import MemoryService as MemoryService
from .memory import Queued as Queued
from .memory import QueueHealth as QueueHealth
from .memory import TaskItem as TaskItem
from .memory import TaskPage as TaskPage
from .ops import BACKFILL_PHASES as BACKFILL_PHASES
from .ops import BackfillDeps as BackfillDeps
from .ops import BackfillOutcome as BackfillOutcome
from .ops import BackfillPresenter as BackfillPresenter
from .ops import BackfillSummary as BackfillSummary
from .ops import Capabilities as Capabilities
from .ops import CascadeHealthReport as CascadeHealthReport
from .ops import CascadeStatus as CascadeStatus
from .ops import ClustersPhaseResult as ClustersPhaseResult
from .ops import HealthReport as HealthReport
from .ops import NullBackfillPresenter as NullBackfillPresenter
from .ops import OmeRun as OmeRun
from .ops import OmeTriggerResult as OmeTriggerResult
from .ops import OpsService as OpsService
from .ops import ProviderStatus as ProviderStatus
from .ops import QuiesceResult as QuiesceResult
from .ops import RebuildResult as RebuildResult
from .ops import SkillsPhaseResult as SkillsPhaseResult
from .ops import VectorsPhaseResult as VectorsPhaseResult
from .ops import compute_disabled_features as compute_disabled_features
from .ops import format_tokens as format_tokens
from .purge import PurgeJobView as PurgeJobView
from .purge import PurgeRequestResult as PurgeRequestResult
from .purge import PurgeService as PurgeService

__all__ = [
    "BACKFILL_PHASES",
    "DEVICE_OWNER_SEPARATOR",
    "MAX_OWNER_ID_LENGTH",
    "RERANK_SCENARIOS",
    "TASK_STATUSES",
    "Application",
    "ArchiveConflictError",
    "ArchiveExportResult",
    "ArchiveFileEntry",
    "ArchiveImportResult",
    "ArchiveIntegrityError",
    "ArchiveManifest",
    "ArchiveRebuildError",
    "ArchiveVerifyResult",
    "BackfillDeps",
    "BackfillOutcome",
    "BackfillPresenter",
    "BackfillSummary",
    "Capabilities",
    "CascadeHealthReport",
    "CascadeStatus",
    "CategoryOverview",
    "ClustersPhaseResult",
    "CreateDocumentResult",
    "DeleteResult",
    "DeviceLine",
    "DocumentContext",
    "DocumentDetail",
    "DocumentListResult",
    "DocumentNotFoundError",
    "DocumentOverviewItem",
    "DuplicateDocumentError",
    "ExtractionEmptyError",
    "FlushResult",
    "GetRequest",
    "GetResponse",
    "HealthReport",
    "KnowledgeExtractor",
    "KnowledgeService",
    "LLMTaskResolution",
    "MemorizeResult",
    "MemoryService",
    "NullBackfillPresenter",
    "OmeRun",
    "OmeTriggerResult",
    "OpsService",
    "PatchResult",
    "ProviderStatus",
    "Providers",
    "PurgeJobView",
    "PurgeRequestResult",
    "PurgeService",
    "QueueHealth",
    "Queued",
    "QuiesceResult",
    "RebuildResult",
    "SearchHit",
    "SearchKnowledgeResult",
    "SearchRequest",
    "SearchResponse",
    "SkillsPhaseResult",
    "TaskItem",
    "TaskPage",
    "TopicDetail",
    "TopicNotFoundError",
    "TopicOverview",
    "VectorsPhaseResult",
    "build_application",
    "build_providers",
    "check_model_routes",
    "compute_disabled_features",
    "configure_process",
    "describe_llm_tasks",
    "describe_multimodal_tasks",
    "embedding_endpoint_warning",
    "export_memory_root",
    "format_tokens",
    "import_memory_archive",
    "resolve_embedding_settings",
    "resolve_rerank_settings",
    "speaker_owner_id",
    "verify_memory_archive",
]
