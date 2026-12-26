"""High-level Python SDK facade for EverOS.

External usage::

    from everos import EverOS, AsyncEverOS

    mem = EverOS(user_id="alice")
    mem.add("We migrated our storage layer to LanceDB.", flush=True)
    result = mem.search("storage layer")
    print(result.format_context())
"""

from __future__ import annotations

from ._http import AsyncEverOS as AsyncEverOS
from ._http import EverOS as EverOS
from ._models import AddResult as AddResult
from ._models import EverOSClientError as EverOSClientError
from ._models import FlushResult as FlushResult
from ._models import HealthSnapshot as HealthSnapshot
from ._models import SearchResult as SearchResult
from ._openai import wrap_openai as wrap_openai

__all__ = [
    "AddResult",
    "AsyncEverOS",
    "EverOS",
    "EverOSClientError",
    "FlushResult",
    "HealthSnapshot",
    "SearchResult",
    "wrap_openai",
]
