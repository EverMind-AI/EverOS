# EverOS MemTrace instrumentation guide

[简体中文](memtrace-instrumentation.zh-CN.md) <!-- cjk-allow: language switcher -->

MemTrace, developed by the ZJUNLP lab, connects the data from a conversation's
ingestion, memory extraction, storage, retrieval, and optional answer evaluation.
It exports execution graphs for inspection, merging, and attribution.

## What MemTrace helps diagnose

A message may enter a buffer, cross a boundary into a memcell, become an
episode, land in Markdown, and appear in a later search. A saved episode or
search result alone shows only one part of that process.

```mermaid
flowchart LR
    M[Message] --> B[Buffer]
    B --> D[Boundary detection]
    D --> C[Memcell]
    C --> E[Extraction]
    E --> P[Markdown memory]
    P --> R[Retrieval candidates]
    R --> H[Hits and context]
    H --> A[Answer and evaluation, optional]
```

Use the graph to see whether extraction ran, what reached storage, where a
candidate disappeared, and what context the caller used. Markdown remains the
source of truth. The graph adds history and provenance for debugging and
quality regressions. Application code supplies the inputs, results, and
dependencies, and `smartcomment` handles graph versions and export.

## Enable tracing locally

From an EverOS checkout, install the optional dependency and enable tracing
for the server process:

```bash
uv sync --frozen --extra memtrace
export EVEROS_MEMTRACE_ENABLED=1
export EVEROS_MEMTRACE_DIR=/tmp/everos-memtrace
```

The default directory is `<memory-root>/memtrace/`. Start EverOS and send a
few `/memory/add`, `/memory/flush`, or `/memory/search` requests. The background
writer creates JSON files after it processes the traces. At shutdown it drains
queued records and reconciles remaining Markdown changes.

Enable tracing for debugging or evaluation. Graphs may contain raw messages
and memory text. Deletion and purge discard affected graph files along with
any other history they contain. [See the export behavior.](memtrace-graphs.md#enabling-tracing)

### Inspect a graph

```bash
.venv/bin/python examples/memtrace/export_png.py \
  /tmp/everos-memtrace --out /tmp/everos-memtrace-png
```

The tool renders one graph per query and two candidates per pool by default.
Use `--top-k 0` to display the complete recorded pool, or `--combined` for a
single graph. PNG export leaves the source JSON intact.

### Add answer attribution

Search returns memories. The caller can attach its prompt, answer, and judge
result after the server has stopped:

```bash
.venv/bin/python examples/memtrace/inject_qa.py \
  --graph-dir /tmp/everos-memtrace \
  --qa-results /path/to/qa_results.json

.venv/bin/python examples/memtrace/merge.py /tmp/everos-memtrace \
  --output /tmp/everos-merged.json

.venv/bin/python examples/memtrace/attribute.py \
  --graph /tmp/everos-merged.json --list-cases
```

Use a destination outside the input directory for the merged graph.
[See the attribution examples.](../examples/memtrace/README.md)

## What the graph records

| Event | Traced data |
| --- | --- |
| `/memory/add` | Input messages, buffer changes, boundary results, memcells, extraction results, and persisted memories |
| `/memory/flush` | The buffer tail, final boundary result, and a request record even if no files were written |
| `/memory/search` | Query, candidate pools, hits, assembled context, and unprocessed messages |
| Markdown observation | Changes to episodes, atomic facts, legacy foresights, cases, profiles, skills, and knowledge |
| Failed request | Error state, limited error details, and collected search stages |
| Answer and evaluation | Caller-supplied prediction, references, judge response, and the context used |

Graphs are partitioned by `app_id`, `project_id`, owner, and session bucket.
Stable identities connect different versions of the same object.

1. Start with the query or input message and follow the edges through its
   buffer, extraction, or retrieval stages.
2. Check `construction_event` for data captured in the pipeline. A `file_diff`
   records an observation of disk state. It provides no request attribution.
3. Inspect `total_count` and `truncated` on candidate pools. Pools normally
   record up to 50 candidates. Hits describe what this query returned, and
   can link to an exact stored revision.
4. Follow the answer and judge edges when the caller supplied them.

`deferred` means the input reached the buffer without boundary detection.
`no_split` means boundary detection yielded no memcell. `status: error` records
a failure the caller also sees. A missing node can indicate an uninstrumented
step or a trimmed recording session.

## Add a recording point

Use the construction or search trace collector at a business boundary with
meaningful inputs and outputs. The tracker replays those records into
`smartcomment` variables, operations, dependency edges, and versions. Add,
boundary detection, extraction, retrieval, update, and deletion are examples
of recorded operations. `MemTraceTracker` owns request grouping, Markdown
observation, restart recovery, and JSON export. Inspect the exported graph
with `smartcomment.runtime.ExecNetwork.import_graph()`.

## Runtime behavior

- The background writer consumes paths reported by the cascade watcher and
  episode persistence. It performs a full reconcile at startup, every
  30 seconds, and at shutdown. A full queue drops new trace requests.
- Each graph retains 1,000 recent SmartComment recording sessions plus its
  sentinel. Those recording sessions are the tracer's internal units of work.
- Transient file changes between observations may be missed. The trace covers
  selected pipeline boundaries. It does not record every model prompt,
  response, retry, OME step, or index operation.
- One server can write to each export directory. A second tracing server
  targeting that directory reports a lock conflict at startup.
- Restrict access to exports and redact them before sharing. The optional
  dependency and the environment toggle control whether recording is active.

## Verify instrumentation

```bash
.venv/bin/python -m pytest -q \
  tests/unit/test_service/test_memorize_memtrace_hook.py \
  tests/unit/test_memory/test_extract/test_trace.py \
  tests/unit/test_memory/test_search/test_trace.py \
  tests/unit/test_infra/test_memtrace_no_split.py \
  tests/unit/test_infra/test_memtrace_boundary_decision.py \
  tests/unit/test_infra/test_memtrace_buffer_lifecycle.py \
  tests/unit/test_infra/test_memtrace_regressions.py
```

When adding instrumentation, cover a relevant successful, empty, or failed
request and verify that the exported JSON can be imported. The graph export
guide describes the recorded topology. [See the graph export guide.](memtrace-graphs.md)
