# Memory lifecycle recovery runbook

This runbook covers the operational questions that follow a deletion, a
failed delivery, or a stale projection. It describes the current behavior on
`main`; an entry marked **gap** is not guaranteed yet and should not be
treated as recovered.

Root paths:

```text
memory root   ~/.everos
markdown      ~/.everos/<app>/<project>/{users,agents,knowledge}
defaults      ~/.everos/default_app/default_project/...
system DB     ~/.everos/.index/sqlite/system.db
input log     ~/.everos/<app>/<project>/.input_log/
derived index ~/.everos/.index/lancedb/
```

## 1. Deleted memory is still visible

Check the three copies separately.

```bash
# markdown (app/project are required path segments)
find ~/.everos/<app>/<project> -iname '*<owner-or-session>*'

# SQLite
sqlite3 ~/.everos/.index/sqlite/system.db \
  "select memcell_id, session_id from memcell where session_id='<session>';"

# input log
grep -R '<request_id-or-owner>' ~/.everos/<app>/<project>/.input_log/ 2>/dev/null
```

What a successful delete leaves depends on its scope:

- **session-only**: the session's memcells, buffer and status should be gone;
- **owner-only or owner+session**: the conversation state intentionally
  remains; only that owner's entries are removed. A surviving `memcell` row
  is therefore not by itself a deletion failure.

For an owner-scoped delete, check the owner's Markdown entries, episodes,
facts, cluster membership and input-log lines, not the whole memcell row.

The index may lag the markdown. Confirm with:

```bash
everos cascade status
```

`lag > 0` or a non-zero failed count means the projection is behind; rebuild
only after the markdown and SQLite state is correct.

**Stop the server first.** `cascade rebuild` refuses to run while a server
holds the same memory root (exit code 3), because it drops and recreates the
active index tables.

```bash
# 1. stop the running `everos server` process
# 2. rebuild against the same root the server uses
everos cascade --root ~/.everos rebuild --yes
# 3. inspect, then restart the server
everos cascade --root ~/.everos status
everos server start --root ~/.everos
```

For a session-only delete, a surviving memcell or buffer row is a deletion
bug. For an owner-scoped delete, a surviving conversation row is expected;
check the owner's own Markdown and SQLite entries instead. Do not rebuild the
index to hide either.

## 2. The input log survived a deletion

A session delete removes that session's lines; an owner delete removes lines
that contain that owner. A failure is reported as incomplete, not success.

```bash
ls -la ~/.everos/<app>/<project>/.input_log/
grep -R '<session-or-owner>' ~/.everos/*/*/.input_log/ 2>/dev/null
```

If lines remain after a successful delete, resend the same delete first. It
is idempotent; a second success is the recovery. Do not hand-edit the log
before checking that the memory rows are already gone.

## 3. The async queue is stuck

List the session's tasks with the **original request scope** and the full
API path. Omitting `app_id` / `project_id` queries `default/default` only,
which makes a different scope look empty.

```bash
for status in queued processing; do
  curl -s "http://127.0.0.1:8000/api/v2/tasks?app_id=<app>&project_id=<project>&session_id=<session>&status=$status"
done
```

`/api/v1/tasks` is the legacy path; it accepts the same query parameters.
Check `data.total` in each response. Both zero means the session is drained.

Rows in `processing` are in flight; rows in `queued` have not started. A row
left `processing` by a crash or restart is replayed on the next start, bounded
by `max_replays`; the worker's stop grace only bounds how long shutdown waits
for an in-flight row, not whether a newer row is replayed. Do not delete the
row by hand: a replay may be the only way its memcell is completed.

**Gap:** owner queue cleanup is not on `main` yet. It is implemented in
#694: queued rows lose the owner's messages, an already `processing` row
makes the delete fail closed, and an accepted task keeps a terminal failed
row for `GET /tasks/{request_id}`. Until #694 merges, do not assume queued
payloads were scrubbed or that the task endpoint reports the discard.

## 4. Schema upgrade stopped midway

SQLite keeps an `ALTER TABLE` that ran before a later failure, so a crash
between adding a column and backfilling it is reachable.

The `schema_migration` ledger records the current column migration. Inspect
its progress and the added columns:

```bash
sqlite3 ~/.everos/.index/sqlite/system.db \
  "select name, started_at, applied_at, error from schema_migration;"
sqlite3 ~/.everos/.index/sqlite/system.db "pragma table_info(memcell);"
```

For the current migration row, `started_at` records the latest attempt;
`applied_at` is set only after success. A null `applied_at` means the attempt
did not finish; `error` records a caught failure, but can be empty after a
process crash. Each column set has its own `name`, so an applied older row
does not certify a newer upgrade.

The forward-only migration adds:

```text
case_extracted_at
case_skip_reason
case_skip_detail_json
delivery_state
```

- all four present: the column pass completed; check the current ledger row
  for overall migration completion;
- any missing, or the current row has no `applied_at`: capture the ledger and
  server error, then restart the current server once; `create_schema` retries
  the unfinished migration;
- the server still fails after restart: capture the error, keep the database,
  and do not run `ALTER TABLE` by hand.

If the ledger table does not exist yet, the server has not completed schema
creation with the ledger-enabled version. Start the current server once,
then repeat these checks. Do not create or mark ledger rows by hand.

## 5. Rebuild the index safely

Rebuild is derived-state only; Markdown remains the truth.

`cascade rebuild` exits with code `3` if the server still holds the same
memory root, so the order is fixed:

```bash
# 1. stop the running `everos server` process
# 2. check the queue and index state with the server stopped
everos cascade --root ~/.everos status
# 3. rebuild the same root
everos cascade --root ~/.everos rebuild --yes
# 4. verify, then restart the server
everos cascade --root ~/.everos status
everos server start --root ~/.everos
```

Do not run `rebuild` while the server is up. Use the same `--root` for all
steps; otherwise the command either rebuilds another root or refuses with
exit code 3.

A rebuild is not a recovery for a missing markdown file, a missing SQLite
row, or a surviving input-log line.

## Escalation

Record before changing anything:

```text
request id
session id
owner id
delete scope (session / owner / owner+session)
whether the delete returned 200, 503, or 500
```

A 500 is `DeletionIncompleteError`: resend the same request. A 503 is a
busy fence: nothing was deleted; retry later. Do not switch scopes between
retries.
