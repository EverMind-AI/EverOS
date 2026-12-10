# Memcell delivery verification

TLA+ models for the memcell delivery state machine introduced by #668 and the
follow-up fixes.  They are design-level safety checks: they model the states
and transitions, not the Python call graph.  Every model is small enough to
run in under a second with TLC.

## Models

| File | What it checks |
|---|---|
| `MemcellDelivery.tla` | `pending` / `done` / `failed` / `retired`, the episode index lag, the agent-case track, and `held_by` choosing any cell that lists the same message ids. Configs: `NoDuplicate`, `AgentOnly`, `NoDeleteRace`, `NoPartialFail`, `Clean`, `AsBuilt`. |
| `MemcellOwnership.tla` | Message ownership: a resend carries a message set, and `_retire_replaced` retires a failed row only when the sets are equal. Configs: `OwnSameSet`, `OwnSubset`, `OwnNoPartial`. |
| `MemcellLock.tla` | The owner-delete / resume interleaving. `LockNo` lets the delete land between resume's load and write; `LockYes` serialises them under the session lock. |

## Results

Expected passing:

- `MemcellDelivery`: `NoDuplicate`, `AgentOnly`.
- `MemcellOwnership`: `OwnSameSet`, `OwnNoPartial`.
- `MemcellLock`: `LockYes`.

Expected failures, and what they mean:

- `MemcellDelivery`: `AsBuilt` and `NoPartialFail` allow a delete between
  resume's load and write, violating `DeletedOwnerNotResurrected`.
  `MemcellLock` checks the session lock used to prevent that interleaving.
- `MemcellDelivery`: `NoDeleteRace` and `Clean` exclude that interleaving,
  but a later resend can create a new cell carrying the deleted owner.
  This also violates `DeletedOwnerNotResurrected`: the property forbids
  re-creation even from newly submitted input, which is stronger than the
  API contract. A session lock does not prevent a later submission.
- `MemcellOwnership`: `OwnSubset` fails `NoDuplicatePerMessage`.  A resend
  that is a strict subset of a failed cell's messages is not retired; the old
  cell remains resumable next to the new one. Duplicate extraction on a
  retry is an accepted limitation; exactly-once recovery is not promised.
  The test
  `test_replacement_cut_requires_the_exact_message_set` pins the current
  exact-set behaviour.
- `MemcellLock`: `LockNo` fails; that is the bug the fix removes.

## Code mapping

- `MemcellDelivery` / `NoDuplicate`: `FinishedMemcells` treats `done` as
  finished, falls back to the markdown episode parent when the index lags,
  and treats an agent-case stamp as finished
  (`src/everos/service/memory/_extraction.py`).  The regressions are in
  `tests/unit/test_service/test_memory/test_resume.py`.
- `MemcellLock`: an owner-only deletion now holds the session lock of every
  unfinished memcell that names the owner
  (`src/everos/service/memory/_delete.py`); the test is
  `test_owner_delete_waits_for_resume_before_removing`.

## Running

Requires Java 17+ and a `tla2tools.jar` from the
[TLA+ releases](https://github.com/tlaplus/tlaplus/releases).
Point `TLA_JAR` at it:

```sh
TLA_JAR=/path/to/tla2tools.jar ./run.sh
```

The script runs every config and checks its expected exit status: 0 for a
passing model, 12 for an intentional safety counterexample. It exits nonzero
if any result differs, including TLC startup, parsing or evaluation errors.
TLC writes `states/`; `run.sh` uses `-cleanup`.

## Limits

The models are safety properties only.  They do not cover the async queue,
restart replay beyond the modelled crash, `mode=chat` versus `mode=agent`, or
liveness.  They are not a code replay: the mapping to implementation lines is
in the table above.

Deletion removes current data; it does not prohibit later submissions.
Resubmitting old messages after deletion may create memories again. The
storage-level test `test_replacement_cut_after_owner_delete_accepts_resubmission`
records that behavior; it is not an outstanding tombstone requirement.
Retry duplicates remain visible as counterexamples without adding a separate
message-ownership or deduplication mechanism.
