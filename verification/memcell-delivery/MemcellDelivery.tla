---- MODULE MemcellDelivery ----
\* v2.1: v2 plus the episode index (cascade lag), the agent-case track and the
\* held_by choice.  Three cells; every non-absent cell is a candidate holder
\* of the same message set, which is the arbitrariness of `held_by`.
EXTENDS Naturals, FiniteSets

Cells == {"old", "new", "new2"}
Senders == {"u1", "u2"}

CONSTANTS AllowPartialFail, AllowDeleteAfterLoad, AllowIndex

VARIABLES status, inflight, payload, written, indexed, agentDone, agentTotal,
          episodes, loaded, deleted, retried

vars == <<status, inflight, payload, written, indexed, agentDone, agentTotal,
          episodes, loaded, deleted, retried>>

Init ==
  /\ status = [c \in Cells |-> IF c = "old" THEN "pending" ELSE "absent"]
  /\ inflight = {}
  /\ payload = [c \in Cells |-> IF c = "old" THEN Senders ELSE {}]
  /\ written = [c \in Cells |-> {}]
  /\ indexed = [c \in Cells |-> {}]
  /\ agentDone = [c \in Cells |-> FALSE]
  /\ agentTotal = 0
  /\ episodes = [u \in Senders |-> 0]
  /\ loaded = [c \in Cells |-> {}]
  /\ deleted = {}
  /\ retried = {}

Start(c) ==
  /\ status[c] \in {"pending", "failed"}
  /\ c \notin inflight
  /\ inflight' = inflight \cup {c}
  /\ UNCHANGED <<status, payload, written, indexed, agentDone, agentTotal,
                   episodes, loaded, deleted, retried>>

WriteUser(c, u) ==
  /\ c \in inflight
  /\ u \in payload[c]
  /\ u \notin written[c]
  /\ written' = [written EXCEPT ![c] = @ \cup {u}]
  /\ episodes' = [episodes EXCEPT ![u] = @ + 1]
  /\ UNCHANGED <<status, inflight, payload, indexed, agentDone, agentTotal,
                   loaded, deleted, retried>>

WriteAgent(c) ==
  /\ c \in inflight
  /\ ~agentDone[c]
  /\ agentDone' = [agentDone EXCEPT ![c] = TRUE]
  /\ agentTotal' = agentTotal + 1
  /\ UNCHANGED <<status, inflight, payload, written, indexed, episodes,
                   loaded, deleted, retried>>

Succeed(c) ==
  /\ c \in inflight
  /\ payload[c] \subseteq written[c]
  /\ agentDone[c]
  /\ status' = [status EXCEPT ![c] = "done"]
  /\ inflight' = inflight \ {c}
  /\ UNCHANGED <<payload, written, indexed, agentDone, agentTotal, episodes,
                   loaded, deleted, retried>>

Fail(c) ==
  /\ c \in inflight
  /\ (AllowPartialFail \/ (written[c] = {} /\ ~agentDone[c]))
  /\ status' = [status EXCEPT ![c] = "failed"]
  /\ inflight' = inflight \ {c}
  /\ UNCHANGED <<payload, written, indexed, agentDone, agentTotal, episodes,
                   loaded, deleted, retried>>

Crash ==
  /\ inflight' = {}
  /\ loaded' = [c \in Cells |-> {}]
  /\ UNCHANGED <<status, payload, written, indexed, agentDone, agentTotal,
                   episodes, deleted, retried>>

ResumeLoad(c) ==
  /\ status[c] \in {"pending", "failed"}
  /\ c \notin inflight
  /\ loaded' = [loaded EXCEPT ![c] = payload[c]]
  /\ UNCHANGED <<status, inflight, payload, written, indexed, agentDone,
                   agentTotal, episodes, deleted, retried>>

ResumeWrite(c) ==
  /\ status[c] \in {"pending", "failed"}
  /\ c \notin inflight
  /\ loaded[c] # {}
  /\ episodes' = [u \in Senders |->
        episodes[u] + (IF u \in loaded[c] \ written[c] THEN 1 ELSE 0)]
  /\ written' = [written EXCEPT ![c] = @ \cup loaded[c]]
  /\ agentDone' = [agentDone EXCEPT ![c] = TRUE]
  /\ agentTotal' = agentTotal + (IF agentDone[c] THEN 0 ELSE 1)
  /\ status' = [status EXCEPT ![c] = "done"]
  /\ loaded' = [loaded EXCEPT ![c] = {}]
  /\ UNCHANGED <<inflight, payload, indexed, deleted, retried>>

\* The cascade catches up with an episode already written to markdown.
Index(c, u) ==
  /\ AllowIndex
  /\ u \in written[c]
  /\ u \notin indexed[c]
  /\ indexed' = [indexed EXCEPT ![c] = @ \cup {u}]
  /\ UNCHANGED <<status, inflight, payload, written, agentDone, agentTotal,
                   episodes, loaded, deleted, retried>>

DeleteOwner(u) ==
  /\ u \notin deleted
  /\ (AllowDeleteAfterLoad \/ \A c \in Cells : loaded[c] = {})
  /\ deleted' = deleted \cup {u}
  /\ episodes' = [episodes EXCEPT ![u] = 0]
  /\ indexed' = [c \in Cells |-> indexed[c] \ {u}]
  /\ payload' = [c \in Cells |-> payload[c] \ {u}]
  /\ status' = [c \in Cells |->
        IF status[c] \in {"pending", "failed"} /\ (payload[c] \ {u}) = {}
        THEN "absent" ELSE status[c]]
  /\ UNCHANGED <<inflight, written, agentDone, agentTotal, loaded, retried>>

RetryPending(c) ==
  /\ status[c] = "pending"
  /\ c \notin retried
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<status, inflight, payload, written, indexed, agentDone,
                   agentTotal, episodes, loaded, deleted>>

\* #609: an indexed user episode means the resend is covered.
RetryIndexed(c) ==
  /\ status[c] \in {"done", "failed"}
  /\ indexed[c] # {}
  /\ c \notin retried
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<status, inflight, payload, written, indexed, agentDone,
                   agentTotal, episodes, loaded, deleted>>

\* A done/retired row owns the resend even before its episode is indexed.
\* This is the #668 fix: delivery state, not the episode index, is the
\* authority for a finished cell.
RetryFinished(c) ==
  /\ status[c] \in {"done", "retired"}
  /\ c \notin retried
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<status, inflight, payload, written, indexed, agentDone,
                   agentTotal, episodes, loaded, deleted>>

\* A failed row that already wrote a markdown episode or an agent case owns
\* the resend: the index may lag, but the work exists.  Resume completes it.
RetryFailedWritten(c) ==
  /\ status[c] = "failed"
  /\ (written[c] # {} \/ agentDone[c])
  /\ c \notin retried
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<status, inflight, payload, written, indexed, agentDone,
                   agentTotal, episodes, loaded, deleted>>

\* Only a failed row with no written user episode and no agent case is cut
\* again.  This is the replacement-cut transaction for an empty failure.
RetryCut(c, n) ==
  /\ c # n
  /\ c \notin inflight
  /\ c \notin retried
  /\ status[n] = "absent"
  /\ status[c] = "failed"
  /\ written[c] = {}
  /\ ~agentDone[c]
  /\ status' = [status EXCEPT
        ![c] = IF status[c] = "failed" THEN "retired" ELSE status[c],
        ![n] = "pending"]
  /\ payload' = [payload EXCEPT ![n] = Senders]
  /\ written' = [written EXCEPT ![n] = {}]
  /\ indexed' = [indexed EXCEPT ![n] = {}]
  /\ agentDone' = [agentDone EXCEPT ![n] = FALSE]
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<inflight, agentTotal, episodes, loaded, deleted>>

Next ==
  \/ \E c \in Cells : Start(c)
  \/ \E c \in Cells, u \in Senders : WriteUser(c, u)
  \/ \E c \in Cells : WriteAgent(c)
  \/ \E c \in Cells : Succeed(c)
  \/ \E c \in Cells : Fail(c)
  \/ Crash
  \/ \E c \in Cells : ResumeLoad(c)
  \/ \E c \in Cells : ResumeWrite(c)
  \/ \E c \in Cells, u \in Senders : Index(c, u)
  \/ \E u \in Senders : DeleteOwner(u)
  \/ \E c \in Cells : RetryPending(c)
  \/ \E c \in Cells : RetryIndexed(c)
  \/ \E c \in Cells : RetryFinished(c)
  \/ \E c \in Cells : RetryFailedWritten(c)
  \/ \E c, n \in Cells : RetryCut(c, n)

Spec == Init /\ [][Next]_vars

NoDuplicateUserEpisode == \A u \in Senders : episodes[u] <= 1
NoDuplicateAgentCase == agentTotal <= 1
DeletedOwnerNotResurrected == \A u \in deleted : episodes[u] = 0
RetiredNotInflight == \A c \in Cells : status[c] = "retired" => c \notin inflight

====
