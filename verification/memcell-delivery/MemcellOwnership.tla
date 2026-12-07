---- MODULE MemcellOwnership ----
\* v2.2: message ownership and partial resends.  v2.1 kept the message set
\* implicit; this model makes it explicit and checks _retire_replaced's
\* exact-set rule.  One sender, two messages, two cells.
EXTENDS Naturals, FiniteSets

Cells == {"old", "new"}
Msgs == {"m1", "m2"}
CONSTANTS ResendSet,   \* the message set a client resends; subset of Msgs
          AllowPartial  \* a failed cell may have written some messages

VARIABLES status, content, written, episodes, inflight, retried

vars == <<status, content, written, episodes, inflight, retried>>

Init ==
  /\ status = [c \in Cells |-> IF c = "old" THEN "pending" ELSE "absent"]
  /\ content = [c \in Cells |-> IF c = "old" THEN Msgs ELSE {}]
  /\ written = [c \in Cells |-> {}]
  /\ episodes = [m \in Msgs |-> 0]
  /\ inflight = {}
  /\ retried = {}

Start(c) ==
  /\ status[c] \in {"pending", "failed"}
  /\ c \notin inflight
  /\ inflight' = inflight \cup {c}
  /\ UNCHANGED <<status, content, written, episodes, retried>>

Write(c, m) ==
  /\ c \in inflight
  /\ m \in content[c]
  /\ m \notin written[c]
  /\ written' = [written EXCEPT ![c] = @ \cup {m}]
  /\ episodes' = [episodes EXCEPT ![m] = @ + 1]
  /\ UNCHANGED <<status, content, inflight, retried>>

Succeed(c) ==
  /\ c \in inflight
  /\ content[c] \subseteq written[c]
  /\ status' = [status EXCEPT ![c] = "done"]
  /\ inflight' = inflight \ {c}
  /\ UNCHANGED <<content, written, episodes, retried>>

Fail(c) ==
  /\ c \in inflight
  /\ (AllowPartial \/ written[c] = {})
  /\ status' = [status EXCEPT ![c] = "failed"]
  /\ inflight' = inflight \ {c}
  /\ UNCHANGED <<content, written, episodes, retried>>

\* Resume replays the whole cell, skipping messages already written for it.
\* It never looks at another cell's episodes.
Resume(c) ==
  /\ status[c] \in {"pending", "failed"}
  /\ c \notin inflight
  /\ episodes' = [m \in Msgs |->
        episodes[m] + (IF m \in content[c] \ written[c] THEN 1 ELSE 0)]
  /\ written' = [written EXCEPT ![c] = @ \cup content[c]]
  /\ status' = [status EXCEPT ![c] = "done"]
  /\ UNCHANGED <<content, inflight, retried>>

\* A failed cell that already wrote something owns the resend; the index may
\* lag, but the work exists and resume completes it.
RetryWritten(c) ==
  /\ status[c] = "failed"
  /\ written[c] # {}
  /\ c \notin retried
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<status, content, written, episodes, inflight>>

\* A done/retired cell owns the resend.
RetryFinished(c) ==
  /\ status[c] \in {"done", "retired"}
  /\ c \notin retried
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<status, content, written, episodes, inflight>>

\* The boundary cut on a resend of an empty failed cell.  If ResendSet equals
\* the failed cell's set, _retire_replaced marks that cell retired (done); a
\* subset/superset is not retired and remains resumable next to the new cell.
Resend(c, n) ==
  /\ c # n
  /\ c \notin inflight
  /\ c \notin retried
  /\ status[n] = "absent" \* the new cell slot is free
  /\ content[n] = {}
  /\ status[c] = "failed"
  /\ written[c] = {}
  /\ content' = [content EXCEPT ![n] = ResendSet]
  /\ status' = [status EXCEPT
        ![c] = IF status[c] = "failed" /\ ResendSet = content[c]
               THEN "retired" ELSE status[c],
        ![n] = "pending"]
  /\ written' = [written EXCEPT ![n] = {}]
  /\ retried' = retried \cup {c}
  /\ UNCHANGED <<episodes, inflight>>

Next ==
  \/ \E c \in Cells : Start(c)
  \/ \E c \in Cells, m \in Msgs : Write(c, m)
  \/ \E c \in Cells : Succeed(c)
  \/ \E c \in Cells : Fail(c)
  \/ \E c \in Cells : Resume(c)
  \/ \E c \in Cells : RetryWritten(c)
  \/ \E c \in Cells : RetryFinished(c)
  \/ \E c, n \in Cells : Resend(c, n)

Spec == Init /\ [][Next]_vars

NoDuplicatePerMessage == \A m \in Msgs : episodes[m] <= 1
RetiredNotInflight == \A c \in Cells : status[c] = "retired" => c \notin inflight
====
