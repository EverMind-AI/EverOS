---- MODULE MemcellLock ----
\* The owner-delete / resume interleaving after the serialization fix.
\* One memcell, two senders; resume holds the session lock from load to write.
EXTENDS Naturals

CONSTANTS DeleteTakesLock

VARIABLES status, payload, written, episodes, loaded, lock, deleted

vars == <<status, payload, written, episodes, loaded, lock, deleted>>

Init ==
  /\ status = "pending"
  /\ payload = {"u1", "u2"}
  /\ written = {}
  /\ episodes = [u \in {"u1", "u2"} |-> 0]
  /\ loaded = {}
  /\ lock = "none"
  /\ deleted = {}

ResumeStart ==
  /\ status \in {"pending", "failed"}
  /\ lock = "none"
  /\ loaded' = payload
  /\ lock' = "resume"
  /\ UNCHANGED <<status, payload, written, episodes, deleted>>

ResumeFinish ==
  /\ status \in {"pending", "failed"}
  /\ lock = "resume"
  /\ loaded # {}
  /\ episodes' = [u \in {"u1", "u2"} |->
        episodes[u] + (IF u \in loaded THEN 1 ELSE 0)]
  /\ written' = written \cup loaded
  /\ status' = "done"
  /\ loaded' = {}
  /\ lock' = "none"
  /\ UNCHANGED <<payload, deleted>>

\* The owner delete does not take the session lock in the broken version; it
\* lands between load and write, and the write recreates the owner.
DeleteOwner(u) ==
  /\ u \in payload
  /\ (DeleteTakesLock => lock = "none")
  /\ deleted' = deleted \cup {u}
  /\ payload' = payload \ {u}
  /\ episodes' = [episodes EXCEPT ![u] = 0]
  /\ UNCHANGED <<status, written, loaded, lock>>

Crash ==
  /\ lock' = "none"
  /\ loaded' = {}
  /\ UNCHANGED <<status, payload, written, episodes, deleted>>

Next ==
  \/ ResumeStart
  \/ ResumeFinish
  \/ \E u \in {"u1", "u2"} : DeleteOwner(u)
  \/ Crash

Spec == Init /\ [][Next]_vars

NoResurrect == deleted = {} \/ \A u \in deleted : episodes[u] = 0

====
