#!/bin/sh
set -u
cd "$(dirname "$0")"
: "${TLA_JAR:?set TLA_JAR to a tla2tools.jar}"
run() {
  module=$1
  cfg=$2
  echo "=== $module / $cfg ==="
  if java -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC \
    -workers auto -cleanup -config "$cfg.cfg" "$module.tla"; then
    echo "PASS $module/$cfg"
  else
    echo "FAIL $module/$cfg (see the invariant above)"
  fi
}
for cfg in AsBuilt NoDeleteRace NoPartialFail Clean NoDuplicate AgentOnly; do
  run MemcellDelivery "$cfg"
done
for cfg in OwnSameSet OwnSubset OwnNoPartial; do
  run MemcellOwnership "$cfg"
done
for cfg in LockNo LockYes; do
  run MemcellLock "$cfg"
done
