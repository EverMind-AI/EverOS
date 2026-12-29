#!/bin/sh
set -u
cd "$(dirname "$0")" || exit 1
: "${TLA_JAR:?set TLA_JAR to a tla2tools.jar}"
result=0
run() {
  module=$1
  cfg=$2
  expected=$3
  echo "=== $module / $cfg ==="
  actual=0
  java -XX:+UseParallelGC -cp "$TLA_JAR" tlc2.TLC \
    -workers auto -cleanup -config "$cfg.cfg" "$module.tla" || actual=$?
  if [ "$actual" -eq "$expected" ]; then
    echo "OK $module/$cfg (exit $actual)"
  else
    echo "UNEXPECTED $module/$cfg: exit $actual, expected $expected" >&2
    result=1
  fi
}
# TLC returns 12 for a violated safety invariant, not for setup/evaluation errors.
for cfg in AsBuilt NoDeleteRace NoPartialFail Clean; do
  run MemcellDelivery "$cfg" 12
done
for cfg in NoDuplicate AgentOnly; do
  run MemcellDelivery "$cfg" 0
done
for cfg in OwnSameSet OwnNoPartial; do
  run MemcellOwnership "$cfg" 0
done
run MemcellOwnership OwnSubset 12
run MemcellLock LockNo 12
run MemcellLock LockYes 0
exit "$result"
