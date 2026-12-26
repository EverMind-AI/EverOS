"""An undrained backfill replay is not a completed backfill.

Phase 2/3 return ``drained=False`` when ``wait_idle`` times out. Before this
regression the phase still printed "phase complete", the summary counted no
failure, and ``run_backfill`` exited 0. The run now stops at that phase with
``INCOMPLETE`` and exit code 5, and the CLI does not claim the phase completed.
"""

from __future__ import annotations

import pytest

from everos.entrypoints.cli.commands._backfill import run_backfill
from everos.memory.models import Cluster
from everos.memory.ports import Scope
from everos.service import BackfillOutcome, BackfillSummary, NullBackfillPresenter
from tests.fakes import (
    FakeEmbeddingProvider,
    InMemoryAgentSkillIndex,
    InMemoryClusterStore,
    InMemorySkillFiles,
    InMemoryVectorTable,
    RecordingCascade,
    ScriptedReplayEngine,
    backfill_deps,
    episode_row,
    make_ops,
)


class _NoClusters(InMemoryClusterStore):
    async def find_cluster_for_member(self, scope, member_type, member_id):  # type: ignore[no-untyped-def]
        return None


def _clusters_ops(engine: ScriptedReplayEngine):
    deps = backfill_deps(
        embedding=FakeEmbeddingProvider(),
        tables={
            "episode": InMemoryVectorTable("episode", [episode_row()]),
            "agent_case": InMemoryVectorTable("agent_case", []),
        },
        clusters=_NoClusters(),
        engine_for=lambda specs: engine,
    )
    return make_ops(backfill=deps)


def _skills_ops(engine: ScriptedReplayEngine):
    owner = Scope(
        app_id="default", project_id="default", owner_id="agent_a", owner_type="agent"
    )
    clusters = InMemoryClusterStore()
    clusters.seed(
        owner,
        "agent_case",
        Cluster(
            id="c_1",
            centroid=(0.0,),
            count=2,
            last_ts=0,
            members=["case_1", "case_2"],
        ),
    )
    deps = backfill_deps(
        embedding=FakeEmbeddingProvider(),
        clusters=clusters,
        skills=InMemoryAgentSkillIndex(),
        skill_files=InMemorySkillFiles(),
        cascade=RecordingCascade(),
        engine_for=lambda specs: engine,
    )
    return make_ops(backfill=deps)


async def test_clusters_replay_that_does_not_drain_is_incomplete() -> None:
    engine = ScriptedReplayEngine(drains=False)
    summary = BackfillSummary()

    outcome = await _clusters_ops(engine).backfill(
        "clusters",
        auto_yes=True,
        presenter=NullBackfillPresenter(),
        summary=summary,
    )

    assert outcome is BackfillOutcome.INCOMPLETE
    assert summary.clusters is not None
    assert summary.clusters.drained is False
    assert summary.undrained_phases == ("clusters",)
    assert engine.stopped is True


async def test_skills_replay_that_does_not_drain_is_incomplete() -> None:
    engine = ScriptedReplayEngine(drains=False)
    summary = BackfillSummary()

    outcome = await _skills_ops(engine).backfill(
        "skills",
        auto_yes=True,
        presenter=NullBackfillPresenter(),
        summary=summary,
    )

    assert outcome is BackfillOutcome.INCOMPLETE
    assert summary.skills is not None
    assert summary.skills.drained is False
    assert summary.undrained_phases == ("skills",)
    assert engine.stopped is True


async def test_all_stops_before_skills_when_clusters_do_not_drain() -> None:
    engine = ScriptedReplayEngine(drains=False)
    summary = BackfillSummary()

    outcome = await _clusters_ops(engine).backfill(
        "all",
        auto_yes=True,
        presenter=NullBackfillPresenter(),
        summary=summary,
    )

    assert outcome is BackfillOutcome.INCOMPLETE
    assert summary.clusters is not None
    assert summary.skills is None


async def test_cli_does_not_print_phase_complete_for_undrained_clusters(
    capsys: pytest.CaptureFixture[str],
) -> None:
    engine = ScriptedReplayEngine(drains=False)

    code = await run_backfill(_clusters_ops(engine), phase="clusters", auto_yes=True)
    out = capsys.readouterr().out

    assert code == 5
    assert "phase 2 incomplete" in out
    assert "phase 2 complete" not in out
    assert "Exit: INCOMPLETE  (5)" in out
    assert "[INCOMPLETE]" in out


async def test_drained_clusters_still_success_and_cli_says_complete(
    capsys: pytest.CaptureFixture[str],
) -> None:
    engine = ScriptedReplayEngine(drains=True)

    code = await run_backfill(_clusters_ops(engine), phase="clusters", auto_yes=True)
    out = capsys.readouterr().out

    assert code == 0
    assert "phase 2 complete" in out
    assert "INCOMPLETE" not in out
