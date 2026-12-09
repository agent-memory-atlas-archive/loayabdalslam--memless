"""
Level 3 — Multi-Agent Shared Memory + Safe Memory Branching + Execution Provenance.

Shows an enterprise multi-agent workflow where:
  - Agent A (planner) and Agent B (coder) share team memory while keeping private notes isolated
  - Coder forks an experimental branch (`fork_branch`) to test a risky architecture change safely
  - Execution lineage (`Run -> Step -> ToolCall -> Decision`) explains WHY a decision was made
"""

from memless import AgentContext, MemlessDB, Visibility


def main() -> None:
    with MemlessDB(":memory:") as db:
        planner = AgentContext(agent_id="planner_agent", namespaces=["platform"])
        coder = AgentContext(agent_id="coder_agent", namespaces=["platform"])

        # 1. Shared team knowledge vs private agent note
        db.remember("GatewayService depends on AuthService.", context=planner, visibility=Visibility.TEAM)
        db.remember("PlannerDraft uses ExperimentalHeuristic.", context=planner, visibility=Visibility.PRIVATE)

        # 2. Execution & Provenance Graph
        run = db.start_run("Reduce AuthService p99 latency", context=coder)
        step = db.record_step(run.id, "Profile DB", "Inspected query latency", context=coder)
        tool = db.record_tool_call(step.id, "pg_stat_statements", {"top": 5}, {"p99_ms": 48}, context=coder)
        db.record_decision(
            step.id,
            decision="Add Redis Read-Through Cache",
            rationale="Cut p99 from 48ms to <2ms",
            context=coder,
            influenced_by_node_ids=[tool.id],
        )

        # 3. Safe Memory Branching
        db.fork_branch("try_sqlite_cache", from_branch="main", context=coder)
        db.remember("AuthService uses SQLiteCache.", context=coder, branch_id="try_sqlite_cache")
        print("Branch view:", db.ask("What does AuthService use?", context=coder, branch_id="try_sqlite_cache").answer)
        db.discard_branch("try_sqlite_cache")
        print("Main view (clean):", db.ask("Why did coder_agent decide to Add Redis Read-Through Cache?", context=planner).answer)


if __name__ == "__main__":
    main()
