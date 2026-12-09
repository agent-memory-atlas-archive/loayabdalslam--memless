"""End-to-end demo of Memless: Agentic Graph Database with Natural Language Querying."""

from datetime import datetime, timezone

from memless import AgentContext, MemlessDB, Visibility


def main() -> None:
    with MemlessDB(":memory:") as db:
        planner = AgentContext(agent_id="planner_agent", namespaces=["platform"])
        coder = AgentContext(agent_id="coder_agent", namespaces=["platform"])

        print("=== 1. Episodic & Semantic Ingestion + Bi-Temporal Resolution ===")
        t1 = datetime(2026, 1, 10, tzinfo=timezone.utc)
        t2 = datetime(2026, 4, 20, tzinfo=timezone.utc)

        db.remember("OrderService uses Redis.", context=planner, valid_from=t1)
        db.remember("OrderService depends on AuthService.", context=planner, valid_from=t1)
        db.remember("AuthService uses Postgres.", context=planner, valid_from=t1)

        # Agent execution & provenance trace
        run = db.start_run("Reduce cache memory footprint", context=coder)
        step1 = db.record_step(run.id, "Profile Cache", "Measured Redis RAM at 24GB", context=coder)
        tool = db.record_tool_call(
            step1.id,
            tool_name="prometheus_query",
            tool_input={"metric": "redis_memory_bytes"},
            tool_output={"gb": 24.3},
            context=coder,
        )
        step2 = db.record_step(run.id, "Migrate Cache", "Switch cache engine", context=coder, parent_step_id=step1.id)
        db.record_decision(
            step2.id,
            decision="Switch OrderService to Dragonfly",
            rationale="Cut RAM usage by 60% with drop-in Redis compatibility",
            context=coder,
            influenced_by_node_ids=[tool.id],
        )

        # Fact update automatically supersedes old Redis edge without deleting history
        update = db.remember(
            "OrderService switched from Redis to Dragonfly because of high RAM usage.",
            context=coder,
            valid_from=t2,
        )
        print(f"Superseded edges: {len(update.edges_superseded)}")

        print("\n=== 2. Natural Language Queries (EN & AR) ===")
        for q in [
            "What does OrderService use now?",
            "What changed for OrderService and why?",
            "How many tools were called?",
            "كم أداة تم استخدامها؟",
        ]:
            res = db.ask(q, context=planner)
            print(f"\nQ: {q}\nStrategy: {res.strategy_used}\n{res.answer}")

        print("\n=== 3. Time-Travel Query (as_of Feb 2026) ===")
        feb = datetime(2026, 2, 1, tzinfo=timezone.utc)
        past = db.ask("What does OrderService use?", context=planner, as_of=feb)
        print(past.answer)

        print("\n=== 4. Memory Branching (Safe Experimentation) ===")
        db.fork_branch("exp_sqlite_cache", from_branch="main", context=coder)
        db.remember("OrderService uses SQLiteCache.", context=coder, branch_id="exp_sqlite_cache")
        print("In branch exp_sqlite_cache:", db.ask("What does OrderService use?", context=coder, branch_id="exp_sqlite_cache").answer)
        print("In main branch (unpolluted):", db.ask("What does OrderService use?", context=coder, branch_id="main").answer)
        db.discard_branch("exp_sqlite_cache")

        print("\n=== 5. Multi-Agent Private Scope ===")
        db.remember("PrivateNote uses DraftPlan.", context=planner, visibility=Visibility.PRIVATE)
        print("Stats:", db.stats())


if __name__ == "__main__":
    main()
