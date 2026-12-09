from datetime import datetime, timezone

from memless import GraphQueryPlan, MemlessDB, QueryStrategy


def _seed_graph(db: MemlessDB) -> None:
    t1 = datetime(2026, 1, 5, tzinfo=timezone.utc)
    t2 = datetime(2026, 4, 10, tzinfo=timezone.utc)

    db.remember("OrderService uses Redis for caching.", valid_from=t1)
    db.remember("OrderService depends on AuthService.", valid_from=t1)
    db.remember("AuthService uses Postgres.", valid_from=t1)
    db.remember("OrderService switched from Redis to Dragonfly because of memory overhead.", valid_from=t2)

    run = db.start_run("Optimize OrderService")
    step = db.record_step(run.id, "Check memory", "Inspect Redis memory")
    db.record_tool_call(step.id, "metrics_query", {"service": "OrderService"}, {"rss_gb": 18})
    db.record_tool_call(step.id, "cost_estimator", {"backend": "Dragonfly"}, {"savings_pct": 40})


def test_hybrid_strategy():
    db = MemlessDB(":memory:")
    _seed_graph(db)
    res = db.ask("What does AuthService use?", strategy=QueryStrategy.HYBRID)
    assert res.strategy_used == "hybrid"
    assert "Postgres" in res.answer
    assert len(res.provenance) >= 1
    db.close()


def test_dsl_aggregate_and_shortest_path():
    db = MemlessDB(":memory:")
    _seed_graph(db)

    # Auto-routed to DSL for counting
    count_res = db.ask("How many tools were called?")
    assert count_res.strategy_used == "dsl"
    assert count_res.metadata.get("node_count") == 2

    # Direct GraphDSL shortest_path between OrderService and Postgres
    path_res = db.query_dsl(
        GraphQueryPlan(operation="shortest_path", seed_entities=["OrderService", "Postgres"], max_hops=4)
    )
    assert path_res.metadata.get("path_length") == 2
    names = [n.name for n in path_res.subgraph.nodes]
    assert "OrderService" in names and "AuthService" in names and "Postgres" in names
    db.close()


def test_multihop_history_and_arabic_routing():
    db = MemlessDB(":memory:")
    _seed_graph(db)

    res_en = db.ask("What changed for OrderService and why?")
    assert res_en.strategy_used == "multihop"
    assert "Dragonfly" in res_en.answer

    res_ar = db.ask("كم أداة تم استخدامها؟")
    assert res_ar.strategy_used == "dsl"
    assert "2" in res_ar.answer
    db.close()
