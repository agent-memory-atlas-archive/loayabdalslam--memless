from memless import AgentContext, MemlessDB


def test_execution_provenance_graph():
    db = MemlessDB(":memory:")
    ctx = AgentContext(agent_id="architect_agent", namespaces=["engineering"])

    run = db.start_run("Evaluate cache backend for low latency", context=ctx)
    s1 = db.record_step(run.id, "Benchmark", "Ran latency benchmarks on Redis vs Dragonfly", context=ctx)
    t1 = db.record_tool_call(
        s1.id,
        tool_name="run_benchmark",
        tool_input={"targets": ["Redis", "Dragonfly"]},
        tool_output={"Redis_p99_ms": 4.2, "Dragonfly_p99_ms": 1.1},
        context=ctx,
    )
    s2 = db.record_step(run.id, "Select Backend", "Choose faster backend", context=ctx, parent_step_id=s1.id)
    dec = db.record_decision(
        s2.id,
        decision="Adopt Dragonfly",
        rationale="Dragonfly achieved 1.1ms p99 vs 4.2ms for Redis",
        context=ctx,
        influenced_by_node_ids=[t1.id],
    )

    sub, refs = db.trace_provenance([dec.id], context=ctx, max_hops=3)
    node_names = {n.name for n in sub.nodes}
    assert "Adopt Dragonfly" in node_names
    assert "run_benchmark" in node_names
    assert len(refs) >= 3

    # Natural language query about why the decision was made
    res = db.ask("Why did architect_agent decide to Adopt Dragonfly?", context=ctx)
    assert res.strategy_used == "multihop"
    assert len(res.provenance) >= 1
    assert "Dragonfly" in res.answer
    db.close()
