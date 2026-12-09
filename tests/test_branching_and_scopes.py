from memless import AgentContext, MemlessDB, Visibility


def test_branch_fork_isolation_and_merge():
    db = MemlessDB(":memory:")
    db.remember("PaymentService uses Postgres.")

    # Fork experimental branch
    db.fork_branch("exp_redis", from_branch="main", description="Test switching cache")
    exp_ctx = AgentContext(branch_id="exp_redis")
    db.remember("PaymentService uses Redis.", context=exp_ctx)

    # Main branch must NOT see Redis
    main_res = db.ask("What does PaymentService use?", branch_id="main")
    assert "Postgres" in main_res.answer
    assert "Redis" not in main_res.answer

    # Experimental branch sees both inherited Postgres and new Redis
    exp_res = db.ask("What does PaymentService use?", branch_id="exp_redis")
    assert "Redis" in exp_res.answer
    assert "Postgres" in exp_res.answer

    # Merge back into main
    merged = db.merge_branch("exp_redis", into="main")
    assert merged["edges_merged"] >= 1

    main_after = db.ask("What does PaymentService use?", branch_id="main")
    assert "Redis" in main_after.answer
    db.close()


def test_branch_discard():
    db = MemlessDB(":memory:")
    db.fork_branch("temp_plan")
    db.remember("AlphaAgent uses TempTool.", branch_id="temp_plan")
    discarded = db.discard_branch("temp_plan", purge_data=True)
    assert discarded["nodes_removed"] >= 1
    assert db.store.get_branch("temp_plan").status == "discarded"
    db.close()


def test_multi_agent_scopes_and_private_visibility():
    db = MemlessDB(":memory:")
    ctx_a = AgentContext(agent_id="agent_a", namespaces=["team_alpha"])
    ctx_b = AgentContext(agent_id="agent_b", namespaces=["team_alpha"])
    ctx_other = AgentContext(agent_id="agent_c", namespaces=["team_beta"])

    db.remember("SecretKey belongs to VaultA.", context=ctx_a, visibility=Visibility.PRIVATE)
    db.remember("SharedAPI uses GraphQL.", context=ctx_a, visibility=Visibility.TEAM)
    db.remember("CompanyPolicy uses ZeroTrust.", context=ctx_a, visibility=Visibility.GLOBAL)

    # Agent A sees its own private episode/nodes
    assert any("SecretKey" in n.summary or n.name == "SecretKey" for n in db.list_nodes(ctx_a))

    # Agent B in same team sees TEAM + GLOBAL, NOT Agent A's PRIVATE memory
    b_nodes = db.list_nodes(ctx_b)
    assert not any("SecretKey" in n.summary or n.name == "SecretKey" for n in b_nodes)
    assert any(n.name == "SharedAPI" for n in b_nodes)
    assert any(n.name == "CompanyPolicy" for n in b_nodes)

    # Agent C in different namespace sees GLOBAL only, NOT team_alpha TEAM memory
    c_nodes = db.list_nodes(ctx_other)
    assert not any(n.name == "SharedAPI" for n in c_nodes)
    assert any(n.name == "CompanyPolicy" for n in c_nodes)
    db.close()
