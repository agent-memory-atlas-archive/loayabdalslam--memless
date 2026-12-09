from datetime import datetime, timedelta, timezone

from memless import AgentContext, MemlessDB


def test_bitemporal_superseding_and_time_travel():
    db = MemlessDB(":memory:")
    t1 = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc)

    r1 = db.remember("Alice works at AcmeCorp.", valid_from=t1)
    assert len(r1.edges_created) == 1
    assert len(r1.edges_superseded) == 0

    r2 = db.remember("Alice works at NovaAI.", valid_from=t2)
    assert len(r2.edges_created) == 1
    assert len(r2.edges_superseded) == 1
    assert r2.edges_superseded[0].valid_to == t2
    assert r2.edges_superseded[0].superseded_by == r2.edges_created[0].id

    # Current state: only NovaAI is active
    active_edges = [e for e in db.get_edges() if e.relation == "WORKS_AT"]
    assert len(active_edges) == 1
    target_now = db.get_node(active_edges[0].target_id)
    assert target_now is not None and target_now.name == "NovaAI"

    # Time-travel to February 2026: AcmeCorp was active!
    feb = datetime(2026, 2, 1, 0, 0, tzinfo=timezone.utc)
    past_ctx = AgentContext(as_of=feb)
    past_edges = [e for e in db.get_edges(context=past_ctx) if e.relation == "WORKS_AT"]
    assert len(past_edges) == 1
    target_past = db.get_node(past_edges[0].target_id)
    assert target_past is not None and target_past.name == "AcmeCorp"

    # Full history includes both
    hist_ctx = AgentContext(include_superseded=True)
    all_edges = [e for e in db.get_edges(context=hist_ctx) if e.relation == "WORKS_AT"]
    assert len(all_edges) == 2
    db.close()


def test_arabic_ingestion_and_replacement():
    db = MemlessDB(":memory:")
    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = t1 + timedelta(days=30)

    r1 = db.remember("أحمد يعمل في شركة النيل.", valid_from=t1)
    assert len(r1.edges_created) == 1

    r2 = db.remember("أحمد يعمل في شركة المستقبل.", valid_from=t2)
    assert len(r2.edges_superseded) == 1

    res = db.ask("أحمد يعمل في أي شركة؟")
    assert "المستقبل" in res.answer
    db.close()
