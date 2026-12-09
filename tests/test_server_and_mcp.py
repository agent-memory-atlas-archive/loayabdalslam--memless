import json

from fastapi.testclient import TestClient

from memless import MemlessDB
from memless.mcp.server import MemlessMCPServer
from memless.server.api import create_app


def test_fastapi_endpoints():
    db = MemlessDB(":memory:")
    app = create_app(db=db)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"

    rem = client.post("/remember", json={"text": "BillingService uses Stripe."})
    assert rem.status_code == 200
    assert len(rem.json()["edges_created"]) == 1

    ask = client.post("/ask", json={"question": "What does BillingService use?"})
    assert ask.status_code == 200
    assert "Stripe" in ask.json()["answer"]

    fork = client.post("/branches/fork", json={"branch_id": "test_br", "from_branch": "main"})
    assert fork.status_code == 200
    assert fork.json()["id"] == "test_br"

    branches = client.get("/branches").json()
    assert any(b["id"] == "test_br" for b in branches)
    db.close()


def test_mcp_jsonrpc_server():
    db = MemlessDB(":memory:")
    server = MemlessMCPServer(db)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "memless"

    tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert "memless_remember" in tool_names
    assert "memless_ask" in tool_names

    call_rem = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "memless_remember", "arguments": {"text": "SearchAgent owns VectorIndex."}},
        }
    )
    rem_data = json.loads(call_rem["result"]["content"][0]["text"])
    assert rem_data["edges_created"] == 1

    call_ask = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "memless_ask", "arguments": {"question": "Who owns VectorIndex?"}},
        }
    )
    ask_data = json.loads(call_ask["result"]["content"][0]["text"])
    assert "SearchAgent" in ask_data["answer"]
    db.close()
