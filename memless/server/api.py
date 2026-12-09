from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from memless.core.db import MemlessDB
from memless.models import AgentContext, NodeType, QueryStrategy, Visibility
from memless.query.dsl import GraphQueryPlan


class RememberRequest(BaseModel):
    text: str
    agent_id: str = "default"
    namespace: str = "default"
    branch_id: str = "main"
    visibility: Visibility = Visibility.TEAM
    valid_from: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AskRequest(BaseModel):
    question: str
    strategy: QueryStrategy = QueryStrategy.AUTO
    agent_id: str = "default"
    namespaces: list[str] = Field(default_factory=lambda: ["default"])
    branch_id: str = "main"
    as_of: datetime | None = None
    include_superseded: bool = False


class DSLRequest(BaseModel):
    plan: GraphQueryPlan
    context: AgentContext = Field(default_factory=AgentContext)


class ForkBranchRequest(BaseModel):
    branch_id: str
    from_branch: str = "main"
    description: str = ""
    agent_id: str = "default"


class MergeBranchRequest(BaseModel):
    branch_id: str
    into: str = "main"


class DiscardBranchRequest(BaseModel):
    branch_id: str
    purge_data: bool = True


class StartRunRequest(BaseModel):
    goal: str
    agent_id: str = "default"
    namespace: str = "default"
    branch_id: str = "main"
    metadata: dict[str, Any] = Field(default_factory=dict)


def create_app(db: MemlessDB | None = None, db_path: str = "memless.db") -> FastAPI:
    app = FastAPI(
        title="Memless — Agentic Graph Database API",
        version="0.1.0",
        description="Embedded-first Agentic Graph Database with Natural Language Querying",
    )
    database = db or MemlessDB(db_path=db_path)
    app.state.db = database

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/studio")
    def studio_ui() -> FileResponse:
        root = Path(__file__).resolve().parent.parent.parent
        studio_path = root / "landing" / "studio.html"
        if not studio_path.exists():
            raise HTTPException(status_code=404, detail="Memless Studio HTML not found")
        return FileResponse(studio_path, media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "engine": "memless"}

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return database.stats()

    @app.post("/remember")
    def remember(req: RememberRequest) -> dict[str, Any]:
        ctx = AgentContext(
            agent_id=req.agent_id,
            namespaces=[req.namespace],
            branch_id=req.branch_id,
        )
        res = database.remember(
            text=req.text,
            context=ctx,
            valid_from=req.valid_from,
            visibility=req.visibility,
            metadata=req.metadata,
        )
        return res.model_dump(mode="json")

    @app.post("/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        ctx = AgentContext(
            agent_id=req.agent_id,
            namespaces=req.namespaces,
            branch_id=req.branch_id,
            as_of=req.as_of,
            include_superseded=req.include_superseded,
        )
        res = database.ask(req.question, context=ctx, strategy=req.strategy)
        return res.model_dump(mode="json")

    @app.post("/dsl")
    def query_dsl(req: DSLRequest) -> dict[str, Any]:
        res = database.query_dsl(req.plan, context=req.context)
        return res.model_dump(mode="json")

    @app.get("/nodes")
    def list_nodes(
        agent_id: str = "default",
        namespace: str = "default",
        branch_id: str = "main",
        node_type: NodeType | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        ctx = AgentContext(agent_id=agent_id, namespaces=[namespace], branch_id=branch_id)
        nodes = database.list_nodes(context=ctx, node_type=node_type, limit=limit)
        return [n.model_dump(mode="json", exclude={"embedding"}) for n in nodes]

    @app.get("/edges")
    def list_edges(
        agent_id: str = "default",
        namespace: str = "default",
        branch_id: str = "main",
        relation: str | None = None,
        include_superseded: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        ctx = AgentContext(
            agent_id=agent_id,
            namespaces=[namespace],
            branch_id=branch_id,
            include_superseded=include_superseded,
        )
        edges = database.get_edges(context=ctx, relation=relation, limit=limit)
        return [e.model_dump(mode="json", exclude={"embedding"}) for e in edges]

    @app.get("/branches")
    def list_branches() -> list[dict[str, Any]]:
        return [b.model_dump(mode="json") for b in database.list_branches()]

    @app.post("/branches/fork")
    def fork_branch(req: ForkBranchRequest) -> dict[str, Any]:
        ctx = AgentContext(agent_id=req.agent_id)
        try:
            branch = database.fork_branch(
                req.branch_id,
                from_branch=req.from_branch,
                description=req.description,
                context=ctx,
            )
            return branch.model_dump(mode="json")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/branches/merge")
    def merge_branch(req: MergeBranchRequest) -> dict[str, int]:
        return database.merge_branch(req.branch_id, into=req.into)

    @app.post("/branches/discard")
    def discard_branch(req: DiscardBranchRequest) -> dict[str, int]:
        try:
            return database.discard_branch(req.branch_id, purge_data=req.purge_data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/runs")
    def start_run(req: StartRunRequest) -> dict[str, Any]:
        ctx = AgentContext(agent_id=req.agent_id, namespaces=[req.namespace], branch_id=req.branch_id)
        node = database.start_run(req.goal, context=ctx, metadata=req.metadata)
        return node.model_dump(mode="json", exclude={"embedding"})

    return app
