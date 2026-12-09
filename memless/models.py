from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str = "") -> str:
    uid = uuid4().hex[:12]
    return f"{prefix}_{uid}" if prefix else uid


class NodeType(str, Enum):
    ENTITY = "entity"
    EPISODE = "episode"
    FACT = "fact"
    CONCEPT = "concept"
    AGENT = "agent"
    RUN = "run"
    STEP = "step"
    TOOL_CALL = "tool_call"
    DECISION = "decision"
    ARTIFACT = "artifact"


class Visibility(str, Enum):
    PRIVATE = "private"
    TEAM = "team"
    GLOBAL = "global"


class QueryStrategy(str, Enum):
    AUTO = "auto"
    HYBRID = "hybrid"
    DSL = "dsl"
    MULTIHOP = "multihop"


class AgentContext(BaseModel):
    """Execution & access context for every read/write operation."""

    agent_id: str = "default"
    namespaces: list[str] = Field(default_factory=lambda: ["default"])
    branch_id: str = "main"
    as_of: datetime | None = None
    include_superseded: bool = False
    include_global: bool = True


class Node(BaseModel):
    id: str = Field(default_factory=lambda: new_id("nd"))
    node_type: NodeType = NodeType.ENTITY
    name: str
    summary: str = ""
    properties: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    namespace: str = "default"
    owner_agent_id: str = "default"
    visibility: Visibility = Visibility.TEAM
    branch_id: str = "main"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class Edge(BaseModel):
    id: str = Field(default_factory=lambda: new_id("ed"))
    source_id: str
    target_id: str
    relation: str
    fact_text: str = ""
    properties: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    embedding: list[float] | None = None
    namespace: str = "default"
    owner_agent_id: str = "default"
    visibility: Visibility = Visibility.TEAM
    branch_id: str = "main"

    # Bi-temporal timestamps
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: datetime | None = None
    recorded_at: datetime = Field(default_factory=utc_now)
    invalidated_at: datetime | None = None

    # Provenance & contradiction lineage
    superseded_by: str | None = None
    source_episode_id: str | None = None


class Branch(BaseModel):
    id: str
    parent_branch_id: str | None = None
    fork_timestamp: datetime = Field(default_factory=utc_now)
    status: Literal["active", "merged", "discarded"] = "active"
    description: str = ""
    created_by: str = "default"
    created_at: datetime = Field(default_factory=utc_now)


class ProvenanceRef(BaseModel):
    episode_id: str | None = None
    node_id: str | None = None
    edge_id: str | None = None
    summary: str = ""
    timestamp: datetime | None = None


class Subgraph(BaseModel):
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)


class QueryResult(BaseModel):
    question: str
    answer: str
    strategy_used: str
    compiled_plan: dict[str, Any] | None = None
    subgraph: Subgraph = Field(default_factory=Subgraph)
    provenance: list[ProvenanceRef] = Field(default_factory=list)
    reasoning_trace: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractedFact(BaseModel):
    subject: str
    subject_type: NodeType = NodeType.ENTITY
    relation: str
    object: str
    object_type: NodeType = NodeType.ENTITY
    fact_text: str = ""
    confidence: float = 0.9
    exclusive_relation: bool = False
    properties: dict[str, Any] = Field(default_factory=dict)


class RememberResult(BaseModel):
    episode_node: Node
    nodes_created: list[Node] = Field(default_factory=list)
    edges_created: list[Edge] = Field(default_factory=list)
    edges_superseded: list[Edge] = Field(default_factory=list)
