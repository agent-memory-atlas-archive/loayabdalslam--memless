from __future__ import annotations

from memless.models import AgentContext, Edge
from memless.storage.rust_store import RustGraphStore


def resolve_and_insert_edge(
    store: RustGraphStore,
    new_edge: Edge,
    ctx: AgentContext,
    exclusive: bool = False,
    replaces_target_name: str | None = None,
) -> tuple[Edge, list[Edge]]:
    """
    Insert a bi-temporal edge while non-destructively superseding conflicting active edges
    natively inside the Rust core engine.
    """
    return store.resolve_and_insert_edge(
        new_edge,
        ctx=ctx,
        exclusive=exclusive,
        replaces_target_name=replaces_target_name,
    )
