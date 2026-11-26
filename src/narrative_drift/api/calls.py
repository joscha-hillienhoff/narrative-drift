"""Shift interpretations and their ledger rows as response models, for the queries of detected
topics and of user topics alike."""

import sqlalchemy as sa

from narrative_drift.api import schemas
from narrative_drift.llm import ledger


def llm_call(conn: sa.Connection, call_id: int) -> schemas.LLMCall:
    call = conn.execute(sa.select(ledger.llm_calls).where(ledger.llm_calls.c.id == call_id)).one()
    return schemas.LLMCall(
        id=call.id,
        provider=call.provider,
        model=call.model,
        prompt_version=call.prompt_version,
        purpose=call.purpose,
        input_tokens=call.input_tokens,
        output_tokens=call.output_tokens,
        cost_usd=None if call.cost_usd is None else float(call.cost_usd),
        latency_ms=call.latency_ms,
        cache_hit=call.cache_hit,
    )


def interpretation(
    conn: sa.Connection, table: sa.TableClause, signal_id: int
) -> tuple[schemas.Interpretation | None, schemas.LLMCall | None]:
    """The interpretation of a signal stored in `table` with its ledger row, or two Nones. A
    column the table lacks (a user topic's interpretation has no `summary`) reads as null."""
    stored = conn.execute(
        sa.select(table, sa.column("created_at", sa.DateTime(timezone=True))).where(
            table.c.signal_id == signal_id
        )
    ).one_or_none()
    if stored is None:
        return None, None
    found = schemas.Interpretation(
        **{name: getattr(stored, name, None) for name in schemas.Interpretation.model_fields}
    )
    return found, llm_call(conn, stored.llm_call_id)
