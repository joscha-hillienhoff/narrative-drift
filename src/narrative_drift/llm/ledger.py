"""Cost ledger: one `llm_calls` row per answered LLM request, and a summary of them."""

from dataclasses import dataclass

import sqlalchemy as sa

from narrative_drift.llm.providers import Completion, Provider

llm_calls = sa.table(
    "llm_calls",
    sa.column("id", sa.BigInteger),
    sa.column("provider", sa.Text),
    sa.column("model", sa.Text),
    sa.column("prompt_version", sa.Text),
    sa.column("purpose", sa.Text),
    sa.column("input_tokens", sa.Integer),
    sa.column("output_tokens", sa.Integer),
    sa.column("cost_usd", sa.Numeric),
    sa.column("latency_ms", sa.Double),
    sa.column("cache_hit", sa.Boolean),
)


def record_call(
    conn: sa.Connection,
    provider: Provider,
    purpose: str,
    prompt_version: str,
    completion: Completion,
) -> int:
    return conn.execute(
        sa.insert(llm_calls)
        .values(
            provider=provider.name,
            model=provider.model,
            prompt_version=prompt_version,
            purpose=purpose,
            input_tokens=completion.input_tokens,
            output_tokens=completion.output_tokens,
            cost_usd=completion.cost_usd,
            latency_ms=completion.latency_ms,
            cache_hit=completion.cache_hit,
        )
        .returning(llm_calls.c.id)
    ).scalar_one()


@dataclass(frozen=True)
class CostRow:
    provider: str
    model: str
    purpose: str
    calls: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    """Sum over the calls whose cost is known."""
    unpriced: int
    """Calls without a reported cost."""
    mean_latency_ms: float


def cost_summary(conn: sa.Connection) -> list[CostRow]:
    """Ledger totals per provider, model and purpose."""
    c = llm_calls.c
    rows = conn.execute(
        sa.select(
            c.provider,
            c.model,
            c.purpose,
            sa.func.count().label("calls"),
            sa.func.count().filter(c.cache_hit).label("cache_hits"),
            sa.func.sum(c.input_tokens).label("input_tokens"),
            sa.func.sum(c.output_tokens).label("output_tokens"),
            sa.func.coalesce(sa.func.sum(c.cost_usd), 0).label("cost_usd"),
            sa.func.count().filter(c.cost_usd.is_(None)).label("unpriced"),
            sa.func.avg(c.latency_ms).label("mean_latency_ms"),
        )
        .group_by(c.provider, c.model, c.purpose)
        .order_by(c.provider, c.model, c.purpose)
    ).all()
    return [
        CostRow(
            provider=row.provider,
            model=row.model,
            purpose=row.purpose,
            calls=row.calls,
            cache_hits=row.cache_hits,
            input_tokens=int(row.input_tokens),
            output_tokens=int(row.output_tokens),
            cost_usd=float(row.cost_usd),
            unpriced=row.unpriced,
            mean_latency_ms=float(row.mean_latency_ms),
        )
        for row in rows
    ]


def format_costs(rows: list[CostRow]) -> str:
    header = ("provider", "model", "purpose", "calls", "cached", "in", "out", "usd", "ms")

    def cost(usd: float, unpriced: int) -> str:
        text = f"{usd:.6f}"
        return f"{text} (+{unpriced} unpriced)" if unpriced else text

    lines = [
        (
            row.provider,
            row.model,
            row.purpose,
            str(row.calls),
            str(row.cache_hits),
            str(row.input_tokens),
            str(row.output_tokens),
            cost(row.cost_usd, row.unpriced),
            f"{row.mean_latency_ms:.0f}",
        )
        for row in rows
    ]
    total_calls = sum(row.calls for row in rows)
    lines.append(
        (
            "total",
            "",
            "",
            str(total_calls),
            str(sum(row.cache_hits for row in rows)),
            str(sum(row.input_tokens for row in rows)),
            str(sum(row.output_tokens for row in rows)),
            cost(sum(row.cost_usd for row in rows), sum(row.unpriced for row in rows)),
            "",
        )
    )
    widths = [max(len(cell) for cell in column) for column in zip(header, *lines, strict=True)]
    numeric = set(range(3, 9))
    return "\n".join(
        "  ".join(
            cell.rjust(width) if i in numeric else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()
        for cells in (header, *lines)
    )
