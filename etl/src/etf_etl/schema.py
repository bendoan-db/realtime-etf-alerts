"""Canonical quote record: parsing and validation.

Everything here is a Spark SQL expression string, so the same rules drive the
silver expectations, the dead-letter filter, and the scoring view.
"""

from __future__ import annotations

# Fields of the JSON payload, in canonical naming.
QUOTE_FIELDS = ["event_id", "etf_id", "venue", "msg_type", "bid", "ask", "bid_size", "ask_size", "event_time"]

# Columns every source is normalized to before parsing.
RAW_COLUMNS = ["raw_value", "source_partition", "source_offset", "source_ts"]

# name -> condition that a valid record satisfies.
VALIDATION_RULES = {
    "has_event_id": "event_id IS NOT NULL",
    "has_instrument": "etf_id IS NOT NULL AND venue IS NOT NULL",
    "valid_event_time": "event_time IS NOT NULL",
    "positive_bid": "msg_type <> 'QUOTE' OR (bid IS NOT NULL AND bid > 0)",
    "ask_not_below_bid": "msg_type <> 'QUOTE' OR (ask IS NOT NULL AND bid IS NOT NULL AND ask >= bid)",
}


def parse_expressions(field_mapping: dict[str, str] | None = None) -> list[str]:
    """SELECT expressions that turn the raw frame into typed quote columns.

    Malformed values become NULL instead of raising, so validation can route
    them to the dead-letter table.
    """
    mapping = field_mapping or {}

    def field(name: str) -> str:
        return f"get_json_object(raw_value, '$.{mapping.get(name, name)}')"

    return [
        f"{field('event_id')} AS event_id",
        f"{field('etf_id')} AS etf_id",
        f"{field('venue')} AS venue",
        f"coalesce({field('msg_type')}, 'QUOTE') AS msg_type",
        f"try_cast({field('bid')} AS DOUBLE) AS bid",
        f"try_cast({field('ask')} AS DOUBLE) AS ask",
        f"try_cast({field('bid_size')} AS DOUBLE) AS bid_size",
        f"try_cast({field('ask_size')} AS DOUBLE) AS ask_size",
        f"try_to_timestamp({field('event_time')}) AS event_time",
        *RAW_COLUMNS,
    ]


def valid_condition() -> str:
    """True only when every validation rule holds (NULL counts as a failure)."""
    return " AND ".join(f"coalesce(({condition}), false)" for condition in VALIDATION_RULES.values())


def errors_expression() -> str:
    """Array of the names of the validation rules a record fails."""
    cases = ", ".join(
        f"CASE WHEN NOT coalesce(({condition}), false) THEN '{name}' END"
        for name, condition in VALIDATION_RULES.items()
    )
    return f"filter(array({cases}), x -> x IS NOT NULL)"


def parse_quotes(raw_df, field_mapping: dict[str, str] | None = None):
    """Typed quote columns from a raw frame (works on batch and streaming DataFrames)."""
    return raw_df.selectExpr(*parse_expressions(field_mapping))
