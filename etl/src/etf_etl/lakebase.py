"""Lakebase (Postgres) access for the scoring handler and the jobs.

Credentials are short-lived OAuth tokens minted through the Databricks SDK for
the identity running the code; nothing is stored. State tables hold absolute
values, so re-applying a commit is harmless, and `source_progress` is written in
the same transaction as the state and the alerts it accounts for.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import psycopg
from databricks.sdk import WorkspaceClient
from psycopg.rows import dict_row

from etf_etl.alerts import AlertState
from etf_etl.config import LakebaseConfig
from etf_etl.features import KeyState

TOKEN_REFRESH_SECONDS = 45 * 60      # tokens last one hour

_FEATURE_COLUMNS = [
    "etf_id", "venue", "n_obs", "bid_mean", "bid_var", "ask_mean", "ask_var",
    "spread_mean_bps", "ret_var", "last_bid", "last_ask", "last_event_time",
]
_ALERT_COLUMNS = [
    "alert_id", "etf_id", "venue", "alert_type", "bucket_start", "first_fired", "last_fired",
    "occurrence_count", "max_priority", "cooldown_until", "last_event_seq", "last_batch_id",
]
BATCH_LOG_COLUMNS = [
    "batch_id", "n_rows", "n_skipped", "n_quotes", "n_scored", "n_rule_flagged", "n_model_flagged",
    "n_events", "n_suppressed", "rules_mode", "model_mode", "min_source_ts", "max_source_ts", "committed_at",
    "ms_collect", "ms_load", "ms_features", "ms_rules", "ms_model", "ms_decide", "ms_commit", "ms_total", "error",
]


NARRATIVE_COLUMNS = [
    "event_id", "alert_id", "event_seq", "etf_id", "venue", "alert_type", "priority", "status",
    "narrative", "narrative_source", "narrative_version", "llm_endpoint",
    "prompt_tokens", "completion_tokens", "generation_ms", "error", "alert_committed_at",
]
NARRATIVE_LOG_COLUMNS = [
    "n_pending", "n_written", "n_llm", "n_template", "n_failed", "ms_select", "ms_endpoint", "ms_total", "error",
]


def _as_datetime(value) -> datetime | None:
    if value is None:
        return None
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class Lakebase:
    def __init__(self, cfg: LakebaseConfig, workspace: WorkspaceClient | None = None):
        self.cfg = cfg
        self.state = cfg.state_schema
        self.log = cfg.log_schema
        self._workspace = workspace
        self._conn: psycopg.Connection | None = None
        self._connected_at = 0.0

    # ---- connection ------------------------------------------------------

    @property
    def workspace(self) -> WorkspaceClient:
        if self._workspace is None:
            self._workspace = WorkspaceClient()
        return self._workspace

    def _connect(self) -> psycopg.Connection:
        w = self.workspace
        endpoint = w.postgres.get_endpoint(name=self.cfg.endpoint_path)
        token = w.postgres.generate_database_credential(endpoint=self.cfg.endpoint_path).token
        conn = psycopg.connect(
            host=endpoint.status.hosts.host,
            dbname=self.cfg.database,
            user=w.current_user.me().user_name,
            password=token,
            sslmode="require",
            connect_timeout=15,
            autocommit=True,
            row_factory=dict_row,
        )
        conn.execute("SET TIME ZONE 'UTC'")
        return conn

    @property
    def conn(self) -> psycopg.Connection:
        """An open connection, re-established before the OAuth token expires."""
        stale = time.time() - self._connected_at > TOKEN_REFRESH_SECONDS
        if self._conn is None or self._conn.closed or self._conn.broken or stale:
            self.close()
            self._conn = self._connect()
            self._connected_at = time.time()
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # ---- setup -----------------------------------------------------------

    def ensure_project(self) -> bool:
        """Create the Lakebase project if it is missing. Returns True if it was created."""
        from databricks.sdk.errors import NotFound
        from databricks.sdk.service.postgres import Project, ProjectSpec

        w = self.workspace
        try:
            w.postgres.get_project(name=self.cfg.project_path)
            return False
        except NotFound:
            w.postgres.create_project(
                project=Project(spec=ProjectSpec(display_name=self.cfg.project)),
                project_id=self.cfg.project,
            ).wait()
            return True

    def create_tables(self) -> None:
        s, g = self.state, self.log
        statements = [
            f"CREATE SCHEMA IF NOT EXISTS {s}",
            f"CREATE SCHEMA IF NOT EXISTS {g}",
            f"""CREATE TABLE IF NOT EXISTS {s}.feature_state (
                    etf_id TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    n_obs BIGINT NOT NULL,
                    bid_mean DOUBLE PRECISION NOT NULL,
                    bid_var DOUBLE PRECISION NOT NULL,
                    ask_mean DOUBLE PRECISION NOT NULL,
                    ask_var DOUBLE PRECISION NOT NULL,
                    spread_mean_bps DOUBLE PRECISION NOT NULL,
                    ret_var DOUBLE PRECISION NOT NULL,
                    last_bid DOUBLE PRECISION NOT NULL,
                    last_ask DOUBLE PRECISION NOT NULL,
                    last_event_time TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    PRIMARY KEY (etf_id, venue))""",
            f"""CREATE TABLE IF NOT EXISTS {s}.alert_state (
                    alert_id TEXT PRIMARY KEY,
                    etf_id TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    bucket_start TIMESTAMPTZ NOT NULL,
                    first_fired TIMESTAMPTZ NOT NULL,
                    last_fired TIMESTAMPTZ NOT NULL,
                    occurrence_count BIGINT NOT NULL,
                    max_priority INT NOT NULL,
                    cooldown_until TIMESTAMPTZ NOT NULL,
                    last_event_seq INT NOT NULL,
                    last_batch_id BIGINT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
            f"CREATE INDEX IF NOT EXISTS alert_state_key_idx ON {s}.alert_state (etf_id, bucket_start DESC)",
            f"""CREATE TABLE IF NOT EXISTS {s}.source_progress (
                    source_partition INT PRIMARY KEY,
                    last_offset BIGINT NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now())""",
            f"""CREATE TABLE IF NOT EXISTS {g}.alert_events (
                    event_id TEXT PRIMARY KEY,
                    alert_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_seq INT NOT NULL,
                    etf_id TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    priority INT NOT NULL,
                    event_time TIMESTAMPTZ NOT NULL,
                    trigger_source_ts TIMESTAMPTZ NOT NULL,
                    batch_id BIGINT NOT NULL,
                    payload JSONB NOT NULL,
                    committed_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp())""",
            f"CREATE INDEX IF NOT EXISTS alert_events_committed_idx ON {g}.alert_events (committed_at)",
            f"""CREATE TABLE IF NOT EXISTS {g}.batch_log (
                    batch_id BIGINT NOT NULL,
                    attempt_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                    n_rows INT, n_skipped INT, n_quotes INT, n_scored INT,
                    n_rule_flagged INT, n_model_flagged INT, n_events INT, n_suppressed INT,
                    rules_mode TEXT, model_mode TEXT,
                    min_source_ts TIMESTAMPTZ, max_source_ts TIMESTAMPTZ, committed_at TIMESTAMPTZ,
                    ms_collect DOUBLE PRECISION, ms_load DOUBLE PRECISION, ms_features DOUBLE PRECISION,
                    ms_rules DOUBLE PRECISION, ms_model DOUBLE PRECISION, ms_decide DOUBLE PRECISION,
                    ms_commit DOUBLE PRECISION, ms_total DOUBLE PRECISION,
                    error TEXT,
                    PRIMARY KEY (batch_id, attempt_at))""",
            f"CREATE INDEX IF NOT EXISTS batch_log_attempt_idx ON {g}.batch_log (attempt_at)",
            # One row per narrated alert event, written by the narrative dispatch flow.
            f"""CREATE TABLE IF NOT EXISTS {g}.alert_narratives (
                    event_id TEXT PRIMARY KEY,
                    alert_id TEXT NOT NULL,
                    event_seq INT NOT NULL,
                    etf_id TEXT NOT NULL,
                    venue TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    priority INT NOT NULL,
                    status TEXT NOT NULL,
                    narrative TEXT,
                    narrative_source TEXT,
                    narrative_version TEXT,
                    llm_endpoint TEXT,
                    prompt_tokens INT,
                    completion_tokens INT,
                    generation_ms DOUBLE PRECISION,
                    error TEXT,
                    alert_committed_at TIMESTAMPTZ NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp())""",
            f"CREATE INDEX IF NOT EXISTS alert_narratives_alert_idx ON {g}.alert_narratives (alert_id, event_seq DESC)",
            f"CREATE INDEX IF NOT EXISTS alert_narratives_created_idx ON {g}.alert_narratives (created_at)",
            f"""CREATE TABLE IF NOT EXISTS {g}.narrative_log (
                    drain_at TIMESTAMPTZ PRIMARY KEY DEFAULT clock_timestamp(),
                    n_pending INT, n_written INT, n_llm INT, n_template INT, n_failed INT,
                    ms_select DOUBLE PRECISION, ms_endpoint DOUBLE PRECISION, ms_total DOUBLE PRECISION,
                    error TEXT)""",
        ]
        # The state tables rewrite a small set of rows many times a second.
        # Vacuum them eagerly and leave room for in-page updates.
        for table in ("feature_state", "alert_state", "source_progress"):
            statements.append(
                f"""ALTER TABLE {s}.{table} SET (
                        fillfactor = 70,
                        autovacuum_vacuum_scale_factor = 0,
                        autovacuum_vacuum_threshold = 200,
                        autovacuum_vacuum_cost_delay = 0)"""
            )
        for statement in statements:
            self.conn.execute(statement)

    def tables_exist(self) -> bool:
        row = self.conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL AND to_regclass(%s) IS NOT NULL AS ok",
            (f"{self.state}.feature_state", f"{self.log}.alert_events"),
        ).fetchone()
        return bool(row["ok"])

    def narrative_tables_exist(self) -> bool:
        row = self.conn.execute(
            "SELECT to_regclass(%s) IS NOT NULL AND to_regclass(%s) IS NOT NULL AS ok",
            (f"{self.log}.alert_narratives", f"{self.log}.narrative_log"),
        ).fetchone()
        return bool(row["ok"])

    def truncate_state(self) -> None:
        s = self.state
        self.conn.execute(f"TRUNCATE {s}.feature_state, {s}.alert_state, {s}.source_progress")

    # ---- scoring handler: load -------------------------------------------

    def load_progress(self) -> dict[int, int]:
        rows = self.conn.execute(f"SELECT source_partition, last_offset FROM {self.state}.source_progress").fetchall()
        return {r["source_partition"]: r["last_offset"] for r in rows}

    def load_feature_state(self, etf_ids: list[str]) -> dict[tuple[str, str], KeyState]:
        rows = self.conn.execute(
            f"SELECT {', '.join(_FEATURE_COLUMNS)} FROM {self.state}.feature_state WHERE etf_id = ANY(%s)",
            (etf_ids,),
        ).fetchall()
        return {
            (r["etf_id"], r["venue"]): KeyState(
                n_obs=r["n_obs"], bid_mean=r["bid_mean"], bid_var=r["bid_var"],
                ask_mean=r["ask_mean"], ask_var=r["ask_var"], spread_mean_bps=r["spread_mean_bps"],
                ret_var=r["ret_var"], last_bid=r["last_bid"], last_ask=r["last_ask"],
                last_event_ts=r["last_event_time"].timestamp(),
            )
            for r in rows
        }

    def load_alert_state(self, etf_ids: list[str], since: datetime) -> list[AlertState]:
        rows = self.conn.execute(
            f"""SELECT {', '.join(_ALERT_COLUMNS)} FROM {self.state}.alert_state
                WHERE etf_id = ANY(%s) AND bucket_start >= %s""",
            (etf_ids, since),
        ).fetchall()
        return [AlertState(**r) for r in rows]

    # ---- scoring handler: commit -----------------------------------------

    def commit(
        self,
        feature_state: dict[tuple[str, str], KeyState],
        alert_states: list[AlertState],
        events: list[dict],
        progress: dict[int, int],
    ) -> None:
        """Write one micro-batch's results in a single transaction."""
        s, g = self.state, self.log
        conn = self.conn
        with conn.transaction():
            if feature_state:
                keys = list(feature_state)
                states = [feature_state[k] for k in keys]
                conn.execute(
                    f"""INSERT INTO {s}.feature_state ({', '.join(_FEATURE_COLUMNS)}, updated_at)
                        SELECT u.*, now() FROM unnest(
                            %s::text[], %s::text[], %s::bigint[], %s::float8[], %s::float8[], %s::float8[],
                            %s::float8[], %s::float8[], %s::float8[], %s::float8[], %s::float8[], %s::timestamptz[]
                        ) AS u
                        ON CONFLICT (etf_id, venue) DO UPDATE SET
                            n_obs = EXCLUDED.n_obs, bid_mean = EXCLUDED.bid_mean, bid_var = EXCLUDED.bid_var,
                            ask_mean = EXCLUDED.ask_mean, ask_var = EXCLUDED.ask_var,
                            spread_mean_bps = EXCLUDED.spread_mean_bps, ret_var = EXCLUDED.ret_var,
                            last_bid = EXCLUDED.last_bid, last_ask = EXCLUDED.last_ask,
                            last_event_time = EXCLUDED.last_event_time, updated_at = EXCLUDED.updated_at""",
                    (
                        [k[0] for k in keys], [k[1] for k in keys],
                        [st.n_obs for st in states],
                        [st.bid_mean for st in states], [st.bid_var for st in states],
                        [st.ask_mean for st in states], [st.ask_var for st in states],
                        [st.spread_mean_bps for st in states], [st.ret_var for st in states],
                        [st.last_bid for st in states], [st.last_ask for st in states],
                        [datetime.fromtimestamp(st.last_event_ts, tz=timezone.utc) for st in states],
                    ),
                )
            if alert_states:
                updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in _ALERT_COLUMNS[4:])
                with conn.cursor() as cur:
                    cur.executemany(
                        f"""INSERT INTO {s}.alert_state ({', '.join(_ALERT_COLUMNS)}, updated_at)
                            VALUES ({', '.join(['%s'] * len(_ALERT_COLUMNS))}, now())
                            ON CONFLICT (alert_id) DO UPDATE SET {updates}, updated_at = now()""",
                        [
                            (
                                a.alert_id, a.etf_id, a.venue, a.alert_type,
                                _as_datetime(a.bucket_start), _as_datetime(a.first_fired), _as_datetime(a.last_fired),
                                a.occurrence_count, a.max_priority, _as_datetime(a.cooldown_until),
                                a.last_event_seq, a.last_batch_id,
                            )
                            for a in alert_states
                        ],
                    )
            if events:
                with conn.cursor() as cur:
                    cur.executemany(
                        f"""INSERT INTO {g}.alert_events
                                (event_id, alert_id, event_type, event_seq, etf_id, venue, alert_type, priority,
                                 event_time, trigger_source_ts, batch_id, payload)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                            ON CONFLICT (event_id) DO NOTHING""",
                        [
                            (
                                e["event_id"], e["alert_id"], e["event_type"], e["event_seq"], e["etf_id"],
                                e["venue"], e["alert_type"], e["priority"], _as_datetime(e["event_time"]),
                                _as_datetime(e["trigger_source_ts"]), e["batch_id"], json.dumps(e["payload"]),
                            )
                            for e in events
                        ],
                    )
            if progress:
                conn.execute(
                    f"""INSERT INTO {s}.source_progress (source_partition, last_offset, updated_at)
                        SELECT u.*, now() FROM unnest(%s::int[], %s::bigint[]) AS u
                        ON CONFLICT (source_partition) DO UPDATE SET
                            last_offset = GREATEST({s}.source_progress.last_offset, EXCLUDED.last_offset),
                            updated_at = EXCLUDED.updated_at""",
                    (list(progress), list(progress.values())),
                )

    def log_batch(self, row: dict) -> None:
        columns = [c for c in BATCH_LOG_COLUMNS if c in row]
        self.conn.execute(
            f"""INSERT INTO {self.log}.batch_log ({', '.join(columns)})
                VALUES ({', '.join(['%s'] * len(columns))})""",
            [_as_datetime(row[c]) if c.endswith("_ts") or c == "committed_at" else row[c] for c in columns],
        )

    # ---- narrative dispatch -------------------------------------------------

    def load_pending_narratives(
        self, event_types: list[str], priorities: list[int], max_age_minutes: float, limit: int
    ) -> list[dict]:
        """Alert events that should have a narrative and do not: most severe first, then oldest."""
        g = self.log
        return self.conn.execute(
            f"""SELECT e.event_id, e.alert_id, e.event_seq, e.etf_id, e.venue, e.alert_type, e.priority,
                       e.committed_at, e.payload
                FROM {g}.alert_events e
                WHERE e.committed_at > now() - make_interval(secs => %s)
                  AND e.event_type = ANY(%s)
                  AND e.priority = ANY(%s)
                  AND NOT EXISTS (SELECT 1 FROM {g}.alert_narratives n WHERE n.event_id = e.event_id)
                ORDER BY e.priority, e.committed_at
                LIMIT %s""",
            (max_age_minutes * 60.0, list(event_types), list(priorities), limit),
        ).fetchall()

    def write_narratives(self, rows: list[dict]) -> int:
        """Insert narratives. An event that already has one keeps it. Returns the rows inserted."""
        if not rows:
            return 0
        conn = self.conn
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {self.log}.alert_narratives ({', '.join(NARRATIVE_COLUMNS)})
                    VALUES ({', '.join(['%s'] * len(NARRATIVE_COLUMNS))})
                    ON CONFLICT (event_id) DO NOTHING""",
                [
                    [_as_datetime(row[c]) if c == "alert_committed_at" else row[c] for c in NARRATIVE_COLUMNS]
                    for row in rows
                ],
            )
            return cur.rowcount

    def log_narrative_drain(self, row: dict) -> None:
        columns = [c for c in NARRATIVE_LOG_COLUMNS if c in row]
        self.conn.execute(
            f"""INSERT INTO {self.log}.narrative_log ({', '.join(columns)})
                VALUES ({', '.join(['%s'] * len(columns))})""",
            [row[c] for c in columns],
        )

    # ---- jobs --------------------------------------------------------------

    def query(self, sql: str, params=None) -> list[dict]:
        return self.conn.execute(sql, params).fetchall()

    def execute(self, sql: str, params=None) -> int:
        return self.conn.execute(sql, params).rowcount
