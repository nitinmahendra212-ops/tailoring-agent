"""Conversation checkpoints and the customer profile store.

Checkpoints hold the graph state per thread (one chat). The profile store outlives threads: it
keeps each customer's area and last measurements per garment, so "same as last time" works in a
new chat.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from tailoring_agent.state import OrderDraft, state_serializer


def make_checkpointer(kind: Literal["memory", "sqlite"] = "memory", path: str | Path = "checkpoints.sqlite") -> Any:
    """In-memory saver for tests and the CLI, SQLite to keep chats across restarts."""
    if kind == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver(serde=state_serializer())
    if kind == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(str(path), check_same_thread=False)
        return SqliteSaver(conn, serde=state_serializer())
    raise ValueError(f"unknown checkpointer kind: {kind}")


@dataclass
class CustomerProfile:
    customer_id: str
    name: str | None = None
    location: str | None = None
    unit: str = "in"
    measurements: dict[str, dict[str, float]] = field(default_factory=dict)  # garment -> name -> value
    order_ids: list[str] = field(default_factory=list)

    def measurements_for(self, garment: str | None) -> dict[str, float]:
        return dict(self.measurements.get(garment or "", {}))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT,
    location TEXT,
    unit TEXT NOT NULL DEFAULT 'in',
    measurements TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    garment TEXT,
    draft TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_by_customer ON orders(customer_id, created_at);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProfileStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def get(self, customer_id: str) -> CustomerProfile | None:
        with self._lock:
            row = self._conn.execute("SELECT name, location, unit, measurements FROM customers WHERE customer_id = ?",
                                     (customer_id,)).fetchone()
            if row is None:
                return None
            orders = [r[0] for r in self._conn.execute(
                "SELECT order_id FROM orders WHERE customer_id = ? ORDER BY created_at, rowid", (customer_id,))]
        name, location, unit, measurements = row
        return CustomerProfile(customer_id, name, location, unit, json.loads(measurements), orders)

    def upsert(self, profile: CustomerProfile) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO customers (customer_id, name, location, unit, measurements, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(customer_id) DO UPDATE SET name = excluded.name, "
                "location = excluded.location, unit = excluded.unit, measurements = excluded.measurements, "
                "updated_at = excluded.updated_at",
                (profile.customer_id, profile.name, profile.location, profile.unit,
                 json.dumps(profile.measurements), _now()))

    def record_order(self, customer_id: str, draft: OrderDraft, order_id: str) -> CustomerProfile:
        """Save a placed order and refresh the profile's area and measurements from it."""
        profile = self.get(customer_id) or CustomerProfile(customer_id)
        if draft.location:
            profile.location = draft.location
        if draft.garment and draft.measurements:
            profile.measurements[draft.garment] = {**profile.measurements_for(draft.garment), **draft.measurements}
            profile.unit = draft.measurement_unit
        self.upsert(profile)
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?)",
                               (order_id, customer_id, draft.garment, draft.model_dump_json(), _now()))
        profile.order_ids.append(order_id)
        return profile

    def close(self) -> None:
        self._conn.close()


def apply_profile(draft: OrderDraft, profile: CustomerProfile | None) -> OrderDraft:
    """Fill gaps in the draft from the profile: saved measurements for "same as last time", and area."""
    if profile is None:
        return draft
    update: dict[str, Any] = {}
    saved = profile.measurements_for(draft.garment)
    if draft.measurement_source == "previous_order" and not draft.measurements and saved:
        update["measurements"] = saved
        update["measurement_unit"] = profile.unit
    if draft.location is None and profile.location:
        update["location"] = profile.location
    return draft.merge(update) if update else draft
