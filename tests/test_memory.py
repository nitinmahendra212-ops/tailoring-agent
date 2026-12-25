from datetime import date

import pytest

from tailoring_agent.agent import TailoringAgent
from tailoring_agent.graph import AgentDeps
from tailoring_agent.memory import CustomerProfile, ProfileStore, apply_profile, make_checkpointer
from tailoring_agent.state import OrderDraft

WED = date(2026, 12, 23)
BLOUSE = "blouse bust 34 waist 30 shoulder 14 length 15 by 10 jan, madhapur"


def test_profile_store_roundtrip(tmp_path) -> None:
    path = tmp_path / "profiles.sqlite"
    store = ProfileStore(path)
    assert store.get("c1") is None
    draft = OrderDraft(garment="blouse", measurements={"bust": 34, "waist": 30}, location="madhapur")
    store.record_order("c1", draft, "ORD-1")
    store.record_order("c1", OrderDraft(garment="blouse", measurements={"waist": 31}), "ORD-2")
    store.close()

    profile = ProfileStore(path).get("c1")
    assert profile.location == "madhapur" and profile.order_ids == ["ORD-1", "ORD-2"]
    assert profile.measurements_for("blouse") == {"bust": 34.0, "waist": 31.0}
    assert profile.measurements_for("kurta") == {}


def test_upsert_overwrites() -> None:
    store = ProfileStore()
    store.upsert(CustomerProfile("c1", name="Asha", location="abids"))
    store.upsert(CustomerProfile("c1", name="Asha", location="kondapur"))
    assert store.get("c1").location == "kondapur"


def test_apply_profile_only_fills_gaps() -> None:
    profile = CustomerProfile("c1", location="abids", measurements={"blouse": {"bust": 34.0}})
    draft = OrderDraft(garment="blouse", measurement_source="previous_order")
    filled = apply_profile(draft, profile)
    assert filled.measurements == {"bust": 34.0} and filled.location == "abids"
    given = OrderDraft(garment="blouse", measurements={"bust": 36.0}, location="madhapur")
    assert apply_profile(given, profile) == given
    assert apply_profile(draft, None) == draft


def test_same_as_last_time_in_new_thread() -> None:
    store = ProfileStore()
    agent = TailoringAgent(AgentDeps(today=lambda: WED, place_order=lambda s: "ORD-1", profiles=store))
    agent.send("chat-1", BLOUSE, customer_id="c9")
    assert agent.send("chat-1", "yes").order_id == "ORD-1"

    res = agent.send("chat-2", "another blouse, same as last time, by 15 jan", customer_id="c9")
    draft = res.state["draft"]
    assert draft.measurements["bust"] == 34.0 and draft.location == "madhapur"
    assert res.awaiting_approval


def test_sqlite_checkpointer_keeps_chat_across_restarts(tmp_path) -> None:
    path = tmp_path / "chk.sqlite"
    deps = AgentDeps(today=lambda: WED)
    first = TailoringAgent(deps, make_checkpointer("sqlite", path))
    first.send("t", "need a kurta")
    second = TailoringAgent(deps, make_checkpointer("sqlite", path))
    res = second.send("t", "bust 36 waist 32 hip 38 shoulder 15 length 40")
    assert res.state["draft"].garment == "kurta" and res.state["turns"] == 2
    assert res.state["pending_field"] == "deadline"


def test_unknown_checkpointer_kind() -> None:
    with pytest.raises(ValueError):
        make_checkpointer("redis")  # type: ignore[arg-type]
