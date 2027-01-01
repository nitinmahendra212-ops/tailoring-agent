import json
from datetime import date

import httpx
import pytest

from tailoring_agent import rules
from tailoring_agent.state import OrderDraft
from tailoring_agent.tools import ToolError, ToolRegistry
from tailoring_agent.tools.http import ServiceClient
from tailoring_agent.tools.order_parser import OrderParserTool, order_to_draft

WED = date(2026, 12, 23)


def client_for(handler) -> ServiceClient:
    return ServiceClient("http://parser.test", retries=1, transport=httpx.MockTransport(handler))


# ----------------------------------------------------------------- rules


@pytest.mark.parametrize(
    "text, garment",
    [("need a blouse stitched", "blouse"), ("ravika kuttali", "blouse"), ("saree fall pico cheyandi", "saree_fall"),
     ("2 pant alteration", "trousers"), ("something for my son", "other")],
)
def test_rule_garments(text, garment) -> None:
    assert rules.parse_message(text, WED)["garment"] == garment


def test_rule_measurements_do_not_double_count() -> None:
    order = rules.parse_message("Blouse: front neck 7, back neck 9, sleeve length 6, length 15, bust-34.5", WED)
    got = {m["name"]: m["value"] for m in order["measurements"]}
    assert got == {"front_neck": 7, "back_neck": 9, "sleeve_length": 6, "length": 15, "bust": 34.5}
    assert {m["unit"] for m in order["measurements"]} == {"in"}
    cm = rules.parse_message("kurta chest 96cm waist 80 cm", WED)
    assert {m["unit"] for m in cm["measurements"]} == {"cm"}


@pytest.mark.parametrize(
    "text, expected",
    [("need it tomorrow", date(2026, 12, 24)), ("kal tak chahiye", date(2026, 12, 24)),
     ("ellundi lopala", date(2026, 12, 25)), ("by friday", date(2026, 12, 25)), ("by wed", date(2026, 12, 30)),
     ("before 2nd jan", date(2027, 1, 2)), ("deliver 28/12", date(2026, 12, 28)), ("no rush", None)],
)
def test_rule_deadlines(text, expected) -> None:
    assert rules.find_deadline(text, WED) == expected


@pytest.mark.parametrize(
    "text, expected",
    [("deliver jan 5", date(2027, 1, 5)), ("by January 3rd please", date(2027, 1, 3)),
     ("before 5th of january", date(2027, 1, 5)), ("sept 2", date(2027, 9, 2)),
     ("waist 30 decent fit by friday", date(2026, 12, 25)), ("need by 31 nov or kal", date(2026, 12, 24)),
     ("31/11 or 2/1", date(2027, 1, 2))],
)
def test_rule_deadline_month_names(text, expected) -> None:
    assert rules.find_deadline(text, WED) == expected


def test_rule_deadline_leap_day_rolls_to_leap_year() -> None:
    assert rules.find_deadline("by 29 feb", WED) == date(2028, 2, 29)
    assert rules.find_deadline("by 29 feb", date(2027, 3, 1)) == date(2028, 2, 29)
    assert rules.find_deadline("30 feb", WED) is None


def test_rule_quantity_changes_and_reference() -> None:
    order = rules.parse_message("3 kurti shorten and add lining, like this https://pin.it/Ab12", WED)
    assert order["quantity"] == 3
    assert {c["action"] for c in order["changes"]} == {"shorten", "add_lining"}
    assert order["reference"] == {"kind": "link", "detail": "https://pin.it/Ab12"}
    assert "quantity" not in rules.parse_message("length 38 kurta", WED)


# ----------------------------------------------------------------- mapping


def test_order_to_draft_maps_fields() -> None:
    order = {"garment": "blouse", "quantity": 2, "deadline": "2026-12-30",
             "measurements": [{"name": "bust", "value": 86, "unit": "cm"}],
             "changes": [{"action": "shorten", "part": "sleeve", "amount": 1, "unit": None}],
             "reference": {"kind": "link", "detail": "https://pin.it/x"}, "notes": "gold piping"}
    draft = OrderDraft().merge(order_to_draft(order))
    assert draft.garment == "blouse" and draft.quantity == 2
    assert draft.measurements == {"bust": 86.0} and draft.measurement_unit == "cm"
    assert draft.changes[0].unit is None and draft.changes[0].amount == 1
    assert draft.reference_image == "https://pin.it/x" and draft.notes == "gold piping"
    assert draft.deadline == date(2026, 12, 30)


def test_previous_order_reference_sets_measurement_source() -> None:
    out = order_to_draft({"garment": "kurta", "reference": {"kind": "previous_order"}})
    assert out == {"garment": "kurta", "measurement_source": "previous_order"}
    assert order_to_draft({"garment": "other"}) == {}


# ----------------------------------------------------------------- tool


def test_service_response_used() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"order": {"garment": "lehenga", "deadline": "2027-01-05"}})

    out = OrderParserTool(client_for(handler)).run(OrderParserTool.input_model(message="lehenga", message_date=WED))
    assert out.source == "service" and out.draft == {"garment": "lehenga", "deadline": "2027-01-05"}
    assert seen == {"message": "lehenga", "message_date": "2026-12-23"}


@pytest.mark.parametrize(
    "handler",
    [
        lambda r: httpx.Response(503),
        lambda r: httpx.Response(200, text="not json"),
        lambda r: httpx.Response(200, json={"order": {"garment": "blouse", "quantity": 0}}),
        lambda r: httpx.Response(200, json=[1, 2]),
    ],
)
def test_falls_back_to_rules(handler) -> None:
    out = ToolRegistry([OrderParserTool(client_for(handler))]).call(
        "parse_order", {"message": "blouse bust 34 by friday", "message_date": "2026-12-23"})
    assert out.ok
    assert out.output["source"] == "fallback" and "parser service failed" in out.output["warning"]
    assert out.output["draft"]["garment"] == "blouse"
    assert out.output["draft"]["deadline"] == "2026-12-25"


def test_offline_without_client(monkeypatch) -> None:
    monkeypatch.delenv("ORDER_PARSER_URL", raising=False)
    tool = OrderParserTool.from_env()
    assert tool.client is None
    out = tool.run(tool.input_model(message="kurta waist 30", message_date=WED))
    assert out.source == "fallback" and out.warning is None


def test_client_retries_then_raises() -> None:
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectError("refused")

    with pytest.raises(ToolError, match="unavailable"):
        client_for(handler).post_json("/parse", {})
    assert len(calls) == 2


def test_client_4xx_is_not_retried() -> None:
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(422, json={"detail": "bad"})

    with pytest.raises(ToolError, match="422"):
        client_for(handler).post_json("/parse", {})
    assert len(calls) == 1
