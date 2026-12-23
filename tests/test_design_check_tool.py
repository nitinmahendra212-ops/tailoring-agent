import httpx
import pytest

from tailoring_agent.tools import ToolRegistry
from tailoring_agent.tools.design_check import DesignCheckOutput, DesignCheckTool, StubDesignCheck
from tailoring_agent.tools.http import ServiceClient

SERVICE_BODY = {
    "similarity": 0.91,
    "level": "high",
    "matches": [{"item_id": "id_00012", "path": "gallery/id_00012.jpg", "similarity": 0.91}],
    "logos": [{"box": [10, 20, 60, 80], "confidence": 0.77, "label": "logo"}],
    "reasons": ["close match to catalogue item id_00012", "logo detected"],
    "needs_review": True,
}


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "ref.jpg"
    p.write_bytes(b"\xff\xd8\xff fake jpeg")
    return p


def tool_with(handler) -> DesignCheckTool:
    return DesignCheckTool(ServiceClient("http://design.test", retries=0, transport=httpx.MockTransport(handler)))


def test_service_result_parsed_and_file_uploaded(photo) -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.content
        return httpx.Response(200, json=SERVICE_BODY)

    out = tool_with(handler).run(DesignCheckTool.input_model(image_path=str(photo)))
    assert seen["path"] == "/check_design"
    assert b'name="image"; filename="ref.jpg"' in seen["body"] and b"fake jpeg" in seen["body"]
    assert out.source == "service" and out.level == "high" and out.needs_review
    assert out.matches[0].item_id == "id_00012" and out.logos[0].label == "logo"


def test_logo_forces_review_even_if_service_says_no(photo) -> None:
    body = {**SERVICE_BODY, "level": "low", "reasons": [], "needs_review": False}
    out = tool_with(lambda r: httpx.Response(200, json=body)).run(DesignCheckTool.input_model(image_path=str(photo)))
    assert out.needs_review


@pytest.mark.parametrize(
    "handler",
    [lambda r: httpx.Response(500), lambda r: httpx.Response(200, json={"level": "extreme"}),
     lambda r: httpx.Response(200, json=[])],
)
def test_service_failure_uses_stub(photo, handler) -> None:
    out = tool_with(handler).run(DesignCheckTool.input_model(image_path=str(photo)))
    assert out.source == "stub" and out.level == "low"
    assert "design check service failed" in out.warning


def test_missing_image_is_a_failed_call(tmp_path) -> None:
    res = ToolRegistry([DesignCheckTool()]).call("check_design", {"image_path": str(tmp_path / "nope.jpg")})
    assert not res.ok and "image not found" in res.error


def test_stub_canned_responses(photo) -> None:
    canned = DesignCheckOutput(similarity=0.88, level="high", reasons=["looks like a designer piece"], needs_review=True)
    tool = DesignCheckTool(stub=StubDesignCheck({"ref.jpg": canned}))
    out = tool.run(DesignCheckTool.input_model(image_path=str(photo)))
    assert out.source == "stub" and out.level == "high" and out.needs_review
    assert canned.source == "service"  # canned object not mutated
    other = photo.with_name("plain.jpg")
    other.write_bytes(b"x")
    assert tool.run(DesignCheckTool.input_model(image_path=str(other))).level == "low"
