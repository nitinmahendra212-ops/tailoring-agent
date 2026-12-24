import httpx
import pytest

from tailoring_agent.tools import ToolRegistry
from tailoring_agent.tools.http import ServiceClient
from tailoring_agent.tools.recommender import RecommenderTool, RecommendInput, StubRecommender


def tool_with(handler) -> RecommenderTool:
    return RecommenderTool(ServiceClient("http://recsys.test", retries=0, transport=httpx.MockTransport(handler)))


@pytest.fixture
def photo(tmp_path):
    p = tmp_path / "ref.png"
    p.write_bytes(b"\x89PNG fake")
    return p


def test_customer_uses_get_with_k() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(method=request.method, path=request.url.path, k=request.url.params.get("k"))
        return httpx.Response(200, json={"customer_id": 42, "strategy": "ranker", "articles": [1, 2, 3, 4]})

    out = tool_with(handler).run(RecommendInput(customer_id="42", k=3))
    assert seen == {"method": "GET", "path": "/recommend/42", "k": "3"}
    assert out.articles == [1, 2, 3] and out.strategy == "ranker" and out.source == "service"


def test_customer_id_is_escaped() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["raw"] = request.url.raw_path
        return httpx.Response(200, json={"strategy": "popular", "articles": []})

    tool_with(handler).run(RecommendInput(customer_id="a/../b"))
    assert seen["raw"].startswith(b"/recommend/a%2F..%2Fb")


def test_image_uses_upload(photo) -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(method=request.method, path=request.url.path, body=request.content)
        return httpx.Response(200, json={"customer_id": None, "strategy": "image", "articles": [9, 8]})

    out = tool_with(handler).run(RecommendInput(image_path=str(photo), customer_id="7", k=2))
    assert seen["method"] == "POST" and seen["path"] == "/recommend/from-image"
    assert b'name="image"; filename="ref.png"' in seen["body"]
    assert b'name="customer_id"' in seen["body"] and b'name="k"' in seen["body"]
    assert out.articles == [9, 8] and out.strategy == "image"


@pytest.mark.parametrize("handler", [lambda r: httpx.Response(503), lambda r: httpx.Response(200, json={"x": 1}),
                                     lambda r: httpx.Response(200, text="not json")])
def test_service_failure_falls_back_to_stub(handler) -> None:
    out = tool_with(handler).run(RecommendInput(customer_id="42", k=4))
    assert out.source == "stub" and len(out.articles) == 4
    assert "recommender service failed" in out.warning


def test_offline_stub_per_customer() -> None:
    tool = RecommenderTool(stub=StubRecommender(by_customer={"c1": [5, 6, 7]}))
    assert tool.run(RecommendInput(customer_id="c1", k=2)).articles == [5, 6]
    assert tool.run(RecommendInput(customer_id="c2")).strategy == "stub_popular"


def test_registry_validation() -> None:
    reg = ToolRegistry([RecommenderTool()])
    assert not reg.call("recommend_designs", {"k": 3}).ok  # needs customer or image
    missing = reg.call("recommend_designs", {"image_path": "/nope.jpg"})
    assert not missing.ok and "image not found" in missing.error
    assert reg.call("recommend_designs", {"customer_id": "1"}).ok
