from datetime import date

import pytest
from fastapi.testclient import TestClient

from tailoring_agent.agent import TailoringAgent
from tailoring_agent.api import MAX_IMAGE_BYTES, create_app
from tailoring_agent.graph import AgentDeps

FULL = "saree fall by 2 jan, ameerpet"


@pytest.fixture
def placed() -> list[str]:
    return []


@pytest.fixture
def client(tmp_path, placed) -> TestClient:
    def place(state) -> str:
        placed.append("ORD-1")
        return "ORD-1"

    agent = TailoringAgent(AgentDeps(today=lambda: date(2026, 12, 23), place_order=place))
    return TestClient(create_app(agent, upload_dir=tmp_path / "uploads"))


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_then_approve(client: TestClient, placed: list[str]) -> None:
    r = client.post("/chat", data={"message": FULL})
    body = r.json()
    assert r.status_code == 200 and body["awaiting_approval"] and body["draft"]["garment"] == "saree_fall"
    assert placed == []
    thread = body["thread_id"]
    r = client.post("/approve", json={"thread_id": thread, "approved": True})
    assert r.json()["order_id"] == "ORD-1" and placed == ["ORD-1"]
    r = client.post("/approve", json={"thread_id": thread, "approved": True})  # retried request
    assert r.status_code == 409 and placed == ["ORD-1"]
    assert client.get(f"/threads/{thread}").json()["order_id"] == "ORD-1"


def test_reject_via_api(client: TestClient, placed: list[str]) -> None:
    thread = client.post("/chat", data={"message": FULL, "thread_id": "abc"}).json()["thread_id"]
    assert thread == "abc"
    body = client.post("/approve", json={"thread_id": "abc", "approved": False}).json()
    assert body["order_id"] is None and not body["awaiting_approval"] and placed == []


def test_image_upload(client: TestClient, tmp_path) -> None:
    files = {"image": ("dress.jpg", b"\xff\xd8\xff fake", "image/jpeg")}
    r = client.post("/chat", data={"message": "stitch this blouse, I'll visit the shop", "thread_id": "img"},
                    files=files)
    assert r.status_code == 200
    saved = list((tmp_path / "uploads").iterdir())
    assert len(saved) == 1 and saved[0].suffix == ".jpg"


def test_bad_requests(client: TestClient) -> None:
    assert client.post("/chat", data={"message": ""}).status_code == 422
    bad_type = {"image": ("a.gif", b"GIF89a", "image/gif")}
    assert client.post("/chat", data={"message": "hi"}, files=bad_type).status_code == 415
    big = {"image": ("a.png", b"0" * (MAX_IMAGE_BYTES + 1), "image/png")}
    assert client.post("/chat", data={"message": "hi"}, files=big).status_code == 413
    assert client.get("/threads/nope").status_code == 404
    assert client.post("/approve", json={"thread_id": "", "approved": True}).status_code == 422
