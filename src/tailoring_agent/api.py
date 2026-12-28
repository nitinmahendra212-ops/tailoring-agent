"""HTTP API.

    uvicorn tailoring_agent.api:app --port 8003

POST /chat is multipart (message, optional thread_id, customer_id and image file) so a phone app
can send a photo with the text. POST /approve is the only other way to resume an order waiting for
approval; it returns 409 when nothing is waiting, so a retried request never places twice.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from tailoring_agent.agent import TailoringAgent, TurnResult
from tailoring_agent.graph import AgentDeps, default_registry
from tailoring_agent.memory import ProfileStore, make_checkpointer
from tailoring_agent.tracing import JsonlTracer

MAX_IMAGE_BYTES = 8 * 1024 * 1024
_IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


class ChatReply(BaseModel):
    thread_id: str
    replies: list[str]
    awaiting_approval: bool
    approval_request: dict[str, Any] | None = None
    order_id: str | None = None
    draft: dict[str, Any] = Field(default_factory=dict)


class ApproveRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool
    comment: str | None = None


def _reply(thread_id: str, res: TurnResult) -> ChatReply:
    draft = res.state.get("draft")
    return ChatReply(thread_id=thread_id, replies=res.replies, awaiting_approval=res.awaiting_approval,
                     approval_request=res.approval_request, order_id=res.order_id,
                     draft=draft.model_dump(mode="json") if draft is not None else {})


def agent_from_env() -> TailoringAgent:
    """Agent configured by env: TA_SQLITE, TA_PROFILES, TA_TRACE, TA_ONLINE=1."""
    sqlite, profiles, trace = os.getenv("TA_SQLITE"), os.getenv("TA_PROFILES"), os.getenv("TA_TRACE")
    deps = AgentDeps(registry=default_registry(offline=os.getenv("TA_ONLINE") != "1"),
                     profiles=ProfileStore(profiles) if profiles else None)
    checkpointer = make_checkpointer("sqlite", sqlite) if sqlite else make_checkpointer("memory")
    return TailoringAgent(deps, checkpointer=checkpointer, tracer=JsonlTracer(trace) if trace else None)


def create_app(agent: TailoringAgent | None = None, upload_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="tailoring-agent")
    app.state.agent = agent
    uploads = Path(upload_dir) if upload_dir else Path(os.getenv("TA_UPLOADS", "data/uploads"))

    def get_agent() -> TailoringAgent:
        if app.state.agent is None:
            app.state.agent = agent_from_env()
        return app.state.agent  # type: ignore[no-any-return]

    async def save_image(image: UploadFile) -> str:
        suffix = _IMAGE_TYPES.get(image.content_type or "")
        if suffix is None:
            raise HTTPException(415, f"unsupported image type: {image.content_type}")
        data = await image.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image is larger than 8 MB")
        if not data:
            raise HTTPException(422, "image is empty")
        uploads.mkdir(parents=True, exist_ok=True)
        path = uploads / f"{uuid.uuid4().hex}{suffix}"
        path.write_bytes(data)
        return str(path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatReply)
    async def chat(message: Annotated[str, Form(min_length=1, max_length=4000)],
                   thread_id: Annotated[str | None, Form()] = None,
                   customer_id: Annotated[str | None, Form()] = None,
                   image: Annotated[UploadFile | None, File()] = None) -> ChatReply:
        thread = thread_id or uuid.uuid4().hex
        image_path = await save_image(image) if image is not None and image.filename else None
        res = get_agent().send(thread, message, image_path=image_path, customer_id=customer_id)
        return _reply(thread, res)

    @app.post("/approve", response_model=ChatReply)
    def approve(req: ApproveRequest) -> ChatReply:
        try:
            res = get_agent().approve(req.thread_id, req.approved, comment=req.comment)
        except LookupError as exc:
            raise HTTPException(409, str(exc)) from exc
        return _reply(req.thread_id, res)

    @app.get("/threads/{thread_id}", response_model=ChatReply)
    def thread(thread_id: str) -> ChatReply:
        ag = get_agent()
        values = ag.state(thread_id)
        if not values:
            raise HTTPException(404, "unknown thread")
        pending = ag.pending_approval(thread_id)
        res = TurnResult(replies=[], awaiting_approval=pending is not None, approval_request=pending,
                         order_id=values.get("order_id"), state=values)
        return _reply(thread_id, res)

    return app


app = create_app()
