"""Recommender tool: fashion-recsys over HTTP, with an offline stub.

Known customers get their precomputed list from ``GET /recommend/{customer_id}``. With a reference
photo the tool uses ``POST /recommend/from-image`` instead, which handles new customers too. The
agent shows the results as "similar designs" next to the quote.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field, ValidationError, model_validator

from tailoring_agent.tools.base import Tool, ToolError
from tailoring_agent.tools.http import ServiceClient

ENV_URL = "RECSYS_URL"

# Popular article ids used when the service is not reachable (stand-ins, not real H&M ids).
STUB_POPULAR: tuple[int, ...] = (706016001, 372860001, 610776002, 759871002, 464297007, 751471001,
                                 448509014, 399223001, 841260003, 818320001, 706016002, 924243001)


class RecommendInput(BaseModel):
    customer_id: str | None = Field(default=None, description="Customer id known to the recommender")
    image_path: str | None = Field(default=None, description="Reference photo for image-based suggestions")
    k: int = Field(default=6, ge=1, le=50)

    @model_validator(mode="after")
    def _need_one(self) -> RecommendInput:
        if not self.customer_id and not self.image_path:
            raise ValueError("give customer_id or image_path")
        return self


class RecommendOutput(BaseModel):
    articles: list[int]
    strategy: str
    source: Literal["service", "stub"] = "service"
    warning: str | None = None


class _ServiceBody(BaseModel):
    strategy: str
    articles: list[int]


class StubRecommender:
    """Offline stand-in: a fixed popular list, optionally per customer."""

    def __init__(self, popular: tuple[int, ...] = STUB_POPULAR,
                 by_customer: dict[str, list[int]] | None = None) -> None:
        self.popular = list(popular)
        self.by_customer = dict(by_customer or {})

    def __call__(self, args: RecommendInput) -> RecommendOutput:
        if args.customer_id and args.customer_id in self.by_customer:
            items, strategy = self.by_customer[args.customer_id], "stub_customer"
        else:
            items, strategy = self.popular, "stub_popular"
        return RecommendOutput(articles=items[:args.k], strategy=strategy, source="stub")


class RecommenderTool(Tool[RecommendInput, RecommendOutput]):
    name: ClassVar[str] = "recommend_designs"
    description: ClassVar[str] = (
        "Suggest catalogue designs for the customer, from their purchase history or from a reference photo."
    )
    input_model: ClassVar[type[BaseModel]] = RecommendInput
    output_model: ClassVar[type[BaseModel]] = RecommendOutput

    def __init__(self, client: ServiceClient | None = None, stub: StubRecommender | None = None) -> None:
        self.client = client
        self.stub = stub or StubRecommender()

    @classmethod
    def from_env(cls) -> RecommenderTool:
        return cls(ServiceClient.from_env(ENV_URL, timeout=30.0))

    def _call_service(self, client: ServiceClient, args: RecommendInput) -> RecommendOutput:
        if args.image_path:
            data = {"k": str(args.k)}
            if args.customer_id:
                data["customer_id"] = args.customer_id
            body = client.post_file("/recommend/from-image", args.image_path, field="image", data=data)
        else:
            body = client.get_json(f"/recommend/{quote(args.customer_id or '', safe='')}", params={"k": args.k})
        parsed = _ServiceBody.model_validate(body)
        return RecommendOutput(articles=parsed.articles[:args.k], strategy=parsed.strategy)

    def run(self, args: RecommendInput) -> RecommendOutput:
        if args.image_path and not Path(args.image_path).is_file():
            raise ToolError(f"image not found: {args.image_path}")
        if self.client is None:
            return self.stub(args)
        try:
            return self._call_service(self.client, args)
        except (ToolError, ValidationError) as exc:
            out = self.stub(args)
            out.warning = f"recommender service failed, used stub: {exc}"
            return out
