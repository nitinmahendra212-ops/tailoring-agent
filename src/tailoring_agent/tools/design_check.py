"""Design similarity tool: design-similarity's check_design over HTTP, with an offline stub.

The service takes a reference photo and returns the closest catalogue designs, any detected
logos and a coarse similarity level. The agent uses it to flag likely copies of branded designs
for the boutique to review before quoting.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError

from tailoring_agent.tools.base import Tool, ToolError
from tailoring_agent.tools.http import ServiceClient

ENV_URL = "DESIGN_CHECK_URL"


class DesignCheckInput(BaseModel):
    image_path: str = Field(description="Path of the customer's reference photo")


class DesignMatch(BaseModel):
    item_id: str
    path: str = ""
    similarity: float


class DetectedLogo(BaseModel):
    box: tuple[float, float, float, float]
    confidence: float
    label: str


class DesignCheckOutput(BaseModel):
    similarity: float = 0.0
    level: Literal["high", "medium", "low"] = "low"
    matches: list[DesignMatch] = Field(default_factory=list)
    logos: list[DetectedLogo] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    needs_review: bool = False
    source: Literal["service", "stub"] = "service"
    warning: str | None = None


class DesignCheckTool(Tool[DesignCheckInput, DesignCheckOutput]):
    name: ClassVar[str] = "check_design"
    description: ClassVar[str] = (
        "Compare the customer's reference photo with known catalogue designs and detect brand logos. "
        "Returns a similarity level and reasons the boutique should review the design."
    )
    input_model: ClassVar[type[BaseModel]] = DesignCheckInput
    output_model: ClassVar[type[BaseModel]] = DesignCheckOutput

    def __init__(self, client: ServiceClient | None = None, stub: StubDesignCheck | None = None) -> None:
        self.client = client
        self.stub = stub or StubDesignCheck()

    @classmethod
    def from_env(cls) -> DesignCheckTool:
        return cls(ServiceClient.from_env(ENV_URL, timeout=30.0))

    def run(self, args: DesignCheckInput) -> DesignCheckOutput:
        if not Path(args.image_path).is_file():
            raise ToolError(f"image not found: {args.image_path}")
        if self.client is None:
            return self.stub(args.image_path)
        try:
            body = self.client.post_file("/check_design", args.image_path, field="image")
            out = DesignCheckOutput.model_validate({**body, "source": "service"})
        except (ToolError, ValidationError, TypeError) as exc:
            out = self.stub(args.image_path)
            out.warning = f"design check service failed, used stub: {exc}"
            return out
        # Keep the service's flag but never drop a review request it implies.
        out.needs_review = out.needs_review or bool(out.reasons) or bool(out.logos)
        return out


class StubDesignCheck:
    """Offline stand-in. Returns canned results by file name, else a neutral 'low' result."""

    def __init__(self, responses: Mapping[str, DesignCheckOutput] | None = None) -> None:
        self.responses = dict(responses or {})

    def __call__(self, image_path: str) -> DesignCheckOutput:
        canned = self.responses.get(Path(image_path).name)
        if canned is not None:
            return canned.model_copy(update={"source": "stub"}, deep=True)
        return DesignCheckOutput(source="stub")
