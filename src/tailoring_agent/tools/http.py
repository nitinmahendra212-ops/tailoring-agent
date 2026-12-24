"""Small JSON-over-HTTP client shared by the remote tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from tailoring_agent.tools.base import ToolError


class ServiceClient:
    """Call a JSON service (GET, POST JSON or a file upload) and return the decoded body.

    Every failure (connection, timeout, HTTP status, non-JSON body) is raised as ``ToolError`` so
    callers only need one except clause to fall back to an offline implementation.
    """

    def __init__(self, base_url: str, timeout: float = 10.0, retries: int = 1,
                 transport: httpx.BaseTransport | None = None, headers: dict[str, str] | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport, headers=headers)

    @classmethod
    def from_env(cls, var: str, **kwargs: Any) -> ServiceClient | None:
        """Client for the URL in env var ``var``, or None when unset (offline mode)."""
        url = os.environ.get(var)
        return cls(url, **kwargs) if url else None

    def _request(self, path: str, method: str = "POST", **kwargs: Any) -> Any:
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                resp = self._client.request(method, path, **kwargs)
            except httpx.TransportError as exc:  # connect errors and timeouts: worth a retry
                last = exc
                continue
            if resp.status_code >= 500:
                last = ToolError(f"{self.base_url}{path} returned {resp.status_code}")
                continue
            if resp.status_code >= 400:
                raise ToolError(f"{self.base_url}{path} returned {resp.status_code}: {resp.text[:200]}")
            try:
                return resp.json()
            except ValueError as exc:
                raise ToolError(f"{self.base_url}{path} returned non-JSON body") from exc
        raise ToolError(f"{self.base_url}{path} unavailable: {last}")

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self._request(path, method="GET", params=params)

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        return self._request(path, json=payload)

    def post_file(self, path: str, file_path: str | Path, field: str = "file",
                  data: dict[str, str] | None = None) -> Any:
        p = Path(file_path)
        if not p.is_file():
            raise ToolError(f"file not found: {p}")
        with p.open("rb") as f:
            return self._request(path, files={field: (p.name, f.read())}, data=data or {})

    def close(self) -> None:
        self._client.close()
