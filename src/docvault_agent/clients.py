"""HTTP clients for DocVault API (Project 1) and DocVault-RAG (Project 4).

Both are called with the *caller's own* DocVault API key, for every request. The agent
holds no privileged credential, so DocVault's and the RAG service's row-level security
decide what it can read or change: a prompt-injected "delete tenant B's documents" still
runs as tenant A and gets a 404.

Status codes are translated into the tool layer's vocabulary: 408/429/5xx and network
errors are transient (retried), 404/409/422 explain themselves to the model, 401 stops
the run.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import httpx

from docvault_agent.tools.base import FatalToolError, ToolInputError, TransientToolError


class AuthError(FatalToolError):
    """The caller's DocVault key is missing, invalid or revoked."""


@dataclass(slots=True)
class Tenant:
    tenant_id: UUID
    name: str


def _raise_for(response: httpx.Response, what: str) -> None:
    code = response.status_code
    if code < 400:
        return
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if code == 401:
        raise AuthError(f"{what}: invalid or revoked DocVault API key")
    if code in (408, 425, 429) or code >= 500:
        retry_after = response.headers.get("retry-after")
        raise TransientToolError(
            f"{what} returned {code}",
            float(retry_after) if retry_after and retry_after.isdigit() else None,
        )
    if code == 404:
        raise ToolInputError(f"{what}: not found (it may not exist or may belong to someone else)")
    raise ToolInputError(f"{what} returned {code}: {detail}")


class _Client:
    service = "service"

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        api_key: str,
        *,
        what: str,
        headers: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        try:
            response = await self._http.request(
                method,
                path,
                headers={"Authorization": f"Bearer {api_key}", **(headers or {})},
                **kwargs,
            )
        except httpx.TimeoutException as exc:
            raise TransientToolError(f"{what}: {self.service} timed out") from exc
        except httpx.HTTPError as exc:
            raise TransientToolError(f"{what}: {self.service} unreachable ({exc})") from exc
        _raise_for(response, what)
        return response


class DocVaultClient(_Client):
    service = "DocVault"

    async def me(self, api_key: str) -> Tenant:
        try:
            body = (await self._request("GET", "/v1/me", api_key, what="identify caller")).json()
        except (TransientToolError, ToolInputError) as exc:
            raise AuthError(str(exc)) from exc
        return Tenant(UUID(body["tenant_id"]), body["name"])

    async def list(
        self, api_key: str, *, query: str | None, tag: str | None, limit: int
    ) -> list[dict[str, Any]]:
        params = {k: v for k, v in {"q": query, "tag": tag, "limit": limit}.items() if v}
        r = await self._request(
            "GET", "/v1/documents", api_key, what="list documents", params=params
        )
        return r.json()["items"]

    async def get(self, api_key: str, doc_id: UUID) -> dict[str, Any]:
        r = await self._request(
            "GET", f"/v1/documents/{doc_id}", api_key, what=f"document {doc_id}"
        )
        return r.json()

    async def create(
        self, api_key: str, *, title: str, content: str, tags: list[str], idempotency_key: str
    ) -> dict[str, Any]:
        # DocVault stores the first response under this key and replays it, so a retry
        # after a timeout or a resume after a crash never creates a second document.
        r = await self._request(
            "POST",
            "/v1/documents",
            api_key,
            what="create document",
            json={"title": title, "content": content, "tags": tags},
            headers={"Idempotency-Key": idempotency_key},
        )
        return r.json()

    async def update(self, api_key: str, doc_id: UUID, changes: dict[str, Any]) -> dict[str, Any]:
        # PATCH sets fields to absolute values, so repeating it is harmless.
        r = await self._request(
            "PATCH", f"/v1/documents/{doc_id}", api_key, what=f"update {doc_id}", json=changes
        )
        return r.json()

    async def delete(self, api_key: str, doc_id: UUID) -> None:
        await self._request("DELETE", f"/v1/documents/{doc_id}", api_key, what=f"delete {doc_id}")


@dataclass(slots=True)
class SearchHit:
    document_id: str  # the DocVault id when the document came from DocVault
    title: str
    section: str
    content: str
    pages: str | None
    score: float


class RagClient(_Client):
    service = "DocVault-RAG"

    async def search(self, api_key: str, query: str, *, k: int) -> list[SearchHit]:
        r = await self._request(
            "POST",
            "/v1/search",
            api_key,
            what="search",
            json={"query": query, "k": k, "mode": "hybrid"},
        )
        hits = r.json()["hits"]
        if not hits:
            return []
        # RAG ids are internal; map them to DocVault ids so the agent can open, cite and
        # act on the same document it found.
        docs = await self._request(
            "GET", "/v1/documents", api_key, what="index listing", params={"limit": 500}
        )
        refs = {
            d["id"]: d["source_ref"] if d["source"] == "docvault" else d["id"] for d in docs.json()
        }
        out = []
        for h in hits:
            start, end = h.get("page_start"), h.get("page_end")
            pages = None if start is None else (f"{start}" if start == end else f"{start}-{end}")
            out.append(
                SearchHit(
                    document_id=refs.get(h["document_id"], h["document_id"]),
                    title=h["title"],
                    section=h["context"],
                    content=h["content"],
                    pages=pages,
                    score=round(float(h["score"]), 4),
                )
            )
        return out


def parse_updated(doc: dict[str, Any]) -> str:
    return datetime.fromisoformat(doc["updated_at"]).date().isoformat()
